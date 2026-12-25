//! A routed expert as a list of byte REGIONS, so an upstream snapshot can be streamed without
//! a repack.
//!
//! A rivoli `.f4` layer file holds each expert as one contiguous, 4096-aligned block. An
//! upstream DeepSeek-V4.1 shard does not: an expert's six tensors sit in two contiguous runs
//! (its three e8m0 scale grids among every expert's scales, its three e2m1 weight matrices
//! among every expert's weights), at offsets no O_DIRECT block divides. Measured over the
//! 1214 snapshot's whole index (`docs/investigations/standard-formats.md` §3.2): 15,744
//! experts, every one exactly two runs, the same intra-run order in all of them, none across
//! two shards, 0 of 31,488 runs starting on a 4 KiB boundary, 43 ending inside their shard's
//! last 4 KiB.
//!
//! So an expert becomes up to six [`ReadRegion`]s: an fd, a [`DiskSpan`] and a slot offset.
//! Each is read as its aligned superset ([`ReadWindow`]) and only its useful window lands at
//! `slot + slot_off` — copied, or decoded where the span is a compressed block of an indexed
//! layer file ([`super::compressed`]); the six kernel pointers then address the useful bytes wherever the
//! regions put them. An FP8 expert ([`super::expert::FP8_NAMING`]) is the same two-run shape,
//! slot layout at `super::expert::fp8_slot`. The slot layout is derived per expert and must be the SAME for every
//! expert of a set ([`ExpertSet::open_snapshot`] refuses otherwise), because a routed pool
//! carries one set of six projection offsets.

use anyhow::{Context, Result, ensure};
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;

use super::compressed::BlockCodec;
use super::expert::{ExpertNaming, F4_NAMING_V4, FP8_NAMING};
use super::header::RoutedFmt;
use super::set::{Blocks, ExpertSet, SetDims};
use super::tensors::Safetensors;
use crate::quant::VQ_ALIGN;

/// O_DIRECT block alignment: offset, length and buffer must all be multiples of it.
pub const ALIGN: usize = VQ_ALIGN;

/// What an O_DIRECT read of the useful bytes `[begin, begin + len)` must fetch: the aligned
/// superset starting at `start`, `nbytes` long, with the `len` useful bytes `sub` bytes into
/// it. The one statement of that arithmetic: the host reader ([`read_regions_into`]) and the
/// demand ring's bounce copy both slice and judge a completed read through it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadWindow {
    pub start: usize,
    pub nbytes: usize,
    pub sub: usize,
    pub len: usize,
}

impl ReadWindow {
    pub fn of(begin: usize, len: usize) -> Self {
        let start = begin & !(ALIGN - 1);
        Self {
            start,
            nbytes: (begin + len).next_multiple_of(ALIGN) - start,
            sub: begin - start,
            len,
        }
    }

    /// Where the useful bytes sit in the aligned read.
    pub fn useful(&self) -> std::ops::Range<usize> {
        self.sub..self.sub + self.len
    }

    /// Whether a read that returned `got` bytes holds every useful byte. A read past
    /// end-of-file returns less than `nbytes` and is whole down to the useful window's end;
    /// less than that is a real mid-file short read.
    pub fn covered_by(&self, got: usize) -> bool {
        got >= self.useful().end
    }
}

/// One block's extent on disk and what it becomes: `len` bytes at file offset `begin`, which
/// `codec` decodes to `raw_len` bytes. A raw span (every snapshot region, every v1 layer-file
/// block) has `raw_len == len`; a compressed block starts block-aligned and shrinks on disk.
/// The one statement of a read's source, shared by the host reader, the routed geometry's
/// table and the demand ring's queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskSpan {
    pub begin: usize,
    pub len: usize,
    pub raw_len: usize,
    pub codec: BlockCodec,
}

impl DiskSpan {
    /// A span stored verbatim: `len` bytes that land as they are.
    pub fn raw(begin: usize, len: usize) -> Self {
        Self {
            begin,
            len,
            raw_len: len,
            codec: BlockCodec::Raw,
        }
    }

    /// The same bytes taken as stored — a compressed record kept whole rather than decoded,
    /// which is what a compressed-in-RAM pool slot holds.
    pub fn as_stored(self) -> Self {
        Self::raw(self.begin, self.len)
    }

    /// The aligned superset an O_DIRECT read of this span fetches.
    pub fn window(self) -> ReadWindow {
        ReadWindow::of(self.begin, self.len)
    }
}

/// One contiguous read of an expert: `span` of `fd`, landing at byte `slot_off` of the
/// expert's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadRegion {
    pub fd: RawFd,
    pub span: DiskSpan,
    pub slot_off: usize,
}

/// **Every region of one expert must land inside ONE `stride`-byte slot, at a block-aligned
/// offset, disjoint from the others.** Both slot builders hold it by construction (a layer
/// file's one region sits at offset 0; [`ExpertSet::open_snapshot`] places each run at the
/// next block boundary), and the routed pool checks it once per set because its reads are
/// unchecked device copies.
///
/// What breaks without it: a region past the stride overwrites the NEIGHBOURING slot, i.e.
/// another resident expert's weights, at a moment that depends on when the reaper reaps — a
/// timing-dependent cross-expert corruption, which is the shape of the defect in
/// `docs/investigations/glm-nondeterminism.md`. Two overlapping regions leave one projection
/// holding another's bytes. An unaligned offset would let [`read_regions_into`]'s direct read,
/// which writes its window's tail padding, reach into the next region. A region's extent is
/// its `raw_len`, which a raw region's copy writes as `len` — so a raw span whose two lengths
/// differ is refused too, or the extent checked would not be the extent written.
pub fn check_slot_fit(regions: &[ReadRegion], stride: usize) -> Result<()> {
    for r in regions {
        let DiskSpan { len, raw_len, .. } = r.span;
        ensure!(
            r.span.codec.is_compressed() || len == raw_len,
            "raw region of {len} bytes claims {raw_len} raw: a raw read lands as it is stored"
        );
    }
    let mut spans: Vec<(usize, usize)> = regions
        .iter()
        .map(|r| (r.slot_off, r.slot_off + r.span.raw_len))
        .collect();
    spans.sort_unstable();
    let mut end = 0;
    for (lo, hi) in spans {
        ensure!(
            lo % ALIGN == 0 && lo >= end && hi <= stride,
            "region [{lo}, {hi}) is off a {ALIGN}-byte boundary, overlaps the previous one \
             (ending {end}), or runs past the {stride}-byte slot; the copy would corrupt another \
             projection or another resident expert"
        );
        end = hi;
    }
    Ok(())
}

/// Read every region of one expert into `slot` on the host — the preloads, the secondary
/// tier, the drafter's slab, the snapshot gate; the demand ring does the same through its
/// bounce arena.
///
/// The regions must fit `slot` by [`check_slot_fit`], checked here on every call. A region
/// whose aligned window starts at its own bytes and fits the slot at an aligned address is
/// read STRAIGHT into the slot (a rivoli layer file's one region into an [`AlignedBuf`] or a
/// pool slot: no copy, as the preload always did); the fit rule is what keeps the window's
/// tail padding off the next region. Any other is read into `staging` and its useful window
/// copied to `slot[slot_off..]`, or — for a compressed region — decoded there by its codec;
/// `staging` grows on demand and is the caller's, so a loop over a set allocates it once.
pub fn read_regions_into(
    regions: &[ReadRegion],
    slot: &mut [u8],
    staging: &mut Vec<u8>,
) -> Result<()> {
    let cap = slot.len();
    check_slot_fit(regions, cap)?;
    for r in regions {
        let w = r.span.window();
        let direct = r.span.codec == BlockCodec::Raw
            && w.sub == 0
            && r.slot_off + w.nbytes <= cap
            && slot[r.slot_off..].as_ptr().align_offset(ALIGN) == 0;
        if direct {
            let got = pread_full(r.fd, &mut slot[r.slot_off..r.slot_off + w.nbytes], w.start)?;
            whole(r, w, got)?;
        } else {
            let buf = staged(staging, w.nbytes)?;
            let got = pread_full(r.fd, buf, w.start)?;
            whole(r, w, got)?;
            let dst = &mut slot[r.slot_off..r.slot_off + r.span.raw_len];
            r.span.codec.decode_into(&buf[w.useful()], dst)?;
        }
    }
    Ok(())
}

/// Refuse a read that stopped before `r`'s useful bytes did.
fn whole(r: &ReadRegion, w: ReadWindow, got: usize) -> Result<()> {
    ensure!(
        w.covered_by(got),
        "short read: {got} bytes at {} of fd {}, the window needs {}",
        w.start,
        r.fd,
        w.useful().end
    );
    Ok(())
}

/// A zeroed host buffer at a block-aligned address, so [`read_regions_into`] can read an
/// aligned region straight into it instead of through staging.
pub struct AlignedBuf {
    buf: Vec<u8>,
    pad: usize,
    len: usize,
}

impl AlignedBuf {
    pub fn zeroed(len: usize) -> Self {
        let buf = vec![0u8; len + ALIGN];
        let pad = buf.as_ptr().align_offset(ALIGN).min(ALIGN);
        Self { buf, pad, len }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.buf[self.pad..self.pad + self.len]
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf[self.pad..self.pad + self.len]
    }
}

/// An `n`-byte, block-aligned slice of `staging`, growing it if it is too small.
fn staged(staging: &mut Vec<u8>, n: usize) -> Result<&mut [u8]> {
    if staging.len() < n + ALIGN {
        staging.resize(n + ALIGN, 0);
    }
    let pad = staging.as_ptr().align_offset(ALIGN);
    staging
        .get_mut(pad..pad + n)
        .with_context(|| format!("no {ALIGN}-aligned {n}-byte window in the staging buffer"))
}

/// `pread` until `buf` is full or the file ends; returns the bytes read.
fn pread_full(fd: RawFd, buf: &mut [u8], at: usize) -> Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        // SAFETY: `buf[done..]` is a live, writable slice of the stated length.
        let n = unsafe {
            libc::pread(
                fd,
                buf[done..].as_mut_ptr().cast(),
                buf.len() - done,
                (at + done) as libc::off_t,
            )
        };
        match n {
            0 => break,
            n if n > 0 => done += n as usize,
            _ => {
                let e = std::io::Error::last_os_error();
                if e.kind() != std::io::ErrorKind::Interrupted {
                    return Err(e).with_context(|| format!("pread fd {fd} at {}", at + done));
                }
            }
        }
    }
    Ok(done)
}

/// Where one region lands in the slot: what every expert of a set must share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RegionShape {
    len: usize,
    slot_off: usize,
}

/// One contiguous run of an expert's tensors in one shard.
#[derive(Clone, Copy, Debug)]
struct Run {
    shard: usize,
    begin: usize,
    shape: RegionShape,
}

/// One expert's runs, in file order, and the six projection offsets they imply in descriptor
/// order: gate weights, gate scale, up weights, up scale, down weights, down scale.
#[derive(Clone, Debug)]
struct ExpertLayout {
    runs: Vec<Run>,
    proj: [usize; 6],
}

impl ExpertLayout {
    /// The part every expert of a set must share: lengths and offsets, never file positions.
    fn shape(&self) -> (Vec<RegionShape>, [usize; 6]) {
        (self.runs.iter().map(|r| r.shape).collect(), self.proj)
    }

    /// The slot bytes the layout spans, rounded up to the O_DIRECT block.
    fn stride(&self) -> usize {
        let end = self.runs.iter().map(|r| r.shape.slot_off + r.shape.len);
        end.max().unwrap_or(0).next_multiple_of(ALIGN)
    }
}

/// Locate expert `base`'s six tensors, check each dtype and shape against `d`, and coalesce
/// the ones adjacent in one shard into runs placed at block-aligned slot offsets.
fn expert_layout(
    st: &Safetensors,
    base: &str,
    naming: &ExpertNaming,
    d: &SetDims,
) -> Result<ExpertLayout> {
    let (expert_in, moe_inter) = (d.expert_in, d.moe_inter);
    let mut tensors = Vec::with_capacity(6);
    let wanted = naming.tensors(expert_in, moe_inter);
    for (slot, (name, dtype, shape)) in wanted.into_iter().enumerate() {
        let name = format!("{base}.{name}");
        let (at, got) = st.locate(&name, dtype)?;
        ensure!(
            got == shape,
            "{name}: shape {got:?}, a .{} expert at ({expert_in}, {moe_inter}) needs {shape:?}",
            naming.fmt.ext()
        );
        tensors.push((at, slot));
    }
    tensors.sort_by_key(|(at, _)| (at.shard, at.begin));
    let mut runs: Vec<Run> = Vec::new();
    let mut proj = [0; 6];
    for (at, slot) in tensors {
        let end = runs.last().map_or(0, |r| r.shape.slot_off + r.shape.len);
        proj[slot] = match runs
            .last_mut()
            .filter(|r| r.shard == at.shard && r.begin + r.shape.len == at.begin)
        {
            Some(run) => {
                run.shape.len += at.len;
                run.shape.slot_off + run.shape.len - at.len
            }
            None => {
                let slot_off = end.next_multiple_of(ALIGN);
                let shape = RegionShape {
                    len: at.len,
                    slot_off,
                };
                runs.push(Run {
                    shard: at.shard,
                    begin: at.begin,
                    shape,
                });
                slot_off
            }
        };
    }
    // Scales and weights: more runs means the tensors are scattered, as when a shard boundary
    // falls inside an expert.
    ensure!(
        runs.len() <= 2,
        "{base}: its tensors sit in {} separate runs (an expert split across shards), a routed \
         slot is read as a scale run and a weight run",
        runs.len()
    );
    Ok(ExpertLayout { runs, proj })
}

/// A snapshot-backed set's read table: one O_DIRECT fd per shard, and per expert the
/// `(shard, file offset)` of each region. Shapes are the set's, shared by every expert.
pub(super) struct SnapshotTable {
    pub(super) fmt: RoutedFmt,
    files: Vec<std::fs::File>,
    /// `regions_per_expert` entries per expert, experts layer-major from the set's first.
    starts: Vec<(usize, usize)>,
    shape: Vec<RegionShape>,
    /// The slot the shape spans, and the six projection offsets inside it.
    pub(super) stride: usize,
    pub(super) proj: [usize; 6],
}

impl SnapshotTable {
    /// Expert `row`'s regions, where `row` counts experts from the set's first.
    pub(super) fn regions(&self, row: usize) -> Result<Vec<ReadRegion>> {
        let k = self.shape.len();
        let starts = self
            .starts
            .get(row * k..(row + 1) * k)
            .with_context(|| format!("expert row {row} is outside the snapshot table"))?;
        Ok(starts
            .iter()
            .zip(&self.shape)
            .map(|(&(shard, begin), s)| ReadRegion {
                fd: self.files[shard].as_raw_fd(),
                span: DiskSpan::raw(begin, s.len),
                slot_off: s.slot_off,
            })
            .collect())
    }

    pub(super) fn regions_per_expert(&self) -> usize {
        self.shape.len()
    }
}

/// What a `transformers` multimodal wrapper prefixes its decoder's tensor names with.
pub const WRAPPED_DECODER: &str = "model.language_model.";

impl ExpertSet {
    /// [`Self::open_snapshot`] under DeepSeek-V4's own tensor names
    /// ([`crate::quant::v4_expert_base`]), the trunk's routed experts.
    pub fn open_v4_snapshot(st: &Safetensors, d: SetDims) -> Result<Self> {
        let n = d.n_experts;
        Self::open_snapshot(st, &|l, e| crate::quant::v4_expert_base(l, e, n), d)
    }

    /// [`Self::open_snapshot_as`] for block-128 FP8 experts under the names a `transformers`
    /// multimodal wrapper gives its decoder's: GLM-5.3-Flash's routed experts.
    pub fn open_fp8_snapshot(st: &Safetensors, d: SetDims) -> Result<Self> {
        let name = |l: usize, e: usize| format!("{WRAPPED_DECODER}layers.{l}.mlp.experts.{e}");
        Self::open_snapshot_as(st, &name, &FP8_NAMING, d)
    }

    /// [`Self::open_snapshot_as`] for FP4 experts whose projections are spelled as DeepSeek-V4
    /// spells them ([`F4_NAMING_V4`]).
    pub fn open_snapshot(
        st: &Safetensors,
        name: &dyn Fn(usize, usize) -> String,
        d: SetDims,
    ) -> Result<Self> {
        Self::open_snapshot_as(st, name, &F4_NAMING_V4, d)
    }

    /// Open the routed experts of an UPSTREAM snapshot, read in place; `name(layer, expert)` is
    /// an expert's tensor prefix (`layers.3.ffn.experts.7`), and `naming` its projections'
    /// names, dtypes and format.
    ///
    /// Every expert in `d`'s layers is located through `st`'s index, shape-checked, and
    /// coalesced into regions; the set's slot layout is expert 0's, and an expert whose
    /// layout differs is refused by name, as is one split into more than two runs. The format is
    /// `naming.fmt`: the bytes are the ones that format's kernel reads.
    pub fn open_snapshot_as(
        st: &Safetensors,
        name: &dyn Fn(usize, usize) -> String,
        naming: &ExpertNaming,
        d: SetDims,
    ) -> Result<Self> {
        let layers = d.layers()?;
        let n_experts = d.n_experts;
        ensure!(
            !layers.is_empty() && n_experts > 0,
            "empty snapshot expert set: layers {layers:?}, {n_experts} experts"
        );
        let mut starts = Vec::new();
        let mut first: Option<ExpertLayout> = None;
        for (l, e) in layers.flat_map(|l| (0..n_experts).map(move |e| (l, e))) {
            let base = name(l, e);
            let lay = expert_layout(st, &base, naming, &d)?;
            let set = first.get_or_insert_with(|| lay.clone());
            ensure!(
                set.shape() == lay.shape(),
                "{base}: region layout {:?} differs from the set's {:?}; a routed pool carries \
                 one slot layout",
                lay.shape(),
                set.shape()
            );
            starts.extend(lay.runs.iter().map(|r| (r.shard, r.begin)));
        }
        let lay = first.context("no expert was located")?;
        let files = st
            .shard_paths()
            .iter()
            .map(|p| open_shard(p))
            .collect::<Result<_>>()?;
        let table = SnapshotTable {
            fmt: naming.fmt,
            files,
            starts,
            shape: lay.shape().0,
            stride: lay.stride(),
            proj: lay.proj,
        };
        Ok(Self::from_blocks(d, Blocks::Snapshot(table)))
    }
}

/// A shard opened for the expert stream: O_DIRECT, so a read neither fills nor evicts the
/// page cache the resident set was loaded through.
///
/// Buffered under `cfg(test)`, and only there: O_DIRECT's `open` is EINVAL on tmpfs and
/// overlayfs, which is where unit tests' scratch lives (and CI's container). Every region read
/// is aligned either way, so the unit tests still score the alignment arithmetic. The cold
/// snapshot the equivalence gate reads is on NFS, which does not enforce O_DIRECT alignment,
/// so a misaligned read is caught by the arithmetic tests and not by any recorded run.
fn open_shard(path: &Path) -> Result<std::fs::File> {
    let shown = path.display();
    #[cfg(not(test))]
    return super::layer_file::open_direct(&path.to_string_lossy())
        .with_context(|| format!("open {shown} O_DIRECT"));
    #[cfg(test)]
    return std::fs::File::open(path).with_context(|| format!("open {shown}"));
}

#[cfg(test)]
mod tests;
