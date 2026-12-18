//! Opening a routed-expert set for DECODE: one O_DIRECT fd per layer, confronted with the
//! dims the caller believes in, and the read specs the streamer turns into NVMe DMA.
//!
//! The read half of what [`super::layer`] writes. Everything here is a check made once at
//! open, because at decode the bytes go from NVMe straight into a pool slot and the host
//! never looks at them — a set opened against a transposed `(expert_in, moe_inter)` streams
//! the wrong bytes for the rest of the run and nothing downstream can tell.
//!
//! [`f4_source`] and [`f4_layer_range`] are here rather than with the rest of
//! `manifest.json` ([`super::meta`]) because the range is not provenance: it is the input to
//! the [`SetDims`] two lines below, the loader's ONLY source for which layers exist, and a
//! `0..num_hidden_layers` guess is precisely wrong for the partial artifact it describes.
//! The producer travels with it for the reason its own doc gives — the two shapes must
//! agree, and one function between them is the cheapest way to guarantee that.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::os::fd::{AsRawFd, RawFd};

pub use super::compressed::BlockCodec;
use super::compressed::{
    self, FLAG_RANS, FLAG_RANS_MXFP8, FLAG_RAW, FLAG_ZSTD, IndexDims, LayerCodec, LayerIndex,
    read_block_into,
};
use super::header::{EXPERT_HEADER_BYTES, ExpertHeader, LayerDims, RoutedFmt};
use crate::quant::{VQ_DIM, VQ_K};

/// The dimensions an expert set is opened against. `n_layers` is EXCLUSIVE and is the
/// CALLER's bound, not the artifact's — the pin opens one layer past `cfg.n_layers` when
/// the MTP head has an expert file, and the V4 pin bounds it by the artifact's own
/// `f4_source` range ([`super::meta::f4_layer_range`]) rather than by `num_hidden_layers`.
///
/// A struct rather than five positional `usize`s, because nothing about a transposed
/// `(expert_in, moe_inter)` fails a check: the set opens, every length matches, and it streams
/// the wrong bytes. Five bare `usize`s in a row is the argument list that gets transposed.
#[derive(Clone, Copy)]
pub struct SetDims {
    /// First layer with a file, and one past the last — [`SetDims::new`] takes them as the
    /// `Range` they are and splits them here only to keep `SetDims` `Copy`. GLM's starts
    /// after the dense prefix and may run one past `cfg.n_layers` for the MTP head; V4's is
    /// the artifact's own `f4_source` range ([`super::meta::f4_layer_range`]), and V4 has no dense
    /// layers at all.
    pub first_layer: usize,
    pub n_layers: usize,
    pub n_experts: usize,
    pub expert_in: usize,
    pub moe_inter: usize,
}

impl SetDims {
    /// Build from the layer range and the expert-block dims.
    ///
    /// Positional, against the "named fields make a transposition visible" argument above —
    /// and the callers pass `cfg.hidden` for `expert_in` (`pin.rs`, `tests/f4_loading.rs`),
    /// correct for GLM and V4, where the two widths are one number. A K3 site written
    /// `SetDims::new(range, cfg.n_experts, cfg.hidden, cfg.moe_inter)` is exactly the
    /// substitution this struct exists to prevent, and nothing at the call site flags it.
    pub fn new(
        layers: std::ops::Range<usize>,
        n_experts: usize,
        expert_in: usize,
        moe_inter: usize,
    ) -> Self {
        Self {
            first_layer: layers.start,
            n_layers: layers.end,
            n_experts,
            expert_in,
            moe_inter,
        }
    }
}

/// Where one layer file's blocks live: fixed v1 stride, or a validated v2/v3 index table.
enum LayerLayout {
    Fixed { hbytes: usize },
    Indexed(LayerIndex),
}

/// One block read: an aligned O_DIRECT range in `fd`, plus how its bytes decode.
/// [`BlockCodec::Raw`] has `raw_len` useful bytes at `begin`; a compressed codec has
/// `disk_len` bytes at `begin` decoding to `raw_len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertReadSpec {
    pub fd: RawFd,
    pub begin: usize,
    pub disk_len: usize,
    pub raw_len: usize,
    pub codec: BlockCodec,
}

impl ExpertReadSpec {
    pub fn is_compressed(self) -> bool {
        self.codec.is_compressed()
    }
    pub fn is_zstd(self) -> bool {
        self.codec.is_zstd()
    }
    pub fn is_rans(self) -> bool {
        self.codec.is_rans()
    }
    pub fn is_rans_mxfp8(self) -> bool {
        self.codec.is_rans_mxfp8()
    }
}

/// The per-layer expert files, opened O_DIRECT — one type for every routed format
/// ([`RoutedFmt`]). Routed experts (`0..n_experts`) stream via [`ExpertSet::read_spec`];
/// where the format carries a shared block (`.vq3`/`.i4`, block `n_experts`) it is read
/// once for resident placement via [`ExpertSet::shared_block`].
pub struct ExpertSet {
    files: Vec<std::fs::File>, // O_DIRECT, index = layer - first_layer
    layouts: Vec<LayerLayout>,
    first_layer: usize,
    n_layers: usize,
    n_experts: usize,
    stride: usize,
    expert_bytes: usize,
    /// Carried from [`RoutedFmt::has_shared`] so [`Self::shared_block`] and the length
    /// check in [`Self::open_routed`] can never disagree about whether block `n_experts`
    /// exists.
    has_shared: bool,
    /// Which format these blocks are, and where its six projections sit inside one — both
    /// resolved at open, from the same [`RoutedFmt`] that sized the file, so a tier cannot
    /// be built against another format's layout ([`RoutedFmt::slot_offsets`]).
    fmt: RoutedFmt,
    slot_offsets: [usize; 6],
}

impl ExpertSet {
    /// Open the routed expert set in one format. See [`RoutedFmt`] — extension,
    /// block-start offset, header magic, block count and block geometry are all read
    /// from it.
    ///
    /// ONE opener rather than one per format, because those are the entire difference and
    /// the pin chooses between them at RUNTIME — separate entry points meant writing the
    /// identical dimension list once each, and nothing about a transposed
    /// `(expert_in, moe_inter)` fails a length check: every set opens and streams the wrong
    /// bytes.
    pub fn open_routed(dir: &str, fmt: RoutedFmt, d: SetDims) -> Result<Self> {
        let SetDims {
            first_layer,
            n_layers,
            n_experts,
            expert_in,
            moe_inter,
        } = d;
        // Refused rather than left to underflow: `n_layers - first_layer` below is a
        // `usize` subtraction, so an inverted range panicked inside `Vec::with_capacity`
        // instead of naming the range. `SetDims` splits the `Range` into two fields to stay
        // `Copy`, and nothing on the way in rejects an inverted one.
        ensure!(
            first_layer <= n_layers,
            "layer range [{first_layer}, {n_layers}) is inverted"
        );
        let (stride, expert_bytes) = fmt.geometry(expert_in, moe_inter);
        let mut files = Vec::with_capacity(n_layers - first_layer);
        let mut layouts = Vec::with_capacity(n_layers - first_layer);
        for layer in first_layer..n_layers {
            let (f, layout) = open_layer(
                dir,
                fmt,
                LayerDims {
                    layer,
                    n_experts,
                    expert_in,
                    moe_inter,
                    stride,
                },
            )?;
            files.push(f);
            layouts.push(layout);
        }
        Ok(Self {
            files,
            layouts,
            first_layer,
            n_layers,
            n_experts,
            stride,
            expert_bytes,
            has_shared: fmt.has_shared(),
            fmt,
            slot_offsets: fmt.slot_offsets(expert_in, moe_inter),
        })
    }

    /// Which routed format this set holds.
    pub fn fmt(&self) -> RoutedFmt {
        self.fmt
    }

    /// The six projection offsets inside one of this set's expert blocks
    /// ([`RoutedFmt::slot_offsets`]).
    pub fn slot_offsets(&self) -> [usize; 6] {
        self.slot_offsets
    }

    /// The layer range this set holds, absolute ids, end-exclusive.
    pub fn layers(&self) -> std::ops::Range<usize> {
        self.first_layer..self.n_layers
    }

    /// Routed experts per layer. Excludes the shared block where the format has one.
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    /// The int3-VQ set, for a caller whose format is not a runtime choice —
    /// `tests/artifact.rs` opens the shipped `.vq3` this way. The engine's own format IS a
    /// runtime choice, so it goes through [`ExpertSet::open_routed`] directly.
    ///
    /// Took the six dimensions loose until 2026-08-15, when the list was replaced by the
    /// [`SetDims`] it was building anyway. Naming each dimension at the call site is what
    /// [`SetDims::new`] is for and it still reads the same there; restating the list a second
    /// time here bought nothing and made this the longest argument list in the file.
    pub fn open_vq3(dir: &str, d: SetDims) -> Result<Self> {
        Self::open_routed(dir, RoutedFmt::Vq3, d)
    }

    /// Cold-read spec for a routed expert: aligned `begin`, on-disk `disk_len`, useful
    /// `raw_len`, and the block's codec.
    pub fn read_spec(&self, layer: usize, expert: usize) -> Result<ExpertReadSpec> {
        ensure!(
            (self.first_layer..self.n_layers).contains(&layer),
            "layer {layer} out of MoE range"
        );
        ensure!(
            expert < self.n_experts,
            "expert {expert} >= {}",
            self.n_experts
        );
        self.spec_for_block(layer, expert)
    }

    /// Spec for block `block` in `layer` (`0..n_experts` routed, `n_experts` shared).
    fn spec_for_block(&self, layer: usize, block: usize) -> Result<ExpertReadSpec> {
        let idx = layer - self.first_layer;
        let fd = self.files[idx].as_raw_fd();
        match &self.layouts[idx] {
            LayerLayout::Fixed { hbytes } => Ok(ExpertReadSpec {
                fd,
                begin: hbytes + block * self.stride,
                disk_len: self.expert_bytes,
                raw_len: self.expert_bytes,
                codec: BlockCodec::Raw,
            }),
            LayerLayout::Indexed(index) => {
                let e = *index
                    .entries
                    .get(block)
                    .with_context(|| format!("block {block} not in index"))?;
                let codec = match (e.flags, index.codec) {
                    (FLAG_RAW, _) => BlockCodec::Raw,
                    (FLAG_ZSTD, LayerCodec::Zstd(k)) => BlockCodec::Zstd(k),
                    (FLAG_RANS, LayerCodec::Rans) => BlockCodec::Rans,
                    (FLAG_RANS_MXFP8, LayerCodec::RansMxfp8) => BlockCodec::RansMxfp8,
                    (flags, codec) => anyhow::bail!("block {block}: {flags} under {codec:?}"),
                };
                Ok(ExpertReadSpec {
                    fd,
                    begin: usize::try_from(e.offset).context("block offset exceeds usize")?,
                    disk_len: e.disk_len as usize,
                    raw_len: self.expert_bytes,
                    codec,
                })
            }
        }
    }

    /// Whether any layer holds at least one compressed (zstd or rANS) block.
    pub fn any_compressed(&self) -> bool {
        self.layouts.iter().any(|l| match l {
            LayerLayout::Fixed { .. } => false,
            LayerLayout::Indexed(i) => i.entries.iter().any(|e| e.flags != FLAG_RAW),
        })
    }

    /// Buffered read of one routed expert into `dst` (raw, zstd or rANS decode).
    pub fn read_expert_into(&self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() == self.expert_bytes,
            "destination {} bytes != expert bytes {}",
            dst.len(),
            self.expert_bytes
        );
        let spec = self.read_spec(layer, expert)?;
        read_block_into(&self.files[layer - self.first_layer], spec, dst)
    }

    /// Read the shared expert's block (index `n_experts`) for resident placement. Refuses on
    /// a format that has no such block rather than relying on the accidental EOF.
    pub fn shared_block(&self, layer: usize) -> Result<Vec<u8>> {
        ensure!(
            self.has_shared,
            "this expert set has no shared block: it holds {} routed experts and stops \
             there. The `.{}` format's shared expert, where the model has one at all, is a \
             resident tensor — in `resident.safetensors`, not in the layer file",
            self.n_experts,
            self.fmt.ext()
        );
        ensure!(
            (self.first_layer..self.n_layers).contains(&layer),
            "layer {layer} out of MoE range"
        );
        let spec = self.spec_for_block(layer, self.n_experts)?;
        let mut out = vec![0u8; self.expert_bytes];
        read_block_into(&self.files[layer - self.first_layer], spec, &mut out)?;
        Ok(out)
    }

    pub fn expert_slot(&self) -> usize {
        self.stride
    }
}

/// Open one layer file O_DIRECT and confront it with `want`: its 40-byte header where the
/// format carries one, its exact length for v1, or its validated index table for v2/v3.
fn open_layer(dir: &str, fmt: RoutedFmt, want: LayerDims) -> Result<(std::fs::File, LayerLayout)> {
    let (layer, ext) = (want.layer, fmt.ext());
    let path = format!("{dir}/L{layer:02}.{ext}");
    let f = open_direct(&path).with_context(|| format!("open {path}"))?;
    let len = f.metadata()?.len();
    // Routed blocks, plus the shared one only where the format has one.
    let total_blocks = want.n_experts + usize::from(fmt.has_shared());
    if fmt.magic().is_none() {
        let bytes = total_blocks as u64 * want.stride as u64;
        ensure!(len == bytes, "{path}: {len} bytes, expected {bytes}");
        return Ok((f, LayerLayout::Fixed { hbytes: 0 }));
    }
    // Header via a separate BUFFERED fd — the O_DIRECT one belongs to the streamer, and 40
    // bytes at offset 0 is neither length- nor buffer-aligned. Measured 2026-08-05: a
    // 40-byte pread took 0.038 s where `std::fs::read` of 76 GLM layers took 180.1 s.
    let mut hf =
        std::fs::File::open(&path).with_context(|| format!("open {path} for its header"))?;
    let mut raw = [0u8; EXPERT_HEADER_BYTES];
    std::io::Read::read_exact(&mut hf, &mut raw).with_context(|| format!("read {path} header"))?;
    let h = ExpertHeader::from_bytes(&raw, fmt)?;
    check_header_dims(&path, &h, want)?;
    if matches!(
        h.version,
        ExpertHeader::VERSION_V2 | ExpertHeader::VERSION_V3 | ExpertHeader::VERSION_V4
    ) {
        let codec = match h.version {
            ExpertHeader::VERSION_V2 => LayerCodec::Zstd(h.chunks_per_block()?),
            ExpertHeader::VERSION_V3 => LayerCodec::Rans,
            ExpertHeader::VERSION_V4 => LayerCodec::RansMxfp8,
            _ => unreachable!(),
        };
        let expert_bytes = fmt.geometry(want.expert_in, want.moe_inter).1;
        let index = compressed::read_and_validate_index(
            &mut hf,
            IndexDims {
                total_blocks,
                expert_bytes,
                stride: want.stride,
                codec,
                file_len: len,
            },
        )?;
        return Ok((f, LayerLayout::Indexed(index)));
    }
    let bytes = fmt.hbytes() as u64 + total_blocks as u64 * want.stride as u64;
    ensure!(len == bytes, "{path}: {len} bytes, expected {bytes}");
    Ok((
        f,
        LayerLayout::Fixed {
            hbytes: fmt.hbytes(),
        },
    ))
}

/// Confront a parsed header with the dims the set is being opened against.
fn check_header_dims(path: &str, h: &ExpertHeader, want: LayerDims) -> Result<()> {
    let LayerDims {
        layer,
        n_experts,
        expert_in,
        moe_inter,
        stride,
    } = want;
    // `stride` is checked too, and it was not before. The converter writes the value it
    // INDEXED BLOCKS WITH (`ExpertHeader::new`'s doc says why it is passed rather than
    // re-derived) while `RoutedFmt::geometry` re-derives it here — so without this conjunct
    // the header's one non-redundant field had no reader, and a writer whose stride disagreed
    // with this build's would pass every check on a file of the right total length.
    ensure!(
        h.layer as usize == layer
            && h.n_experts as usize == n_experts
            && h.expert_in as usize == expert_in
            && h.moe_inter as usize == moe_inter
            && h.stride as usize == stride,
        // `expert_in (hidden_size)` rather than bare `expert_in`: whoever reads this
        // is holding a config.json and an artifact, and `expert_in` is a name that
        // appears in neither. For GLM and V4 the value IS `hidden_size`; on K3 it
        // is `routed_expert_hidden_size`, which is why both are named.
        "{path}: header (layer {} experts {} expert_in {} moe_inter {} stride {}) \
         disagrees with config (layer {layer} experts {n_experts} \
         expert_in [hidden_size / routed_expert_hidden_size] {expert_in} \
         moe_inter [moe_intermediate_size] {moe_inter} stride {stride})",
        h.layer,
        h.n_experts,
        h.expert_in,
        h.moe_inter,
        h.stride
    );
    Ok(())
}

/// Open a file O_DIRECT (page-cache-bypassing NVMe DMA).
fn open_direct(path: &str) -> Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    Ok(std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)?)
}

/// Load the 3 per-projection codebooks from `<dir>/codebooks.f32` (gate, up, down),
/// each `VQ_K·VQ_DIM` f32, concatenated in that order.
pub fn load_codebooks(dir: &str) -> Result<[Vec<f32>; 3]> {
    let raw = crate::quant::read_f32(&std::fs::read(format!("{dir}/codebooks.f32"))?);
    ensure!(
        raw.len() == 3 * VQ_K * VQ_DIM,
        "codebooks.f32: {} f32, expected {}",
        raw.len(),
        3 * VQ_K * VQ_DIM
    );
    let n = VQ_K * VQ_DIM;
    Ok([
        raw[..n].to_vec(),
        raw[n..2 * n].to_vec(),
        raw[2 * n..].to_vec(),
    ])
}

/// The `f4_source` provenance block, written by every `.f4` converter and read by
/// [`f4_layer_range`]. `layers` is the loader's sole source for which layers an artifact holds
/// (a partial artifact is normal), so producer and consumer sit adjacent.
///
/// **CORRECTED 2026-11-25:** `--f4` on the Inkling converters QUANTIZES via
/// `quant::quantize_f4_row`; they overwrite `chain` beside this block rather than letting it
/// claim a bit-exact repack.
pub fn f4_source(tool: &str, src_dir: &str, layers: std::ops::Range<usize>) -> serde_json::Value {
    source_block((tool, "fp4->fp4 (repack)"), src_dir.as_ref(), layers)
}

/// The `mxfp8_source` block — Inkling-2-Small's counterpart of [`f4_source`], written by
/// `convert_inkling_small` and read by [`mxfp8_layer_range`]. A Small convert is routinely
/// PARTIAL (the 619 GB checkpoint arrives 48 shards at a time). `chain` is
/// `fp8->fp8 (repack)`: the source bytes ARE MXFP8, so nothing is fit or re-rounded.
/// `convert_inkling --mxfp8` is a second producer that overwrites `chain` for Mini's NVFP4
/// layers; they stamp their own chain beside this block.
pub fn mxfp8_source(
    tool: &str,
    src_dir: &str,
    layers: std::ops::Range<usize>,
) -> serde_json::Value {
    source_block((tool, "fp8->fp8 (repack)"), src_dir.as_ref(), layers)
}

/// The `nvfp4_source` block — Inkling 2 Mini's vendor NVFP4 layers stored verbatim
/// (`convert_inkling --nvfp4`). Never the whole artifact: Mini's last four layers ship at MXFP8,
/// so this block always travels with an `mxfp8_source` or `f4_source` covering the rest, and
/// [`routed_layer_plan`] is what holds the two to tiling the layers exactly.
pub fn nvfp4_source(tool: &str, src: &str, layers: std::ops::Range<usize>) -> serde_json::Value {
    source_block((tool, NVFP4_CHAIN), src.as_ref(), layers)
}

/// The `nvfp4_source` chain: a row permutation and a tail, nothing fit or re-rounded.
const NVFP4_CHAIN: &str = "nvfp4->nvfp4 (repack: w13 rows de-interleaved, amax/denominator tail)";

/// The `qwen_source` block `convert_qwen` stamps: provenance only (no engine loader reads it),
/// in [`source_block`]'s shape; experts are copied verbatim, BF16 scales widened to f32.
pub fn qwen_source(src: &str, layers: std::ops::Range<usize>) -> serde_json::Value {
    source_block(
        (
            "convert_qwen",
            "fp8->fp8 (copy; bf16 scale grids widened to f32)",
        ),
        src.as_ref(),
        layers,
    )
}

/// The layer range a converter's `--from`/`--to` asked for, inside `allowed`; `to` defaults to
/// `allowed.end`. **Refused, not clamped** — `--to 999` must not silently convert everything.
pub fn requested_layers(
    from: usize,
    to: Option<usize>,
    allowed: std::ops::Range<usize>,
) -> Result<std::ops::Range<usize>> {
    let to = to.unwrap_or(allowed.end);
    ensure!(
        allowed.start <= from && from < to && to <= allowed.end,
        "layer range [{from}, {to}) is not inside this model's [{}, {})",
        allowed.start,
        allowed.end
    );
    Ok(from..to)
}

/// One `<fmt>_source` provenance block — the producer half of [`source_layer_range`]'s shape.
fn source_block(
    (tool, chain): (&str, &str),
    src_dir: &std::path::Path,
    layers: std::ops::Range<usize>,
) -> serde_json::Value {
    serde_json::json!({
        "tool": tool,
        "chain": chain,
        "src": src_dir,
        "layers": [layers.start, layers.end],
    })
}

/// The layer range an `.f4` artifact actually HOLDS, from `manifest.json`'s `f4_source`,
/// confronted with the model's own layer count.
///
/// **Read, never inferred from `num_hidden_layers`:** a V4 config's per-layer tables are
/// indexed by the REAL layer id, so a partial artifact is normal. Absent or malformed is an
/// ERROR (this is the loader's only source for which layers exist); `to > n_layers` mixes
/// runs and `from >= to` holds nothing.
pub fn f4_layer_range(dir: &str, n_layers: usize) -> Result<std::ops::Range<usize>> {
    // EVERY converter that produces `.f4` is named, because the message is the first thing a
    // reader sees and "not a convert_v4 artifact" in front of a Kimi-K3 directory sends them
    // looking for the wrong bug. `convert_k3` shipped without this stamp for exactly one
    // commit, and this is the error it produced; the two Inkling members joined 2026-11-25,
    // when `--f4` became the format's first QUANTIZING producer.
    source_layer_range(
        std::path::Path::new(dir),
        (
            "f4_source",
            "convert_v4, convert_v41, convert_k3, convert_inkling, or convert_inkling_small",
        ),
        n_layers,
    )
}

/// Whether `dir` is an `.mxfp8` artifact at all — a cheap sniff the loader makes BEFORE it
/// commits to a backend, not a validation.
///
/// The question asked is exactly one: does `<dir>/manifest.json` parse and carry a top-level
/// `mxfp8_source` key? An absent manifest, an unreadable one and malformed JSON all answer
/// `false`, and the two wrong answers are deliberately not symmetric. A `false` sends the
/// loader down the bf16 container, which either loads (a Mini artifact built without
/// `--mxfp8`) or fails naming the tensor that is missing; a `true` on a directory that is
/// something else would commit the loader to layer files that are not there. Every real check
/// — the key's `layers`, the dims, each layer file's length and header — stays with
/// [`mxfp8_layer_range`] and [`ExpertSet::open_routed`], where a wrong answer is worth its cost.
///
/// One file read, once per engine open — `manifest.json` and nothing else.
pub fn has_mxfp8_source(dir: &str) -> bool {
    has_source_key(dir, "mxfp8_source")
}

/// Whether `dir` is an `.f4` artifact at all — the sniff the loader makes before it commits to
/// the FP4 backend, and the exact counterpart of [`has_mxfp8_source`].
///
/// The question asked is one: does `<dir>/manifest.json` parse and carry a top-level
/// `f4_source` key? The two formats are the same container at the same block size and differ
/// only in the packed width, so a sniff that asked anything less specific would commit the
/// loader to `.f4` layer files in a `.mxfp8` directory (or the reverse). As with `.mxfp8`, a
/// `false` is the safe answer: it sends the loader down the bf16 container, which either loads
/// or names the tensor that is missing, while every real check — the key's `layers`, the dims,
/// each layer file's length and header — stays with [`f4_layer_range`] and
/// [`ExpertSet::open_routed`].
pub fn has_f4_source(dir: &str) -> bool {
    has_source_key(dir, "f4_source")
}

/// Whether `dir` carries Inkling 2 Mini's native NVFP4 layers — the loader asks this FIRST,
/// because such an artifact also carries the `mxfp8_source` or `f4_source` block for its last
/// layers and would otherwise be taken for a single-format one.
pub fn has_nvfp4_source(dir: &str) -> bool {
    has_source_key(dir, "nvfp4_source")
}

/// The routed formats an artifact holds and the layers each covers, in layer order — read from
/// every `<fmt>_source` block present and held to TILING `0..n_layers` exactly (gate g2 of
/// `docs/investigations/inkling-nvfp4.md`).
///
/// A single-format artifact answers one entry over every layer. A gap would leave a layer with
/// no expert file (decode reads past the pool's table), and an overlap would be two runs'
/// half-built containers both claiming a layer; both are refused with the ranges named. Each
/// layer file's own header magic is checked at [`ExpertSet::open_routed`], so a block whose files
/// are another format's is refused there.
pub fn routed_layer_plan(
    dir: &str,
    n_layers: usize,
) -> Result<Vec<(RoutedFmt, std::ops::Range<usize>)>> {
    let path = std::path::Path::new(dir).join("manifest.json");
    let raw = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let v: serde_json::Value =
        serde_json::from_slice(&raw).with_context(|| format!("parse {}", path.display()))?;
    plan_of(&v, n_layers).with_context(|| format!("{}", path.display()))
}

/// [`routed_layer_plan`] over an already-parsed manifest.
fn plan_of(
    v: &serde_json::Value,
    n_layers: usize,
) -> Result<Vec<(RoutedFmt, std::ops::Range<usize>)>> {
    let mut plan = Vec::new();
    for fmt in [RoutedFmt::Nvfp4, RoutedFmt::MxFp8, RoutedFmt::F4] {
        let key = format!("{}_source", fmt.ext());
        if let Some(block) = v.get(&key) {
            let [from, to]: [usize; 2] = serde_json::from_value(block["layers"].clone())
                .with_context(|| format!("{key}.layers malformed"))?;
            ensure!(from < to, "{key}.layers [{from}, {to}) is empty");
            plan.push((fmt, from..to));
        }
    }
    ensure!(!plan.is_empty(), "no routed `<fmt>_source` block");
    plan.sort_by_key(|(_, r)| r.start);
    let mut next = 0;
    for (fmt, r) in &plan {
        ensure!(
            r.start == next,
            "the .{} block starts at layer {} where layer {next} was expected: the routed blocks \
             must tile [0, {n_layers}) with no gap or overlap ({plan:?})",
            fmt.ext(),
            r.start
        );
        next = r.end;
    }
    ensure!(
        next == n_layers,
        "the routed blocks end at layer {next}, not num_hidden_layers={n_layers} ({plan:?})"
    );
    Ok(plan)
}

/// Whether `<dir>/manifest.json` parses and carries a top-level `key` block — the one statement
/// [`has_mxfp8_source`] and [`has_f4_source`] both make, written once because the two formats
/// are told apart by the KEY alone and a second copy is how one of them gets a fix the other
/// does not.
///
/// An absent manifest, an unreadable one and malformed JSON all answer `false`.
fn has_source_key(dir: &str, key: &str) -> bool {
    let path = std::path::Path::new(dir).join("manifest.json");
    let Ok(raw) = std::fs::read(&path) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&raw).is_ok_and(|v| v.get(key).is_some())
}

/// The layer range an `.mxfp8` artifact holds, from `manifest.json`'s `mxfp8_source` —
/// [`f4_layer_range`]'s argument applies verbatim. Producers: `convert_inkling_small` and
/// `convert_inkling --mxfp8`.
pub fn mxfp8_layer_range(dir: &str, n_layers: usize) -> Result<std::ops::Range<usize>> {
    source_layer_range(
        std::path::Path::new(dir),
        (
            "mxfp8_source",
            "convert_inkling_small or convert_inkling --mxfp8",
        ),
        n_layers,
    )
}

/// Read `<key>.layers` out of `dir`'s `manifest.json` and confront it with the model's own
/// layer count.
///
/// The `<key>` and the producer names are parameters rather than two hand-written copies of
/// this walk, which is what the second format would have cost: the READ side of a provenance
/// block and its WRITE side ([`source_block`]) are one shape, and a copy is how one of them
/// gets a fix the other does not. Every `.f4`/`.mxfp8` artifact in existence was opened
/// through this function.
fn source_layer_range(
    dir: &std::path::Path,
    (key, producers): (&str, &str),
    n_layers: usize,
) -> Result<std::ops::Range<usize>> {
    /// Just the field the loader needs. `tool`/`chain`/`src` are provenance for a human;
    /// a field with no reader is how [`I4Source::group`] nearly became decoration.
    #[derive(Deserialize)]
    struct Source {
        layers: [usize; 2],
    }

    let path = dir.join("manifest.json");
    let path = path.display();
    let raw = std::fs::read(dir.join("manifest.json")).with_context(|| format!("read {path}"))?;
    let mut v: serde_json::Value =
        serde_json::from_slice(&raw).with_context(|| format!("parse {path}"))?;
    let f = v
        .get_mut(key)
        .map(serde_json::Value::take)
        .with_context(|| format!("{path} has no `{key}` — not a {producers} artifact"))?;
    let [from, to] = serde_json::from_value::<Source>(f)
        .with_context(|| format!("{path}: {key} malformed"))?
        .layers;
    ensure!(
        from < to && to <= n_layers,
        "{path}: {key}.layers [{from}, {to}) is not a non-empty range inside \
         [0, num_hidden_layers={n_layers})"
    );
    Ok(from..to)
}

#[cfg(test)]
mod tests {
    // One `manifest.json` per case, written to disk: the subject is a sniff over real JSON, so
    // a fixture that bypassed the parse would not exercise it. Crate-wide `unwrap`/`expect` are
    // `deny`; a firing one IS the report.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{RoutedFmt, has_f4_source, has_mxfp8_source, plan_of, requested_layers};

    /// Every edge of the range check: the default end, both floors, the empty range and the
    /// overshoot — each refusal naming the range it was asked for.
    #[test]
    fn a_requested_layer_range_is_refused_outside_the_model_never_clamped() {
        assert_eq!(requested_layers(0, None, 0..4).unwrap(), 0..4);
        assert_eq!(requested_layers(1, Some(3), 1..4).unwrap(), 1..3);
        for (from, to, want) in [
            (0, None, "[0, 4) is not inside this model's [1, 4)"),
            (3, Some(3), "[3, 3)"),
            (1, Some(5), "[1, 5)"),
        ] {
            let err = requested_layers(from, to, 1..4).unwrap_err().to_string();
            assert!(err.contains(want), "{err}");
        }
    }

    /// **g2: the routed blocks tile the layers exactly.** The native Mini plan and a single-format
    /// plan are accepted in layer order; a gap, an overlap, a short tiling and an empty manifest
    /// are each refused — every red here is a manifest a converter could plausibly write.
    #[test]
    fn the_routed_blocks_must_tile_every_layer() {
        let plan = |s: &str| plan_of(&serde_json::from_str(s).unwrap(), 24);
        let native =
            r#"{"mxfp8_source": {"layers": [20, 24]}, "nvfp4_source": {"layers": [0, 20]}}"#;
        assert_eq!(
            plan(native).unwrap(),
            vec![(RoutedFmt::Nvfp4, 0..20), (RoutedFmt::MxFp8, 20..24)]
        );
        assert_eq!(
            plan(r#"{"f4_source": {"layers": [0, 24]}}"#).unwrap(),
            vec![(RoutedFmt::F4, 0..24)]
        );
        for (bad, why) in [
            (
                r#"{"nvfp4_source": {"layers": [0, 19]}, "mxfp8_source": {"layers": [20, 24]}}"#,
                "starts at layer 20",
            ),
            (
                r#"{"nvfp4_source": {"layers": [0, 21]}, "mxfp8_source": {"layers": [20, 24]}}"#,
                "starts at layer 20",
            ),
            (
                r#"{"nvfp4_source": {"layers": [0, 20]}}"#,
                "end at layer 20",
            ),
            (
                r#"{"nvfp4_source": {"layers": [0, 24]}, "f4_source": {"layers": [0, 24]}}"#,
                "starts at layer 0",
            ),
            ("{}", "no routed"),
        ] {
            let err = format!("{:#}", plan(bad).unwrap_err());
            assert!(err.contains(why), "{bad}: {err}");
        }
    }

    /// **The two formats are told apart by the manifest KEY alone** — same block size, same
    /// scale encoding, different packed width — so an artifact of one must never answer `true`
    /// to the other's sniff. A missing, empty or malformed manifest answers `false` to both:
    /// the loader then falls back to the bf16 container, which either loads or names the
    /// tensor that is missing, while a false `true` would commit it to layer files that are
    /// not there.
    #[test]
    fn the_source_key_alone_tells_f4_from_mxfp8() {
        let dir = std::env::temp_dir().join("rivoli_has_source_key");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dir = dir.to_string_lossy().to_string();
        let write = |body: &str| std::fs::write(format!("{dir}/manifest.json"), body).unwrap();

        write(r#"{"f4_source": {"layers": [0, 3]}}"#);
        assert!(has_f4_source(&dir));
        assert!(
            !has_mxfp8_source(&dir),
            "an .f4 manifest answered the .mxfp8 sniff"
        );

        write(r#"{"mxfp8_source": {"layers": [0, 3]}}"#);
        assert!(has_mxfp8_source(&dir));
        assert!(
            !has_f4_source(&dir),
            "a .mxfp8 manifest answered the .f4 sniff"
        );

        for body in ["{}", "not json"] {
            write(body);
            assert!(
                !has_f4_source(&dir) && !has_mxfp8_source(&dir),
                "`{body}` was taken for a routed artifact"
            );
        }
        std::fs::remove_file(format!("{dir}/manifest.json")).unwrap();
        assert!(!has_f4_source(&dir) && !has_mxfp8_source(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
