//! **The minimal exhibit for the bounce-arena hop, at rate.**
//!
//! Usage: `arena_repro <layer-file> <iters> [stride-bytes] [--arena-refresh] [--copy-via-cpu]`
//! Run under `flock /var/run/sys-gpu.lock` — see "GPU tenancy" below.
//!
//! Phase 1 localised GLM's nondeterminism to the pinned bounce arena: every probe cell that does
//! not read it diverges, and both cells that do are clean. The suspected gap is that io_uring's CQE
//! establishes the NVMe DMA's writes are visible to the CPU while the agent that actually reads the
//! arena is the GPU's copy path, and nothing orders those two — see
//! `kernels/async.hip::rivoli_pinned_alloc` (at tag `archive/hip-kernels`) for the full chain.
//!
//! The engine reproduces that at roughly **one event per 40,000–80,000 reads**, i.e. a 20-minute
//! arm per sample. This does the same reads in a hot loop and verifies every one, which turns the
//! same statistics into minutes — and if it fires, it is the minimal driver-level exhibit, because
//! it contains no model, no MoE and no scheduling.
//!
//! ## What it does, and the three things that make it faithful
//!
//! It drives the engine's own [`Streamer`] — the same io_uring O_DIRECT ring, the same
//! `hipHostMalloc`'d arena, the same `hipMemcpyAsync` — rather than a re-implementation, so a
//! reproduction here is a reproduction of the shipping path and not of a lookalike.
//!
//! 1. **Staging slots are REUSED round-robin**, because that is the condition the hypothesis needs:
//!    a slot's previous contents were themselves read through the GPU, so the GPU may hold a cached
//!    copy of that host range when the NVMe DMA overwrites it.
//! 2. **Consecutive uses of one slot carry DIFFERENT payloads.** If a slot were refilled with the
//!    same bytes, a stale line would be invisible — the read would return the right answer for the
//!    wrong reason. So it cycles over `EXPERTS` distinct block offsets, and the count is chosen
//!    coprime to the slot count so (slot, previous tenant) pairs keep changing.
//! 3. **It never reads the arena.** Verification folds the DESTINATION on the device after the copy
//!    — the `sc` position, which was measured NOT to suppress. Reading the arena is the one thing
//!    that makes the defect disappear, so a repro that verified there would be a repro of nothing.
//!
//! No host sync sits between the copy and its verifying fold: both are enqueued on the fetch stream
//! and the whole batch is joined once, which is how the engine orders them too. The reference folds
//! are computed once from BUFFERED reads of the same ranges, so a mismatch means the O_DIRECT +
//! copy path delivered something the ordinary read path does not.
//!
//! ## GPU tenancy: this is NOT a deviceless test
//!
//! The plan that called for this described it as having "zero GPU tenancy". That is not true of this
//! implementation and could not be: `hipHostMalloc` initialises the HIP runtime and the copy and the
//! verifying fold are device work, so it holds a KFD entry and appears to every witness. **Take the
//! flock.** What it does avoid is a 281 GB model load and a decode, so it is cheap to run between
//! GPU cells — not free of them.

#![allow(clippy::unwrap_used, clippy::expect_used)] // a repro harness dies loudly

use anyhow::{Context, Result, bail, ensure};
use rivoli_artifact::format::{
    BlockCodec, EXPERT_HEADER_BYTES, ExpertHeader, FLAG_RANS, FLAG_ZSTD, IndexDims, LayerCodec,
    RoutedFmt, read_and_validate_index,
};
use rivoli_engine::device::{DeviceBuf, VmmBuf};
use rivoli_engine::fetch::stream::{ALIGN, FetchKnobs, ReadDst, ReadSpan, Streamer, slot_span};
use std::io::Read;
use std::os::fd::{AsRawFd, RawFd};

/// Distinct block offsets cycled through, so a staging slot's payload changes every time it is
/// reused. 17 is coprime to the 16 staging slots, which keeps the (slot, previous tenant) pairing
/// moving instead of repeating every cycle.
const EXPERTS: usize = 17;
/// Staging slots — the io_uring ring depth, a power of two as `Streamer::new` requires.
const SLOTS: u32 = 16;

// jscpd:ignore-start
//
// EXEMPT FROM THE DUPLICATION GATE — two examples sharing a module cannot avoid this line.
//
// The matched region is `mod common; fn main() -> Result<()> { let args = common::start();` — 26
// tokens of language scaffolding that IS the sharing. Cargo compiles each example independently,
// so both must declare the module and both must call it; the only way to stop the text matching is
// to stop sharing, which is strictly more duplication (the previous shape had the logging blocks
// themselves cloned, and widening `common` from `logging()` to `start()` removed the last of the
// real overlap). The alternative — reshaping one `main` to differ — would be changing code to suit
// the gate rather than the reader, which this repo rejects.
//
// The exemption is deliberately on THIS file only, and it is minimal: it covers the declaration and
// the first statement, nothing below. `glm_smoke.rs` carries no marker, so the gate still watches
// the whole of the other side of the pair.
mod common;

fn main() -> Result<()> {
    let args = common::start();
    // jscpd:ignore-end
    let cfg = Config::parse(&args)?;
    match &cfg.v2 {
        Some(v2) => run_v2(&cfg, v2),
        None => run_v1(&cfg),
    }
}

fn run_v1(cfg: &Config) -> Result<()> {
    let stride = cfg.stride.unwrap_or(15_335_424);
    ensure!(
        stride.is_multiple_of(ALIGN),
        "stride {stride} must be a multiple of the {ALIGN}-byte O_DIRECT block"
    );
    let (direct, buffered) = open_both_paths(&cfg.file)?;
    let want = reference_folds(&buffered, stride, stride)?;
    let spans = (0..EXPERTS)
        .map(|e| ReadSpan {
            begin: ALIGN + e * stride,
            len: stride,
            raw_len: stride,
            codec: BlockCodec::Raw,
        })
        .collect();
    let plan = RunPlan::v1(direct.as_raw_fd(), spans, want, stride);
    let mut h = Harness::new(cfg, plan)?;
    let (reads, bad, secs) = drive(&mut h, cfg.iters)?;
    report(reads, bad, secs, &h.streamer);
    Ok(())
}

fn load_v2_spans(
    buffered: &mut std::fs::File,
    cfg: &Config,
    v2: &V2Args,
) -> Result<(Vec<ReadSpan>, usize, usize)> {
    let mut raw = [0u8; EXPERT_HEADER_BYTES];
    buffered
        .read_exact(&mut raw)
        .with_context(|| format!("read {} header", v2.file))?;
    let header = parse_v2_header(&raw, v2.fmt)?;
    let stride = usize::try_from(header.stride).context("v2 stride exceeds usize")?;
    ensure!(
        stride.is_multiple_of(ALIGN),
        "v2 stride {stride} must be a multiple of the {ALIGN}-byte O_DIRECT block"
    );
    if let Some(s) = cfg.stride {
        ensure!(s == stride, "--v2 stride {stride} != argument stride {s}");
    }
    let n_experts = usize::try_from(header.n_experts).context("n_experts exceeds usize")?;
    ensure!(
        n_experts >= EXPERTS,
        "v2 layer has {n_experts} experts, need {EXPERTS}"
    );
    let (_, raw_len) = v2
        .fmt
        .geometry(header.expert_in as usize, header.moe_inter as usize);
    ensure!(
        raw_len <= stride && raw_len.is_multiple_of(4),
        "v2 expert bytes {raw_len} must be a multiple of 4 and <= stride {stride}"
    );
    let total_blocks = n_experts + usize::from(matches!(v2.fmt, RoutedFmt::Vq3));
    let index = read_and_validate_index(
        buffered,
        IndexDims {
            total_blocks,
            expert_bytes: raw_len,
            stride,
            codec: header.codec,
            file_len: buffered.metadata()?.len(),
        },
    )?;
    let spans = index.entries[..EXPERTS]
        .iter()
        .map(|entry| {
            let disk_len = entry.disk_len as usize;
            let codec = match (entry.flags, index.codec) {
                (FLAG_ZSTD, LayerCodec::Zstd(k)) => BlockCodec::Zstd(k),
                (FLAG_RANS, LayerCodec::Rans) => BlockCodec::Rans,
                _ => BlockCodec::Raw,
            };
            Ok(ReadSpan {
                begin: usize::try_from(entry.offset).context("v2 block offset exceeds usize")?,
                len: disk_len,
                raw_len,
                codec,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((spans, stride, raw_len))
}

fn run_v2(cfg: &Config, v2: &V2Args) -> Result<()> {
    let (direct, mut buffered) = open_both_paths(&v2.file)?;
    let (spans, stride, raw_len) = load_v2_spans(&mut buffered, cfg, v2)?;
    let reference =
        std::fs::File::open(&cfg.file).with_context(|| format!("open reference {}", cfg.file))?;
    let want = reference_folds(&reference, stride, raw_len)?;
    let plan = RunPlan::v2(direct.as_raw_fd(), spans, want, (stride, raw_len));
    let mut h = Harness::new(cfg, plan)?;
    let (reads, bad, secs) = drive(&mut h, cfg.iters)?;
    ensure!(
        h.streamer.decoded_blocks() > 0,
        "v2 arm saw zero decoded blocks — no span was marked compressed"
    );
    ensure!(
        h.streamer.disk_bytes() < h.streamer.raw_bytes(),
        "v2 arm moved {} disk bytes for {} raw bytes — compression did not apply",
        h.streamer.disk_bytes(),
        h.streamer.raw_bytes(),
    );
    report_v2((reads, bad, secs), &h.streamer, raw_len);
    Ok(())
}

/// One BATCH per outer step: `SLOTS` reads queued together, then reaped, each reap enqueueing its
/// copy/decode and then its verifying fold on the same stream, then ONE join.
fn drive(h: &mut Harness, iters: usize) -> Result<(usize, usize, f64)> {
    let t0 = std::time::Instant::now();
    let (mut reads, mut bad) = (0usize, 0usize);
    while reads < iters {
        let batch = SLOTS as usize;
        let expect = h.queue_batch()?;
        h.reap_batch()?;
        bad += h.verify_batch(&expect, reads)?;
        reads += batch;
        if reads % (batch * 256) == 0 {
            tracing::info!(
                "{reads} reads, {bad} mismatches, {:.0} reads/s",
                reads as f64 / t0.elapsed().as_secs_f64()
            );
        }
    }
    Ok((reads, bad, t0.elapsed().as_secs_f64()))
}

struct V2Args {
    file: String,
    fmt: RoutedFmt,
}

/// The command line, parsed: positional arguments, optional stride, and intervention flags.
struct Config {
    file: String,
    iters: usize,
    stride: Option<usize>,
    /// ARENA REFRESH: the engine-side mitigation, testable here too so a firing repro can be
    /// re-run against it without the engine.
    refresh: bool,
    /// COPY VIA CPU: the candidate fix. The verifying fold then reads a destination the CPU
    /// wrote, on the same stream with no sync — exactly the coherence property the fix spends.
    by_cpu: bool,
    v2: Option<V2Args>,
}

impl Config {
    fn parse(args: &[String]) -> Result<Self> {
        let (mut refresh, mut by_cpu, mut v2) = (false, false, None);
        let mut pos: Vec<&String> = Vec::new();
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--arena-refresh" => refresh = true,
                "--copy-via-cpu" => by_cpu = true,
                "--v2" => {
                    let file = args.get(i + 1).context("--v2 needs <file> <fmt>")?.clone();
                    let fmt = args.get(i + 2).context("--v2 needs <file> <fmt>")?;
                    v2 = Some(V2Args {
                        file,
                        fmt: parse_fmt(fmt)?,
                    });
                    i += 2;
                }
                a if a.starts_with("--") => bail!("unknown flag {a}"),
                _ => pos.push(&args[i]),
            }
            i += 1;
        }
        let [file, iters, rest @ ..] = pos.as_slice() else {
            bail!(
                "usage: arena_repro <layer-file> <iters> [stride-bytes] [--arena-refresh] \
                 [--copy-via-cpu] [--v2 <v2-file> <mxfp8|f4|vq3|nvfp4>]"
            );
        };
        ensure!(rest.len() <= 1, "unexpected extra argument {}", rest[1]);
        let iters: usize = iters.parse().context("iters")?;
        let stride: Option<usize> = match rest.first() {
            Some(s) => Some(s.parse().context("stride-bytes")?),
            None => None,
        };
        Ok(Self {
            file: (*file).clone(),
            iters,
            stride,
            refresh,
            by_cpu,
            v2,
        })
    }
}

fn parse_fmt(s: &str) -> Result<RoutedFmt> {
    match s {
        "mxfp8" => Ok(RoutedFmt::MxFp8),
        "f4" => Ok(RoutedFmt::F4),
        "vq3" => Ok(RoutedFmt::Vq3),
        "nvfp4" => Ok(RoutedFmt::Nvfp4),
        other => bail!("unknown --v2 format {other} (mxfp8|f4|vq3|nvfp4)"),
    }
}

struct V2Header {
    n_experts: u32,
    expert_in: u32,
    moe_inter: u32,
    stride: u64,
    codec: LayerCodec,
}

fn parse_v2_header(raw: &[u8; EXPERT_HEADER_BYTES], fmt: RoutedFmt) -> Result<V2Header> {
    let magic: [u8; 4] = raw[0..4].try_into()?;
    ensure!(
        Some(magic) == fmt.magic(),
        "expected .{} header magic {:?}, file has {magic:?}",
        fmt.ext(),
        fmt.magic()
    );
    let word = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    let ver = word(4);
    let stride = u64::from_le_bytes([
        raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
    ]);
    let reserved = u64::from_le_bytes([
        raw[32], raw[33], raw[34], raw[35], raw[36], raw[37], raw[38], raw[39],
    ]);
    let codec = match ver {
        ExpertHeader::VERSION_V2 => {
            ensure!(
                reserved >> 8 == 0 && (reserved & 0xFF) >= 1,
                "bad v2 reserved {reserved:#x}"
            );
            LayerCodec::Zstd((reserved & 0xFF) as u8)
        }
        ExpertHeader::VERSION_V3 => {
            ensure!(reserved == 0, "v3 reserved {reserved:#x} must be 0");
            LayerCodec::Rans
        }
        _ => bail!("expected v2 or v3 header, got version {ver}"),
    };
    Ok(V2Header {
        n_experts: word(12),
        expert_in: word(16),
        moe_inter: word(20),
        stride,
        codec,
    })
}

/// Two handles on purpose: O_DIRECT for the path under test, buffered for the reference. The
/// reference must come from a DIFFERENT path, or a corruption common to both would cancel.
/// O_DIRECT is 0o40000 on Linux; spelled here rather than pulling in a libc dependency for one
/// constant, and asserted by the open failing loudly if it is wrong for this platform.
fn open_both_paths(file: &str) -> Result<(std::fs::File, std::fs::File)> {
    let direct = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0o40000)
        .open(file)
        .with_context(|| format!("open O_DIRECT {file}"))?;
    let buffered = std::fs::File::open(file).with_context(|| format!("open {file}"))?;
    Ok((direct, buffered))
}

/// Reference folds, one per cycled offset, from the buffered path over `raw_len` bytes.
fn reference_folds(buffered: &std::fs::File, stride: usize, raw_len: usize) -> Result<Vec<u64>> {
    let mut want = Vec::with_capacity(EXPERTS);
    let mut host = vec![0u8; raw_len];
    for e in 0..EXPERTS {
        let off = (ALIGN + e * stride) as u64;
        read_exact_at(buffered, &mut host, off)?;
        want.push(rivoli_core::hash::xor_fold(as_f32(&host)));
    }
    tracing::info!(
        "reference: {EXPERTS} blocks of {:.2} MiB from the buffered path",
        raw_len as f64 / (1u64 << 20) as f64
    );
    Ok(want)
}

/// One destination per staging slot, so a batch's copies never share a destination — the engine
/// has the same property (a slot's ticket gates its reuse).
///
/// `--copy-via-cpu` needs HOST-WRITABLE destinations, which `hipMalloc` memory is not on this
/// APU — that is why `VmmBuf` exists (device-local, host-fillable; exactly what the engine's
/// pool is). The other arms keep `DeviceBuf`, so the repro's clean record stays on the memory
/// type it was measured on. The two differ only in allocation; both hand out one pointer.
enum Dst {
    Dev(DeviceBuf),
    Vmm(VmmBuf),
}

impl Dst {
    fn ptr(&mut self) -> *mut u8 {
        match self {
            Dst::Dev(b) => b.ptr_mut(),
            Dst::Vmm(b) => b.ptr_mut(),
        }
    }
}

/// Everything needed to build a [`Harness`], grouped so the constructor takes one parameter.
struct RunPlan {
    fd: RawFd,
    spans: Vec<ReadSpan>,
    want: Vec<u64>,
    stride: usize,
    raw_len: usize,
    /// Force `VmmBuf` destinations even without `--copy-via-cpu`.
    vmm: bool,
}

impl RunPlan {
    fn v1(fd: RawFd, spans: Vec<ReadSpan>, want: Vec<u64>, stride: usize) -> Self {
        Self::new(fd, spans, want, (stride, stride, false))
    }

    fn v2(
        fd: RawFd,
        spans: Vec<ReadSpan>,
        want: Vec<u64>,
        (stride, raw_len): (usize, usize),
    ) -> Self {
        Self::new(fd, spans, want, (stride, raw_len, true))
    }

    fn new(
        fd: RawFd,
        spans: Vec<ReadSpan>,
        want: Vec<u64>,
        (stride, raw_len, vmm): (usize, usize, bool),
    ) -> Self {
        Self {
            fd,
            spans,
            want,
            stride,
            raw_len,
            vmm,
        }
    }
}

struct Harness {
    streamer: Streamer,
    fetch: rivoli_backend::Stream,
    dst: Vec<Dst>,
    /// One device u64 per staging slot — the verifying folds, drained per batch.
    folds: DeviceBuf,
    got: Vec<u8>,
    /// The O_DIRECT fd the reads come from. The `File` stays open in `main` for the run.
    fd: RawFd,
    spans: Vec<ReadSpan>,
    /// The buffered-path reference folds, indexed by cycled offset.
    want: Vec<u64>,
    raw_len: usize,
    /// The cycled block offset, advanced per queued read and coprime to the slot count.
    e: usize,
}

impl Harness {
    fn new(cfg: &Config, plan: RunPlan) -> Result<Self> {
        let any_zstd = plan.spans.iter().any(|s| s.codec.zstd_chunks() > 0);
        let streamer = Streamer::new(
            SLOTS,
            slot_span(plan.stride.max(plan.raw_len)),
            FetchKnobs {
                arena_refresh: cfg.refresh,
                cpu_copy: cfg.by_cpu,
                cpu_bounce: any_zstd,
            },
        )?;
        let fetch = rivoli_backend::Stream::fetch()?;
        let use_vmm = cfg.by_cpu || plan.vmm;
        let dst: Vec<Dst> = (0..SLOTS)
            .map(|_| {
                if use_vmm {
                    VmmBuf::new(plan.stride).map(Dst::Vmm)
                } else {
                    DeviceBuf::new(plan.stride).map(Dst::Dev)
                }
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            streamer,
            fetch,
            dst,
            folds: DeviceBuf::new(SLOTS as usize * 8)?,
            got: vec![0u8; SLOTS as usize * 8],
            fd: plan.fd,
            spans: plan.spans,
            want: plan.want,
            raw_len: plan.raw_len,
            e: 0,
        })
    }

    /// Zero the fold slab, queue one read per staging slot at the next cycled spans, and
    /// submit the batch. Returns the reference fold each slot's read must reproduce.
    fn queue_batch(&mut self) -> Result<Vec<u64>> {
        let batch = SLOTS as usize;
        self.folds.copy_in_at(0, &vec![0u8; SLOTS as usize * 8])?;
        let mut expect = Vec::with_capacity(batch);
        for (slot, d) in self.dst.iter_mut().enumerate().take(batch) {
            // SAFETY: `dst[slot]` owns `stride` >= the aligned superset/raw extent, is
            // ALIGN-aligned (device allocation), and stays live for the whole batch.
            unsafe {
                self.streamer.queue(
                    self.fd,
                    self.spans[self.e],
                    ReadDst {
                        ptr: d.ptr(),
                        slot: slot as u32,
                        fold: rivoli_engine::fetch::asyncfetch::FetchFolds::OFF,
                        decode_dst: std::ptr::null_mut(),
                    },
                )?
            };
            expect.push(self.want[self.e]);
            self.e = (self.e + 1) % EXPERTS;
        }
        self.streamer.submit()?;
        Ok(expect)
    }

    /// Reap every read of the batch; each reap enqueues its copy/decode and then its verifying
    /// fold on the same stream, with no host sync in between.
    fn reap_batch(&mut self) -> Result<()> {
        let n_f32 = self.raw_len / 4;
        for _ in 0..SLOTS as usize {
            // SAFETY: `fetch` is a live stream; each destination outlives the batch.
            let slot = unsafe { self.streamer.reap(self.fetch.raw())? };
            // The VERIFYING fold, at the `sc` position: after the copy, on the same stream, reading
            // the DESTINATION. Never the arena — that is the read which makes the defect vanish.
            // SAFETY: `dst[slot]` holds `stride` bytes the copy just targeted; `folds` owns
            // `SLOTS * 8` bytes and `slot < SLOTS`.
            unsafe {
                rivoli_backend::launch_hash_rows(
                    self.dst[slot].ptr() as *const f32,
                    rivoli_backend::HashSpan {
                        n: n_f32,
                        stride: 1,
                        i_base: 0,
                    },
                    (self.folds.ptr_mut() as *mut u64).add(slot),
                    self.fetch.raw(),
                )?
            };
        }
        Ok(())
    }

    /// Join the batch (its ONE sync), drain the fold slab, and compare every slot against its
    /// reference. Returns the batch's mismatch count; `reads` only names the read in the log.
    fn verify_batch(&mut self, expect: &[u64], reads: usize) -> Result<usize> {
        rivoli_backend::device_sync()?;
        self.folds.copy_out_into(&mut self.got)?;
        let mut bad = 0;
        for (slot, w) in expect.iter().enumerate() {
            let mut b = [0u8; 8];
            b.copy_from_slice(&self.got[slot * 8..slot * 8 + 8]);
            let g = u64::from_le_bytes(b);
            if g != *w {
                bad += 1;
                tracing::error!(
                    "MISMATCH read #{} slot {slot}: got {g:016x} want {w:016x} — the O_DIRECT + \
                     hipMemcpyAsync path delivered bytes the buffered path does not",
                    reads + slot
                );
            }
        }
        Ok(bad)
    }
}

/// The run's verdict. The bound is the point of a clean run, so it is printed rather than left
/// to the reader: at 0 events over N reads the 95% upper bound on the per-read rate is 3/N (the
/// rule-of-three).
fn report(reads: usize, bad: usize, secs: f64, streamer: &Streamer) {
    println!(
        "arena_repro: {reads} reads, {bad} MISMATCHES, {:.0} reads/s, {:.1} s, \
         copies=[memcpy {} / cpu {}]",
        reads as f64 / secs,
        secs,
        streamer.copies_issued()[0],
        streamer.copies_issued()[1],
    );
    if bad == 0 {
        println!(
            "  clean: 95% upper bound on the per-read rate is {:.2e} (rule of three, 3/N). The \
             engine implies ~1/40,000-80,000, so a clean run at N >= 1e6 is a real exclusion.",
            3.0 / reads as f64
        );
    }
}

fn report_v2((reads, bad, secs): (usize, usize, f64), streamer: &Streamer, raw_len: usize) {
    let secs = secs.max(1e-9);
    let raw_gb = reads as f64 * raw_len as f64 / 1e9;
    println!(
        "arena_repro v2: {reads} reads, {bad} MISMATCHES, {:.0} reads/s, {:.1} s, \
         uring_wait={:.1} ms, decode={:.1} ms, effective_uncompressed={:.2} GB/s, \
         blocks={}, disk={} B raw={} B",
        reads as f64 / secs,
        secs,
        streamer.uring_wait_ns() as f64 / 1e6,
        streamer.decode_ns() as f64 / 1e6,
        raw_gb / secs,
        streamer.decoded_blocks(),
        streamer.disk_bytes(),
        streamer.raw_bytes(),
    );
    if bad == 0 {
        println!(
            "  clean: 95% upper bound on the per-read rate is {:.2e} (rule of three, 3/N).",
            3.0 / reads as f64
        );
    }
}

/// `f32` view of a byte buffer, for the host fold. The payload is packed indices and bf16 scales,
/// not floats — the fold is over raw bits, so the interpretation is irrelevant and only the length
/// has to be right.
fn as_f32(b: &[u8]) -> &[f32] {
    // SAFETY: `b` comes from a `Vec<u8>` whose length is a multiple of 4 (a multiple of ALIGN), and
    // `f32` has no invalid bit patterns. Alignment: `Vec<u8>`'s buffer is only 1-aligned in general,
    // so this reads through a possibly-underaligned pointer — which is why it is
    // `align_to` rather than a cast, and the prefix must come back empty.
    let (head, mid, tail) = unsafe { b.align_to::<f32>() };
    assert!(
        head.is_empty() && tail.is_empty(),
        "reference buffer is not f32-aligned ({} head, {} tail)",
        head.len(),
        tail.len()
    );
    mid
}

/// `pread` the whole buffer at `off`, looping over short reads.
fn read_exact_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        let n = f.read_at(&mut buf[done..], off + done as u64)?;
        if n == 0 {
            bail!("short reference read at {off}: {done} of {}", buf.len());
        }
        done += n;
    }
    Ok(())
}

use std::os::unix::fs::OpenOptionsExt;
