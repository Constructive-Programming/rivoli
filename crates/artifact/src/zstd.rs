//! Chunked-zstd codec for ExpertHeader v2 records.
//!
//! Every frame is emitted with `ZSTD_c_checksumFlag = 1` and verified on decode: a frame
//! without a content checksum, with trailing bytes, or decoding to the wrong length is
//! refused. Multi-chunk records decode in parallel with `std::thread::scope`, and every
//! scoped worker is joined before the first error is returned.

use anyhow::{Context, Result, bail, ensure};
use std::ffi::CStr;
use std::os::raw::c_void;
use zstd_sys::{
    ZSTD_CCtx, ZSTD_CCtx_setParameter, ZSTD_DCtx, ZSTD_FrameHeader, ZSTD_FrameType_e,
    ZSTD_cParameter, ZSTD_compress2, ZSTD_compressBound, ZSTD_createCCtx, ZSTD_createDCtx,
    ZSTD_decompressDCtx, ZSTD_findFrameCompressedSize, ZSTD_freeCCtx, ZSTD_freeDCtx,
    ZSTD_getErrorName, ZSTD_getFrameHeader, ZSTD_isError,
};

/// zstd level every routed-expert chunk is encoded at.
pub const DEFAULT_LEVEL: i32 = 1;
/// Chunks per expert block in the default v2 container (32 matches Zen 5 SMT hardware threads;
/// measured 2026-12-17 on Inkling-2-Small MXFP8: 32 chunks / 32 threads reaches 23.2 GB/s
/// output vs 15.6 GB/s at 16 chunks, clearing the ~13.8 GB/s NVMe read rate with margin).
pub const DEFAULT_CHUNKS: u8 = 32;

/// Balanced partition of `len` bytes into `chunks` non-empty slices.
#[derive(Clone, Copy)]
pub(crate) struct Partition {
    len: usize,
    chunks: u8,
}

impl Partition {
    pub(crate) fn new(len: usize, chunks: u8) -> Result<Self> {
        let k = usize::from(chunks);
        ensure!(k >= 1, "chunk count must be >= 1");
        ensure!(k <= len, "chunk count {k} exceeds length {len}");
        Ok(Self { len, chunks })
    }

    pub(crate) fn count(self) -> usize {
        usize::from(self.chunks)
    }

    /// Byte range `(start, end)` of chunk `c`: the first `rem` chunks carry `base + 1` bytes
    /// and the rest `base`, so every chunk is non-empty and the ranges tile `0..len`.
    pub(crate) fn bounds(self, c: usize) -> (usize, usize) {
        let k = self.count();
        let base = self.len / k;
        let rem = self.len % k;
        let start = c * base + c.min(rem);
        let count = base + usize::from(c < rem);
        (start, start + count)
    }
}

/// Chunked-zstd framing parameters (chunk count and compression level).
#[derive(Clone, Copy)]
struct EncodeOpts {
    level: i32,
    checksum: bool,
}

/// `ZSTD_CCtx` freed on drop.
struct CCtx(*mut ZSTD_CCtx);

impl CCtx {
    fn new() -> Result<Self> {
        let p = unsafe { ZSTD_createCCtx() };
        ensure!(!p.is_null(), "ZSTD_createCCtx returned null");
        Ok(Self(p))
    }
}

impl Drop for CCtx {
    fn drop(&mut self) {
        unsafe {
            ZSTD_freeCCtx(self.0);
        }
    }
}

/// `ZSTD_DCtx` freed on drop.
struct DCtx(*mut ZSTD_DCtx);

// SAFETY: `ZSTD_DCtx` has no thread affinity and is used exclusively by one thread at a time
// (protected by `WorkerPool.gate` for worker 0, or owned by one background worker thread).
unsafe impl Send for DCtx {}

impl DCtx {
    fn new() -> Result<Self> {
        let p = unsafe { ZSTD_createDCtx() };
        ensure!(!p.is_null(), "ZSTD_createDCtx returned null");
        Ok(Self(p))
    }
}

impl Drop for DCtx {
    fn drop(&mut self) {
        unsafe {
            ZSTD_freeDCtx(self.0);
        }
    }
}

/// Turn a zstd return code into `Err` with the library's own message, or pass it through.
fn check(code: usize, what: &str) -> Result<usize> {
    if unsafe { ZSTD_isError(code) } != 0 {
        let ptr = unsafe { ZSTD_getErrorName(code) };
        let msg = if ptr.is_null() {
            "unknown zstd error".to_owned()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        };
        bail!("zstd {what}: {msg}");
    }
    Ok(code)
}

impl CCtx {
    fn configure(&self, opts: EncodeOpts) -> Result<()> {
        let rc = unsafe {
            ZSTD_CCtx_setParameter(self.0, ZSTD_cParameter::ZSTD_c_compressionLevel, opts.level)
        };
        check(rc, "set compressionLevel")?;
        let rc = unsafe {
            ZSTD_CCtx_setParameter(
                self.0,
                ZSTD_cParameter::ZSTD_c_checksumFlag,
                i32::from(opts.checksum),
            )
        };
        check(rc, "set checksumFlag")?;
        Ok(())
    }

    fn compress_chunk(&self, src: &[u8], dst: &mut [u8]) -> Result<usize> {
        let n = run_zstd_buf(self.0, (src, dst), "compress", ZSTD_compress2)?;
        ensure!(n > 0, "zstd produced an empty frame");
        ensure!(
            n <= dst.len(),
            "zstd wrote {n} bytes into a {} buffer",
            dst.len()
        );
        Ok(n)
    }
}

type ZstdBufOp<T> = unsafe extern "C" fn(*mut T, *mut c_void, usize, *const c_void, usize) -> usize;

/// Run one zstd buffer-to-buffer operation (`ZSTD_compress2` or `ZSTD_decompressDCtx`).
fn run_zstd_buf<T>(
    ctx: *mut T,
    io: (&[u8], &mut [u8]),
    what: &str,
    op: ZstdBufOp<T>,
) -> Result<usize> {
    let (src, dst) = io;
    let n = unsafe {
        op(
            ctx,
            dst.as_mut_ptr().cast::<c_void>(),
            dst.len(),
            src.as_ptr().cast::<c_void>(),
            src.len(),
        )
    };
    check(n, what)
}

fn compress_slice(src: &[u8], level: i32) -> Result<Vec<u8>> {
    let bound = unsafe { ZSTD_compressBound(src.len()) };
    let mut out = vec![0u8; bound];
    let cctx = CCtx::new()?;
    cctx.configure(EncodeOpts {
        level,
        checksum: true,
    })?;
    let n = cctx.compress_chunk(src, &mut out)?;
    out.truncate(n);
    Ok(out)
}

/// Compress `raw` into a chunked record `[chunk_lens: [u32; K] LE][zstd frames...]`.
///
/// Refuses `chunks == 0` or `chunks > raw.len()`: every chunk must be non-empty, which
/// [`Partition`] enforces up front. Multi-chunk blocks compress in parallel across cores.
pub fn compress_chunks(raw: &[u8], chunks: u8, level: i32) -> Result<Vec<u8>> {
    let part = Partition::new(raw.len(), chunks)?;
    let k = part.count();
    let header = k.checked_mul(4).context("chunk length table overflow")?;
    let frames: Vec<Vec<u8>> = if k == 1 {
        vec![compress_slice(raw, level)?]
    } else {
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..k)
                .map(|c| {
                    let (start, end) = part.bounds(c);
                    s.spawn(move || compress_slice(&raw[start..end], level))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("zstd compress worker panicked"))?
                })
                .collect::<Result<Vec<_>>>()
        })?
    };
    let total = frames
        .iter()
        .try_fold(header, |acc, f| acc.checked_add(f.len()))
        .context("chunked zstd output capacity overflow")?;
    let mut record = Vec::with_capacity(total);
    for f in &frames {
        let n_u32 = u32::try_from(f.len()).context("compressed chunk exceeds u32")?;
        record.extend_from_slice(&n_u32.to_le_bytes());
    }
    for f in &frames {
        record.extend_from_slice(f);
    }
    Ok(record)
}

/// Decode one checksum-bearing zstd frame into exactly `dst.len()` bytes.
fn decompress_one_frame(dctx: &DCtx, src: &[u8], dst: &mut [u8]) -> Result<()> {
    ensure!(!src.is_empty(), "empty zstd frame");
    let mut hdr: ZSTD_FrameHeader = unsafe { std::mem::zeroed() };
    let rc = unsafe { ZSTD_getFrameHeader(&mut hdr, src.as_ptr().cast::<c_void>(), src.len()) };
    let _ = check(rc, "getFrameHeader")?;
    ensure!(
        rc == 0,
        "incomplete zstd frame header: need {rc} bytes, have {}",
        src.len()
    );
    ensure!(
        hdr.frameType == ZSTD_FrameType_e::ZSTD_frame,
        "skippable zstd frame is not allowed in a chunk record"
    );
    ensure!(
        hdr.checksumFlag == 1,
        "chunk zstd frame lacks a content checksum (checksumFlag = {})",
        hdr.checksumFlag
    );
    let n = run_zstd_buf(dctx.0, (src, dst), "decompress", ZSTD_decompressDCtx)?;
    ensure!(
        n == dst.len(),
        "zstd decoded {n} bytes, expected {}",
        dst.len()
    );
    let framed = unsafe { ZSTD_findFrameCompressedSize(src.as_ptr().cast::<c_void>(), src.len()) };
    let framed = check(framed, "findFrameCompressedSize")?;
    ensure!(
        framed == src.len(),
        "zstd frame is {framed} bytes but chunk slice is {} (trailing bytes or concatenated frame)",
        src.len()
    );
    Ok(())
}

/// Decompress a chunked record produced by [`compress_chunks`] into `dst`.
///
/// Multi-chunk records fan out over `std::thread::scope`. ALL scoped workers are joined
/// before the first error (or `Ok(())`) is returned, so no worker can still be writing into
/// `dst` when this returns or when a caller drops the buffer on error.
pub fn decompress_chunks_into(record: &[u8], chunks: u8, dst: &mut [u8]) -> Result<()> {
    let part = Partition::new(dst.len(), chunks)?;
    decompress_impl(record, part, dst, |_| {})
}

/// Parse `[chunk_lens: [u32; K]][frames...]` into `K` validated frame slices.
fn split_record_frames(record: &[u8], part: Partition) -> Result<Vec<&[u8]>> {
    let k = part.count();
    let header = k.checked_mul(4).context("chunk length table overflow")?;
    ensure!(
        record.len() >= header,
        "chunked record {} bytes is shorter than its {k}-entry length table ({header} bytes)",
        record.len()
    );
    let mut frames = Vec::with_capacity(k);
    let mut pos = header;
    for c in 0..k {
        let len = u32::from_le_bytes(record[c * 4..c * 4 + 4].try_into()?) as usize;
        ensure!(len > 0, "chunk {c} has zero compressed length");
        let end = pos.checked_add(len).context("frame offset overflow")?;
        ensure!(
            end <= record.len(),
            "chunk {c} end {end} exceeds record length {}",
            record.len()
        );
        frames.push(&record[pos..end]);
        pos = end;
    }
    ensure!(
        pos == record.len(),
        "chunk lengths sum to {}, record holds {} payload bytes",
        pos - header,
        record.len() - header
    );
    Ok(frames)
}

/// Partition `dst` into disjoint mutable slices matching `part`.
fn split_dst_chunks(dst: &mut [u8], part: Partition) -> Vec<&mut [u8]> {
    let mut dsts = Vec::with_capacity(part.count());
    let mut rest = dst;
    for c in 0..part.count() {
        let (start, end) = part.bounds(c);
        let (mine, tail) = rest.split_at_mut(end - start);
        dsts.push(mine);
        rest = tail;
    }
    dsts
}

/// One chunk's source and destination slices for the persistent worker pool.
#[derive(Clone, Copy)]
struct ChunkIo {
    src: *const u8,
    src_len: usize,
    dst: *mut u8,
    dst_len: usize,
}

/// Raw job descriptor shared across the worker barrier; valid strictly between `start` and `done`.
#[derive(Clone, Copy)]
struct JobPtrs {
    items: *const ChunkIo,
    len: usize,
    errs: *const std::sync::Mutex<Option<anyhow::Error>>,
    hook: *const (dyn Fn(usize) + Sync),
}

// SAFETY: published only while the caller blocks between `start` and `done` barriers; each worker
// writes only its disjoint chunk destinations and its own error slot.
unsafe impl Send for JobPtrs {}

struct JobSlot {
    start: std::sync::Barrier,
    done: std::sync::Barrier,
    state: std::sync::Mutex<Option<JobPtrs>>,
    /// Set by `WorkerPool::new` if any background thread fails to spawn; `run` refuses rather
    /// than deadlocking on `Barrier::wait`.
    broken: std::sync::atomic::AtomicBool,
}

/// Persistent worker pool with one reusable `ZSTD_DCtx` per thread, avoiding per-expert thread
/// creation (~0.4 ms/expert on `std::thread::scope`, measured 2026-12-17: Inkling-2-Mini v2
/// rose from 7.01 to 7.86 tok/s when persistent threads replaced per-expert spawns).
///
/// The calling thread participates as worker 0; `n - 1` background threads wait on `Barrier`s so
/// every worker finishes before `run` returns (unconditional quiescence on error).
///
/// Decompresses straight into `dst` (VMM pool slots on Strix Halo are cacheable unified LPDDR5;
/// staging through a private scratch copy added +0.34 ms/expert on 32.85 MB blocks, measured
/// 2026-12-17).
struct WorkerPool {
    gate: std::sync::Mutex<Option<DCtx>>,
    job: std::sync::Arc<JobSlot>,
    workers: usize,
}

static WORKER_POOL: std::sync::LazyLock<WorkerPool> = std::sync::LazyLock::new(WorkerPool::new);

fn run_worker_slice(job: JobPtrs, (tid, workers): (usize, usize), dctx: &DCtx) {
    // SAFETY: caller holds `items`, `errs`, and `hook` live across `start`..`done`.
    let items = unsafe { std::slice::from_raw_parts(job.items, job.len) };
    let hook = unsafe { &*job.hook };
    let mut err: Option<anyhow::Error> = None;
    for c in (tid..items.len()).step_by(workers) {
        let io = items[c];
        hook(c);
        let src = unsafe { std::slice::from_raw_parts(io.src, io.src_len) };
        let dst = unsafe { std::slice::from_raw_parts_mut(io.dst, io.dst_len) };
        if let Err(e) = decompress_one_frame(dctx, src, dst)
            && err.is_none()
        {
            err = Some(e);
        }
    }
    if let Some(e) = err {
        let slot = unsafe { &*job.errs.add(tid) };
        if let Ok(mut g) = slot.lock() {
            *g = Some(e);
        }
    }
}

fn spawn_worker(tid: usize, workers: usize, job: std::sync::Arc<JobSlot>) -> bool {
    std::thread::Builder::new()
        .name(format!("rivoli-zstd-{tid}"))
        .spawn(move || {
            let dctx = DCtx::new().ok();
            loop {
                job.start.wait();
                let ptrs = job.state.lock().ok().and_then(|g| *g);
                if let Some(p) = ptrs {
                    match dctx.as_ref() {
                        Some(ctx) => run_worker_slice(p, (tid, workers), ctx),
                        None => {
                            // SAFETY: `errs` lives until `done.wait()`.
                            let slot = unsafe { &*p.errs.add(tid) };
                            if let Ok(mut g) = slot.lock() {
                                *g =
                                    Some(anyhow::anyhow!("ZSTD_createDCtx failed on worker {tid}"));
                            }
                        }
                    }
                }
                job.done.wait();
            }
        })
        .is_ok()
}

impl WorkerPool {
    fn new() -> Self {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(16)
            .clamp(2, 32);
        let job = std::sync::Arc::new(JobSlot {
            start: std::sync::Barrier::new(workers),
            done: std::sync::Barrier::new(workers),
            state: std::sync::Mutex::new(None),
            broken: std::sync::atomic::AtomicBool::new(false),
        });
        for tid in 1..workers {
            if !spawn_worker(tid, workers, job.clone()) {
                job.broken.store(true, std::sync::atomic::Ordering::Release);
                break;
            }
        }
        Self {
            gate: std::sync::Mutex::new(None),
            job,
            workers,
        }
    }

    fn run<F: Fn(usize) + Sync>(&self, items: &[ChunkIo], hook: &F) -> Result<()> {
        ensure!(
            !self.job.broken.load(std::sync::atomic::Ordering::Acquire),
            "zstd decode worker pool failed to spawn"
        );
        let mut dctx_slot = self
            .gate
            .lock()
            .map_err(|_| anyhow::anyhow!("zstd pool lock poisoned"))?;
        let dctx = match dctx_slot.as_ref() {
            Some(c) => c,
            None => dctx_slot.insert(DCtx::new()?),
        };
        let errs: Vec<std::sync::Mutex<Option<anyhow::Error>>> = (0..self.workers)
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        let hook_ref: &(dyn Fn(usize) + Sync) = hook;
        // SAFETY: `hook_ref` stays alive on this stack frame until after `done.wait()`.
        #[allow(clippy::missing_transmute_annotations)]
        let hook_ptr: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(hook_ref) };
        let ptrs = JobPtrs {
            items: items.as_ptr(),
            len: items.len(),
            errs: errs.as_ptr(),
            hook: hook_ptr,
        };
        if let Ok(mut g) = self.job.state.lock() {
            *g = Some(ptrs);
        }
        self.job.start.wait();
        run_worker_slice(ptrs, (0, self.workers), dctx);
        self.job.done.wait();
        if let Ok(mut g) = self.job.state.lock() {
            *g = None;
        }
        errs.into_iter()
            .find_map(|s| s.lock().ok().and_then(|mut g| g.take()))
            .map_or(Ok(()), Err)
    }
}

fn decompress_impl<F: Fn(usize) + Sync>(
    record: &[u8],
    part: Partition,
    dst: &mut [u8],
    hook: F,
) -> Result<()> {
    let frames = split_record_frames(record, part)?;
    let mut dsts = split_dst_chunks(dst, part);
    if part.count() == 1 {
        hook(0);
        let dctx = DCtx::new()?;
        return decompress_one_frame(&dctx, frames[0], dsts[0]);
    }
    let items: Vec<ChunkIo> = frames
        .iter()
        .zip(dsts.iter_mut())
        .map(|(f, d)| ChunkIo {
            src: f.as_ptr(),
            src_len: f.len(),
            dst: d.as_mut_ptr(),
            dst_len: d.len(),
        })
        .collect();
    WORKER_POOL.run(&items, &hook)
}

#[cfg(test)]
mod tests {
    // The subject is the zstd frame codec itself; fixtures are in-memory records and the
    // barrier test drives real scoped threads. A firing unwrap/expect here IS the report.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn sample(len: usize) -> Vec<u8> {
        (0..len).map(|i| ((i * 7 + i / 5) % 251) as u8).collect()
    }

    #[test]
    fn chunk_bounds_are_balanced_nonempty_and_sum_to_len() {
        for (len, chunks) in [(17, 16u8), (16, 16), (1, 1), (100, 16), (33, 5)] {
            let part = Partition::new(len, chunks).unwrap();
            let mut total = 0;
            for c in 0..part.count() {
                let (start, end) = part.bounds(c);
                assert_eq!(start, total);
                assert!(start < end, "len {len} chunks {chunks} chunk {c} empty");
                total = end;
            }
            assert_eq!(total, len);
        }
    }

    #[test]
    fn roundtrip_holds_at_chunk_boundaries_and_non_divisible_lengths() {
        for (len, chunks) in [(17, 16u8), (1, 1), (64, 1), (4096, 32), (100, 16)] {
            let raw = sample(len);
            let rec = compress_chunks(&raw, chunks, DEFAULT_LEVEL).unwrap();
            let mut out = vec![0u8; len];
            decompress_chunks_into(&rec, chunks, &mut out).unwrap();
            assert_eq!(out, raw, "len {len} chunks {chunks}");
        }
    }

    #[test]
    fn zero_or_oversized_chunk_counts_are_refused() {
        let raw = sample(10);
        assert!(compress_chunks(&raw, 0, DEFAULT_LEVEL).is_err());
        assert!(compress_chunks(&raw, 11, DEFAULT_LEVEL).is_err());
        let rec = compress_chunks(&raw, 1, DEFAULT_LEVEL).unwrap();
        let mut out = vec![0u8; 10];
        assert!(decompress_chunks_into(&rec, 0, &mut out).is_err());
        assert!(decompress_chunks_into(&rec, 11, &mut out).is_err());
    }

    #[test]
    fn a_bit_flip_in_the_compressed_body_is_refused() {
        let raw = sample(100_000);
        let mut rec = compress_chunks(&raw, DEFAULT_CHUNKS, DEFAULT_LEVEL).unwrap();
        let pos = rec.len() - 5;
        rec[pos] ^= 1;
        let mut out = vec![0u8; raw.len()];
        let err = decompress_chunks_into(&rec, DEFAULT_CHUNKS, &mut out).unwrap_err();
        assert!(
            format!("{err:#}").contains("zstd"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn a_missing_checksum_frame_is_refused() {
        let raw = sample(100);
        let cctx = CCtx::new().unwrap();
        let raw_frame = |checksum: bool| {
            cctx.configure(EncodeOpts {
                level: DEFAULT_LEVEL,
                checksum,
            })
            .unwrap();
            let mut frame = vec![0u8; unsafe { ZSTD_compressBound(50) }];
            let n = cctx.compress_chunk(&raw[..50], &mut frame).unwrap();
            frame.truncate(n);
            frame
        };
        let frame = raw_frame(false);
        let frame0 = raw_frame(true);
        let mut rec = Vec::new();
        rec.extend_from_slice(&(frame0.len() as u32).to_le_bytes());
        rec.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        rec.extend_from_slice(&frame0);
        rec.extend_from_slice(&frame);
        let mut out = vec![0u8; 100];
        let err = decompress_chunks_into(&rec, 2, &mut out).unwrap_err();
        assert!(format!("{err:#}").contains("checksum"), "{err:#}");
    }

    #[test]
    fn truncated_records_and_bad_chunk_lens_are_refused() {
        let raw = sample(8192);
        let rec = compress_chunks(&raw, DEFAULT_CHUNKS, DEFAULT_LEVEL).unwrap();
        let mut out = vec![0u8; raw.len()];
        assert!(decompress_chunks_into(&rec[..rec.len() - 1], DEFAULT_CHUNKS, &mut out).is_err());
        let mut bumped = rec.clone();
        bumped[..4].copy_from_slice(&(rec.len() as u32).to_le_bytes());
        assert!(decompress_chunks_into(&bumped, DEFAULT_CHUNKS, &mut out).is_err());
        assert!(decompress_chunks_into(&rec[..8], DEFAULT_CHUNKS, &mut out).is_err());
    }

    #[test]
    fn a_failing_chunk_joins_every_blocked_worker_before_returning() {
        let raw = sample(4096);
        let mut rec = compress_chunks(&raw, 2, DEFAULT_LEVEL).unwrap();
        // Corrupt chunk 0 so it fails immediately.
        let len0 = u32::from_le_bytes(rec[..4].try_into().unwrap()) as usize;
        let pos = 8 + len0 / 2;
        rec[pos] ^= 0x40;
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<Result<()>>();
        let rec_owned = rec.clone();
        let handle = std::thread::spawn(move || {
            let mut out = vec![0u8; raw.len()];
            let release_rx = std::sync::Mutex::new(release_rx);
            let hook = move |c: usize| {
                if c == 1 {
                    entered_tx.send(()).unwrap();
                    release_rx.lock().unwrap().recv().unwrap();
                }
            };
            let part = Partition::new(out.len(), 2).unwrap();
            let r = decompress_impl(&rec_owned, part, &mut out, hook);
            done_tx.send(r).unwrap();
        });
        entered_rx.recv().unwrap();
        assert!(
            matches!(
                done_rx.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ),
            "decompress returned while a worker was still blocked"
        );
        release_tx.send(()).unwrap();
        handle.join().unwrap();
        assert!(done_rx.recv().unwrap().is_err());
    }
}
