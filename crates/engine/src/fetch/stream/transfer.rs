//! The second half of a reap: moving or decoding one completed read's arena window into its
//! destination, per codec, and the divergence folds that bracket that hop — plus the whole-record
//! rANS decode it shares with the resident compressed pool.

use super::Streamer;
#[cfg(feature = "corruption-probe")]
use crate::fetch::asyncfetch::FoldProbe;
use crate::fetch::asyncfetch::RamDecode;
use crate::fetch::stage;
use anyhow::Result;
use rivoli_artifact::format::BlockCodec;
use std::ffi::c_void;
use std::time::Instant;

/// Decode one whole `RAN4` record of `raw_len` bytes from `src` into `dst` on `stream`. The tile
/// count is derived from `raw_len` exactly as the encoder derived it, never passed, so a caller
/// cannot hand the launcher a count its record disagrees with.
///
/// # Safety
/// `src` holds the whole record, `dst` is `raw_len` writable bytes not overlapping it, both
/// outlive `stream`'s completion, and `stream` is live (or null for the default stream).
pub unsafe fn rans_decode_record(
    src: *const u8,
    dst: *mut u8,
    raw_len: usize,
    stream: *mut c_void,
) -> Result<()> {
    let n_tiles = rivoli_artifact::rans::rans_tile_count(raw_len);
    // SAFETY: the caller's contract.
    unsafe { rivoli_backend::launch_rans_decode(src, dst, raw_len, n_tiles, stream) }
}

/// One SDMA hop out of a slot's arena window: the bytes `within` it, landing `at` bytes past
/// the destination's base — 0 for a raw read or a kept record, the head's length for a rANS-head
/// record's verbatim tail.
struct Hop {
    within: std::ops::Range<usize>,
    at: usize,
}

/// Which of the two bracket positions a divergence fold serves — see the BRACKET THE
/// COPY comment in [`Streamer::reap`]. The position selects everything: the accumulator,
/// the mode, the log label, and the subject buffer, because the buffer IS what the
/// position means (pre-copy = the arena window the read landed in, post-copy = the pool
/// slot the copy targeted).
#[cfg(feature = "corruption-probe")]
#[derive(Clone, Copy)]
pub(super) enum FoldSide {
    /// Pre-copy: `bh` hashes what the drive delivered into the pinned arena.
    Bounce,
    /// Post-copy: `sc` hashes what arrived in the pool slot.
    Slot,
}

impl Streamer {
    /// Move or decode slot `ud`'s bounce window into its destination according to its codec.
    ///
    /// A raw read has two paths to one destination: by default `hipMemcpyAsync` (SDMA) on the
    /// fetch stream, and under `--copy-via-cpu` (or a cacheable bounce arena) a HOST memcpy,
    /// right here on the reaper thread. The CPU path is the candidate FIX and its argument is a
    /// subtraction: after it, NO GPU agent anywhere reads memory the NVMe's DMA wrote. The arena
    /// is read only by the CPU — the visibility the io_uring CQE actually guarantees (and the
    /// one btrfs's datasum check already spends) — and the slot is written only by the CPU,
    /// whose writes to this VMM are verified GPU-coherent (`kernels/vmm.hip`; the resident
    /// tier's startup load spends the same property at 281 GB). The ticket still signals on
    /// the fetch stream after this returns, so the consumer side is byte-identical.
    ///
    /// # Safety
    /// `src` is slot `ud`'s arena window holding the just-read bytes, which cover its window's
    /// useful end (checked at completion); the destination and a non-null `decode_dst` own the
    /// write extents [`Streamer::queue`]'s contract names for this codec; `stream` is live.
    pub(super) unsafe fn transfer_slot(
        &mut self,
        ud: usize,
        src: *mut u8,
        stream: *mut c_void,
    ) -> Result<()> {
        let (read, dst) = self.queued[ud];
        let w = read.window();
        match read.codec {
            BlockCodec::Zstd(chunks) => unsafe { self.decode_zstd(ud, src, chunks) }?,
            BlockCodec::Rans => unsafe { self.decode_rans(ud, src, stream) }?,
            BlockCodec::RansHead(head) => unsafe { self.decode_rans_head(ud, head, stream) }?,
            BlockCodec::Raw if self.cpu_copy || self.cpu_bounce => {
                // SAFETY: the useful window ends at or before `nbytes <= span`, inside this
                // slot's arena window; `dst.ptr` owns `len` bytes (`queue`'s contract).
                let src = unsafe { src.add(w.sub) };
                unsafe { std::ptr::copy_nonoverlapping(src, dst.ptr, w.len) };
                self.issued[1] += 1;
                self.log_applied_once(format!(
                    "COPY VIA CPU applied: host memcpy of {} B, arena slot {ud} -> pool slot",
                    w.len
                ));
            }
            // Fused rANS: the compressed record goes whole into the pool slot; the fused MoE
            // kernel decodes it on the fly from there.
            BlockCodec::RansMxfp8 | BlockCodec::RansFp8 => {
                unsafe { self.copy_window(ud, 0..w.nbytes, stream) }?
            }
            BlockCodec::Raw => unsafe { self.copy_window(ud, w.useful(), stream) }?,
        }
        Ok(())
    }

    /// Where slot `ud`'s transfer leaves the bytes the consumer reads, and how many: the
    /// decode target and `raw_len` for a decoded block, the pool slot and the aligned record
    /// for one kept whole, the pool slot and `len` for a raw read.
    pub(super) fn landed(&self, ud: usize) -> (*mut u8, usize) {
        let (read, dst) = self.queued[ud];
        match read.codec {
            BlockCodec::Raw => (dst.ptr, read.len),
            BlockCodec::RansHead(_) => (dst.ptr, read.raw_len),
            BlockCodec::RansMxfp8 | BlockCodec::RansFp8 => (dst.ptr, read.window().nbytes),
            BlockCodec::Zstd(_) | BlockCodec::Rans if dst.decode_dst.is_null() => {
                (dst.ptr, read.raw_len)
            }
            BlockCodec::Zstd(_) | BlockCodec::Rans => (dst.decode_dst, read.raw_len),
        }
    }

    /// CPU-decode slot `ud`'s chunked-zstd record straight into its destination.
    ///
    /// # Safety
    /// As [`Self::transfer_slot`].
    unsafe fn decode_zstd(&mut self, ud: usize, src: *mut u8, chunks: u8) -> Result<()> {
        let read = self.queued[ud].0;
        let (into, raw_len) = self.landed(ud);
        // A compressed read starts block-aligned (`queue`), so its record is the window.
        let record = unsafe { std::slice::from_raw_parts(src, read.len) };
        let dst = unsafe { std::slice::from_raw_parts_mut(into, raw_len) };
        let t = Instant::now();
        rivoli_artifact::zstd::decompress_chunks_into(record, chunks, dst)?;
        self.decode_ns += t.elapsed().as_nanos() as u64;
        self.decoded_blocks += 1;
        self.log_applied_once(format!(
            "CPU ZSTD DECODE applied: {} B -> {raw_len} B (slot {ud}, {chunks} chunks)",
            read.window().nbytes
        ));
        Ok(())
    }

    /// GPU-decode slot `ud`'s rANS record into its destination, or — for a pool that keeps the
    /// record — copy the record into the pool slot and decode it into `decode_dst`, both on
    /// `stream`.
    ///
    /// # Safety
    /// As [`Self::transfer_slot`].
    unsafe fn decode_rans(&mut self, ud: usize, src: *mut u8, stream: *mut c_void) -> Result<()> {
        let (read, dst) = self.queued[ud];
        let nbytes = read.window().nbytes;
        if !dst.decode_dst.is_null() {
            // The record persists in the pool slot via SDMA; the decode reads the pinned
            // bounce `src`, on the same stream.
            unsafe { self.copy_window(ud, 0..nbytes, stream) }?;
        }
        let (into, raw_len) = self.landed(ud);
        unsafe { rans_decode_record(src, into, raw_len, stream) }?;
        self.decoded_blocks += 1;
        self.log_applied_once(format!(
            "GPU RANS DECODE applied: {nbytes} B -> {raw_len} B (slot {ud}, {} tiles)",
            rivoli_artifact::rans::rans_tile_count(raw_len)
        ));
        Ok(())
    }

    /// Slot `ud`'s rANS-head copy record (`--expert-copy`, D6 arm C): SDMA the verbatim tail
    /// to `dst + head`, and GPU-decode the head record from the bounce arena into `dst`, both
    /// on `stream` — one read per miss, the scale run inflated on the device.
    ///
    /// # Safety
    /// As [`Self::transfer_slot`]; `dst` owns the block's `raw_len` bytes.
    unsafe fn decode_rans_head(&mut self, ud: usize, head: u32, stream: *mut c_void) -> Result<()> {
        let read = self.queued[ud].0;
        let rec = rivoli_artifact::format::rans_head_record_len(read.len, read.raw_len, head)?;
        let head = head as usize;
        let tail = Hop {
            within: rec..read.len,
            at: head,
        };
        unsafe { self.copy_window_at(ud, tail, stream) }?;
        let (into, _) = self.landed(ud);
        // SAFETY: slot `ud`'s arena window holds the whole record (`rec <= len <= span`), and
        // `into` owns `raw_len >= head` bytes.
        let src = unsafe { self.arena.add(ud * self.span) };
        unsafe { rans_decode_record(src, into, head, stream) }?;
        self.decoded_blocks += 1;
        self.log_applied_once(format!(
            "RANS-HEAD COPY applied: {} B read -> {head} B head decoded + {} B tail copied \
             (slot {ud})",
            read.len,
            read.len - rec
        ));
        Ok(())
    }

    /// Enqueue one RAM-resident scale record's decode into its pool slot on `stream`
    /// (`--scales-in-ram`, D6 arm B), counted in [`Self::ram_bytes`].
    ///
    /// # Safety
    /// `h.record` holds `h.len` readable bytes of one `RAN4` record and `h.dst` owns `h.raw_len`
    /// writable bytes, both until this read's ticket resolves; `stream` is live.
    pub unsafe fn decode_from_ram(&mut self, h: RamDecode, stream: *mut c_void) -> Result<()> {
        unsafe { rans_decode_record(h.record, h.dst, h.raw_len, stream) }?;
        self.ram_bytes += h.len as u64;
        self.log_applied_once(format!(
            "SCALES FROM RAM applied: {} B record -> {} B head, decoded beside the weight read",
            h.len, h.raw_len
        ));
        Ok(())
    }

    /// SDMA-copy bytes `within` slot `ud`'s arena window into its pool destination on
    /// `stream`, counted in `issued[0]` — a kept rANS record's copy included, since it is an
    /// SDMA copy too.
    ///
    /// # Safety
    /// `within` lies inside the read's window (`nbytes <= span`, checked in `queue`), whose
    /// bytes the completed read wrote; the destination owns `within.len()` writable bytes, and
    /// both outlive the copy; `stream` is live.
    unsafe fn copy_window(
        &mut self,
        ud: usize,
        within: std::ops::Range<usize>,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe { self.copy_window_at(ud, Hop { within, at: 0 }, stream) }
    }

    /// [`Self::copy_window`] into the destination `hop.at` bytes past its base.
    ///
    /// # Safety
    /// As [`Self::copy_window`], with the destination owning `hop.at + hop.within.len()` bytes.
    unsafe fn copy_window_at(&mut self, ud: usize, hop: Hop, stream: *mut c_void) -> Result<()> {
        let Hop { within, at } = hop;
        let (read, dst) = self.queued[ud];
        // SAFETY: `ud < entries` and `within` ends inside this slot's `span`-byte window; `at`
        // lies inside the destination (caller's contract).
        let src = unsafe { self.arena.add(ud * self.span + within.start) };
        let into = unsafe { dst.ptr.add(at) };
        unsafe { stage::copy_to_slot(into, src, within.len(), stream) }.map_err(|e| {
            anyhow::anyhow!("{:?} staging copy failed on slot {ud} ({e})", read.codec)
        })?;
        self.issued[0] += 1;
        Ok(())
    }

    /// One divergence fold at either bracket position: pick the buffer extent the armed
    /// mode calls for and enqueue ONE `hash_rows` on the fetch stream. `i_base = ud * n` is
    /// non-zero so payload swaps between slots move the fold. LOGGED, NOT `?`: a failure
    /// must not abandon the batch mid-reap and turn the instrument into the bug.
    ///
    /// # Safety
    /// `Bounce`: the arena window holds the read's window `nbytes` readable bytes; `Slot`: the
    /// landing [`Self::landed`] names holds its bytes, live until this read's signal.
    #[cfg(feature = "corruption-probe")]
    pub(super) unsafe fn launch_fold(&self, ud: usize, side: FoldSide, stream: *mut c_void) {
        let f = &self.queued[ud].1.fold;
        // SAFETY: `ud < entries` and every read's superset fits `span` (checked in `queue`).
        let (mode, acc, label, base, bytes) = match side {
            FoldSide::Bounce => {
                let src = unsafe { self.arena.add(ud * self.span) };
                let nbytes = self.queued[ud].0.window().nbytes;
                (f.bh_mode, f.bh, "bh", src as *const f32, nbytes)
            }
            FoldSide::Slot => {
                let (slot, len) = self.landed(ud);
                (f.sc_mode, f.sc, "sc", slot as *const f32, len)
            }
        };
        let n = bytes / 4;
        let (buf, count, stride) = match mode {
            FoldProbe::Off => (base, 0, 1),
            FoldProbe::Full => (base, n, 1),
            // Every cache line of the buffer, ~1/32 of its bytes — a sweep that COVERS it,
            // so unlike reading one line at the front it could actually be a fix.
            FoldProbe::Line => (base, n, f.line_stride),
            // Same size, same bandwidth, same duration — a buffer that is NOT the subject.
            FoldProbe::Decoy => (f.decoy, n, 1),
            // Same launch and the same stream-boundary cache maintenance, ~no work.
            FoldProbe::Nop => (f.decoy, 1, 1),
        };
        if count == 0 {
            return;
        }
        // SAFETY: caller's contract — `buf` owns `count` readable f32, `acc` is one live
        // device u64, `stream` is live.
        let r = unsafe {
            rivoli_backend::launch_hash_rows(
                buf,
                rivoli_backend::HashSpan {
                    n: count,
                    stride,
                    i_base: (ud as u64) * n as u64,
                },
                acc,
                stream,
            )
        };
        if let Err(e) = r {
            tracing::error!("divergence probe: {label} fold failed on slot {ud} ({e:#})");
        }
    }
}
