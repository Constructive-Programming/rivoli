//! io_uring O_DIRECT cold-expert streamer. A single NVMe read is latency-bound
//! (~4 GB/s here); io_uring keeps the queue full and the NVMe delivers ~5.8 GB/s
//! random (QD≥4). So a MoE layer submits all its cold reads at once and joins
//! once — folding the old mmap-warm + memcpy-fetch into one overlapped stream.
//!
//! The ring is the `io-uring` crate (talks to the io_uring syscalls directly — no
//! liburing system lib). This module owns the O_DIRECT alignment math (block-aligned
//! offset/length/buffer), the fds, and the VMM destination pointers; the two BACKEND ops
//! (host staging arena, async H2D copy) are `rivoli_*` wrappers in `rivoli_backend::hiprt` (once `kernels/async.hip`) under
//! `rocm` — see [`stage`], which was the whole of the per-backend difference until the
//! Vulkan half was deleted with that backend on 2026-08-06.
//!
//! There is ONE destination path: every read lands in a pinned HOST staging arena (the
//! kernel cannot pin device-local VMM pages for DMA), then either the GPU copies it into
//! the VMM slot or, for chunked-zstd blocks, the CPU decodes it straight into the slot.
//!
//! SQPOLL is requested on the ring (own poller thread). Without it, submit is an
//! `io_uring_enter` in which the CALLING thread walks the SQEs and drives the
//! btrfs/blk-mq dispatch inline, serially (~2.96 ms/expert at 6 SQEs): the call
//! doesn't return promptly AND the batch reaches the device at queue depth 1 (2.53
//! GB/s) instead of the 6.69 GB/s the array delivers at P≥4. The poller takes the whole
//! SQ tail at once, so the batch is genuinely concurrent. Falls back to a plain ring
//! (the QD1 perf arm, still correct) if SQPOLL setup is refused.
//!
//! Needs a backend — its sole consumer is the GPU decode pin. The
//! ring itself is backend-independent; only the two staging ops differ, and they are the
//! whole of [`stage`] below.
#![cfg(feature = "rocm")]

use crate::fetch::asyncfetch::FetchFolds;
#[cfg(feature = "corruption-probe")]
use crate::fetch::asyncfetch::FoldProbe;
use crate::fetch::stage; // the HIP FFI half — the ONLY backend-specific block here
use anyhow::{Result, ensure};
use io_uring::{IoUring, opcode, types};
use rivoli_artifact::format::BlockCodec;
use std::ffi::c_void;
use std::io;
use std::mem::ManuallyDrop;
use std::os::fd::RawFd;
use std::time::Instant;

/// O_DIRECT block alignment. 4 KiB is a safe superset of any real logical block
/// (512/4096) and matches the page/VMM granularity — offset, length, and buffer
/// must all be multiples of it.
pub const ALIGN: usize = 4096;

/// Destination bytes needed to O_DIRECT-read `len` bytes starting at an arbitrary
/// file offset: the aligned superset, upper-bounded independent of the offset so a
/// reused slot can be sized once. `align_up(len) + ALIGN` covers the worst-case
/// straddle (up to `ALIGN-1` leading pad + trailing round-up).
pub fn slot_span(len: usize) -> usize {
    len.next_multiple_of(ALIGN) + ALIGN
}

/// Minimum bytes an O_DIRECT completion must deliver to cover the useful window
/// `[begin, begin+len)`, given the read starts at the aligned-down offset: the
/// sub-block offset (`begin - align_down(begin)`) plus `len`. A completion of at
/// least this is fine even if the aligned SUPERSET was truncated by trailing EOF
/// padding; anything less is a real mid-file short read (stale slot-tail bytes).
fn min_completion(begin: usize, len: usize) -> u64 {
    let ab = begin & !(ALIGN - 1);
    ((begin - ab) + len) as u64
}

/// A ring of in-flight reads. `entries` caps how many can be queued before a
/// `reap` batch — sized to a layer's cold-read count with margin.
/// One read's byte extent. Grouped because `begin` and `len` are two bare `usize` a
/// caller can transpose and O_DIRECT alignment makes the wrong pair plausible.
#[derive(Clone, Copy)]
pub struct ReadSpan {
    pub begin: usize,
    /// On-disk bytes to read (`disk_len`).
    pub len: usize,
    /// Uncompressed output bytes (`== len` when `codec == BlockCodec::Raw`).
    pub raw_len: usize,
    /// On-disk encoding (`Raw`, `Zstd(chunks)`, or GPU-decoded `Rans`).
    pub codec: BlockCodec,
}

/// The fetch path's knobs — what survives of the intervention matrix the GLM
/// nondeterminism investigation built. The nine refuted/answered diagnostic arms were
/// deleted end-to-end 2026-08-20; `docs/investigations/glm-nondeterminism-closeout.md`
/// keeps the record of what each measured. Still a struct rather than two `bool`
/// parameters: bundled knobs are what keeps [`Streamer::new`] out of the transposition
/// hazard this workspace refuses everywhere else.
///
/// [`FetchKnobs::default`] is the STOCK configuration (all arms off) — derivable now
/// that the deleted `bounce` field, whose derived default would have been the wrong
/// mode, is gone.
#[derive(Clone, Copy, Default)]
pub struct FetchKnobs {
    /// `--arena-refresh`: full-width device read of the just-written arena window,
    /// pre-copy. The ONE clean cell of the matrix — a mitigation, not a fix.
    pub arena_refresh: bool,
    /// `--copy-via-cpu`: the bounce→slot hop as a HOST memcpy on the reaper thread —
    /// the candidate FIX. No GPU agent then ever reads memory the NVMe wrote: the
    /// arena is read only by the CPU (the CQE's own guarantee, the one btrfs's datasum
    /// verification already relies on) and the slot is written only by the CPU (the
    /// CPU→GPU coherence `kernels/vmm.hip` was verified to have and the resident
    /// tier's 281 GB startup load already spends). The ticket is signalled on the
    /// fetch stream exactly as after an SDMA copy, so the consumer side is unchanged.
    pub cpu_copy: bool,
    /// Cacheable host bounce arena for CPU-read paths (compressed v2 experts): ordinary
    /// `std::alloc` RAM, not HIP-pinned. DMA still writes it via O_DIRECT, but every
    /// bounce→slot hop must be a CPU memcpy and no GPU kernel may read the arena.
    pub cpu_bounce: bool,
}

/// One read's destination: the aligned pointer, the slot whose ticket gates reuse, the
/// optional divergence-fold target, and the optional decoded destination.
#[derive(Clone, Copy)]
pub struct ReadDst {
    pub ptr: *mut u8,
    pub slot: u32,
    /// `--divergence-log` only; see [`FetchFolds`] for why it is a named pair rather than a base
    /// pointer plus an offset.
    pub fold: FetchFolds,
    /// Compressed-in-RAM pools: null decodes straight into `ptr`. Non-null caches the
    /// compressed record in `ptr` and decodes the raw bytes into this scratch slot.
    pub decode_dst: *mut u8,
}

pub struct Streamer {
    /// `ManuallyDrop` so `Drop` can tear the ring down BEFORE freeing the arena the
    /// ring's SQEs point into (Rust would otherwise run the `Drop` body — the arena
    /// free — before dropping this field). Access is transparent via `Deref`.
    ring: ManuallyDrop<IoUring>,
    /// Ring/arena capacity in staging slots. A batch is bounded by this (see `queue`), and
    /// the fetcher needs one timeline per slot.
    entries: u32,
    /// Per-read pinned-bounce stride: the largest aligned superset any single read
    /// may deliver. A `queue` whose superset exceeds this can't fit its bounce slot.
    span: usize,
    /// Staging arena, `entries * span` bytes: read slot `user_data` is
    /// `arena + user_data * span`. HIP-pinned under `rocm`, or cacheable host RAM when
    /// [`FetchKnobs::cpu_bounce`] is set — see [`stage`]. Never null: `new` refuses to
    /// build a `Streamer` around a failed allocation.
    arena: *mut u8,
    /// `arena`'s size in bytes, kept for the cacheable allocator's matching dealloc.
    arena_bytes: usize,
    /// `arena` is cacheable host RAM (`alloc_host_cacheable`) rather than HIP-pinned.
    cpu_bounce: bool,
    /// Per-SLOT VMM destination + aligned read length. `reap` copies
    /// `nbytes` from the arena slot into `dst`. Indexed by staging slot — which is the
    /// read's `user_data` — and NOT cleared per batch: a slot's lifetime is owned by its
    /// [`Ticket`](crate::fetch::asyncfetch::Ticket) now, not by the batch that happened to use it.
    dst: Vec<*mut u8>,
    nbytes: Vec<u32>,
    /// Per-SLOT uncompressed output bytes (`raw_len`) and on-disk block codec.
    raw_len: Vec<u32>,
    codec: Vec<BlockCodec>,
    /// Per-SLOT divergence-fold targets, parallel to `dst`. [`FetchFolds::OFF`] = folds off.
    fold: Vec<FetchFolds>,
    /// Per-SLOT decoded destination when caching compressed-in-RAM; null decodes into `dst`.
    decode_dst: Vec<*mut u8>,
    /// ARENA REFRESH: enqueue a full-width device read of the just-written arena window on the
    /// fetch stream BEFORE the copy. The only intervention measured to make GLM decode
    /// reproduce itself; a MITIGATION with an unexplained mechanism, not a root-cause fix.
    /// Evidence, the fifteen refuted alternatives, and the ceiling: `kernels/async.hip` (at tag `archive/hip-kernels`) and
    /// `docs/investigations/glm-nondeterminism-closeout.md`.
    arena_refresh: bool,
    /// `--copy-via-cpu`: the bounce→slot hop as a host memcpy on the reaper thread — see
    /// [`FetchKnobs::cpu_copy`].
    cpu_copy: bool,
    /// One-shot: has the first arm application been LOGGED yet. Positive evidence that the
    /// intervention ran, not that it was asked for — two rounds of the nondeterminism
    /// investigation were lost to arms that never applied, and an arm that did not apply reds
    /// exactly like one that does not work.
    logged_refresh: bool,
    /// Device word the refresh kernel stores to only on an impossible value — it exists to stop
    /// the loads being optimised away, is never read, and needs no synchronisation.
    refresh_sink: *mut u64,
    /// Copies actually issued, per path — `[sdma-memcpy, host-cpu]`.
    ///
    /// **A COUNT, not the flag.** Two rounds of the nondeterminism investigation were spent on an
    /// arm that could not be believed because nothing observed whether the intervention applied:
    /// the log recorded the intent and the runtime was free to do something else. An intervention
    /// that never applied and one that does not work produce the same red, so the candidate fix
    /// reports what it DID.
    issued: [u64; 2],
    /// Per-SLOT minimum completion length (sub-block offset + useful len). `reap` compares
    /// the completion `res` against it so a real mid-file short read is caught while
    /// EOF-padding truncation is tolerated.
    min_res: Vec<u64>,
    /// Accumulated ns blocked in `io_uring` completion waits (pure NVMe wait, no decode).
    uring_wait_ns: u64,
    /// Accumulated ns spent in CPU chunked-zstd decompression.
    decode_ns: u64,
    /// Blocks decompressed in CPU (`chunks > 0` completions).
    decoded_blocks: u64,
    /// On-disk bytes reaped, and uncompressed bytes produced.
    disk_bytes: u64,
    raw_bytes: u64,
}

/// Which of the two bracket positions a divergence fold serves — see the BRACKET THE
/// COPY comment in [`Streamer::reap`]. The position selects everything: the accumulator,
/// the mode, the log label, and the subject buffer, because the buffer IS what the
/// position means (pre-copy = the arena window the read landed in, post-copy = the pool
/// slot the copy targeted).
#[cfg(feature = "corruption-probe")]
#[derive(Clone, Copy)]
enum FoldSide {
    /// Pre-copy: `bh` hashes what the drive delivered into the pinned arena.
    Bounce,
    /// Post-copy: `sc` hashes what arrived in the pool slot.
    Slot,
}

// SAFETY: the ring + arena are exclusively owned by whoever holds the `Streamer`.
// io_uring rings are NOT thread-safe, so this only asserts the handle can MOVE across
// threads — `AsyncFetch` moves it once into its reaper thread, which is then the sole
// accessor. Never share a `&Streamer`/`&mut Streamer` across threads.
unsafe impl Send for Streamer {}

impl Streamer {
    /// `entries` = max in-flight reads; `span` = the largest aligned superset a
    /// single read may deliver (`slot_span` of the biggest projection tensor); `knobs`
    /// selects the mitigation and the candidate fix (see [`FetchKnobs`]).
    /// Always allocates the `entries * span` host staging arena — it is the only
    /// destination path (see this module's header).
    pub fn new(entries: u32, span: usize, knobs: FetchKnobs) -> Result<Self> {
        let FetchKnobs {
            arena_refresh,
            cpu_copy,
            cpu_bounce,
        } = knobs;
        // The bounce arena has exactly `entries` slots and `queue` indexes it by the
        // SQE's user_data. io_uring rounds the SQ up to a power of two, so `entries` MUST
        // be a power of two for the arena to match the SQ capacity — otherwise a push
        // could succeed for a user_data past the arena's last slot (OOB pinned write).
        // The sole caller passes `(top_k+4).next_power_of_two()`.
        debug_assert!(
            entries.is_power_of_two(),
            "Streamer entries ({entries}) must be a power of two (arena ↔ SQ capacity)"
        );
        // Own SQPOLL poller (sq_thread_idle 2000ms, re-armed on submit); fall back to a
        // plain ring if the kernel refuses SQPOLL (the QD1 perf arm, still correct).
        let ring = IoUring::builder()
            .setup_sqpoll(2000)
            .build(entries)
            .or_else(|_| IoUring::new(entries))
            .map_err(|e| {
                // Docker's default seccomp profile refuses io_uring_setup with EPERM, which
                // otherwise surfaces as a bare "Operation not permitted" mid-load (measured
                // 2026-12-11 on the release image; `seccomp=unconfined` cleared it).
                let hint = if e.kind() == io::ErrorKind::PermissionDenied {
                    " — io_uring is blocked here; in a container, run with \
                     `--security-opt seccomp=unconfined` (Docker's default profile denies it)"
                } else {
                    ""
                };
                anyhow::anyhow!("io_uring setup failed: {e}{hint}")
            })?;

        // `--copy-via-cpu` IS the copy path and it leaves no GPU-side reader of the arena, so
        // the refresh arm loses its subject. A silently-ignored knob is how an arm gets
        // attributed to the wrong cause.
        ensure!(
            !((cpu_copy || cpu_bounce) && arena_refresh),
            "--copy-via-cpu and the cacheable CPU bounce both leave no GPU-side reader of the \
             arena; --arena-refresh has no subject"
        );
        let (arena, arena_bytes) = alloc_arena(entries, span, cpu_bounce)?;

        if cpu_copy {
            tracing::info!(
                "COPY VIA CPU (--copy-via-cpu): the bounce->slot hop is a host memcpy on the \
                 reaper thread; no GPU agent reads IO-written memory anywhere on the path"
            );
        }

        Ok(Self {
            ring: ManuallyDrop::new(ring),
            entries,
            span,
            cpu_copy,
            cpu_bounce,
            arena_bytes,
            logged_refresh: false,
            arena,
            dst: vec![std::ptr::null_mut(); entries as usize],
            nbytes: vec![0; entries as usize],
            raw_len: vec![0; entries as usize],
            codec: vec![BlockCodec::Raw; entries as usize],
            fold: vec![FetchFolds::OFF; entries as usize],
            decode_dst: vec![std::ptr::null_mut(); entries as usize],
            arena_refresh,
            // The sink is a pinned word, not a device allocation: the kernel's store is never
            // taken, so the address only has to be writable and mapped. It reuses the arena's
            // first word, which avoids an allocation whose lifetime would have to be argued
            // against teardown order.
            refresh_sink: arena.cast::<u64>(),
            issued: [0; 2],
            min_res: vec![0; entries as usize],
            uring_wait_ns: 0,
            decode_ns: 0,
            decoded_blocks: 0,
            disk_bytes: 0,
            raw_bytes: 0,
        })
    }
}

fn alloc_arena(entries: u32, span: usize, cpu_bounce: bool) -> Result<(*mut u8, usize)> {
    let arena_bytes = entries as usize * span;
    let arena = if cpu_bounce {
        stage::alloc_host_cacheable(arena_bytes, ALIGN)
    } else {
        stage::alloc(arena_bytes)
    };
    let kind = if cpu_bounce {
        "cacheable host"
    } else {
        "pinned host"
    };
    tracing::info!(
        "bounce arena: {:.0} MiB {kind} ({entries} slots x {span} B)",
        arena_bytes as f64 / (1u64 << 20) as f64,
    );
    ensure!(
        !arena.is_null(),
        "bounce arena alloc failed (entries={entries}, {:.0} MiB)",
        arena_bytes as f64 / (1u64 << 20) as f64
    );
    Ok((arena, arena_bytes))
}

impl Streamer {
    /// Log an arm's first APPLICATION, once — positive evidence the intervention ran, as
    /// against the flag that asked for it. Two rounds of the nondeterminism investigation
    /// were lost to arms that never applied; every arm's acceptance line comes through here.
    fn log_applied_once(&mut self, text: String) {
        if !self.logged_refresh {
            self.logged_refresh = true;
            tracing::info!("{text}");
        }
    }

    /// Queue an O_DIRECT read of `len` disk bytes at file offset `begin` (from `fd`) into
    /// `dst`, staged through bounce arena slot `slot`. Compressed spans decode `raw_len`
    /// bytes (into `decode_dst` when non-null, else into `dst`); raw spans copy the aligned
    /// superset. `dst` must be `ALIGN`-aligned and own at least `max(slot_span(len),
    /// raw_len)` bytes when `decode_dst` is null, else `slot_span(len)` bytes. Returns the
    /// sub-block offset where the useful bytes land (0 for compressed spans).
    ///
    /// **`slot` is chosen by the caller, not by queue order.** It used to be a `queued++`
    /// counter reset per batch, which made a slot's lifetime the batch's lifetime; slot
    /// reuse is now gated on the slot's own timeline in `AsyncFetch::take_slot`.
    ///
    /// # Safety
    /// `dst` must be `ALIGN`-aligned and valid for `slot_span(len)` writable bytes until
    /// this read's [`reap`](Self::reap) completes; a non-null `decode_dst` must be
    /// `ALIGN`-aligned and own `raw_len` writable bytes for as long. `slot` must not be in
    /// use by a read whose bounce copy has not yet retired (the caller's ticket gate).
    pub unsafe fn queue(&mut self, fd: RawFd, span: ReadSpan, dst: ReadDst) -> Result<usize> {
        let ReadSpan {
            begin,
            len,
            raw_len,
            codec,
        } = span;
        let ReadDst {
            ptr: dst,
            slot,
            fold,
            decode_dst,
        } = dst;
        debug_assert_eq!(
            dst as usize % ALIGN,
            0,
            "O_DIRECT dst must be block-aligned"
        );
        let ab = begin & !(ALIGN - 1);
        let ae = (begin + len).next_multiple_of(ALIGN);
        let nbytes = ae - ab;
        ensure!(
            nbytes <= self.span,
            "read superset {nbytes} exceeds bounce span {} (raise Streamer span)",
            self.span
        );
        let sub = begin - ab; // useful bytes start `sub` into the aligned read
        if codec.is_compressed() {
            ensure!(
                sub == 0,
                "compressed read must start block-aligned (sub-offset {sub})"
            );
            if codec.is_rans() {
                ensure!(
                    !self.cpu_bounce,
                    "GPU rANS decode requires a HIP-pinned bounce arena (cpu_bounce must be false)"
                );
            }
        }
        let ud = slot;
        ensure!(
            ud < self.entries,
            "staging slot {ud} out of range (entries {})",
            self.entries
        );
        // The read lands in this slot's arena window and `reap` copies it on to `dst`.
        //
        // SAFETY: `ud < entries` (checked above), and the arena is `entries*span` with
        // every read's `nbytes <= span` (checked above), so this slot's window is owned
        // and in bounds.
        let into = unsafe { self.arena.add(ud as usize * self.span) };
        let read = opcode::Read::new(types::Fd(fd), into, nbytes as u32)
            .offset(ab as u64)
            .build()
            .user_data(u64::from(ud));
        // SAFETY: `into` is valid for `nbytes` writable bytes until this read's reap
        // (caller's `dst` contract, or our arena slot); the SQE references it by raw
        // pointer, so it must outlive the completion — it does.
        let pushed = unsafe { self.ring.submission().push(&read) };
        // io_uring owns the real SQ occupancy, so the capacity it ran out of is the only
        // number worth reporting — a parallel `queued` counter existed solely for this
        // message and could never have said anything the ring had not already decided.
        ensure!(
            pushed.is_ok(),
            "io_uring SQ full: the ring holds {} entries (raise it)",
            self.entries
        );
        self.dst[ud as usize] = dst;
        self.nbytes[ud as usize] = nbytes as u32;
        self.raw_len[ud as usize] = raw_len as u32;
        self.codec[ud as usize] = codec;
        self.fold[ud as usize] = fold;
        self.decode_dst[ud as usize] = decode_dst;
        // The completion must deliver at least the useful window `[begin,begin+len)`
        // from the aligned start; a shorter read is mid-file truncation (checked in
        // `reap` against `min_res`). Trailing EOF padding beyond this is fine.
        self.min_res[ud as usize] = min_completion(begin, len);
        Ok(sub)
    }

    /// Submit the queued reads to the kernel WITHOUT waiting, so they start running
    /// on the NVMe/DMA side immediately. The following per-read [`reap`](Self::reap)
    /// calls collect the same completions; the bookkeeping is deliberately left intact
    /// for them.
    ///
    /// Submitting here (rather than at reap time) starts the reads promptly and
    /// CONCURRENTLY — the whole batch reaches the device before any host work that
    /// follows, instead of dispatching serially at join time. The own-poller is what
    /// makes that concurrency real (see [`Streamer::new`]).
    pub fn submit(&self) -> Result<()> {
        // With SQPOLL this wakes the poller if idle; otherwise it does the io_uring_enter
        // submit. Either way the already-pushed SQEs are handed to the kernel and the
        // CQEs are collected by the matching `reap` calls. (The sole caller only submits
        // non-empty batches; an empty SQ would be a harmless no-op regardless.)
        // EINTR is retried for the same reason `reap` retries it: a stray signal on the
        // reaper thread must not poison a fetch whose SQEs are already pushed. `submit`
        // does not wait, so this is far less likely than in `reap` — but the two calls
        // were inconsistent, and `reap`'s own comment already grants that a signal can
        // land here. `io_uring_enter` is not in the SA_RESTART-able class, so nothing
        // retries it for us. (This also has to hold before any SIGPROF-based profiler
        // could ever be attached — see docs/measurement/traces.md, "Pyroscope".)
        loop {
            match self.ring.submit() {
                Ok(_) => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(anyhow::anyhow!("io_uring submit failed: {e}")),
            }
        }
    }

    /// Block for the NEXT completion and validate it: a nonnegative `res` that reaches
    /// the slot's minimum useful length (`min_res`). Returns the completed read's
    /// `user_data`, which is its staging slot.
    fn next_completed_slot(&mut self) -> Result<usize> {
        // Block for the next completion. A ready CQE is taken immediately; otherwise
        // submit_and_wait(1) parks until at least one more lands (submits nothing new —
        // the batch was already submitted).
        let t = Instant::now();
        let (res, ud) = loop {
            if let Some(rd) = self.next_cqe() {
                break rd;
            }
            // Park until at least one more completion lands. A caught signal (EINTR) is
            // benign — the batch is still queued in the kernel — so retry rather than
            // poison the whole fetch on e.g. a SIGWINCH delivered to the reaper thread.
            match self.ring.submit_and_wait(1) {
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(anyhow::anyhow!("io_uring wait failed: {e}")),
            }
        };
        self.uring_wait_ns += t.elapsed().as_nanos() as u64;
        ensure!(
            res >= 0,
            "io_uring read failed: {}",
            io::Error::from_raw_os_error(-res)
        );
        let ud = ud as usize;
        ensure!(
            res as u64 >= self.min_res[ud],
            "short read on expert slot {ud}: {res} < {} useful bytes",
            self.min_res[ud]
        );
        Ok(ud)
    }

    /// Per-read async reap: block for the NEXT read to complete, kick its bounce→slot
    /// copy on `stream` (or, under `--copy-via-cpu`, perform it on the spot as a host
    /// memcpy), and return the completed read's `user_data` (the index into the batch).
    /// The caller reaps exactly once per read it queued. Reads run concurrently on the
    /// NVMe; completions arrive in device order, each resolving its own expert.
    ///
    /// # Safety
    /// `stream` is a live HipStream handle; the copied read's `dst` slot must stay
    /// valid until that stream's completion signal fires.
    pub unsafe fn reap(&mut self, stream: *mut c_void) -> Result<usize> {
        let ud = self.next_completed_slot()?;
        let codec = self.codec[ud];
        self.disk_bytes += u64::from(self.nbytes[ud]);
        self.raw_bytes += u64::from(self.raw_len[ud]);
        // SAFETY: `ud < entries`, and every read's `nbytes <= span`, so this slot's arena window
        // is owned and in bounds.
        let src = unsafe { self.arena.add(ud * self.span) };
        let zstd_cpu = matches!(codec, BlockCodec::Zstd(_));
        if self.arena_refresh && !zstd_cpu {
            unsafe {
                stage::touch_region(src, self.nbytes[ud] as usize, stream, self.refresh_sink)
            }
            .map_err(|e| anyhow::anyhow!("arena refresh launch failed: {e}"))?;
        }
        #[cfg(feature = "corruption-probe")]
        if self.fold[ud].bh_armed() && !self.cpu_bounce {
            // SAFETY: this slot's arena window holds `nbytes[ud]` bytes just written by io_uring.
            unsafe { self.launch_fold(ud, FoldSide::Bounce, stream) };
        }
        unsafe { self.transfer_slot(ud, (src, codec), stream) }?;
        #[cfg(feature = "corruption-probe")]
        if self.fold[ud].sc_armed() {
            // THE POST-COPY POSITION — the one measured to suppress the divergence.
            // SAFETY: the pool slot holds `raw_len[ud]` bytes, live until this read's signal;
            // `stream` is live and the copy/decode is already done, so any arm reads it after.
            unsafe { self.launch_fold(ud, FoldSide::Slot, stream) };
        }
        Ok(ud)
    }

    /// Move or decode slot `ud`'s bounce window into `dst[ud]` according to `codec`, and
    /// into `decode_dst[ud]` when that target is set.
    ///
    /// # Safety
    /// `src` is slot `ud`'s arena window holding `nbytes[ud]` bytes (`min_res[ud]` useful);
    /// `dst[ud]` owns the write extent its path needs; a non-null `decode_dst[ud]` owns
    /// `raw_len[ud]` writable bytes; `stream` is live.
    unsafe fn transfer_slot(
        &mut self,
        ud: usize,
        (src, codec): (*mut u8, BlockCodec),
        stream: *mut c_void,
    ) -> Result<()> {
        let (nbytes, raw_len) = (self.nbytes[ud] as usize, self.raw_len[ud] as usize);
        match codec {
            BlockCodec::Zstd(chunks) => {
                let record = unsafe { std::slice::from_raw_parts(src, self.min_res[ud] as usize) };
                let dst = unsafe { std::slice::from_raw_parts_mut(self.dst[ud], raw_len) };
                let t = Instant::now();
                rivoli_artifact::zstd::decompress_chunks_into(record, chunks, dst)?;
                self.decode_ns += t.elapsed().as_nanos() as u64;
                self.decoded_blocks += 1;
                self.log_applied_once(format!(
                    "CPU ZSTD DECODE applied: {nbytes} B -> {raw_len} B (slot {ud}, {chunks} chunks)"
                ));
            }
            BlockCodec::Rans => {
                let n_tiles = raw_len.div_ceil(rivoli_artifact::rans::RANS_TILE_BYTES);
                let decode_dst = self.decode_dst[ud];
                if decode_dst.is_null() {
                    unsafe {
                        rivoli_backend::launch_rans_decode(
                            src,
                            self.dst[ud],
                            raw_len,
                            n_tiles,
                            stream,
                        )
                    }?;
                } else {
                    // Persist compressed bytes into the pool slot via SDMA, then GPU-decode
                    // from the pinned bounce `src` into `decode_dst` on the same stream.
                    unsafe { stage::copy_to_slot(self.dst[ud], src, nbytes, stream) }.map_err(
                        |e| anyhow::anyhow!("compressed staging copy failed on slot {ud} ({e})"),
                    )?;
                    unsafe {
                        rivoli_backend::launch_rans_decode(
                            src, decode_dst, raw_len, n_tiles, stream,
                        )
                    }?;
                }
                self.decoded_blocks += 1;
                self.log_applied_once(format!(
                    "GPU RANS DECODE applied: {nbytes} B -> {raw_len} B (slot {ud}, {n_tiles} tiles)"
                ));
            }
            BlockCodec::Raw if self.cpu_copy || self.cpu_bounce => {
                unsafe { std::ptr::copy_nonoverlapping(src, self.dst[ud], nbytes) };
                self.issued[1] += 1;
                self.log_applied_once(format!(
                    "COPY VIA CPU applied: host memcpy of {nbytes} B, arena slot {ud} -> pool slot"
                ));
            }
            BlockCodec::RansMxfp8 => {
                // Fused MXFP8 rANS: copy the compressed `FMX8` record straight into the pool
                // slot with zero intermediate decompression; the fused MoE kernel decodes on
                // the fly directly from the slot.
                unsafe { stage::copy_to_slot(self.dst[ud], src, nbytes, stream) }.map_err(|e| {
                    anyhow::anyhow!("fused-rans staging copy failed on slot {ud} ({e})")
                })?;
                self.issued[0] += 1;
            }
            BlockCodec::Raw => {
                unsafe { stage::copy_to_slot(self.dst[ud], src, nbytes, stream) }.map_err(|e| {
                    anyhow::anyhow!("bounce staging copy failed on slot {ud} ({e})")
                })?;
                self.issued[0] += 1;
            }
        }
        Ok(())
    }

    /// One divergence fold at either bracket position: pick the buffer extent the armed
    /// mode calls for and enqueue ONE `hash_rows` on the fetch stream. `i_base = ud * n` is
    /// non-zero so payload swaps between slots move the fold. LOGGED, NOT `?`: a failure
    /// must not abandon the batch mid-reap and turn the instrument into the bug.
    ///
    /// # Safety
    /// `Bounce`: the arena window holds `nbytes[ud]` readable bytes; `Slot`: the pool slot
    /// holds `raw_len[ud]` readable bytes live until this read's signal.
    #[cfg(feature = "corruption-probe")]
    unsafe fn launch_fold(&self, ud: usize, side: FoldSide, stream: *mut c_void) {
        let f = &self.fold[ud];
        // SAFETY: `ud < entries` and every read's superset fits `span` (checked in `queue`).
        let (mode, acc, label, base) = match side {
            FoldSide::Bounce => {
                let src = unsafe { self.arena.add(ud * self.span) };
                (f.bh_mode, f.bh, "bh", src as *const f32)
            }
            FoldSide::Slot => {
                let slot = if self.decode_dst[ud].is_null() {
                    self.dst[ud]
                } else {
                    self.decode_dst[ud]
                };
                (f.sc_mode, f.sc, "sc", slot as *const f32)
            }
        };
        let n = match side {
            FoldSide::Bounce => self.nbytes[ud] as usize / 4,
            FoldSide::Slot => self.raw_len[ud] as usize / 4,
        };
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

    /// Take one ready completion (if any), advancing the CQ head. Returns
    /// `(res, user_data)`; the guard's `sync` refreshes visible completions and its
    /// drop writes the consumed head back to the kernel.
    fn next_cqe(&mut self) -> Option<(i32, u64)> {
        let mut cq = self.ring.completion();
        cq.sync();
        cq.next().map(|c| (c.result(), c.user_data()))
    }

    /// Copies issued per path, `[hipMemcpyAsync, host memcpy]` — the OBSERVATION a
    /// candidate-fix arm is read off, as against the flag it was asked for.
    pub fn copies_issued(&self) -> [u64; 2] {
        self.issued
    }

    /// Staging-slot count — the ring's capacity, and the number of per-slot timelines the
    /// fetcher needs.
    pub fn entries(&self) -> u32 {
        self.entries
    }

    pub fn uring_wait_ns(&self) -> u64 {
        self.uring_wait_ns
    }

    pub fn decode_ns(&self) -> u64 {
        self.decode_ns
    }

    pub fn decoded_blocks(&self) -> u64 {
        self.decoded_blocks
    }

    pub fn disk_bytes(&self) -> u64 {
        self.disk_bytes
    }

    pub fn raw_bytes(&self) -> u64 {
        self.raw_bytes
    }
}

impl Drop for Streamer {
    fn drop(&mut self) {
        // Drop the ring BEFORE freeing the arena its SQEs point into. On every live path
        // a batch is fully reaped before the Streamer drops (normal: per-batch reap;
        // abandoned-poison: those reads complete into CQEs long before the reaper thread
        // exits and drops this), so no read is actually in flight at this point. The
        // ordering is belt-and-suspenders — it does NOT rely on io_uring teardown being a
        // synchronous drain (the kernel defers cancel-and-wait to a workqueue after
        // close()), only on not freeing first, which is strictly no worse than the
        // reverse. Rust runs this Drop body before dropping fields, so without ManuallyDrop
        // the arena would free first.
        // SAFETY: `ring` is never touched again; `ManuallyDrop::drop` runs exactly once
        // (single owner, no Clone).
        unsafe { ManuallyDrop::drop(&mut self.ring) };
        // SAFETY: `arena` came from `stage::alloc` (or `alloc_host_cacheable` with
        // `arena_bytes`/`ALIGN`), and `new` refuses to build a `Streamer` around a null
        // one, so this is a live allocation; single owner, no Clone, so it is freed
        // exactly once. (`refresh_sink` borrows the arena's first word, so it is freed
        // with it.)
        if self.cpu_bounce {
            unsafe { stage::free_host_cacheable(self.arena, self.arena_bytes, ALIGN) };
        } else {
            unsafe { stage::free(self.arena) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_span_covers_worst_case_straddle() {
        // Any begin offset's superset fits in slot_span(len).
        for len in [1usize, 4095, 4096, 4097, 19_000_000] {
            for begin in [0usize, 1, 4095, 4096, 100_003] {
                let ab = begin & !(ALIGN - 1);
                let ae = (begin + len).next_multiple_of(ALIGN);
                assert!(ae - ab <= slot_span(len), "len={len} begin={begin}");
                assert_eq!(slot_span(len) % ALIGN, 0);
            }
        }
    }

    // The short-read guard's threshold arithmetic (the Rust-side logic; the reap only
    // compares `cqe.res` against it). Forcing a genuine mid-file short io_uring
    // completion is not unit-testable in this harness — O_DIRECT `open()` returns
    // EINVAL on tmpfs/overlayfs (the container test stage), and against a valid
    // snapshot a short read only ever occurs as trailing EOF padding, which the
    // guard deliberately tolerates. So test the threshold, not the completion.
    #[test]
    fn min_completion_covers_useful_window() {
        // Aligned begin: threshold is exactly the useful length.
        assert_eq!(min_completion(0, 100), 100);
        assert_eq!(min_completion(ALIGN, 4096), 4096);
        // Straddling begin: threshold includes the leading sub-block offset, so the
        // completion must reach past the pad into the useful bytes.
        assert_eq!(min_completion(1, 100), 101);
        assert_eq!(min_completion(4097, 4096), 1 + 4096);
        assert_eq!(min_completion(100_003, 10), (100_003 - 98_304 + 10) as u64);
        // The threshold never exceeds the aligned superset actually read.
        for len in [1usize, 4095, 4096, 4097, 1_000_000] {
            for begin in [0usize, 1, 4095, 4096, 100_003] {
                let ab = begin & !(ALIGN - 1);
                let superset = ((begin + len).next_multiple_of(ALIGN) - ab) as u64;
                assert!(
                    min_completion(begin, len) <= superset,
                    "len={len} begin={begin}"
                );
            }
        }
    }
}
