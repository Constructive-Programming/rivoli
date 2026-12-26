#![cfg(feature = "rocm")]
//! Per-expert async loads: the io_uring→future adapter under the expert stream.
//!
//! Backend-independent: the fetch stream and the [`Timeline`] both come from
//! the backend waist, and it is a REAL dedicated stream on both — a `hipStream_t` under
//! `rocm`, its own `VkQueue` with its own command-buffer ring and timeline under `vulkan`.
//! It is a real separate engine on both, and that is worth what the Vulkan port paid for it:
//! increment 1 ran every stream on one queue and hid nothing at all (docs/investigations/vulkan-port.md,
//! "Increment 2: measured").
//!
//! The "96% of fetch hidden on ROCm, 97% on Vulkan" that used to be claimed here came from a
//! metric that could not measure hiding — see `Profile::summary`, which now puts it at ~22%.
//! Separate queues are still what makes ANY overlap possible; they were never worth 96%.
//!
//! `Stream::fetch()` rather than `Stream::new()` at the construction below, and that is not
//! cosmetic: the Vulkan side maps the handle onto one of three queues and cannot infer which
//! from context, so the ROLE is named where it is known.
//!
//! A reaper thread owns the demand ring and a dedicated fetch [`Stream`]. Per
//! MoE layer the pipeline hands it a batch of cold reads; it queues+submits them
//! (so they run concurrently on the NVMe), then reaps completions one at a time.
//! Because [`Streamer::reap`] already kicks each read's bounce→slot copy on the
//! fetch stream, the reaper just signals that read's [`Ticket`] on the same stream —
//! so the ticket is satisfied when the COPY lands, not merely the NVMe read. A cache
//! hit never enters here; it carries [`Ticket::RESIDENT`].
//!
//! This is the whole concurrency surface, and it is now entirely device-side: the
//! decode loop stays single-threaded, the reaper blocks off-thread, and the two meet
//! only through the per-slot timelines. The one host round trip left — a `Signal` armed
//! per read with `hipLaunchHostFunc` — was deleted once nothing polled it.
//!
//! ## What bounds it
//!
//! The demand fetch runs at ~10 GB/s and the drive delivers 7.7 GB/s at QD1 rising to
//! ~13 GB/s at QD4 under the engine's own load (docs/measurement/probes/fetch_batch.hip), so a layer's
//! batch is close to what its queue depth can buy. What is NOT close is the duty cycle: the
//! ring only has work between a layer's routing and its MoE launch, so the drive idles
//! ~35% of every token. Nothing here can fix that — a read cannot be issued before the
//! router names it. See docs/reference/architecture.md §4.

use crate::fetch::stream::Streamer;
use anyhow::{Result, anyhow, ensure};
use rivoli_artifact::format::DiskSpan;
use rivoli_backend::{Stream, Timeline};
use std::os::fd::RawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

/// One cold read: file range → pool slot. `dst` is the DMA TARGET for that slot, valid
/// across threads and never CPU-dereferenced here — under HIP the pool's unified pointer,
/// under Vulkan its host mapping (`RoutedPool::host_ptr`, not `ptr`).
pub struct ReadSpec {
    pub fd: RawFd,
    pub span: DiskSpan,
    pub dst: *mut u8,
    /// Which expert of the batch this read belongs to. An expert streamed from an upstream
    /// snapshot is several regions, so several reads; none of its tickets is published until
    /// every one of its reads has its copy enqueued — see [`GroupGate`].
    pub group: usize,
    /// Compressed-in-RAM pools: null decodes straight into `dst`; non-null caches the
    /// compressed record in `dst` and decodes the raw bytes into this scratch slot.
    pub decode_dst: *mut u8,
    /// `--divergence-log` only; see [`FetchFolds`]. `FetchFolds::OFF` in every build without the
    /// feature and every run without the flag.
    pub fold: FetchFolds,
    /// `--scales-in-ram` (D6 arm B): the expert's scale head, decoded from host RAM into its slot.
    /// On the first read of a miss only, `None` everywhere else.
    pub ram: Option<RamDecode>,
}

/// D6 arm B: one expert's scale head, a `RAN4` record of `len` bytes at `record` in a
/// device-visible host buffer, decoded into `raw_len` bytes at `dst` in its pool slot.
///
/// Enqueued on the fetch stream when the expert's weight read is QUEUED, before the read is
/// submitted, so the GPU decodes while the NVMe reads; the expert's tickets publish after its
/// last copy on that same in-order stream, so they cover the decode too and the consumer side
/// is unchanged.
#[derive(Clone, Copy, Debug)]
pub struct RamDecode {
    pub record: *const u8,
    pub len: usize,
    pub dst: *mut u8,
    pub raw_len: usize,
}

/// What runs at ONE of the two fetch-path fold positions — before the copy (`bh`) or after it
/// (`sc`). One enum for both, because the ladder is the same question asked at two points and a
/// second copy of it would drift.
///
/// **A ladder, and each rung removes exactly one ingredient.** [`FoldProbe::Full`] both takes time,
/// moves bandwidth, launches a kernel and reads the slot, so on its own it cannot say which of
/// those repaired the hazard. The other three hold all but one constant:
///
/// | arm | launch | duration & bandwidth | touches the slot | suppression means |
/// |---|---|---|---|---|
/// | [`FoldProbe::Nop`] | yes | ~0 | no | the LAUNCH BOUNDARY itself — its cache maintenance, not its work |
/// | [`FoldProbe::Decoy`] | yes | same as `Full` | **no** | time/bandwidth, not this slot |
/// | [`FoldProbe::Line`] | yes | ~1/32 of `Full` | yes, every cache line | touching the bytes, and this is also a ~0.8% candidate FIX |
/// | [`FoldProbe::Full`] | yes | full | yes | the known suppressor; the baseline the others are read against |
///
/// **`Decoy` replaced an equal-duration spin kernel that read nothing** (deleted 2026-08-17).
/// Review killed it on this tree's own evidence: `hash_rows` is *bandwidth-bound* by its own
/// comment, so a variant that removes 100% of the bandwidth and keeps only the ALU is not
/// equal-duration by construction — it is guaranteed to be far SHORTER, and an arm that then
/// failed to suppress would have been read as "the hazard is not time" when it delivered perhaps a
/// tenth of the delay. Folding a decoy buffer of the same size holds duration and bandwidth
/// constant while still never touching the slot, which is the comparison that was wanted.
///
/// `Nop` is a one-element fold of that same decoy, so it needs no second kernel: same launch, same
/// cache maintenance at the stream boundary, negligible work. It should run FIRST — if a bare
/// launch suppresses, every other arm is confounded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FoldProbe {
    #[default]
    Off,
    Full,
    Nop,
    Decoy,
    Line,
}

/// Elements per cache line: **128 B on gfx1151**, so 32 f32.
///
/// Measured in this tree, not assumed — `kernels/linalg.hip` prices a 32 B/wave access as "a
/// quarter line at a time against a 128 B cache line" (117 of 256 GB/s) and `kernels/mla.hip`
/// (tag `archive/hip-kernels`) records a 128 B wave load as "exactly one cache line". An earlier
/// version of this constant said 64 B / 16 f32 with no citation, which would have made the sweep
/// touch every OTHER line and the arm test a quantity nobody named.
pub const LINE_F32: usize = 32;

/// The two device u64 a cold read XOR-folds into: the bounce arena before the copy, the pool slot
/// after it. `--divergence-log` only.
///
/// **A PAIR OF NAMED POINTERS, not a base plus `.add(1)`.** The first version handed the fetch path
/// one pointer and reached the second slot by offset, which is correct only because of the order
/// two enum variants happen to be declared in — so it needed a test to catch a future reordering,
/// and three SAFETY paragraphs restating the offset. Naming both makes the reorder unrepresentable
/// instead of test-detected, which is this workspace's rule (review, 2026-08-17).
///
/// Raw pointers because [`crate::fetch::stream::Streamer::reap`] runs on the reaper thread while
/// the probe lives on the decode thread. They are device memory and are never dereferenced on the
/// CPU, exactly like `ReadSpec::dst`.
#[derive(Clone, Copy)]
pub struct FetchFolds {
    pub bh: *mut u64,
    /// WHAT runs at the PRE-copy position. `bh` is the measured suppressor, so this ladder is how
    /// the fix is chosen: `Full` reads the whole arena slot, `Nop` is the same launch with ~no work,
    /// `Line` reads one cache line. If `Nop` suppresses, the repair is the LAUNCH's acquire and no
    /// read is needed — which makes a coherent allocation or an explicit cache op the fix, and a
    /// read merely an accident that works.
    pub bh_mode: FoldProbe,
    pub sc: *mut u64,
    /// Element stride for the `-line` arms, carried per read so `reap` needs no probe handle.
    pub line_stride: usize,
    /// A slot-sized scratch buffer the no-touch arms fold instead of the pool slot. Null unless an
    /// arm needs it; never the destination of any copy, so folding it cannot perturb the payload.
    pub decoy: *const f32,
    /// WHAT runs at the post-copy position — a full fold, an equal-duration spin that reads
    /// nothing, or a one-cacheline read. See `rivoli_engine::probe::FoldProbe`.
    pub sc_mode: FoldProbe,
}

impl FetchFolds {
    /// Folds disabled — the shipping configuration and every non-probe build.
    ///
    /// **This type is NOT feature-gated, and the cost is stated rather than claimed away.** A build
    /// without `corruption-probe` still carries three null pointers and a discriminant per
    /// [`ReadSpec`] (~130 per token), one `Vec<FetchFolds>` of `entries` per `Streamer`, and one
    /// 32-byte store per queued read — call it ~4 KB of stores per token against a 388 ms budget,
    /// and NO new branch on any hot path (the fold sites are `#[cfg]`-gated out entirely). An
    /// earlier commit message claimed "no new field cost", which was simply false; gating five
    /// fields to recover this would add ten `#[cfg]` attributes and cfg'd initialisers in three
    /// arms, which is the worse trade. (The numbers were 16 B / four fields before `Decoy` and
    /// `Nop` arrived — kept current because a stale cost claim is how the false one started.)
    pub const OFF: Self = Self {
        bh: std::ptr::null_mut(),
        bh_mode: FoldProbe::Off,
        sc: std::ptr::null_mut(),
        decoy: std::ptr::null(),
        // 1, not 0: `OFF` must never describe a fold that reads nothing while claiming to sample.
        line_stride: 1,
        sc_mode: FoldProbe::Off,
    };

    /// Is the pre-copy (bounce arena) fold armed?
    #[inline]
    pub fn bh_armed(&self) -> bool {
        if self.bh.is_null() || self.bh_mode == FoldProbe::Off {
            return false;
        }
        !matches!(self.bh_mode, FoldProbe::Nop | FoldProbe::Decoy) || !self.decoy.is_null()
    }

    /// Is anything armed at the post-copy position?
    ///
    /// Two independent checks rather than one `armed()`, because the whole point of Phase 1 is to
    /// run the positions SEPARATELY: a single flag would have made `bh`-only silently enable the
    /// post-copy read, which is the position under suspicion.
    #[inline]
    pub fn sc_armed(&self) -> bool {
        if self.sc.is_null() || self.sc_mode == FoldProbe::Off {
            return false;
        }
        // The no-touch arms are inert without their decoy, and silently degrading to "no launch"
        // would make the cell green for a reason the log does not record.
        !matches!(self.sc_mode, FoldProbe::Nop | FoldProbe::Decoy) || !self.decoy.is_null()
    }
}
// SAFETY: `dst` and `fold`'s two pointers are only handed to io_uring / hipMemcpyAsync / a fold
// launch on the reaper thread, never dereferenced on the CPU; `fd` is a plain descriptor.
unsafe impl Send for ReadSpec {}

/// A layer's demand batch: the reads plus the ticket each one redeems.
///
/// There was a `Vec<Signal>` here too, one per read, armed on the fetch stream as each copy
/// landed. Nothing awaited it — `gpu.rs` took the vec and dropped it — since the ticketed
/// dataflow moved the dependency onto the device. It cost a `hipLaunchHostFunc` per read
/// INSIDE the `io_wait` clock (7.2 us of enqueue each, 4% of the fetch stream's throughput;
/// docs/measurement/probes/fetch_stream_ops.hip), and worse, it made the teardown path look correct
/// while releasing nothing that anyone was waiting on.
struct ReapJob {
    reads: Vec<ReadSpec>,
    /// `tickets[i].value` is what the reaper signals on `tickets[i]`'s timeline once read
    /// `i`'s copy has been enqueued on the fetch stream. Assigned on the DECODE thread at
    /// submit, which is the whole point: a consumer can enqueue its wait before the reaper
    /// has even seen the completion.
    tickets: Vec<Ticket>,
}

/// A promise that some data will be present, redeemable as a DEVICE-SIDE wait.
///
/// This replaces the `hit: Vec<bool>` that used to tell `gpu.rs` whether to await. That
/// mask was a second, host-side encoding of "is this expert's data ready?", and when it
/// disagreed with the Signal it silently won — `gpu.rs` launches every `hit` expert with no
/// wait at all, so a mask that said "ready" made the kernel read unwritten memory. A ticket
/// cannot disagree with anything: it IS the dependency, and the only way to launch is to
/// enqueue its wait.
///
/// A resident expert carries [`Ticket::RESIDENT`] — value 0, which every timeline starts at,
/// so its wait is satisfied on arrival. Resident, missing and in-flight therefore take ONE
/// code path with no branch for anyone to get wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    /// Which staging slot's timeline carries this dependency.
    pub slot: u16,
    /// The value that timeline reaches once the data has landed.
    pub value: u64,
}

impl Ticket {
    /// Data that is already present. Timelines start at 0, so waiting on 0 is free.
    pub const RESIDENT: Ticket = Ticket { slot: 0, value: 0 };

    #[inline]
    pub fn is_resident(&self) -> bool {
        self.value == 0
    }
}

/// Owns the demand ring + fetch stream on a reaper thread; services one [`ReapJob`]
/// per MoE layer. Reads submitted via [`submit`](Self::submit) resolve their
/// per-read [`Ticket`] when loaded.
pub struct AsyncFetch {
    tx: Option<Sender<ReapJob>>,
    reaper: Option<JoinHandle<()>>,
    /// Accumulated reaper wall (queue→submit→reap all misses), off the main thread —
    /// the true fetch cost the overlap hides. The profile reads it against the MoE
    /// wall to report how much fetch was buried behind compute.
    fetch_ns: Arc<AtomicU64>,
    /// Accumulated time the reaper spent BLOCKED IN `io_uring` completions — the
    /// `reap` loop only, excluding the queue/submit syscalls around it. Measured at
    /// the ring rather than inferred: the profile's old `io-wait` was
    /// `moe_wall - compute_gpu`, a host clock minus a GPU clock, which understated it.
    ///
    /// This runs on the reaper thread, so it OVERLAPS the decode thread's wall and is
    /// not a share of it. That is the point — see `ProfileSummary`'s class line.
    io_wait_ns: Arc<AtomicU64>,
    /// Accumulated CPU chunked-zstd decode time on the reaper thread.
    decode_ns: Arc<AtomicU64>,
    /// `[disk, ram]`: bytes the reaper has read from disk (each read's aligned window) and bytes
    /// of scale records it has decoded from RAM — what a miss COST, so two arms whose bytes per
    /// miss are equal cannot pass for different ones.
    bytes: Arc<[AtomicU64; 2]>,
    /// Set once by the reaper on any fetch error: the ring is left dirty by a
    /// mid-batch bail, so it's abandoned rather than reused (reusing it would index
    /// stale `user_data` → C-side OOB / signal-index panic). `submit` then fails
    /// fast so the decode returns a clean `Err` instead of streaming garbage.
    poisoned: Arc<AtomicBool>,
    /// One timeline per staging slot, shared with the reaper. Per-SLOT rather than one for
    /// the whole stream because a ticket has to be known at submit time: read `i` of a batch
    /// deterministically lands in slot `i`, so its (slot, value) is computable on the decode
    /// thread before the read has been queued, let alone completed.
    slot_tl: Arc<Vec<Timeline>>,
    /// Next value to hand out per slot — and, since it is bumped at hand-out, also the LAST
    /// value issued for that slot. So `slot_tl[s].completed() >= slot_next[s]` is exactly
    /// "slot `s`'s bytes have been copied out", which is the reuse gate. Decode-thread only.
    slot_next: Vec<u64>,
    /// Round-robin hand-out cursor, so slots age evenly instead of always retrying the one
    /// whose copy was enqueued most recently.
    cursor: usize,
    /// Times [`take_slot`](Self::take_slot) found every slot still in flight and had to
    /// park. Should stay 0: a layer uses ~2 of 16 slots and a copy retires in ~1.2 ms
    /// against a ~3.5 ms layer. Non-zero means the ring is undersized for the lookahead.
    slot_stalls: u64,
}

impl AsyncFetch {
    /// Take ownership of the demand `streamer` and spawn the reaper with its own
    /// fetch stream.
    pub fn new(streamer: Streamer) -> Result<Self> {
        let fetch = Stream::fetch()?;
        let nslots = streamer.entries() as usize;
        let mut tls = Vec::with_capacity(nslots);
        for _ in 0..nslots {
            tls.push(Timeline::new()?);
        }
        let slot_tl = Arc::new(tls);
        let (tx, rx) = channel::<ReapJob>();
        let fetch_ns = Arc::new(AtomicU64::new(0));
        let io_wait_ns = Arc::new(AtomicU64::new(0));
        let decode_ns = Arc::new(AtomicU64::new(0));
        let bytes = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let poisoned = Arc::new(AtomicBool::new(false));
        let reaper_state = Reaper {
            streamer,
            fetch,
            fetch_ns: fetch_ns.clone(),
            io_wait_ns: io_wait_ns.clone(),
            decode_ns: decode_ns.clone(),
            bytes: bytes.clone(),
            poisoned: poisoned.clone(),
            slot_tl: slot_tl.clone(),
        };
        let reaper = std::thread::Builder::new()
            .name("rivoli-reaper".into())
            .spawn(move || reaper_state.run(rx))?;
        Ok(Self {
            tx: Some(tx),
            reaper: Some(reaper),
            fetch_ns,
            io_wait_ns,
            decode_ns,
            bytes,
            poisoned,
            slot_tl,
            slot_next: vec![0; nslots],
            cursor: 0,
            slot_stalls: 0,
        })
    }

    /// Times a slot hand-out had to park because every staging slot still had a copy in
    /// flight. See [`slot_stalls`](Self::slot_stalls).
    pub fn slot_stalls(&self) -> u64 {
        self.slot_stalls
    }

    /// The staging slots, which bound the reads in flight.
    pub fn ring(&self) -> usize {
        self.slot_next.len()
    }

    /// Has `t`'s data landed? A host poll that waits for nothing.
    pub fn landed(&self, t: Ticket) -> bool {
        self.slot_tl[usize::from(t.slot)].completed() >= t.value
    }

    /// Block the host until every one of `tickets` has landed.
    pub fn settle(&self, tickets: &[Ticket]) -> Result<()> {
        while !tickets.iter().all(|&t| self.landed(t)) {
            ensure!(
                !self.poisoned.load(Ordering::Acquire),
                "AsyncFetch poisoned while waiting for its reads"
            );
            std::thread::yield_now();
        }
        Ok(())
    }

    /// Take a staging slot whose previous read's bounce copy has retired.
    ///
    /// This is the reuse gate the old per-batch `queued = 0` reset skipped: an integer
    /// reset with no relationship to whether the bounce copy OUT of a slot had retired.
    /// That was safe only because every demand read happens to be awaited inside its
    /// issuing layer — an emergent property of the consumer, written nowhere and enforced
    /// nowhere, and the reason the first speculative preloader corrupted.
    ///
    /// Bumping `slot_next` at hand-out makes the returned slot fail its own test until its
    /// copy lands, so a slot cannot be handed out twice — including twice within one batch.
    fn take_slot(&mut self) -> Result<usize> {
        loop {
            // Destructured so the closure can borrow the timelines while `cursor` moves.
            let Self {
                cursor,
                slot_tl,
                slot_next,
                ..
            } = self;
            if let Some(s) = scan_free(slot_next.len(), cursor, |s| {
                slot_tl[s].completed() >= slot_next[s]
            }) {
                return Ok(s);
            }
            // Nothing free. The reaper is the only thing that can advance a timeline, so if
            // it has died there is no wake-up coming — check before parking again.
            if self.poisoned.load(Ordering::Acquire) {
                return Err(anyhow!(
                    "AsyncFetch poisoned while waiting for a staging slot"
                ));
            }
            self.slot_stalls += 1;
            std::thread::yield_now();
        }
    }

    /// Accumulated reaper fetch wall in ns (across all layers so far).
    pub fn fetch_ns(&self) -> u64 {
        self.fetch_ns.load(Ordering::Relaxed)
    }

    /// Accumulated ns the reaper spent blocked in `io_uring` completions — the measured
    /// io-wait, taken at the ring. Off-thread, so it overlaps the decode wall.
    pub fn io_wait_ns(&self) -> u64 {
        self.io_wait_ns.load(Ordering::Relaxed)
    }

    /// CPU chunked-zstd decompression time accumulated on the reaper thread.
    pub fn decode_ns(&self) -> u64 {
        self.decode_ns.load(Ordering::Relaxed)
    }

    /// `[disk, ram]` bytes the misses so far have cost — see the field.
    pub fn bytes(&self) -> [u64; 2] {
        self.bytes.each_ref().map(|b| b.load(Ordering::Relaxed))
    }

    /// Submit a layer's cold reads; returns one [`Ticket`] per read, in the same order.
    /// Reads run concurrently on the NVMe; a ticket is satisfied once its read's bounce copy
    /// has landed on the fetch stream. Empty `reads` returns an empty vec (an all-hit layer).
    pub fn submit(&mut self, reads: Vec<ReadSpec>) -> Result<Vec<Ticket>> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(anyhow!("AsyncFetch poisoned by an earlier reaper error"));
        }
        if reads.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(
            reads.len() <= self.slot_next.len(),
            "batch of {} reads exceeds {} staging slots",
            reads.len(),
            self.slot_next.len()
        );
        // The staging slot is chosen HERE, on the decode thread, and travels with the read —
        // so the ticket is computable before the reaper has touched anything, which is what
        // lets a consumer enqueue its wait ahead of the producer (INV-4). It used to be the
        // read's position in the batch, which is what tied a slot's life to a batch's.
        let mut tickets: Vec<Ticket> = Vec::with_capacity(reads.len());
        for _ in &reads {
            let s = self.take_slot()?;
            self.slot_next[s] += 1;
            tickets.push(Ticket {
                slot: s as u16,
                value: self.slot_next[s],
            });
        }
        let job = ReapJob {
            reads,
            tickets: tickets.clone(),
        };
        self.tx
            .as_ref()
            .ok_or_else(|| anyhow!("AsyncFetch closed"))?
            .send(job)
            .map_err(|_| anyhow!("reaper thread gone"))?;
        Ok(tickets)
    }
}

impl AsyncFetch {
    /// Enqueue a DEVICE-SIDE wait for `t` on `stream_raw`. The only way to consume a
    /// ticket, so there is no path from "I have data" to "I launched" that skips the
    /// dependency — which is precisely the gap the `hit` mask left open.
    ///
    /// A resident ticket is value 0 and every timeline starts there, so the wait would be
    /// satisfied immediately; it is skipped rather than enqueued because ~7 of 9 experts per
    /// layer are resident and a no-op packet each is pure queue traffic. That is a LOCAL
    /// shortcut inside the one function that consumes tickets, not a contract a caller can
    /// get wrong.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn wait(&self, t: Ticket, stream_raw: *mut std::ffi::c_void) -> Result<()> {
        if t.is_resident() {
            return Ok(());
        }
        self.slot_tl[t.slot as usize].wait(stream_raw, t.value)
    }
}

/// One round-robin sweep for a slot `landed` accepts, advancing `cursor` past whatever it
/// returns. `None` = every slot still has a copy in flight. Split out from
/// [`AsyncFetch::take_slot`] only so the hand-out order is testable without a device.
fn scan_free(n: usize, cursor: &mut usize, landed: impl Fn(usize) -> bool) -> Option<usize> {
    for _ in 0..n {
        let s = *cursor;
        *cursor = (*cursor + 1) % n;
        if landed(s) {
            return Some(s);
        }
    }
    None
}

impl Drop for AsyncFetch {
    fn drop(&mut self) {
        // Close the channel → `reaper_loop`'s `for job in rx` ends → thread exits.
        self.tx.take();
        if let Some(h) = self.reaper.take() {
            let _ = h.join();
        }
    }
}

/// Everything the reaper thread holds for its whole life: the demand ring and fetch stream
/// it owns outright, plus the four handles it shares with the [`AsyncFetch`] on the decode
/// thread. One struct because they are one unit — every field is moved into the thread at
/// spawn and read by every job — and because the alternative is threading seven parameters
/// through the loop and five more through each job.
struct Reaper {
    streamer: Streamer,
    fetch: Stream,
    /// Shares [`AsyncFetch::fetch_ns`]; this thread is the only writer.
    fetch_ns: Arc<AtomicU64>,
    /// Shares [`AsyncFetch::io_wait_ns`]; this thread is the only writer.
    io_wait_ns: Arc<AtomicU64>,
    /// Shares [`AsyncFetch::decode_ns`]; this thread is the only writer.
    decode_ns: Arc<AtomicU64>,
    /// Shares [`AsyncFetch::bytes`]; this thread is the only writer.
    bytes: Arc<[AtomicU64; 2]>,
    /// Shares [`AsyncFetch::poisoned`]; this thread is the only writer.
    poisoned: Arc<AtomicBool>,
    /// Shares [`AsyncFetch::slot_tl`] — the timelines a ticket is redeemed against.
    slot_tl: Arc<Vec<Timeline>>,
}

impl Reaper {
    /// Reaper thread: one job per layer until the channel closes. Times each job's wall
    /// into `fetch_ns` — the fetch cost the main-thread compute overlaps.
    fn run(mut self, rx: Receiver<ReapJob>) {
        for job in rx {
            // Once poisoned, the ring is dirty (a prior job bailed mid-batch, leaving
            // undrained CQEs and stale per-slot windows). Touching it again would index a
            // stale user_data → C-side OOB or a panic that kills this thread and hangs
            // every later consumer. So don't: abandon the ring and release the tickets.
            if self.poisoned.load(Ordering::Acquire) {
                release(&job, &self.slot_tl);
                continue;
            }
            let t = std::time::Instant::now();
            let r = self.run_job(&job);
            self.fetch_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if let Err(e) = r {
                // Fatal fetch error: poison (abandon the dirty ring for all later jobs),
                // log, and release this job's tickets so no consumer hangs. `run_job` may
                // have signalled some of them already; `release` is monotone.
                tracing::error!("reaper: {e:#}");
                self.poisoned.store(true, Ordering::Release);
                release(&job, &self.slot_tl);
            }
        }
    }

    fn run_job(&mut self, job: &ReapJob) -> Result<()> {
        // Destructured so the ring can be borrowed mutably while the stream, the counter
        // and the timelines are read alongside it.
        let Self {
            streamer,
            fetch,
            io_wait_ns,
            decode_ns,
            bytes,
            slot_tl,
            ..
        } = self;
        for (r, t) in job.reads.iter().zip(&job.tickets) {
            // SAFETY: `dst` (and a non-null `decode_dst`) address device slots the pipeline
            // keeps live until this read's signal resolves, each owning the extent
            // `Streamer::queue` names for the span's codec: the routed geometry proves it once
            // per set at open (`RoutedGeom::check_reads_fit_their_slots` — the raw extents via
            // `rivoli_artifact::format::check_slot_fit`, a kept record's aligned superset
            // against the pool stride). `t.slot` came from `take_slot`, so its previous copy
            // has retired.
            unsafe {
                streamer.queue(
                    r.fd,
                    r.span,
                    crate::fetch::stream::ReadDst {
                        ptr: r.dst,
                        slot: u32::from(t.slot),
                        fold: r.fold,
                        decode_dst: r.decode_dst,
                    },
                )?
            };
            if let Some(h) = r.ram {
                // SAFETY: `h.record` lies in the pool geometry's RAM-head buffer, which the pool
                // drops only after this thread is joined (`RoutedPool::fetch` is declared first); `h.dst` is the head of the slot `r.dst` heads, owned the
                // same way until this read's ticket resolves; `fetch` is live.
                unsafe { streamer.decode_from_ram(h, fetch.raw()) }?;
            }
        }
        let mut gate = GroupGate::new(job.reads.iter().map(|r| r.group).collect());
        streamer.submit()?;
        // Everything above is CPU (building and submitting SQEs); the loop below blocks on
        // NVMe completions and CPU-decodes compressed blocks. `io_wait_ns` takes the
        // streamer's pure io_uring wait delta, so decode never pollutes it.
        let io0 = streamer.uring_wait_ns();
        let dec0 = streamer.decode_ns();
        let t_io = std::time::Instant::now();
        for _ in 0..job.reads.len() {
            // SAFETY: `fetch` is a live stream; `reap` kicks this read's copy on it and
            // returns the completed read's user_data — which is now the STAGING SLOT, so
            // the batch position it belongs to has to be looked up. A batch is ≤ top_k
            // reads, so the scan is cheaper than carrying a slot→position map.
            let slot = unsafe { streamer.reap(fetch.raw())? };
            let u = job
                .tickets
                .iter()
                .position(|t| usize::from(t.slot) == slot)
                .ok_or_else(|| {
                    anyhow!("completion for slot {slot}, which this batch never queued")
                })?;
            // Publish the tickets of this read's expert once its LAST read is reaped: enqueued
            // on the fetch stream AFTER every one of that expert's copies or CPU decodes, so —
            // the stream being in order — any one of those timelines reaching its value means
            // the whole expert has landed. That is why a consumer waits on one ticket per
            // expert. This is what a consumer's `wait` is gated on, and the only thing published
            // here — a `Signal::arm_on` used to follow, a `hipLaunchHostFunc` for a future
            // nobody polled.
            for &i in gate.complete(u) {
                let t = job.tickets[i];
                slot_tl[t.slot as usize].signal(fetch.raw(), t.value)?;
            }
        }
        let e_io = std::time::Instant::now();
        io_wait_ns.fetch_add(streamer.uring_wait_ns() - io0, Ordering::Relaxed);
        decode_ns.fetch_add(streamer.decode_ns() - dec0, Ordering::Relaxed);
        let [disk, ram] = &**bytes;
        disk.store(streamer.disk_bytes(), Ordering::Relaxed);
        ram.store(streamer.ram_bytes(), Ordering::Relaxed);
        // Emitted on the REAPER thread against the same shared anchor as the decode
        // thread's spans, so a trace viewer draws them on one timeline. This is the pair
        // whose overlap the whole streaming design is a bet on: io-wait bars should sit
        // underneath the decode thread's gpu-wait bars, not beside them.
        crate::telemetry::spans::record("io-wait/uring-reap", "reaper", t_io, e_io);
        Ok(())
    }
}

/// Which reads of a job may publish their tickets: a read's group (its expert) is released
/// whole, at the reap of its last read. Split out so the release rule is testable without a
/// device.
struct GroupGate {
    group: Vec<usize>,
    left: Vec<usize>,
    out: Vec<usize>,
}

impl GroupGate {
    fn new(group: Vec<usize>) -> Self {
        let mut left = vec![0; group.iter().max().map_or(0, |g| g + 1)];
        for &g in &group {
            left[g] += 1;
        }
        Self {
            group,
            left,
            out: Vec::new(),
        }
    }

    /// Read `i` has been reaped: the reads whose tickets may now be published — all of its
    /// group's if it was the group's last, none otherwise.
    fn complete(&mut self, i: usize) -> &[usize] {
        let g = self.group[i];
        self.left[g] -= 1;
        self.out.clear();
        if self.left[g] == 0 {
            self.out
                .extend((0..self.group.len()).filter(|&j| self.group[j] == g));
        }
        &self.out
    }
}

/// Teardown: force every ticket in `job` to its value from the HOST, so consumers already
/// gated on it stop waiting for a copy that will never be enqueued.
///
/// **This releases the ticket, not a `Signal`, and that is the whole point.** The poison
/// path used to resolve one `Signal` per read and leave the timelines untouched. Once the
/// ticketed dataflow moved the dependency onto the device, nothing awaited those signals and
/// everything waited on the timelines — so a fetch error stopped surfacing as an error and
/// started HANGING the device on a `hipStreamWaitValue64` whose value nothing would write.
/// The teardown path kept releasing the thing that had become vestigial.
///
/// The slot's bytes are stale, which is correct to allow: `submit` fails fast from here on
/// so the decode returns the real fetch error, and the forward's finiteness guard localises
/// whatever the released kernels computed in the meantime.
fn release(job: &ReapJob, slot_tl: &[Timeline]) {
    for t in &job.tickets {
        slot_tl[t.slot as usize].release(t.value);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]
    use super::*;

    /// The hand-out rule, without a device: a slot is free iff its timeline has reached the
    /// last value issued for it, and bumping that value at hand-out is what stops the same slot
    /// being handed out twice — the property the old per-batch integer reset lacked.
    ///
    /// **INV-9: nothing on the host path can make two runs of one input a different program.**
    /// This test predates the invariant and is what carries it, which is why it was RENAMED
    /// rather than joined by a second one (review, 2026-08-17 — the second one asserted the same
    /// three things and its declared red proof reddened this one too).
    ///
    /// The connection: the one host decision on the routed path that reads DEVICE PROGRESS
    /// rather than its own inputs is this hand-out, since `landed(s)` is a timeline value, i.e.
    /// wall-clock. If it could vary between two runs of one input the runs would stop being the
    /// same program there. It cannot, because of a barrier somewhere else —
    /// `glm::forward::run_layer` ends every layer with an unconditional `device_sync`, so at the
    /// next `submit` every prior bounce copy has retired, `landed` is uniformly true, and
    /// `scan_free` is pure round-robin over the miss sequence. `AsyncFetch::slot_stalls()` is
    /// the observable that falsifies that precondition: non-zero means it did not hold and a
    /// determinism comparison over that run is unsound.
    ///
    /// CORRECTED 2026-12-26: a GLM-5.3-Flash decode also reads device progress when it retires a
    /// guessed read (`RoutedPool::settle_ahead`), and may submit with guessed copies in flight. Which
    /// slots are pinned, hence evicted, can then differ between two runs. The ids may not:
    /// `glm53_moe.rs` holds the bits under every residency, `tests/determinism-glm53.sh` the ids.
    ///
    /// What the assertions below have teeth against is the contrapositive — that an un-landed
    /// slot is never issued and does change the hand-out. Red-proofed 2026-08-17 by making
    /// `scan_free` ignore `landed`: the `None` assertion becomes `Some`.
    ///
    /// **Scope.** Two runs are the same PROGRAM, not the same OUTPUT. The output property is a
    /// device property; its gate is `tests/determinism-glm.sh` (GPU, real artifact, >=256 tokens
    /// for 82% power against the measured rate). See
    /// `docs/investigations/glm-nondeterminism.md`.
    #[test]
    fn inv_9_a_slot_is_not_reissued_until_its_copy_lands() {
        const N: usize = 4;
        let completed = [0u64; N]; // nothing has landed yet
        let mut next = [0u64; N]; // ...and nothing has been issued yet either
        let mut cursor = 0;
        let mut got = Vec::new();
        // Hand out a full batch. Each pick bumps `next[s]` past `completed[s]`, so the
        // sweep cannot return it again even though no copy has retired.
        for _ in 0..N {
            let s = scan_free(N, &mut cursor, |s| completed[s] >= next[s]).expect("a free slot");
            next[s] += 1;
            got.push(s);
        }
        got.sort_unstable();
        assert_eq!(got, [0, 1, 2, 3], "every slot handed out exactly once");
        // All four copies are still in flight: the ring is exhausted, and the caller must
        // park rather than reuse a slot whose bytes are still being read out.
        assert_eq!(scan_free(N, &mut cursor, |s| completed[s] >= next[s]), None);
        // ...and the hand-out above was a real sweep, not an early `None`. Without this, a
        // `scan_free` that always returned `None` would satisfy every assertion in this test
        // (review, 2026-08-17): `got` would be empty, `[]` sorts to `[]`, and the exhaustion
        // assertion would pass for the wrong reason.
        assert_eq!(next, [1u64; N], "every slot was issued exactly once");
        // One copy retires → exactly that slot comes back.
        let landed = [1u64, 0, 0, 0];
        assert_eq!(
            scan_free(N, &mut cursor, |s| landed[s] >= next[s]),
            Some(0),
            "the slot whose timeline advanced is the one reissued"
        );
    }

    /// An expert's tickets are published together, at its LAST read, whatever order the
    /// reads complete in — and a one-read expert is published at its own completion.
    #[test]
    fn a_groups_tickets_publish_at_its_last_read() {
        let mut gate = GroupGate::new(vec![0, 0, 1, 2, 2]);
        assert_eq!(gate.complete(1), [] as [usize; 0]);
        assert_eq!(gate.complete(2), [2]);
        assert_eq!(gate.complete(4), [] as [usize; 0]);
        assert_eq!(gate.complete(0), [0, 1]);
        assert_eq!(gate.complete(3), [3, 4]);
    }

    /// Round-robin, not first-fit: a slot just handed back is the LAST candidate, so slots
    /// age evenly instead of hammering the one whose copy was enqueued most recently.
    #[test]
    fn hand_out_is_round_robin() {
        let mut cursor = 0;
        let picks: Vec<usize> = (0..5)
            .map(|_| scan_free(3, &mut cursor, |_| true).expect("all free"))
            .collect();
        assert_eq!(picks, [0, 1, 2, 0, 1]);
    }
}
