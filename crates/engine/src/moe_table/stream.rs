//! One pass's experts through the streaming pool, computing while the missing ones load.
//!
//! **Two shapes.** A step whose picks fit one table launch runs the resident ones on the null
//! stream at once and the missing ones on a stream of their own behind their tickets
//! ([`ExpertStream::table`]). A tile runs expert by expert in pool batches, and where the pool has
//! room for two, the next batch loads while this one computes ([`ExpertStream::walk`]).
//!
//! **The sum does not see residency.** Every pick's output ends at its rank and one fold adds them
//! in rank order, so a row's bits are the same whatever the pool held.
//!
//! **Why no slot is evicted under a launch.** The pool overwrites a slot only for a submit, and at
//! every submit here all earlier launches that read an evictable slot have retired:
//! - the first submit of a pass follows the host's read of that pass's router logits, and reads
//!   ahead of it follow the host's read of the logits they are guessed from. Both logits are queued
//!   on the null stream behind the previous pass's fold, and the fold waited for the missing picks'
//!   stream;
//! - a later batch of a tile is submitted either after a join of the whole device, or while the
//!   batch before it is held: then only that batch's launches are queued, its experts cannot be
//!   evicted, one that moves is copied on the null stream behind them, and the launches still to
//!   come take the new slot from `reslot`.
//!
//! - a step's reads for the layer after start behind its own launches, and name the experts these
//!   read ([`RoutedPool::read_ahead`]), which the pool then neither evicts nor overwrites.
//!
//! **Why the missing picks read finished rows.** Their stream does not wait for the null stream by
//! itself, and a caller may queue the rows' quantisation there after its last join. So it first
//! waits for everything queued before the call ([`MissLane::follow`]).
//!
//! **Why the host waits for the reads.** Both shapes return with the null stream behind the missing
//! experts, and the caller's next upload goes there. [`RoutedPool::settle`] says why that needs the
//! reads landed. It costs little: the next layer's router waits for them in any case.

use super::ExpertRows;
use super::decode::{TableExpert, TableRun};
use crate::device::as_le_bytes;
use crate::fetch::asyncfetch::Ticket;
use crate::resident::{Fp8Mlp, Fp8Weight};
use crate::routed::{ExpertSlot, ProjSlot, ResolvedBatch, RoutedPool};
use anyhow::{Result, ensure};
use rivoli_artifact::quant::{ExpertArith, FP8_BLOCK};
use rivoli_backend::gpustream::{HipStream, Timeline, stream_signal};
use rivoli_backend::hip::{PinnedHostBuf, device_sync, launch_moe_scatter_rows};
use rivoli_backend::{NULL_STREAM, block_on};
use std::ops::Range;

/// A streamed expert's slot as the MLP its launchers take, every projection between `hidden` and
/// `inter`.
pub fn expert_mlp(slot: ExpertSlot, hidden: usize, inter: usize) -> Fp8Mlp {
    let weight = |p: ProjSlot, o_dim, i_dim| Fp8Weight {
        packed: p.packed,
        scale: p.scale.cast(),
        block: FP8_BLOCK,
        o_dim,
        i_dim,
    };
    Fp8Mlp {
        gate: weight(slot.gate, inter, hidden),
        up: weight(slot.up, inter, hidden),
        down: weight(slot.down, hidden, inter),
    }
}

/// The pool a layer's experts come from.
pub(crate) struct Source<'a> {
    pub pool: &'a mut RoutedPool,
    pub layer: usize,
    /// The router's scores, for the pool's access trace; empty on an arm that writes none.
    pub choice: &'a [f32],
    /// Likely experts of the layer after, in the order they matter: a step starts their reads once
    /// its own launches are queued. Empty for no guess.
    pub next: &'a [usize],
}

impl<'a> Source<'a> {
    /// For an arm that writes no access trace.
    pub fn untraced(pool: &'a mut RoutedPool, layer: usize) -> Self {
        Self {
            pool,
            layer,
            choice: &[],
            next: &[],
        }
    }

    /// Start the reads of [`Self::next`] behind this layer's `picks`, whose launches are queued.
    fn read_next(&mut self, picks: &[usize], tickets: &[Ticket]) -> Result<()> {
        if self.next.is_empty() {
            return Ok(());
        }
        let busy = (self.layer, picks, tickets);
        self.pool
            .read_ahead((self.layer + 1, self.next), Some(busy))
    }
}

/// What a step's table launches read and write.
#[derive(Clone, Copy)]
pub(crate) struct TableIo {
    /// `[rows][hidden]`, quantised.
    pub x: *const f32,
    /// `[2 · picks][inter]`.
    pub inner: *mut u8,
    /// `[picks][hidden]`.
    pub down: *mut u8,
    /// `[rows][top_k][hidden]`, apart from `down`.
    pub ranks: *mut f32,
    /// `(hidden, inter)`.
    pub dims: (usize, usize),
    pub top_k: usize,
    pub arith: ExpertArith,
}

impl TableIo {
    /// `experts` as one table launch on `stream`, writing rows `at..` of `inner` and `down`.
    ///
    /// # Safety
    /// [`TableRun::launch`]'s, with rows `at..at + experts.len()` inside both.
    unsafe fn run<E: TableExpert>(
        &self,
        experts: &[(E, *const f32)],
        at: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        if experts.is_empty() {
            return Ok(());
        }
        let ((hidden, inter), row) = (self.dims, size_of::<f32>());
        let run = TableRun {
            experts,
            gate_up: self.inner.wrapping_add(2 * at * inter * row),
            down: self.down.wrapping_add(at * hidden * row),
            stream,
        };
        // SAFETY: the caller's contract.
        unsafe { run.launch(self.arith) }
    }
}

/// The missing picks' stream, and the counters that order it with the null stream.
struct MissLane {
    stream: HipStream,
    /// What the null stream had queued before the pass's experts.
    ready: Timeline,
    done: Timeline,
    /// The pass, in both counters.
    ticket: u64,
}

impl MissLane {
    /// Hold this stream until what the null stream has queued so far has run.
    fn follow(&mut self) -> Result<()> {
        self.ticket += 1;
        self.ready.signal(NULL_STREAM, self.ticket)?;
        self.ready.wait(self.stream.raw(), self.ticket)
    }

    /// Hold the null stream until the missing picks' launches have run.
    fn join(&mut self) -> Result<()> {
        self.done.signal(self.stream.raw(), self.ticket)?;
        self.done.wait(NULL_STREAM, self.ticket)
    }
}

/// The host side of streaming a pass's experts, one for every layer.
pub(crate) struct ExpertStream {
    miss: MissLane,
    /// `(row, rank)` u32 pairs the movers read, rewritten once per pass after the router's logits
    /// have landed.
    pairs: PinnedHostBuf,
    now: ResolvedBatch,
    /// The batch that loads while `now` computes.
    next: ResolvedBatch,
}

impl ExpertStream {
    /// For passes of at most `picks` picks, all rows together.
    pub(crate) fn new(picks: usize) -> Result<Self> {
        Ok(Self {
            miss: MissLane {
                stream: HipStream::miss()?,
                ready: Timeline::new()?,
                done: Timeline::new()?,
                ticket: 0,
            },
            pairs: PinnedHostBuf::new(picks * size_of::<[u32; 2]>())?,
            now: ResolvedBatch::default(),
            next: ResolvedBatch::default(),
        })
    }

    /// Where the device reads pair `at` and the ones after it.
    pub(crate) fn pairs_at(&self, at: usize) -> *const u32 {
        self.pairs.ptr().cast::<u32>().wrapping_add(2 * at)
    }

    /// Write `pairs` from pair `at` on.
    fn publish_pairs(&mut self, at: usize, pairs: &[(u32, u32)]) {
        let at = at * size_of::<[u32; 2]>();
        let bytes = as_le_bytes(pairs);
        self.pairs.as_mut_slice()[at..][..bytes.len()].copy_from_slice(bytes);
    }

    /// Pin every group's pairs back to back: the experts picked, and each one's run of pairs. The
    /// movers of the previous pass must have run: they read the list this overwrites.
    pub(crate) fn publish_groups(
        &mut self,
        groups: &[ExpertRows],
    ) -> (Vec<usize>, Vec<Range<usize>>) {
        let (mut at, mut out) = (0, (Vec::new(), Vec::new()));
        for (e, pairs) in groups.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
            self.publish_pairs(at, pairs);
            out.0.push(e);
            out.1.push(at..at + pairs.len());
            at += pairs.len();
        }
        out
    }

    /// `picks`, `[rows][top_k]` in rank order, whose distinct experts are `union`: the resident
    /// ones on the null stream at once, the missing ones on their own stream behind their tickets.
    /// `read` is a slot as its launches take it, between `hidden` and `inter`. Returns the picks at
    /// their ranks: `io.down` when nothing was missing, else `io.ranks`.
    ///
    /// # Safety
    /// `io`'s buffers are live at their shapes until the null stream has run this, and whatever
    /// still writes `io.x` is queued on the null stream; no launch still reads a slot the submit
    /// may evict (module header), nor the pairs of the previous pass.
    pub(crate) unsafe fn table<E: TableExpert>(
        &mut self,
        mut src: Source<'_>,
        (picks, union): (&[usize], &[usize]),
        (io, read): (TableIo, fn(ExpertSlot, usize, usize) -> E),
    ) -> Result<*const f32> {
        let ((hidden, inter), top_k) = (io.dims, io.top_k);
        let batch = (src.layer, union, &[][..]);
        src.pool.submit_batch(batch, src.choice, &mut self.now)?;
        let at: Vec<usize> = (picks.iter())
            .filter_map(|e| union.iter().position(|u| u == e))
            .collect();
        ensure!(at.len() == picks.len(), "a pick outside the batch's union");
        let resident = |&i: &usize| self.now.tickets[at[i]].is_resident();
        let (hits, misses): (Vec<usize>, Vec<usize>) = (0..at.len()).partition(resident);
        let x = |i: usize| io.x.wrapping_add(i / top_k * hidden);
        let expert = |&i: &usize| (read(self.now.slots[at[i]], hidden, inter), x(i));
        let [on_hand, late] = [&hits, &misses].map(|s| s.iter().map(expert).collect::<Vec<_>>());
        if !misses.is_empty() {
            // Ahead of the resident picks, which the missing ones need not wait for.
            self.miss.follow()?;
        }
        // SAFETY: both runs lie in the two buffers and apart; every missing pick's stream has
        // waited for the rows, and for its ticket, before its launch.
        unsafe {
            io.run(&on_hand, 0, NULL_STREAM)?;
            if misses.is_empty() {
                src.read_next(union, &self.now.tickets)?;
                // Launch order is rank order.
                return Ok(io.down.cast_const().cast());
            }
            let lane = self.miss.stream.raw();
            for &t in self.now.tickets.iter().filter(|t| !t.is_resident()) {
                src.pool.wait_on(t, lane)?;
            }
            let launched = io.run(&late, hits.len(), lane);
            let ahead = src.read_next(union, &self.now.tickets);
            src.pool.settle(&self.now.tickets)?;
            // Also after a failure: what did launch still reads slots the next submit may evict.
            self.miss.join()?;
            launched.and(ahead)?;
            let order = hits.iter().chain(&misses);
            let pairs: Vec<_> = order.map(|&i| super::place(i, top_k)).collect();
            self.publish_pairs(0, &pairs);
            let (down, at) = (io.down.cast_const().cast(), self.pairs_at(0));
            launch_moe_scatter_rows(down, io.ranks, at, pairs.len(), hidden, top_k, NULL_STREAM)?;
        }
        Ok(io.ranks)
    }

    /// Each of the distinct `experts` through `run`, which gets its index and its slot and launches
    /// on the null stream, in pool batches. The order inside a batch is resident ones first.
    ///
    /// # Safety
    /// [`Self::table`]'s for the pool's slots, and `run` launches nothing that reads its slot on
    /// another stream.
    pub(crate) unsafe fn walk(
        &mut self,
        mut src: Source<'_>,
        experts: &[usize],
        run: &mut dyn FnMut(usize, ExpertSlot) -> Result<()>,
    ) -> Result<()> {
        let size = src.pool.max_batch().max(1);
        let ahead = src.pool.holds_two(size);
        let batches: Vec<&[usize]> = experts.chunks(size).collect();
        for (i, &batch) in batches.iter().enumerate() {
            let next = batches.get(i + 1).copied();
            if i == 0 || !ahead {
                let batch = (src.layer, batch, &[][..]);
                src.pool.submit_batch(batch, src.choice, &mut self.now)?;
            }
            let mut run = |k: usize, slot| run(i * size + k, slot);
            self.batch(&mut src, (batch, next.filter(|_| ahead)), &mut run)?;
            if next.is_some() {
                // The next submit may evict this batch.
                device_sync()?;
            }
        }
        src.pool.settle(&self.now.tickets)
    }

    /// Compute `batch`, which is `now` resolved, and load `next`, which is `now` on return: the
    /// resident experts first, then the submit of `next`, then the missing ones.
    fn batch(
        &mut self,
        src: &mut Source<'_>,
        (batch, next): (&[usize], Option<&[usize]>),
        run: &mut dyn FnMut(usize, ExpertSlot) -> Result<()>,
    ) -> Result<()> {
        // The resident experts' slots are theirs until the next submit, which holds them; the
        // missing ones wait for their tickets, at the slots they last moved to.
        self.experts(src, true, run)?;
        let Some(next) = next else {
            return self.experts(src, false, run);
        };
        self.fetch_ahead(src, (next, batch))?;
        self.experts(src, false, run)?;
        std::mem::swap(&mut self.now, &mut self.next);
        Ok(())
    }

    /// Submit the batch after `now`, which has landed first: the pool may move a resident expert,
    /// and must not move one whose read is still in flight.
    fn fetch_ahead(
        &mut self,
        src: &mut Source<'_>,
        (next, now): (&[usize], &[usize]),
    ) -> Result<()> {
        let lane = self.miss.stream.raw();
        for &t in &self.now.tickets {
            src.pool.wait_on(t, lane)?;
        }
        block_on(stream_signal(lane)?);
        let batch = (src.layer, next, now);
        src.pool.submit_batch(batch, src.choice, &mut self.next)?;
        src.pool.reslot(src.layer, now, &mut self.now.slots)
    }

    /// The experts of `now` that were resident when it was submitted, or the ones that were not.
    fn experts(
        &self,
        src: &Source<'_>,
        resident: bool,
        run: &mut dyn FnMut(usize, ExpertSlot) -> Result<()>,
    ) -> Result<()> {
        for (i, (&ticket, &slot)) in self.now.tickets.iter().zip(&self.now.slots).enumerate() {
            if ticket.is_resident() == resident {
                src.pool.wait_on(ticket, NULL_STREAM)?;
                run(i, slot)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
