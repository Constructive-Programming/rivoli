//! Fetching a layer's next expert batch while the current one computes.
//!
//! A prefill layer runs its experts in batches of `max_batch`, and each batch used to be
//! fetched, joined, then computed, so the NVMe idled through every batch's compute.
//! Measured 2026-12-09 (7608-token V4.1 prefill, per-layer probe): 0.5 s of fetch and 0.7 s of
//! compute per layer, in series. Overlapping them means submitting batch `i + 1` before
//! batch `i`'s kernels run, which a plain [`RoutedPool::submit`] makes unsafe twice over:
//!
//! - `submit` opens a new pin set, so batch `i + 1`'s misses may EVICT batch `i`'s experts and
//!   read into their slots while batch `i`'s kernels read them.
//!   [`RoutedPool::submit_holding`] pins `hold` (batch `i`) through the new admissions.
//! - an admission may RELOCATE a resident slot (a null-stream device copy, joined before
//!   [`RoutedPool::submit_holding`] returns; corrected 2026-12-22 from "synchronous"). A held
//!   expert keeps its bytes but moves, so the slots `submit` resolved for batch `i` can be stale.
//!   [`RoutedPool::reslot`] resolves them again, after the admissions.
//!
//! The overlap needs room for two batches, which a small `--max-mem` may not leave:
//! [`RoutedPool::holds_two`] is the caller's test, and below it the loop stays serial.
//!
//! Both are safe only at the point the prefill loop calls them: batch `i`'s reads have landed
//! (joined) and no kernel is in flight, so the relocation copy races nothing and batch
//! `i`'s misses can be marked loaded.
//!
//! **Before the router.** [`RoutedPool::read_ahead`] starts reads for experts a caller only
//! guesses its next selection will hold. It moves reads earlier and decides nothing else: the
//! selection is submitted as ever, and an expert of it that was read ahead comes back behind its
//! read's own ticket. [`ReadAhead`](rivoli_core::read_ahead::ReadAhead) keeps the reads that have
//! not landed.
//!
//! **Behind a layer that still runs.** A caller that guesses a whole layer earlier has that layer's
//! launches queued, on slots whose bytes may still be on their way. It names them as [`Busy`]: they
//! are pinned through the admissions, and the missing ones are listed with the reads in flight, so a
//! move copies one behind its read. The admissions join the device after a move, so no launch loses
//! the slot it was given.

use super::{
    ExpertSlot, MAX_BATCH, ResolvedBatch, RoutedPool, Selection, Ticket, expert_key, slot_at,
};
use anyhow::{Context, Result, ensure};
use rivoli_backend::{NULL_STREAM, device_sync};

/// A selection whose launches are queued: its layer, its experts, and their tickets.
pub type Busy<'a> = (usize, &'a [usize], &'a [Ticket]);

impl RoutedPool {
    /// [`Self::submit_holding`] holding nothing: the one-batch-at-a-time protocol.
    pub fn submit(
        &mut self,
        sel: Selection<'_>,
        choice: &[f32],
        out: &mut ResolvedBatch,
    ) -> Result<()> {
        self.submit_holding((sel, &[]), choice, out)
    }

    /// [`Self::submit_holding`] of `experts` of `layer` with `hold`, experts of the same layer, and
    /// no divergence folds: a tile's batches.
    pub fn submit_batch(
        &mut self,
        (layer, experts, hold): (usize, &[usize], &[usize]),
        choice: &[f32],
        out: &mut ResolvedBatch,
    ) -> Result<()> {
        let sel = Selection {
            layer,
            experts,
            fold: crate::fetch::asyncfetch::FetchFolds::OFF,
        };
        self.submit_holding((sel, hold), choice, out)
    }

    /// Can the pool pin two batches of `batch` experts at once? The partition guarantees one
    /// (`resident::PoolPlan::decide`'s floor); holding batch `i` while batch `i + 1` is
    /// admitted needs two, and with one the admission would find nothing it may evict.
    pub fn holds_two(&self, batch: usize) -> bool {
        self.scratch.is_none() && self.arena.budget() >= 2 * batch * self.geom.pool_stride()
    }

    /// Start reads for those of `guess`, distinct experts of `layer` in the order they matter, that
    /// are not resident. The ones that are stay through these admissions and are not counted as
    /// used. Reads as many as leave room for the selection to come, in the arena and in the fetch
    /// ring; a pool of one batch reads nothing.
    ///
    /// As at a submit, no launch may still read a slot, but for `busy`'s, which are all queued: the
    /// selection last submitted.
    pub fn read_ahead(
        &mut self,
        (layer, guess): (usize, &[usize]),
        busy: Option<Busy<'_>>,
    ) -> Result<()> {
        ensure!(
            self.scratch.is_none() && guess.len() <= MAX_BATCH,
            "read_ahead of {} experts, of {MAX_BATCH} at most, over raw slots or records",
            guess.len()
        );
        for &e in guess {
            self.geom.addressable(layer, e)?;
        }
        let picks = self.keep_busy(busy)?;
        let resident = |&e: &usize| self.resident(layer, e);
        let (held, mut due): (Vec<usize>, Vec<usize>) = guess.iter().partition(|e| resident(e));
        for &e in &held {
            self.policy.pin(expert_key(layer, e));
        }
        due.truncate(self.room_ahead(held.len() + picks));
        let keys: Vec<u32> = due.iter().map(|&e| expert_key(layer, e)).collect();
        self.admit_misses(&keys)?;
        let sel = Selection {
            layer,
            experts: &due,
            fold: crate::fetch::asyncfetch::FetchFolds::OFF,
        };
        let mut reads = ResolvedBatch::default();
        self.resolve(sel, &[false; MAX_BATCH], &mut reads)?;
        // They are `ahead`'s to mark loaded: the next batch opens before they land.
        self.pending_loaded.clear();
        self.ahead.start(keys.into_iter().zip(reads.tickets));
        Ok(())
    }

    /// Open a batch in which `busy`'s experts stay where the launches find them. Returns how many.
    fn keep_busy(&mut self, busy: Option<Busy<'_>>) -> Result<usize> {
        let (layer, picks, tickets) = busy.unwrap_or_default();
        self.settle_ahead((layer, &[]), picks.len())?;
        let keys = picks.iter().map(|&e| expert_key(layer, e));
        if busy.is_some() {
            // `trace` poisons a slot as it is placed, on the null stream and ahead of the join that
            // follows a move: no launch may still read one.
            #[cfg(feature = "trace")]
            device_sync()?;
            // The list's to mark loaded: this batch opens before they land.
            self.pending_loaded.clear();
            let reads = keys.clone().zip(tickets.iter().copied());
            self.ahead.follow(reads.filter(|(_, t)| !t.is_resident()));
        }
        self.open_batch()?;
        keys.for_each(|k| self.policy.pin(k));
        Ok(picks.len())
    }

    /// The experts [`Self::read_ahead`] may read beside `held` pinned ones, the reads still in
    /// flight and a whole batch of misses.
    fn room_ahead(&self, held: usize) -> usize {
        let taken = self.max_batch + self.ahead.len();
        let slots = self.arena.budget() / self.geom.pool_stride();
        let reads = self.fetch.ring() / self.geom.reads().0.max(1);
        slots
            .saturating_sub(taken + held)
            .min(reads.saturating_sub(taken))
    }

    /// Retire the guessed reads that have landed, except those `sel` is about to claim; and wait
    /// for all of them where their pinned slots, `sel` and `held` more would overfill the pool.
    pub(super) fn settle_ahead(
        &mut self,
        (layer, experts): (usize, &[usize]),
        held: usize,
    ) -> Result<()> {
        if self.ahead.is_empty() {
            return Ok(());
        }
        let selected = |k| experts.iter().any(|&e| expert_key(layer, e) == k);
        let mut landed = self.ahead.retire(selected, |t| self.fetch.landed(t));
        let pinned = self.ahead.len() + experts.len() + held;
        if pinned * self.geom.pool_stride() > self.arena.budget() {
            for t in self.ahead.tickets() {
                self.fetch.wait(t, NULL_STREAM)?;
            }
            device_sync()?;
            landed.extend(self.ahead.retire(|_| false, |_| true));
        }
        landed.into_iter().for_each(|k| self.mark_loaded(k));
        Ok(())
    }

    /// `[started, claimed]`: the experts read ahead, and those of them a selection then used.
    pub fn read_ahead_counts(&self) -> [u64; 2] {
        self.ahead.counts()
    }

    /// Slots moved while the read into them was in flight.
    pub fn moved_in_flight(&self) -> u64 {
        self.moved_in_flight
    }

    /// The current slots of resident `experts` of `layer`, into `out` (cleared first).
    pub fn reslot(&self, layer: usize, experts: &[usize], out: &mut Vec<ExpertSlot>) -> Result<()> {
        ensure!(
            self.scratch.is_none(),
            "reslot is unsupported on compressed-in-RAM pools"
        );
        out.clear();
        for &e in experts {
            let (hot, idx) = self
                .slot(expert_key(layer, e))
                .context("reslot: a held expert is no longer resident")?;
            // SAFETY: address arithmetic into a resolved slot, as in `resolve`.
            out.push(unsafe { slot_at(self.ptr(hot, idx), &self.geom.off) });
        }
        Ok(())
    }
}
