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

use super::{ExpertSlot, ResolvedBatch, RoutedPool, Selection, expert_key, slot_at};
use anyhow::{Context, Result, ensure};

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
