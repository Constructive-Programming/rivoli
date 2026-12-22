//! The routed-MoE record shared by the arms that carry a [`Probe`]: one call per launch folds
//! `h`, `ac`, `se` and `ex` and sets the layer's host columns.

use super::{Cols, FoldBuf, Folds, Probe, Q};
use crate::fetch::asyncfetch::Ticket;
use crate::routed::RoutedPool;
use anyhow::Result;

/// The routed pool's two counters a layer's columns report as DELTAS, sampled when the layer
/// begins.
#[derive(Clone, Copy)]
pub struct PoolCounters {
    misses: u64,
    relocs: u64,
}

impl PoolCounters {
    pub fn of(pool: &RoutedPool) -> Self {
        Self {
            misses: pool.misses(),
            relocs: pool.relocs(),
        }
    }
}

/// One routed-MoE launch's record, read after every producer stream retired and before the
/// drain resets the accumulator.
pub struct MoeRecord<'a> {
    /// The gate-logit BYTES of every row the launch routed.
    pub logits: &'a [u8],
    /// The `pk` column: the picks folded by the arm (see [`Cols::pk`] for each arm's order).
    pub pk: u64,
    /// The experts the launch ran, in launch-union order.
    pub union: &'a [usize],
    /// The pool's tickets for `union`, in the same order (`ex` reads which were misses).
    pub tickets: &'a [Ticket],
    /// The pool's counters when the layer began.
    pub base: PoolCounters,
    /// The SwiGLU intermediate, bounded to exactly its written extent.
    pub h: FoldBuf,
    /// The fixed-point accumulator about to be drained, its u64 slots as f32 words.
    pub acc: FoldBuf,
    /// Whether `se` may fold `union` at this launch. False where the layer launches again over
    /// the same slots: `se` hashes each slot at its union index, so a resident expert at the
    /// same index in two launches would XOR itself out and two runs would "agree" about bytes
    /// neither hashed.
    pub at_rest: bool,
}

impl Probe {
    /// Record one MoE launch: fold `h`, plus `ac` and `se` when enabled, and set the layer's
    /// host columns.
    ///
    /// # Safety
    /// `r.h` and `r.acc` must be live device f32 whose writers have retired, and so must every
    /// writer of `r.union`'s pool slots.
    pub unsafe fn record_moe(
        &mut self,
        layer: usize,
        pool: &RoutedPool,
        r: MoeRecord<'_>,
    ) -> Result<()> {
        let cols = Cols {
            gl: rivoli_core::hash::fnv1a(r.logits),
            pk: r.pk,
            sl: pool.slot_fold(layer, r.union),
            miss: pool.misses() - r.base.misses,
            reloc: pool.relocs() - r.base.relocs,
            h_taken: r.h.n > 0,
            se_taken: r.at_rest,
        };
        // An empty union (a second device took every pick) wrote no `h`, and the launcher
        // refuses a 0-element fold.
        if r.h.n > 0 {
            // SAFETY: forwarded from this function's contract.
            unsafe { self.fold(Q::H, layer, r.h)? };
        }
        if self.folds.ac {
            // SAFETY: forwarded from this function's contract.
            unsafe { self.fold(Q::Ac, layer, r.acc)? };
        }
        // On every MoE layer, including one that missed nothing: a layer of pure hits can still
        // read corrupt bytes that arrived on an earlier token, which is the case `bh`/`sc`
        // (bracketing this token's copies only) cannot see.
        if self.folds.se && r.at_rest {
            let se = self.slot_ptr(layer, Q::Se)?;
            // SAFETY: `se` is one live u64 in the slab; the slots' writers retired (contract).
            unsafe { pool.fold_slots(layer, r.union, se)? };
        }
        if r.at_rest {
            // SAFETY: the slots' writers retired (contract).
            unsafe { self.fold_experts(layer, pool, &r)? };
        }
        self.set_cols(layer, cols)
    }
}

/// An engine whose routed path carries a [`Probe`]. The seam (`crate::seam::probes`) picks one
/// and refuses every other arm, so arming and writing share that one decision.
pub trait DivergenceHost {
    /// Allocate the fold slab with `folds` enabled, refusing a fold this arm has no site for.
    fn arm_divergence_log(&mut self, folds: Folds) -> Result<()>;
    /// The armed probe, if any.
    fn divergence_probe(&self) -> Option<&Probe>;
    /// Write the log. After the run, never during it.
    fn write_divergence_log(&self, path: &str) -> Result<()> {
        self.divergence_probe().map_or(Ok(()), |p| p.write(path))
    }
}
