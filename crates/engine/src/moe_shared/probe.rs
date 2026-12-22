//! `--divergence-log`'s routed-MoE half for the `.f4` arms: one
//! [`Probe::record_moe`] per launch, taken where GLM's `glm/mlp.rs::probe_moe` takes it —
//! after every producer stream has retired and before the drain zeroes the accumulator. The
//! engine folds `xa`, `xn` and `x` and drains once per pass (`v41/divergence.rs`).

use super::{DrainSpan, MoeState, RowScope};
use crate::probe::{FoldBuf, MoeRecord, PoolCounters, Probe};
use crate::routed::RoutedPool;
use anyhow::{Context, Result};
use rivoli_core::hash::fnv1a_u64s;

/// The armed log, plus the pool counters sampled when the layer began.
pub(crate) struct MoeProbe {
    pub(crate) log: Probe,
    base: PoolCounters,
}

impl MoeProbe {
    pub(crate) fn new(log: Probe, pool: &RoutedPool) -> Self {
        Self {
            log,
            base: PoolCounters::of(pool),
        }
    }
}

impl MoeState {
    /// Sample the pool's counters at the start of a layer's MoE.
    pub(super) fn probe_begin(&mut self, pool: &RoutedPool) {
        if let Some(p) = self.probe.as_mut() {
            p.base = PoolCounters::of(pool);
        }
    }

    /// Record the launch `span` is about to drain.
    ///
    /// Runs after `launch_ranges`' JOIN 2, whose `device_sync` retired every writer of `moe_h`,
    /// `moe_acc` and the union's slots, and before the drain, which zeroes `moe_acc` as it
    /// converts.
    ///
    /// A layer that takes several launches (`m > 1`: a row loop or chunks) XORs each launch's
    /// `h` and `ac` into the same slots and skips `se` (see [`MoeRecord::at_rest`]); its columns
    /// and `h_taken` are the LAST launch's, except `miss`/`reloc`, which are the whole layer's
    /// so far. `pk` folds the launch's union (deduplicated, after the second device's split),
    /// which in decode without a second device is the row's picks in rank order. Decode is one
    /// launch per layer, so there every column is exact. The grouped prefill path (`m >= 64`)
    /// drains elsewhere and records nothing here, so its rows print `-` for `h`, `ac` and the
    /// host columns.
    pub(super) fn probe_rows(&mut self, scope: &RowScope<'_, '_>, span: DrainSpan) -> Result<()> {
        let Some(p) = self.probe.as_mut() else {
            return Ok(());
        };
        let DrainSpan { t0, rows, blocks } = span;
        let (d, io, pool) = (scope.d, scope.io, &*scope.pool);
        let ne = d.n_experts * size_of::<f32>();
        let record = MoeRecord {
            logits: self
                .gl_host
                .get(t0 * ne..(t0 + rows) * ne)
                .context("divergence probe: gate-logits staging shorter than the rows")?,
            pk: fnv1a_u64s(self.union_sel.iter().map(|&e| e as u64)),
            union: &self.union_sel,
            tickets: &self.resolved.tickets,
            base: p.base,
            // EXACTLY the written extent: the range kernels write `h[(e·R + t)·inter + j]` for
            // `e < union_sel.len()` and `R == rows` (the single-row launch runs at
            // `d.rows == 1`), and past it is `hipMalloc` memory whose bits differ per run.
            h: FoldBuf {
                ptr: self.moe_h.ptr().cast(),
                n: self.union_sel.len() * rows * d.inter,
            },
            // The drain's own extent: `blocks` producer blocks of `rows * dim` u64.
            acc: FoldBuf {
                ptr: self.moe_acc.ptr().cast(),
                n: blocks * rows * d.dim * 2,
            },
            at_rest: io.m == 1,
        };
        // SAFETY: `h` lies inside `moe_h` (`max_experts * MOE_BATCH_ROWS * inter`) and `acc`
        // inside `moe_acc` (`drain_rows`' bound); JOIN 2 retired every writer of both and of the
        // union's slots, and the fold runs on the null stream ahead of the drain.
        unsafe { p.log.record_moe(io.layer, pool, record) }
    }
}
