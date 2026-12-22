//! `--divergence-log` on V4.1: the engine half. The routed-MoE record (`h`, `ac`, `se` and the
//! host columns) is `moe_shared/probe.rs`'s; here are the residual folds and the one drain per
//! pass.
//!
//! | slot | V4.1 quantity | taken |
//! |---|---|---|
//! | `xa` | `h[cur]`, the `[m, hc, dim]` streams after the attention sublayer (opt-in) | before the FFN's `hc_pre` |
//! | `xn` | `xw`, the FFN's collapsed and normed input | before the router GEMV |
//! | `x` | `h[cur]` after the FFN sublayer | after `join_layer` |
//!
//! The head is not folded: logs that agree through the last layer of the pass that produced a
//! differing id place the event in the head or the argmax. `bh`/`sc` are refused: they fold on
//! the reaper's fetch stream, and only GLM's submit path hands the pool a `FetchFolds`.

use super::engine::V41Engine;
use crate::fetch::asyncfetch::FoldProbe;
use crate::probe::{DivergenceHost, FoldBuf, Folds, Probe, Q};
use crate::v4::select::Extent;
use anyhow::{Result, ensure};

/// The residual-stream quantities the engine folds itself.
#[derive(Clone, Copy)]
pub(super) enum Residual {
    /// After the attention sublayer.
    Xa,
    /// The FFN's normed input.
    Xn,
    /// After the FFN sublayer.
    X,
}

impl V41Engine<'_> {
    /// Fold `which` for `layer` over `m` rows, when the log is armed (and, for the opt-in `xa`,
    /// enabled). Every launch it orders against is on the null stream.
    pub(super) fn probe_fold(&mut self, which: Residual, layer: usize, m: usize) -> Result<()> {
        let (dim, hc) = (self.geom.dim, self.geom.hc);
        let stream = FoldBuf {
            ptr: self.h[self.cur].ptr().cast(),
            n: m * hc * dim,
        };
        let (q, buf) = match which {
            Residual::Xa => (Q::Xa, stream),
            Residual::Xn => (
                Q::Xn,
                FoldBuf {
                    ptr: self.xw.ptr().cast(),
                    n: m * dim,
                },
            ),
            Residual::X => (Q::X, stream),
        };
        let Some(p) = self.moe.probe.as_mut().map(|p| &mut p.log) else {
            return Ok(());
        };
        if matches!(which, Residual::Xa) && !p.folds().xa {
            return Ok(());
        }
        // SAFETY: `xw` is `max_m * dim` and `h[cur]` `max_m * hc * dim` f32 with `m <= max_m`;
        // their writers are null-stream launches, which the fold follows on the same stream.
        unsafe { p.fold(q, layer, buf) }
    }

    /// The end of a layer: fold `x`, check `ex`'s uses, and after the last layer drain the pass
    /// in one D2H — the one place both layer loops (`forward`, the verify block) pass through.
    ///
    /// `ex` drains EVERY layer, not once per pass: `join_layer` has just idled the device and
    /// the next layer has submitted nothing, so the slot a use folded still holds its key and
    /// a CHANGE is checked in the state it was folded in. The cost, only with `ex` armed: per
    /// MoE layer an 8-word D2H, a fill and a `device_sync` after the one `join_layer` made — a
    /// host round trip per layer the run did not have (see the `probe` module header).
    pub(super) fn probe_layer_end(&mut self, layer: usize, at: Extent) -> Result<()> {
        self.probe_fold(Residual::X, layer, at.seqlen)?;
        let n = self.pin.n_layers();
        let Some(p) = self.moe.probe.as_mut() else {
            return Ok(());
        };
        p.log.drain_experts(at.start_pos, &self.pin.routed)?;
        match layer + 1 == n {
            true => p.log.drain(at.start_pos, at.seqlen, 0..n),
            false => Ok(()),
        }
    }
}

impl DivergenceHost for V41Engine<'_> {
    fn arm_divergence_log(&mut self, folds: Folds) -> Result<()> {
        ensure!(
            folds.bh == FoldProbe::Off && folds.sc == FoldProbe::Off,
            "--divergence-folds {}: bh and sc fold on the fetch stream, which V4.1's submit \
             path does not hand the pool; use xa, ac, se and ex",
            folds.label()
        );
        // `ex` folds only one-launch layers (`m == 1`), whose union is one row's picks.
        let ex_width = Some(self.moe.dims.top_k);
        let log = Probe::new(
            self.pin.n_layers(),
            folds,
            self.pin.routed.slot_bytes(),
            ex_width,
        )?;
        self.moe.probe = Some(crate::moe_shared::MoeProbe::new(log, &self.pin.routed));
        Ok(())
    }

    fn divergence_probe(&self) -> Option<&Probe> {
        self.moe.probe.as_ref().map(|p| &p.log)
    }
}
