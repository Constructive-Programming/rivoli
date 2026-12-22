//! `--route-probe`: how well can a layer's routed experts be known BEFORE its router runs?
//!
//! Deeper prefetch needs a prediction made early enough to cover one expert read (17.9 MiB
//! on V4.1, ~3.4 ms of decode per layer measured 2026-12-11), and its recall and waste decide
//! whether prefetch can pay. The archived GLM attempt measured 82.7% recall for a
//! pre-attention router and still closed negative on timing
//! (`old:docs/investigations/cross-layer-prefetch.md`); V4.1's per-layer compute is the lever
//! that document named, so the recall question is asked again here, on this arm.
//!
//! Each prediction runs the TARGET layer's own `ffn_norm` and gate over a candidate input with
//! the same kernels the real router uses, then ranks with the real `route_into`, widened to
//! [`RANKED`]. Four candidates per decode layer `L`:
//!
//! - `pre`: at `L`'s attention sublayer, the FFN's `pre_mix` (already computed there, into
//!   `head_pre`) blended over the PRE-attention stream — lead time ≈ attention.
//! - `next1` / `next2`: at layer `L-1` / `L-2`'s FFN, that FFN's real input stream through
//!   `L`'s norm and gate — lead time ≈ one / two layers.
//! - `own`: at `L`'s FFN, the real input through `L`'s norm and gate. It is the probe's own
//!   check: its top-k must equal the engine's selection on every record, or nothing else the
//!   probe reports is evidence (the analysis refuses a file where it does not).
//!
//! Residency is snapshotted when each prediction is made and again just before `L`'s MoE runs,
//! so the analysis can score recall on the experts that actually MISSED and count the reads a
//! prefetch would have wasted. Records are held in memory and written after the decode.
//!
//! The probe adds one blocking D2H per candidate, so it perturbs timing by design: read its
//! file for recall, never its run's tok/s. It leaves the decode's buffers untouched — its
//! blend, norm and logits go to its own scratch — so the emitted ids must match a stock run's.

use super::engine::V41Engine;
use crate::device::DeviceBuf;
use crate::moe_shared::GateWeight;
use anyhow::{Result, ensure};
use rivoli_backend::{NULL_STREAM, launch_rmsnorm_batch, rivoli_hc_blend_only};
use rivoli_core::num::Scoring;
use rivoli_core::routing::{RoutePolicy, RouteScratch, route_into};
use std::fmt::Write as _;

/// Experts ranked per prediction. A prefetch of the top `k` is scored for every `k` up to this
/// offline, so the instrument does not have to choose the operating point.
const RANKED: usize = 16;

/// The four candidates, as indices into a layer's pending slots and as the record's keys.
const KINDS: [&str; 4] = ["pre", "next1", "next2", "own"];
const PRE: usize = 0;
const OWN: usize = 3;

/// One ranked prediction and the residency of each ranked expert when it was made.
struct Pred {
    ranked: Vec<usize>,
    resident: Vec<bool>,
}

/// Where a candidate input comes from: the residual stream and the `pre_mix` blending it.
#[derive(Clone, Copy)]
struct Source {
    h: *const f32,
    pre: *const f32,
}

/// The probe's scratch, its pending predictions per target layer, and the records so far.
pub(crate) struct RouteProbe {
    x: DeviceBuf,
    logits: DeviceBuf,
    host: Vec<u8>,
    scores: Vec<f32>,
    choice: Vec<f32>,
    sel: Vec<usize>,
    pending: Vec<[Option<Pred>; 4]>,
    /// Residency of every expert of the layer about to run its MoE.
    snap: Vec<bool>,
    step: usize,
    out: String,
}

impl V41Engine<'_> {
    /// Arm the probe for the next decode.
    pub(crate) fn arm_route_probe(&mut self) -> Result<()> {
        let n = self.cfg.n_routed_experts;
        self.route_probe = Some(RouteProbe {
            x: DeviceBuf::new(self.geom.dim * size_of::<f32>())?,
            logits: DeviceBuf::new(n * size_of::<f32>())?,
            host: Vec::with_capacity(n * size_of::<f32>()),
            scores: vec![0.0; n],
            choice: vec![0.0; n],
            sel: Vec::with_capacity(RANKED),
            pending: (0..self.pin.n_layers())
                .map(|_| Default::default())
                .collect(),
            snap: vec![false; n],
            step: 0,
            out: String::new(),
        });
        Ok(())
    }

    /// Write the records, one JSON object per (decode step, layer).
    pub(crate) fn write_route_probe(&self, path: &str) -> Result<()> {
        let p = self.route_probe.as_ref();
        let p = p.ok_or_else(|| anyhow::anyhow!("--route-probe was never armed"))?;
        std::fs::write(path, &p.out)?;
        Ok(())
    }

    /// The prediction hook, after this sublayer's `hc_pre` and before its body. Decode only:
    /// prefetch serves the per-token loop, and a prefill row's routing is a different question.
    pub(super) fn route_probe_at(&mut self, layer: usize, m: usize, ffn: bool) -> Result<()> {
        let Some(mut p) = self.route_probe.take_if(|_| m == 1) else {
            return Ok(());
        };
        let r = self.predict_from(&mut p, layer, ffn);
        self.route_probe = Some(p);
        r
    }

    /// The record hook, after this layer's MoE has selected and run.
    pub(super) fn route_probe_record(&mut self, layer: usize, m: usize) -> Result<()> {
        let Some(mut p) = self.route_probe.take_if(|_| m == 1) else {
            return Ok(());
        };
        let r = self.record(&mut p, layer);
        self.route_probe = Some(p);
        r
    }

    fn predict_from(&self, p: &mut RouteProbe, layer: usize, ffn: bool) -> Result<()> {
        let h = self.h[self.cur].ptr().cast::<f32>();
        if !ffn {
            let src = Source {
                h,
                pre: self.head_pre.ptr().cast(),
            };
            return self.predict(p, (layer, PRE), src);
        }
        let src = Source {
            h,
            pre: self.hc_pre_mix.ptr().cast(),
        };
        for (ahead, kind) in [(0, OWN), (1, 1), (2, 2)] {
            if layer + ahead < self.pin.n_layers() {
                self.predict(p, (layer + ahead, kind), src)?;
            }
        }
        for (e, r) in p.snap.iter_mut().enumerate() {
            *r = self.pin.routed.resident(layer, e);
        }
        Ok(())
    }

    /// Rank layer `target`'s experts from `src`, through `target`'s own norm and gate.
    fn predict(
        &self,
        p: &mut RouteProbe,
        (target, kind): (usize, usize),
        src: Source,
    ) -> Result<()> {
        let lp = self.pin.layer(target)?;
        let (dim, hc, n) = (self.geom.dim, self.geom.hc, self.cfg.n_routed_experts);
        let x = p.x.ptr_mut().cast::<f32>();
        // SAFETY: `h` is a live `[1, hc, dim]` stream and `pre` its `[1, hc]` mix; `x` is the
        // probe's own `dim` f32 and `logits` its own `n` f32, so nothing the decode reads is
        // written; every launch is on the null stream the decode also uses.
        unsafe {
            let rc = rivoli_hc_blend_only((src.h, src.pre, x), (1, hc, dim), NULL_STREAM);
            ensure!(
                rc == 0,
                "route probe: hc_blend_only failed with status {rc}"
            );
            launch_rmsnorm_batch(x, lp.ffn_norm, 1, dim, self.geom.norm_eps, NULL_STREAM)?;
            GateWeight::F32(lp.gate_w).rows((x, p.logits.ptr_mut().cast()), 1, (dim, n))?;
        }
        p.logits
            .copy_out_prefix(&mut p.host, n * size_of::<f32>())?;
        let policy = RoutePolicy {
            scoring: Scoring::SqrtSoftplus,
            top_k: RANKED,
        };
        let scratch = RouteScratch {
            scores: &mut p.scores,
            choice: &mut p.choice,
            sel: &mut p.sel,
        };
        route_into(&p.host, &lp.bias.text, policy, scratch);
        let resident = p
            .sel
            .iter()
            .map(|&e| self.pin.routed.resident(target, e))
            .collect();
        p.pending[target][kind] = Some(Pred {
            ranked: p.sel.clone(),
            resident,
        });
        Ok(())
    }

    fn record(&self, p: &mut RouteProbe, layer: usize) -> Result<()> {
        if layer == 0 {
            p.step += 1;
        }
        let act = &self.moe.union_sel;
        let miss: Vec<u8> = act.iter().map(|&e| u8::from(!p.snap[e])).collect();
        write!(
            p.out,
            r#"{{"s":{},"l":{layer},"act":{act:?},"miss":{miss:?}"#,
            p.step
        )?;
        for (kind, pred) in KINDS.iter().zip(std::mem::take(&mut p.pending[layer])) {
            if let Some(Pred { ranked, resident }) = pred {
                let res: Vec<u8> = resident.into_iter().map(u8::from).collect();
                write!(p.out, r#","{kind}":{ranked:?},"{kind}_res":{res:?}"#)?;
            }
        }
        p.out.push_str("}\n");
        Ok(())
    }
}
