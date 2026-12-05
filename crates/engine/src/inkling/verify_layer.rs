//! The batched verify's layer visit (stage 2): the per-row fronts, every weight reader once for all
//! `k` rows, the per-row backs — each per-row piece the serial code's own, on the row swapped in.
//!
//! **What reads its weights once per visit.** The five fp8 attention projections, the routed MoE
//! (one union range) and — stage B1 (2026-12-03) — every small bf16 projection: the rel states,
//! sink logits and dynamic sconv taps (`attention::attn_project`), the four MessageGates' down /
//! forget / gain (`passes::message_gate_rows`), and the router, whose `k` rows of logits come back
//! in ONE blocking readback per visit and are routed on the host row by row. Plus the rel-logit
//! GEMM at `m = heads·k` (`attention.rs` header). Per serial row and forward that is 448
//! `gemv_bf16`, 48 `gemm_bf16` launches and 48 readbacks the verify no longer repeats for each
//! extra row (`docs/investigations/inkling-drafting.md`, window 26's census).
//!
//! **What stays per row, and why it is exact.** The block-residual queries and messages (their
//! banks are the row's own state), the norms and elementwise kernels, and every cache-crossing
//! write — the KV scatter before the row's attend and the window advances, in row order inside
//! `attention::attend_row` and the post-convs here. Each batched projection reads only the rows'
//! own inputs from 16-byte-aligned `[k][width]` rows, where `gemv_bf16` at `nrow = k` is
//! per-row bit-identical to its one-row launch (`kernel_rows_gemv.rs`).

use super::attention::{AttnBatch, AttnRows, attention_rows};
use super::decode::{LayerIn, LayerStep, LoopCtx, NormDst};
use super::forward::{AttnCall, Shape, proj_rows};
use super::geometry::{F32, Slot, Visit};
use super::moe_mxfp8::{MoeRows, Stage, stage_pool};
use super::passes::{Gate, GateRow, GateWhich};
use super::verify::Verifier;
use crate::device::DeviceBuf;
use anyhow::{Result, ensure};

/// One row's routing, saved between the router readback and the union dispatch.
#[derive(Default)]
pub(super) struct RowRoute {
    sel: Vec<usize>,
    /// `scores[sel[j]] · scale` — the product the serial staging writes, computed the same way.
    w: Vec<f32>,
}

impl RowRoute {
    /// This row's weight on expert `e`: exactly `0` when it did not route there, which the range
    /// kernel skips.
    fn weight_of(&self, e: usize) -> f32 {
        self.sel
            .iter()
            .position(|&s| s == e)
            .map_or(0.0, |j| self.w[j])
    }
}

/// One row's attention front: its window and τ and its three normed inputs.
#[derive(Clone, Copy)]
struct Front {
    n: usize,
    tau: Option<f32>,
    inputs: [*const f32; 3],
}

impl<'a> Verifier<'_, 'a> {
    pub(super) fn layer_rows(&mut self, v: Visit, slot: Slot, ctx: &mut [LoopCtx]) -> Result<()> {
        let steps: Vec<LayerStep> = ctx.iter().map(|c| self.eng.step_at(slot, c.pos)).collect();
        // Each looped row's message bank, `None` on a visit without messages — one value for the
        // whole visit, so a row cannot be gated while its neighbour is not.
        let (fronts, msgs) = match v {
            Visit::Looped { i, .. } => {
                let (fronts, msgs) = self.gated_fronts(i, &steps, ctx)?;
                (fronts, Some(msgs))
            }
            Visit::Plain { .. } | Visit::SavePreLoop | Visit::PassStart { .. } => {
                let fronts = ctx
                    .iter()
                    .zip(&steps)
                    .enumerate()
                    .map(|(r, (c, &s))| self.plain_front(s, (r, c)))
                    .collect::<Result<Vec<Front>>>()?;
                (fronts, None)
            }
        };
        // The batched projections read row `r` at `inputs₀ + r·hidden`: every row of one visit
        // takes the same T11 branch, so its inputs are the same buffers one row down.
        let hidden = self.batch.hidden;
        for (r, f) in fronts.iter().enumerate() {
            ensure!(
                (0..3).all(|w| f.inputs[w] == fronts[0].inputs[w].wrapping_add(r * hidden)),
                "row {r}'s attention inputs are not row {r} of the batch"
            );
        }
        self.attn_rows(&steps, ctx, &fronts)?;
        self.mlp_rows(&steps, ctx, msgs.as_deref())
    }

    /// Row `r`'s attention inputs: `[xq, xk, xv]` row `r`.
    fn dst(&self, r: usize) -> [*mut f32; 3] {
        let b = &self.batch;
        [b.xq, b.xk, b.xv].map(|base| b.row(base, r))
    }

    /// A visit without messages: row `r`'s serial front (block query, norms, T11) into its row.
    fn plain_front(&mut self, s: LayerStep, (r, c): (usize, &LoopCtx)) -> Result<Front> {
        let dst = self.dst(r);
        self.with_row(r, |e| {
            let (n, tau, inputs) = e.attn_norms(s, LayerIn::of(c, None), dst)?;
            Ok(Front { n, tau, inputs })
        })
    }

    /// A looped visit: each row's messages and block query on its own state, the three q/k/v
    /// MessageGates once for all rows each, then each row's three distinct norms (T11, T13).
    /// Returns the fronts and each row's message bank.
    fn gated_fronts(
        &mut self,
        i: usize,
        steps: &[LayerStep],
        ctx: &[LoopCtx],
    ) -> Result<(Vec<Front>, Vec<*const f32>)> {
        let (b, layer) = (self.batch, steps[0].layer);
        // Layer 0 opens the bank with no block query; it is never looped, and the gated norms
        // below assume a query row exists.
        ensure!(layer != 0, "layer 0 cannot carry MessageGates");
        let mut msgs = Vec::with_capacity(ctx.len());
        for (r, (c, &s)) in ctx.iter().zip(steps).enumerate() {
            msgs.push(self.with_row(r, |e| {
                let m = e.messages(i, c)?;
                e.block_query(s, c.n_bank, b.res_row(r))?;
                Ok(m)
            })?);
        }
        let full = steps[0].full;
        for which in GateWhich::QKV {
            let w = which.index();
            let rows: Vec<GateRow> = msgs
                .iter()
                .enumerate()
                .map(|(r, &messages)| GateRow {
                    // A full layer has three query rows, a sliding one gates its one row thrice.
                    hidden: b.row(b.res_row(r), if full { w } else { 0 }),
                    messages,
                    out: b.row(b.tmp[w], r),
                })
                .collect();
            self.eng
                .message_gate_rows(Gate { layer, which }, &rows, b.gates)?;
        }
        let mut fronts = Vec::with_capacity(ctx.len());
        for (r, &s) in steps.iter().enumerate() {
            let (n, tau) = self.eng.window(s)?;
            let gated = b.tmp.map(|t| b.row(t, r).cast_const());
            let norm = NormDst::for_step(s, true, self.dst(r));
            let inputs = self.eng.norm_inputs(s, gated, norm)?;
            fronts.push(Front { n, tau, inputs });
        }
        Ok((fronts, msgs))
    }

    /// The attention sub-block over every row (`attention::attention_rows`), then each row's
    /// post-attention convolution and residual (T7) on its own state.
    fn attn_rows(
        &mut self,
        steps: &[LayerStep],
        ctx: &mut [LoopCtx],
        fronts: &[Front],
    ) -> Result<()> {
        let b = self.batch;
        let calls: Vec<AttnCall> = steps
            .iter()
            .zip(fronts)
            .enumerate()
            .map(|(r, (&step, f))| AttnCall {
                step,
                n: f.n,
                tau: f.tau,
                inputs: f.inputs,
                out: b.row(b.attn.out, r),
            })
            .collect();
        let dims = self.eng.layer_dims(steps[0]);
        let batch = AttnBatch {
            pin: &self.eng.pin.layers[steps[0].layer],
            sc: &self.eng.sc,
            dims: &dims,
            rows: AttnRows {
                nrow: ctx.len(),
                inputs: fronts[0].inputs,
                bufs: b.attn,
            },
            calls: &calls,
        };
        // SAFETY: every batch buffer holds `MAX_ROWS ≥ k` rows of its width; the pin is live.
        unsafe { attention_rows(&batch)? };
        for (r, (c, &s)) in ctx.iter_mut().zip(steps).enumerate() {
            let br = b.row(b.attn.out, r);
            self.with_row(r, |e| e.attn_back(s, c, br))?;
        }
        Ok(())
    }

    /// Each row's MLP query on its own state, the MLP MessageGate once for all rows (on a looped
    /// visit, `msgs` holding each row's bank), each row's pre-MLP norm, the router once, ONE union
    /// MoE dispatch, each row's MLP back.
    fn mlp_rows(
        &mut self,
        steps: &[LayerStep],
        ctx: &[LoopCtx],
        msgs: Option<&[*const f32]>,
    ) -> Result<()> {
        let (b, layer) = (self.batch, steps[0].layer);
        for (r, (c, &s)) in ctx.iter().zip(steps).enumerate() {
            self.with_row(r, |e| e.mlp_query(s, c.n_bank, b.res_row(r)))?;
        }
        if let Some(msgs) = msgs {
            let rows: Vec<GateRow> = msgs
                .iter()
                .enumerate()
                .map(|(r, &messages)| GateRow {
                    hidden: b.res_row(r),
                    messages,
                    out: b.row(b.tmp[0], r),
                })
                .collect();
            let gate = Gate {
                layer,
                which: GateWhich::Mlp,
            };
            self.eng.message_gate_rows(gate, &rows, b.gates)?;
        }
        for (r, &s) in steps.iter().enumerate() {
            let src = match msgs {
                Some(_) => b.row(b.tmp[0], r),
                None => b.res_row(r),
            };
            self.eng.mlp_norm(s, src, b.row(b.xn, r))?;
        }
        self.route_rows(layer, ctx.len())?;
        self.moe_union(layer, ctx.len())?;
        for (r, &s) in steps.iter().enumerate() {
            self.with_row(r, |e| e.mlp_back(s, b.row(b.moe, r)))?;
        }
        Ok(())
    }

    /// The router for all `k` rows: ONE `gemv_bf16` at `nrow = k`, ONE blocking readback (which
    /// also drains the null stream before the host picks), then each row routed on its own logits
    /// with the serial step's policy and scale.
    fn route_rows(&mut self, layer: usize, k: usize) -> Result<()> {
        let (b, cfg) = (self.batch, self.eng.cfg);
        let width = cfg.n_routed_experts * F32;
        let sh = Shape {
            i_dim: cfg.hidden_size,
            nrow: k,
        };
        // SAFETY: `xn` holds `k` rows of `hidden`, `router` `k` rows of `n_routed_experts`; the
        // copy is a blocking null-stream D2H.
        unsafe {
            proj_rows(b.xn, &self.eng.pin.layers[layer].router, b.router, sh)?;
            DeviceBuf::copy_out_raw(b.router.cast(), k * width, &mut self.host)?;
        }
        for r in 0..k {
            let logits = &self.host[r * width..(r + 1) * width];
            let scale = self.eng.route_host(layer, logits);
            self.save_route(r, scale);
        }
        Ok(())
    }

    fn save_route(&mut self, r: usize, scale: f32) {
        let (sel, scores) = (&self.eng.route_sel, &self.eng.route_scores);
        let rr = &mut self.routes[r];
        rr.sel.clear();
        rr.sel.extend_from_slice(sel);
        rr.w.clear();
        rr.w.extend(sel.iter().map(|&e| scores[e] * scale));
    }

    /// ONE range over the union of the `k` rows' picks at `nrow = k`, each row's weight `0` on the
    /// experts it did not pick; per-token accumulators, drained at `k · hidden` per lane.
    fn moe_union(&mut self, layer: usize, k: usize) -> Result<()> {
        self.union.clear();
        for rr in &self.routes[..k] {
            rr.sel.iter().for_each(|&e| push_unique(&mut self.union, e));
        }
        let (routes, union, eng) = (&self.routes[..k], &self.union, &mut *self.eng);
        let st = Stage {
            layer,
            experts: union,
            choice: &eng.route_choice,
            rows: k,
            weight: |i: usize, t: usize| routes[t].weight_of(union[i]),
        };
        let n_res = stage_pool((&mut eng.moe8, &mut eng.pin), st)?;
        let rows = MoeRows {
            x: self.batch.xn,
            out: self.batch.moe,
            rows: k,
        };
        eng.dispatch_moe8(layer, n_res, rows)
    }
}

/// Append `e` unless `v` already holds it — the union keeps each expert's first appearance.
fn push_unique(v: &mut Vec<usize>, e: usize) {
    if !v.contains(&e) {
        v.push(e);
    }
}
