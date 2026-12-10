//! Inkling 2's MLP half: the block-residual query, the MLP MessageGate (T13's fourth), the pre-MLP
//! norm, the router (a bf16 GEMV, one blocking readback, host top-k with T5's epsilon), the routed
//! MoE, the post-MLP convolution and the residual add.
//!
//! Split from `decode.rs` (2026-12-03) when the verify's B1 seams brought it to 782 of 800 lines.
//! The cut is the layer's own: `decode.rs` keeps the attention half, the position loop and the
//! seam's entry points; this file the MLP half, whose pieces the batched verify composes per row
//! (`verify_layer.rs`) around its one router launch and one union MoE.

use super::decode::{LayerIn, LayerStep};
use super::engine::InklingEngine;
use super::forward::{p, pc, proj};
use super::passes::{Gate, GateRow, GateWhich};
use anyhow::Result;
use rivoli_backend::{
    NULL_STREAM, fill_u32, launch_rmsnorm_single, launch_situ_glu_f32, launch_vadd, launch_vaxpy,
};
use rivoli_core::routing::{
    Combine, Guard, Picks, RoutePolicy, RouteScale, RouteScratch, route_into, weigh,
};

/// The MLP half: block-residual query, optional message gate, pre-MLP norm, the routed MoE, the
/// post-MLP convolution, and the residual add.
///
/// **Two `Ffn` spans with the MoE's own stamps between them**, so every millisecond of the half
/// lands in exactly one bucket: the MoE reports its launches as `Ffn` and, on the miss path, the
/// residual miss-stream wait as `FetchWait` (see `moe_mxfp8`). The dispatch call itself is the
/// only unstamped gap, and it is a call.
impl InklingEngine<'_> {
    pub(super) fn mlp_phase(&mut self, s: LayerStep, front: LayerIn) -> Result<()> {
        let t = std::time::Instant::now();
        let combine = self.mlp_front(s, front, p(&self.sc.xn))?;
        self.prof.lap(crate::telemetry::Phase::Ffn, t);
        self.moe(s.layer, combine)?;
        let t = std::time::Instant::now();
        let r = self.mlp_back(s, pc(&self.sc.moe_acc));
        self.lap_ffn(t, r)
    }

    /// Before the MoE: the block-residual query, the message gate, the pre-MLP norm into `xn`, and
    /// the router reading it. Returns the router's combine weight.
    fn mlp_front(
        &mut self,
        s: LayerStep,
        LayerIn { n_bank, msg }: LayerIn,
        xn: *mut f32,
    ) -> Result<Combine> {
        let out = p(&self.sc.res_out);
        self.mlp_query(s, n_bank, out)?;
        let mlp_in = match msg {
            Some(m) => {
                let row = GateRow {
                    hidden: out,
                    messages: m,
                    out: p(&self.sc.xn_q_tmp),
                };
                let gate = Gate {
                    layer: s.layer,
                    which: GateWhich::Mlp,
                };
                self.message_gate_rows(gate, &[row], self.gate_bufs())?;
                pc(&self.sc.xn_q_tmp)
            }
            None => out as *const f32,
        };
        self.mlp_norm(s, mlp_in, xn)?;
        self.route(s.layer, xn)
    }

    /// The MLP's block-residual query into `out` (one row).
    pub(super) fn mlp_query(&mut self, s: LayerStep, n_bank: usize, out: *mut f32) -> Result<()> {
        let br = self.block_res(n_bank, self.pin.layers[s.layer].mlp_query, 1);
        self.block_res_attend(&br, out)
    }

    /// The pre-MLP norm `src → xn`.
    pub(super) fn mlp_norm(&self, s: LayerStep, src: *const f32, xn: *mut f32) -> Result<()> {
        let (hidden, eps) = (self.cfg.hidden_size, self.cfg.rms_norm_eps as f32);
        let post_ln = self.pin.layers[s.layer].post_attn_ln;
        // SAFETY: `src` is `hidden` f32 into the `hidden`-f32 `xn`.
        unsafe { launch_rmsnorm_single(src, post_ln, hidden, eps, xn) }
    }

    /// After the MoE: the post-MLP convolution `moe → branch` (distinct), then the residual add.
    pub(super) fn mlp_back(&mut self, s: LayerStep, moe: *const f32) -> Result<()> {
        let hidden = self.cfg.hidden_size;
        let (conv, state) = (
            self.pin.layers[s.layer].post_mlp_conv,
            p(&self.sc.sconv[s.cache_layer][3]),
        );
        let br = p(&self.sc.branch);
        self.post_sconv(conv, state, (moe, br))?;
        // SAFETY: `x` and `branch` are distinct `hidden`-f32 buffers.
        unsafe { launch_vadd(p(&self.sc.x), br, hidden) }
    }

    /// The router: a bf16 gate GEMV on the normed input, one blocking D2H, then host top-k.
    /// Returns the combine weight `s · (route_scale / (Σ scores + 1e-20))` (T5's epsilon); the bias
    /// shifts SELECTION only.
    fn route(&mut self, layer: usize, xn: *const f32) -> Result<Combine> {
        let hidden = self.cfg.hidden_size;
        let router = self.pin.layers[layer].router;
        // SAFETY: `xn` is `hidden` f32, `router_logits` is `n_routed_experts` writable.
        unsafe { proj(xn, &router, p(&self.sc.router_logits), hidden)? };
        // The layer's one blocking readback; it also drains the null stream, so the attention half
        // has retired before the host picks experts.
        self.sc.router_logits.copy_out_into(&mut self.router_host)?;
        // Taken for the call and put back: `route_host` writes the route scratch beside it.
        let host = std::mem::take(&mut self.router_host);
        let combine = self.route_host(layer, &host);
        self.router_host = host;
        Ok(combine)
    }

    /// Host top-k over one row's router logits (raw little-endian f32), into `route_sel` /
    /// `route_scores`; returns that row's combine weight.
    pub(super) fn route_host(&mut self, layer: usize, logits: &[u8]) -> Combine {
        let policy = RoutePolicy {
            top_k: self.cfg.num_experts_per_tok,
            scoring: rivoli_core::num::Scoring::Sigmoid, // the config's `scoring_func` default, pinned (INV-1)
        };
        route_into(
            logits,
            &self.pin.router_bias_host[layer],
            policy,
            RouteScratch {
                scores: &mut self.route_scores,
                choice: &mut self.route_choice,
                sel: &mut self.route_sel,
            },
        );
        let picks = Picks {
            scores: &self.route_scores,
            sel: &self.route_sel,
        };
        weigh(
            picks,
            RouteScale(self.cfg.route_scale as f32),
            Guard::Factor,
        )
    }

    /// The routed MoE — the ONE branch the two members take differently.
    ///
    /// Mini's whole-layer slabs are sliced on the host ([`Self::moe_bf16`]); Small's `.mxfp8`
    /// experts come from the pool's slots, their fills overlapped on two streams when the layer
    /// misses at least one expert and on the null stream alone when it misses none
    /// ([`Self::moe_mxfp8`]). Everything before and after this call — the router, the norms, the
    /// post-MLP convolution, the residual — is the same code for both.
    fn moe(&mut self, layer: usize, combine: Combine) -> Result<()> {
        if self.pin.is_mxfp8() {
            return self.moe_mxfp8(layer, combine);
        }
        self.moe_bf16(layer, combine)
    }

    /// Mini's MoE: per expert `situ_glu(gate_up · x)`, then `down`, accumulated in fp32 with
    /// `combine.of(scores[e])`. The softcaps are K3's SiTU-GLU at b1=4, b2=25 — the sigmoid sees the
    /// RAW gate (T6).
    fn moe_bf16(&mut self, layer: usize, combine: Combine) -> Result<()> {
        let t = std::time::Instant::now();
        let (hidden, inter) = (self.cfg.hidden_size, self.cfg.intermediate_size);
        let (b1, b2) = (
            self.cfg.mlp_gate_softcap as f32,
            self.cfg.mlp_up_softcap as f32,
        );
        let acc = p(&self.sc.moe_acc);
        // SAFETY: `moe_acc` is `hidden` f32, zeroed by an async memset on the null stream.
        unsafe { fill_u32(acc as *mut u8, 0, hidden * 4)? };
        let xn = pc(&self.sc.xn);
        // **The accumulation ORDER deliberately follows `route_sel` (descending router score),
        // while the reference torch path folds in ASCENDING expert id.** fp32 addition is not
        // associative, so the two sums differ in the last bits — and this is why the MoE is
        // scored against a relative floor rather than bit-identity. The same applies to the
        // weighting: `score[e] · (route_scale / (Σ + 1e-20))` is applied per expert here, where
        // torch normalises the scores first; the interval the tolerance carries is calibrated on
        // that difference (`docs/measurement/how-to-measure.md`).
        for i in 0..self.route_sel.len() {
            let e = self.route_sel[i];
            let w = combine.of(self.route_scores[e]);
            let (gate_up, down) = self.pin.expert_weights(layer, e)?;
            // SAFETY: `moe_gu` is `2·inter`, `moe_h` `inter`, `moe_out`/`moe_acc` `hidden` f32;
            // `proj` checks each weight's input width against the activation.
            unsafe {
                proj(xn, &gate_up, p(&self.sc.moe_gu), hidden)?;
                let gu = p(&self.sc.moe_gu);
                launch_situ_glu_f32(
                    gu,
                    gu.add(inter),
                    inter,
                    b1,
                    b2,
                    p(&self.sc.moe_h),
                    NULL_STREAM,
                )?;
                proj(pc(&self.sc.moe_h), &down, p(&self.sc.moe_out), inter)?;
                launch_vaxpy(acc, pc(&self.sc.moe_out), w, hidden, NULL_STREAM)
            }?;
        }
        // Launch time, not execution: nothing on this arm joins before the next router
        // readback, so the span is the enqueue cost — the same semantics GLM's resident half
        // carries, and the reason Mini's `fetch-wait` stays 0 (its experts are pinned weights,
        // not pooled fills).
        self.lap_ffn(t, Ok(()))
    }
}
