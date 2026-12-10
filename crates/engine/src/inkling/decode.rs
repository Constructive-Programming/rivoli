//! Inkling 2's decode driver: the per-position loop over the schedule's visits, the attention
//! half's order (block query, gates, norms — **T11** — the attention call, the post-attention
//! conv and **T7**'s boundary rule: a boundary's residual is the attention output alone), the
//! block-residual bank, the logit tail, and the seam's
//! [`decode`](InklingEngine::decode)/[`score`](InklingEngine::score) entry points.
//!
//! The attention sub-block's launches are `attention.rs`'s; the MLP half, the router (**T5**: it
//! divides by `Σ scores + 1e-20`) and the routed MoE are `decode_mlp.rs`'s; the loop passes
//! (**T8** an extra pass restarts from the pre-loop states, **T16** each pass has its own cache
//! layers) and the MessageGates are `passes.rs`'s.

use super::attention::attention;
use super::engine::InklingEngine;
use super::forward::{AttnCall, BlockRes, LayerCall, LayerDims, copy_dev, p, pc};
use super::geometry::{is_block_boundary, log_scale_tau, sconv_static_divisor};
use super::passes::{Gate, GateRow, GateWhich};
use crate::greedy::{LogitTail, launch_pick, logit_tail, read_pick};
use crate::seam::Fetched;
use anyhow::{Result, ensure};
use rivoli_backend::{
    NULL_STREAM, launch_embed_bf16_row_bcast, launch_rmsnorm_single, launch_sconv, launch_vadd,
};

/// One stored layer's application: stored layer, cache layer (T16), position, full-attention flag.
#[derive(Clone, Copy)]
pub struct LayerStep {
    pub layer: usize,
    pub cache_layer: usize,
    pub pos: usize,
    pub full: bool,
}

/// What a layer half reads besides its step: the bank length its block query attends and, on a
/// looped pass, the four messages (T13).
#[derive(Clone, Copy)]
pub(super) struct LayerIn {
    pub n_bank: usize,
    pub msg: Option<*const f32>,
}

impl LayerIn {
    pub(super) fn of(c: &LoopCtx, msg: Option<*const f32>) -> Self {
        Self {
            n_bank: c.n_bank,
            msg,
        }
    }
}

/// Where the attention inputs' norms land, and whether one shared norm serves all three (T11).
#[derive(Clone, Copy)]
pub(super) struct NormDst {
    pub shared: bool,
    pub dst: [*mut f32; 3],
}

impl NormDst {
    /// T11's rule: a sliding layer whose inputs were not gated norms ONE vector (its three inputs
    /// are the same block-query row); a full layer, or any gated input, norms three.
    pub(super) fn for_step(s: LayerStep, gated: bool, dst: [*mut f32; 3]) -> Self {
        Self {
            shared: !s.full && !gated,
            dst,
        }
    }
}

/// The loop's cursor over one position: the block-residual bank's length and, inside an extra
/// pass, the previous pass's snapshot length its messages attend.
pub(super) struct LoopCtx {
    pub pos: usize,
    pub block: usize,
    pub n_bank: usize,
    pub prev_len: usize,
}

impl LoopCtx {
    pub(super) fn new(pos: usize, block: usize) -> Self {
        Self {
            pos,
            block,
            n_bank: 0,
            prev_len: 0,
        }
    }
}

/// One decoder layer: the attention half, then the MLP half.
///
/// **Only the attention half is stamped here.** The MLP half stamps itself — `Ffn` around
/// everything that is not the routed MoE, and the MoE's own dispatch stamps `Ffn`/`FetchWait` at
/// its awaits. Wrapping the whole half in one `Ffn` span (what this loop did before the `.mxfp8`
/// miss path grew a fetch-wait stamp) would put the fetch wait INSIDE ffn and drive
/// `PROFILE/tok`'s `other` remainder negative — the double-count its bucket-sum gate reads as a
/// broken instrument.
impl InklingEngine<'_> {
    pub(super) fn lap_ffn<T>(&mut self, t: std::time::Instant, res: Result<T>) -> Result<T> {
        self.prof.lap(crate::telemetry::Phase::Ffn, t);
        res
    }

    pub(super) fn layer(
        &mut self,
        s: LayerStep,
        c: &mut LoopCtx,
        msg: Option<*const f32>,
    ) -> Result<()> {
        let t = std::time::Instant::now();
        self.attn_phase(s, c, msg)?;
        self.prof.lap(crate::telemetry::Phase::Attend, t);
        let input = LayerIn::of(c, msg);
        self.mlp_phase(s, input)
    }
}

/// The attention half: the block query (or layer 0's input), the gates, the norms, the attention,
/// the post-attention convolution, and the residual/boundary rule.
impl InklingEngine<'_> {
    fn attn_phase(&mut self, s: LayerStep, c: &mut LoopCtx, msg: Option<*const f32>) -> Result<()> {
        let input = LayerIn::of(c, msg);
        let dst = [p(&self.sc.xn), p(&self.sc.xn_k), p(&self.sc.xn_v)];
        let (n, tau, inputs) = self.attn_norms(s, input, dst)?;
        let dims = self.layer_dims(s);
        let call = AttnCall {
            step: s,
            n,
            tau,
            inputs,
            out: p(&self.sc.branch),
        };
        let io = self.layer_call(s.layer, &call, &dims);
        // SAFETY: the pin and scratch are live for the call; the NULL stream orders the chain.
        unsafe { attention(&io)? };
        self.attn_back(s, c, p(&self.sc.branch))
    }

    /// What one layer's launch chain reads: its resolved weights, the scratch, the call, the dims.
    pub(super) fn layer_call<'s>(
        &'s self,
        layer: usize,
        call: &'s AttnCall,
        dims: &'s LayerDims,
    ) -> LayerCall<'s> {
        LayerCall {
            pin: &self.pin.layers[layer],
            sc: &self.sc,
            call,
            dims,
        }
    }

    /// One call's geometry (τ rides each row's [`AttnCall`]).
    pub(super) fn layer_dims(&self, s: LayerStep) -> LayerDims {
        LayerDims::of(self.cfg, s.full, self.n_ctx)
    }

    /// After the attention: the post-attention convolution IN PLACE on `br` (this row's attention
    /// output), then the boundary rule (T7) or the residual add.
    pub(super) fn attn_back(&mut self, s: LayerStep, c: &mut LoopCtx, br: *mut f32) -> Result<()> {
        let hidden = self.cfg.hidden_size;
        let (conv, state) = (
            self.pin.layers[s.layer].post_attn_conv,
            p(&self.sc.sconv[s.cache_layer][2]),
        );
        self.post_sconv(conv, state, (br, br))?;
        if is_block_boundary(s.layer, c.block) {
            self.bank_push((c.n_bank, hidden), br)?;
            c.n_bank += 1;
            Ok(())
        } else {
            // SAFETY: `x` and `br` are distinct `hidden`-f32 buffers.
            unsafe { launch_vadd(p(&self.sc.x), br, hidden) }
        }
    }

    /// A block boundary (T7, INCLUDING layer 0): append the layer INPUT to the bank, then make the
    /// attention output the residual — no residual add, the bank entry carries the input forward.
    fn bank_push(&mut self, (n_bank, hidden): (usize, usize), br: *const f32) -> Result<()> {
        // SAFETY: `block_bank` has one free row per boundary (the scratch sized one per boundary
        // plus the partial); `x`/`br` are `hidden` f32.
        unsafe {
            copy_dev(
                (pc(&self.sc.block_bank) as *mut f32).add(n_bank * hidden),
                pc(&self.sc.x),
                hidden,
            )?;
            copy_dev(p(&self.sc.x), br, hidden)
        }
    }

    /// One post convolution `src → out`: this cache layer's window state, `hidden` channels,
    /// divisor `√(k+1)`. `src` is either distinct from `out` or `out` itself — the attention conv
    /// is in place — which the kernel's read-then-write order allows.
    pub(super) fn post_sconv(
        &self,
        conv: *const f32,
        state: *mut f32,
        (src, out): (*const f32, *mut f32),
    ) -> Result<()> {
        let (hidden, k) = (self.cfg.hidden_size, self.cfg.sconv_kernel_size);
        // SAFETY: `state` is this cache layer's window and `src`/`out` are `hidden` f32; the
        // caller's contract covers the aliasing.
        unsafe {
            launch_sconv(
                conv,
                state,
                src,
                hidden,
                k,
                sconv_static_divisor(k),
                out,
                NULL_STREAM,
            )
        }
    }

    /// The block-residual sources a query reads: the bank, the partial row, and the `nq`-row query
    /// bank at `query`. ONE author, so no two queries can disagree about which buffers they read.
    pub(super) fn block_res(&self, n_bank: usize, query: *const f32, nq: usize) -> BlockRes {
        BlockRes {
            bank: pc(&self.sc.block_bank),
            n_bank,
            partial: pc(&self.sc.x),
            query,
            nq,
        }
    }

    /// The window, τ, and the three pre-normed attention inputs, written to `dst` (`(q, k, v)`;
    /// a sliding layer without messages writes `dst[0]` alone and returns it three times).
    ///
    /// **T11 lives here.** Sliding: one block query, gates if this pass has messages, then ALL
    /// THREE gated vectors through the SAME `input_layernorm`. Full: three distinct queries,
    /// gated individually, then the three distinct q/k/v norms.
    pub(super) fn attn_norms(
        &mut self,
        s: LayerStep,
        LayerIn { n_bank, msg }: LayerIn,
        dst: [*mut f32; 3],
    ) -> Result<(usize, Option<f32>, [*const f32; 3])> {
        let cfg = self.cfg;
        let (n, tau) = self.window(s)?;
        let x = pc(&self.sc.x);
        if s.layer == 0 {
            // No `attention_input` (the boundary opens the bank); one shared norm.
            let (xn, ln0, eps) = (
                dst[0],
                self.pin.layers[0].input_ln[0],
                cfg.rms_norm_eps as f32,
            );
            // SAFETY: `x` is `hidden` f32 into the `hidden`-f32 `xn`.
            unsafe { launch_rmsnorm_single(x, ln0, cfg.hidden_size, eps, xn)? };
            return Ok((n, tau, [xn as *const f32; 3]));
        }
        let out = p(&self.sc.res_out);
        self.block_query(s, n_bank, out)?;
        let gated = self.gate_inputs(s, out, msg)?;
        let norm = NormDst::for_step(s, msg.is_some(), dst);
        Ok((n, tau, self.norm_inputs(s, gated, norm)?))
    }

    /// A position's attention window and LogScale τ (T9; τ only on full layers).
    pub(super) fn window(&self, s: LayerStep) -> Result<(usize, Option<f32>)> {
        let cfg = self.cfg;
        let tau = s
            .full
            .then(|| log_scale_tau(s.pos, cfg.log_scaling_alpha as f32, cfg.log_scaling_n_floor));
        let n = match s.full {
            true => s.pos + 1,
            false => (s.pos + 1).min(cfg.sliding_window_size),
        };
        // The kernel's own ceiling, not a transcribed number: `sink_attend` refuses past it
        // (1001), and `open` already refuses a `--ctx` that could reach it — this is the guard
        // that keeps the two agreeing if either moves.
        ensure!(
            n <= rivoli_backend::abi::SINK_ATTEND_MAX_N as usize,
            "position {} wants {n} keys, past the sink_attend LDS cap {}",
            s.pos,
            rivoli_backend::abi::SINK_ATTEND_MAX_N
        );
        Ok((n, tau))
    }

    /// The block-residual query into `out`: 3 rows on a full layer, 1 on a sliding one.
    pub(super) fn block_query(&mut self, s: LayerStep, n_bank: usize, out: *mut f32) -> Result<()> {
        let nq = match s.full {
            true => 3,
            false => 1,
        };
        let br = self.block_res(n_bank, self.pin.layers[s.layer].attn_query, nq);
        self.block_res_attend(&br, out)
    }

    /// Apply the layer's MessageGates to the query rows in `(q, k, v)` order (T13); without
    /// messages the rows pass through untouched.
    fn gate_inputs(
        &mut self,
        s: LayerStep,
        out: *mut f32,
        msg: Option<*const f32>,
    ) -> Result<[*const f32; 3]> {
        let hidden = self.cfg.hidden_size;
        let mut gated = if s.full {
            // SAFETY: `out` holds 3 rows of `hidden` on full layers.
            unsafe {
                [
                    out as *const f32,
                    (out as *const f32).add(hidden),
                    (out as *const f32).add(2 * hidden),
                ]
            }
        } else {
            [out as *const f32; 3]
        };
        if let Some(m) = msg {
            self.apply_qkv_gates(s.layer, &mut gated, m)?;
        }
        Ok(gated)
    }

    /// Run the three attention MessageGates `(q, k, v)` in order into their temp buffers.
    fn apply_qkv_gates(
        &mut self,
        layer: usize,
        gated: &mut [*const f32; 3],
        m: *const f32,
    ) -> Result<()> {
        let tmp = [
            p(&self.sc.xn_q_tmp),
            p(&self.sc.xn_k_tmp),
            p(&self.sc.xn_v_tmp),
        ];
        for which in GateWhich::QKV {
            let w = which.index();
            let row = GateRow {
                hidden: gated[w],
                messages: m,
                out: tmp[w],
            };
            self.message_gate_rows(Gate { layer, which }, &[row], self.gate_bufs())?;
            gated[w] = tmp[w] as *const f32;
        }
        Ok(())
    }

    /// The input norms (T11): a sliding layer's ONE shared norm (a single vector when nothing was
    /// gated), a full layer's three distinct q/k/v norms.
    pub(super) fn norm_inputs(
        &mut self,
        s: LayerStep,
        gated: [*const f32; 3],
        NormDst {
            shared,
            dst: [xn, xnk, xnv],
        }: NormDst,
    ) -> Result<[*const f32; 3]> {
        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps as f32;
        let lp = &self.pin.layers[s.layer];
        let norms = match s.full {
            true => [lp.input_ln[0], lp.input_ln[1], lp.input_ln[2]],
            false => [lp.input_ln[0]; 3],
        };
        let (dsts, count): ([*mut f32; 3], usize) = match shared {
            true => ([xn, xn, xn], 1),
            false => ([xn, xnk, xnv], 3),
        };
        for which in 0..count {
            // SAFETY: `gated[which]` is `hidden` f32 into the `hidden` writable `dsts[which]`.
            unsafe { launch_rmsnorm_single(gated[which], norms[which], hidden, eps, dsts[which])? };
        }
        Ok(dsts.map(|d| d.cast_const()))
    }
}

/// The per-position loop: embedding, the prefix, the core's passes with their messages, the
/// suffix, and the final block-residual query.
impl InklingEngine<'_> {
    /// Run one position's whole stack, leaving the final hidden state in `res_out`.
    pub(super) fn hidden_state(&mut self, tok: u32, pos: usize) -> Result<()> {
        self.embed(tok, pos)?;
        let mut c = LoopCtx::new(pos, self.cfg.n_layers_per_attn_res_block);
        for i in 0..self.visits.len() {
            self.visit(self.visits[i], &mut c)?;
        }
        self.final_query(c.n_bank)
    }

    /// The final block-residual query into `res_out`.
    pub(super) fn final_query(&mut self, n_bank: usize) -> Result<()> {
        let br = self.block_res(n_bank, self.pin.globals.final_query, 1);
        let out = p(&self.sc.res_out);
        self.block_res_attend(&br, out)
    }

    /// The embedding row of `tok` into `x`, normed.
    pub(super) fn embed(&mut self, tok: u32, pos: usize) -> Result<()> {
        let (hidden, vocab) = (self.cfg.hidden_size, self.cfg.vocab_size);
        ensure!(
            (tok as usize) < vocab,
            "token id {tok} names no embedding row (the vocab is {vocab})"
        );
        ensure!(
            pos < self.n_ctx,
            "position {pos} is outside the {} positions this KV cache was sized for",
            self.n_ctx
        );
        self.sampled = false;
        let eps = self.cfg.rms_norm_eps as f32;
        // SAFETY: the embed table is `[vocab, hidden]` bf16 with `tok < vocab` checked; `xn`/`x`
        // are `hidden` f32.
        unsafe {
            launch_embed_bf16_row_bcast(
                self.pin.globals.embed.packed,
                tok as usize,
                hidden,
                1,
                p(&self.sc.xn),
                NULL_STREAM,
            )?;
            launch_rmsnorm_single(
                p(&self.sc.xn),
                self.pin.globals.embed_norm,
                hidden,
                eps,
                p(&self.sc.x),
            )?;
        }
        Ok(())
    }
}

/// The logit path and the prefill/decode entry points.
impl InklingEngine<'_> {
    /// The final norm, the lm_head, the softcap, and the device argmax — the token's ONE join.
    pub(super) fn sample_x(&mut self) -> Result<u32> {
        let t = std::time::Instant::now();
        if let Some(head) = self.pin.secondary_head.as_mut() {
            // SAFETY: `res_out` is the final query's `hidden` row on the primary; the head's
            // peer copy joins the primary before it reads, and its own D2H is the join.
            let pick = unsafe { head.sample_from_primary(pc(&self.sc.res_out))? };
            let tok = pick.token(self.cfg.unpadded_vocab_size)?;
            self.prof.lap(crate::telemetry::Phase::Head, t);
            self.sampled = true;
            return Ok(tok);
        }
        let cfg = self.cfg;
        let tail = LogitTail {
            norm_w: self.pin.globals.final_norm,
            head: self.pin.globals.lm_head,
            hidden: cfg.hidden_size,
            vocab: cfg.unpadded_vocab_size,
            eps: cfg.rms_norm_eps as f32,
            mult: 1.0,
            cap: cfg.final_logit_softcapping as f32,
        };
        // SAFETY: `res_out` is the final query's `hidden` row, `xn` `hidden` f32, `logits` `vocab`
        // f32, and `pick` takes one i32 then one f32.
        unsafe {
            logit_tail(
                pc(&self.sc.res_out),
                p(&self.sc.xn),
                p(&self.sc.logits),
                &tail,
            )?;
            launch_pick(
                pc(&self.sc.logits),
                cfg.unpadded_vocab_size,
                p(&self.sc.pick).cast(),
            )?;
        }
        // No `device_sync` here: `copy_out_into` is a blocking null-stream D2H `hipMemcpy`, which
        // returns only after every launch enqueued on the null stream before it has retired
        // (`device.rs::copy_out_joined` states the contract it restates). A sync here joined the
        // same work twice and is measurable on the per-token path.
        let tok = read_pick(&self.sc.pick, &mut self.pick_host, cfg.unpadded_vocab_size)?;
        self.prof.lap(crate::telemetry::Phase::Head, t);
        self.sampled = true;
        Ok(tok)
    }

    /// Feed the whole prompt, then sample the token the last position predicts.
    pub(super) fn prefill_and_sample(&mut self, prompt: &[u32], enabled: bool) -> Result<u32> {
        ensure!(!prompt.is_empty(), "empty prompt");
        crate::seam::prefill_tokens("inkling", prompt, enabled, |t, p| self.hidden_state(t, p))?;
        self.sample_x()
    }

    /// The last forward's logit row on the host — the teacher-forcing row (post-softcap, so a TF
    /// gate can see the softcap at all).
    pub fn logits(&mut self) -> Result<Vec<f32>> {
        ensure!(
            self.sampled,
            "logits() before sample_x — no forward has produced a row"
        );
        if let Some(head) = self.pin.secondary_head.as_ref() {
            return head.logits();
        }
        self.sc.logits.copy_out_into(&mut self.row_host)?;
        rivoli_core::num::f32s_le(&self.row_host).ok_or_else(|| {
            anyhow::anyhow!(
                "logits readback length {} not a multiple of 4",
                self.row_host.len()
            )
        })
    }
}

// The seam's decode entry point. **Every short-convolution state is zeroed first**
// (`reset_state`, in `prefill`): the state belongs to a REQUEST, and a second prompt that
// inherited the first one's windows would let tokens the caller never wrote influence the text.
crate::greedy::greedy_arm!(InklingEngine<'_> {
    fn prefill(&mut self, prompt: &[u32], progress: bool) -> Result<u32> {
        self.reset_state()?;
        let first = self.prefill_and_sample(prompt, progress)?;
        self.flush_trace()?;
        Ok(first)
    }
    fn prefill_note(&self, f0: Fetched, _tokens: usize) -> String {
        let (pinned, streamed) = self.residency();
        format!(
            " | {pinned} pinned / {streamed} streamed | {} fills, {} hits",
            f0.misses, f0.hits
        )
    }
    /// The trace is flushed at the ONE step the decode loop, the teacher-forced walk and the
    /// verify probe all go through, so none can capture a run whose sink silently stopped.
    fn step(&mut self, cur: u32, pos: usize) -> Result<u32> {
        self.hidden_state(cur, pos)?;
        let decided = self.sample_x()?;
        self.flush_trace()?;
        Ok(decided)
    }
});
