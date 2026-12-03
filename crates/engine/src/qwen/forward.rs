//! The Qwen3.8-Flash-Next forward pass: 48 layers as `12 × (3 × GatedDeltaNet + 1 × QSA)`,
//! 4-wide Gated Residual hyper-connections, PLE n-gram injection at layer 1, FP8 block-128 MoE
//! on every layer, and the final 4→1 `hyper_connection_mixer` + `lm_head` (no `model.norm`).

use super::engine::{LayerState, PrefillBufs, QwenEngine, f32_from_le};
use super::gdn;
use super::gdn::{GdnState, GdnWeights};
use super::geometry::{Dims, PREFILL_ROWS};
use super::pin::{AttnWeights, FinalMixerWeights, GatedResidualWeights};
use super::qsa::{QsaTileCall, QsaTileIo, QsaTokenIo};
use crate::device::as_le_bytes;
use crate::resident::{Bf16Weight, Fp8Weight, bproj};
use anyhow::{Context as _, Result, bail, ensure};
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    GdnBufs, HeadCount, HeadDim, device_sync, fill_u32, launch_act_quant_f8_prefix,
    launch_embed_bf16_row_bcast, launch_gated_residual_collapse_f32,
    launch_gated_residual_collapse_rows_f32, launch_gated_residual_write_rows,
    launch_gdn_recurrent_f32, launch_gemm_bf16_rows, launch_gemv_fp8_bf16,
    launch_moe_combine_rows, launch_rmsnorm_centered_cycle_rows,
    launch_rmsnorm_centered_single, launch_rmsnorm_gate_heads_f32,
    launch_short_conv_silu_f32, launch_swiglu, launch_vadd, launch_vaxpy, launch_vaxpy_rows,
};
use rivoli_core::num::{f32s_le, silu};
use rivoli_core::routing::{softmax, topk_into};

/// Single-row FP8 block-128 GEMV on the null stream: `out = w · x`.
///
/// # Safety
/// `x` holds `w.i_dim` live f32, `out` holds `w.o_dim` writable f32, non-aliasing.
unsafe fn fp8_proj(x: *const u8, w: Fp8Weight, out: *mut u8) -> Result<()> {
    unsafe {
        launch_gemv_fp8_bf16(
            x.cast(),
            w.packed,
            w.scale,
            1,
            w.o_dim,
            w.i_dim,
            w.block,
            1,
            out.cast(),
            NULL_STREAM,
        )
    }
}
/// One row tile of a chunk: its first row and its row count.
#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub(super) t0: usize,
    pub(super) rows: usize,
}

impl Tile {
    /// The tile starting at `t0` inside an `n`-row chunk, clipped to [`PREFILL_ROWS`].
    pub(super) fn at(t0: usize, n: usize) -> Self {
        Self {
            t0,
            rows: PREFILL_ROWS.min(n - t0),
        }
    }
}

/// One token's dilated-conv rows: the pre-norm gated values, their conv norm, and the output.
struct ConvRows<'a> {
    v_host: &'a [f32],
    v_norm: &'a [f32],
    out_host: &'a mut [f32],
}

/// One token's PLE gate inputs: the normed key, the normed query, and the raw values.
pub(super) struct PleGate<'a> {
    pub(super) nk: &'a [f32],
    pub(super) nq: &'a [f32],
    pub(super) val: &'a [f32],
}

/// Per-branch signed-sqrt sigmoid gate over `value_proj(e)`.
fn ple_gate_values(gate: PleGate<'_>, n_r: usize) -> Vec<f32> {
    let mut v_host = vec![0.0f32; n_r * gate.val.len()];
    ple_gate_into(gate, n_r, &mut v_host);
    v_host
}

/// [`ple_gate_values`] into a caller's buffer — the chunk path gates a whole tile's rows into
/// one reused vector instead of allocating per token.
pub(super) fn ple_gate_into(gate: PleGate<'_>, n_r: usize, v_host: &mut [f32]) {
    let (nk, nq, val) = (gate.nk, gate.nq, gate.val);
    let dim = val.len();
    let inv_sqrt_d = 1.0f32 / (dim as f32).sqrt();
    for b in 0..n_r {
        let base = b * dim;
        let mut dot = 0.0f64;
        for j in 0..dim {
            dot += f64::from(nk[base + j]) * f64::from(nq[base + j]);
        }
        let g_raw = (dot as f32) * inv_sqrt_d;
        let g_ss = g_raw.signum() * g_raw.abs().max(1e-6).sqrt();
        let gate = 1.0f32 / (1.0f32 + (-g_ss).exp());
        for j in 0..dim {
            v_host[base + j] = gate * val[j];
        }
    }
}

/// In-place FP8 block-128 activation quantization on the null stream.
///
/// # Safety
/// `buf` holds `len` live readable/writable f32 on device.
unsafe fn act_quant_f8_inplace(buf: *mut u8, len: usize) -> Result<()> {
    unsafe {
        launch_act_quant_f8_prefix(
            buf.cast(),
            buf.cast(),
            1,
            len,
            len,
            FP8_BLOCK,
            NULL_STREAM,
        )
    }
}

#[derive(Clone, Copy)]
struct GroupNorm<'a> {
    d: &'a Dims,
    eps: f64,
}

impl GroupNorm<'_> {
    /// Group zero-centred RMSNorm over `d.hc_count` branches of `d.hidden` floats.
    ///
    /// # Safety
    /// `src`, `w`, and `dst` each hold `hc_count * hidden` f32 on device.
    unsafe fn run(self, src: *const u8, w: *const f32, dst: *mut u8) -> Result<()> {
        let (n_r, dim) = (self.d.hc_count, self.d.hidden);
        let eps = self.eps as f32;
        let stride = dim * size_of::<f32>();
        for b in 0..n_r {
            unsafe {
                launch_rmsnorm_centered_single(
                    src.add(b * stride).cast(),
                    w.add(b * dim),
                    dim,
                    eps,
                    dst.add(b * stride).cast(),
                    NULL_STREAM,
                )?;
            }
        }
        Ok(())
    }
}

pub(super) struct CycleNorm {
    pub x: *const f32,
    pub w: *const f32,
    pub y: *mut f32,
    pub rows: usize,
    pub n: usize,
    pub n_r: usize,
    pub eps: f32,
    pub stream: *mut std::ffi::c_void,
}

/// The three device buffers and the stream one cycle-norm pass moves between.
pub(super) struct CycleRows {
    pub x: *const f32,
    pub w: *const f32,
    pub y: *mut f32,
    pub stream: *mut std::ffi::c_void,
}

/// A cycle-norm pass's flat row count, row width, weight-cycle period, and epsilon.
pub(super) struct CycleShape {
    pub rows: usize,
    pub n: usize,
    pub n_r: usize,
    pub eps: f32,
}

impl CycleNorm {
    pub fn new(rows: CycleRows, shape: CycleShape) -> Self {
        Self {
            x: rows.x,
            w: rows.w,
            y: rows.y,
            rows: shape.rows,
            n: shape.n,
            n_r: shape.n_r,
            eps: shape.eps,
            stream: rows.stream,
        }
    }

    pub fn run(self) -> Result<()> {
        unsafe { cycle_norm(self) }
    }
}

pub(super) unsafe fn cycle_norm(c: CycleNorm) -> Result<()> {
    unsafe { launch_rmsnorm_centered_cycle_rows(c.x, c.w, c.y, c.rows, c.n, c.n_r, c.eps, c.stream) }
}

impl QwenEngine<'_> {
    /// Run one token at `pos` through all 48 layers, leaving `logits` populated.
    ///
    /// This is the DECODE step (`SyncArm::arm_step` forwards here) and the token-sequential
    /// prefill reference the chunked path is scored against; both must stay this exact call
    /// order, which is what the recorded ids were pinned to.
    pub fn forward(&mut self, tok: u32, pos: usize) -> Result<()> {
        let (vocab, ceiling) = (self.cfg.vocab, self.max_ctx);
        ensure!(
            (tok as usize) < vocab,
            "token id {tok} is past vocab {vocab}"
        );
        ensure!(
            pos < ceiling,
            "position {pos} is past --ctx {ceiling} sizing"
        );
        // Seed the 4-wide hyper-connection stream by repeating `embed[tok]` 4× (MOD:1417).
        let (hid, hc) = (self.d.hidden, self.d.hc_count);
        unsafe {
            launch_embed_bf16_row_bcast(
                self.pin.embed.packed,
                tok as usize,
                hid,
                hc,
                self.hc_stream.ptr_mut().cast(),
                NULL_STREAM,
            )?;
        }
        for l in 0..self.d.n_layers {
            self.layer(l, tok, pos)?;
        }
        self.head_tail()
    }

    

    

    

    

    

    

    

    fn layer(&mut self, l: usize, tok: u32, pos: usize) -> Result<()> {
        if l == self.d.ple_host {
            self.ple_inject(tok)?;
        }
        let t = std::time::Instant::now();
        let attn_hc = self.pin.layers[l].attn_hc;
        let attn_scales = self.hc_read(attn_hc)?;
        let attn_w = self.pin.layers[l].attn;
        match (attn_w, &mut self.layers[l]) {
            (AttnWeights::Gdn(w), LayerState::Gdn(st)) => {
                // SAFETY: `x_in` and `sub` are distinct `hidden`-f32 device buffers.
                let step = gdn::GdnStep {
                    d: &self.d,
                    eps: self.cfg.rms_norm_eps as f32,
                    w,
                    x_dev: self.x_in.ptr().cast(),
                    out_dev: self.sub.ptr_mut().cast(),
                };
                unsafe {
                    gdn::step_token(step, st, &mut self.gdn_sc)?;
                }
            }
            (AttnWeights::Qsa(w), LayerState::Qsa(st)) => {
                // SAFETY: `x_in` and `sub` are distinct `hidden`-f32 device buffers.
                let io = QsaTokenIo {
                    x_dev: self.x_in.ptr().cast(),
                    out_dev: self.sub.ptr_mut().cast(),
                    stream: NULL_STREAM,
                };
                unsafe { st.step_token(pos, w, io)? };
            }
            _ => bail!("layer {l}: mismatched attention weights and LayerState"),
        }
        self.hc_write(&attn_scales)?;
        let t = self.prof.lap(crate::telemetry::Phase::Attend, t);

        let mlp_hc = self.pin.layers[l].mlp_hc;
        let mlp_scales = self.hc_read(mlp_hc)?;
        self.moe_sublayer(l)?;
        self.hc_write(&mlp_scales)?;
        crate::seam::sync_ffn_phase(&mut self.prof, t)
    }

    /// Shared Gated Residual collapse stage: group zero-centred RMSNorm -> `(1/n_r) W_d` ->
    /// SiLU -> `W_u` -> `gated_residual_collapse_f32`. Used by both per-sublayer wrappers
    /// (`block_inject = Some(...)`) and the model-level `hyper_connection_mixer` (`None`).
    fn hc_collapse(
        &mut self,
        mixer: FinalMixerWeights,
        block_inject: Option<crate::resident::Bf16Weight>,
    ) -> Result<()> {
        let (n_r, dim, low) = (self.d.hc_count, self.d.hidden, self.d.hc_lowrank);
        let norm = GroupNorm { d: &self.d, eps: self.cfg.rms_norm_eps };
        unsafe {
            norm.run(self.hc_stream.ptr(), mixer.hc_norm, self.hc_rhat.ptr_mut())?;
            bproj(self.hc_rhat.ptr(), mixer.mix_down, self.hc_low.ptr_mut())?;
            if let Some(inj) = block_inject {
                bproj(self.hc_rhat.ptr(), inj, self.hc_inject.ptr_mut())?;
            } else {
                // The final mixer has no injection branch; do not leak layer N-1's scale.
                rivoli_backend::hip::fill_u32(
                    self.hc_inject.ptr_mut().cast(),
                    0,
                    n_r * size_of::<f32>(),
                )?;
            }
        }
        device_sync()?;
        let low_bytes = self.hc_low.copy_out()?;
        let mut low_vals = f32s_le(&low_bytes).context("ragged hc_low readback")?;
        let inv_nr = 1.0f32 / n_r as f32;
        for v in &mut low_vals[..low] {
            *v = silu(*v * inv_nr);
        }
        self.hc_low.copy_in_at(0, as_le_bytes(&low_vals))?;
        unsafe {
            bproj(self.hc_low.ptr(), mixer.mix_up, self.hc_mix.ptr_mut())?;
            launch_gated_residual_collapse_f32(
                self.hc_rhat.ptr().cast(),
                self.hc_mix.ptr().cast(),
                self.hc_inject.ptr().cast(),
                n_r,
                dim,
                self.x_in.ptr_mut().cast(),
                self.hc_scale.ptr_mut().cast(),
                NULL_STREAM,
            )?;
        }
        Ok(())
    }

    /// Gated Residual read stage (TR Eq. 30-33, MOD:941-969).
    fn hc_read(&mut self, w: GatedResidualWeights) -> Result<Vec<f32>> {
        self.hc_collapse(mixer_of(w), Some(w.block_inject))?;
        device_sync()?;
        let sc_bytes = self.hc_scale.copy_out()?;
        f32s_le(&sc_bytes).context("ragged hc_scale readback")
    }

    /// Gated Residual write stage (TR Eq. 34): `R'_i = R_i + s_i * sub` on the pre-norm stream.
    fn hc_write(&mut self, scales: &[f32]) -> Result<()> {
        let (n_r, dim) = (self.d.hc_count, self.d.hidden);
        let stride = dim * size_of::<f32>();
        for (b, &s) in scales.iter().take(n_r).enumerate() {
            unsafe {
                launch_vaxpy(
                    self.hc_stream.ptr_mut().add(b * stride).cast(),
                    self.sub.ptr().cast(),
                    s,
                    dim,
                    NULL_STREAM,
                )?;
            }
        }
        Ok(())
    }

    /// PLE hashed n-gram injection at layer 1 (`qwen-architecture.md` §5, MOD:1150-1220).
    fn ple_inject(&mut self, tok: u32) -> Result<()> {
        self.ngram_hasher.step(tok, &mut self.ngram_rows);
        self.pin
            .ngram
            .gather_dequant(&self.ngram_rows, &mut self.ngram_host)?;
        self.ple_embed
            .copy_in_at(0, as_le_bytes(&self.ngram_host))?;

        let ple = self.pin.ple;
        let (n_r, stream_w) = (self.d.hc_count, self.d.hc_stream);
        let norm = GroupNorm { d: &self.d, eps: self.cfg.rms_norm_eps };
        unsafe {
            bproj(self.ple_embed.ptr(), ple.key_proj, self.ple_key.ptr_mut())?;
            bproj(self.ple_embed.ptr(), ple.value_proj, self.ple_val.ptr_mut())?;
            for (src, w, dst) in [
                (self.ple_key.ptr(), ple.norm_key, self.ple_norm_k.ptr_mut()),
                (
                    self.hc_stream.ptr(),
                    ple.norm_query,
                    self.ple_norm_q.ptr_mut(),
                ),
            ] {
                norm.run(src, w, dst)?;
            }
        }
        device_sync()?;

        let nk = f32s_le(&self.ple_norm_k.copy_out()?).context("ple norm_k readback")?;
        let nq = f32s_le(&self.ple_norm_q.copy_out()?).context("ple norm_q readback")?;
        let val = f32s_le(&self.ple_val.copy_out()?).context("ple val readback")?;
        let v_host = ple_gate_values(PleGate { nk: &nk, nq: &nq, val: &val }, n_r);
        self.ple_v.copy_in_at(0, as_le_bytes(&v_host))?;
        unsafe {
            norm.run(self.ple_v.ptr(), ple.norm_conv, self.ple_v_norm.ptr_mut())?;
        }
        device_sync()?;
        let v_norm = f32s_le(&self.ple_v_norm.copy_out()?).context("ple v_norm readback")?;
        let out_host = self.ple_dilated_conv(&v_host, &v_norm);
        self.ple_v.copy_in_at(0, as_le_bytes(&out_host))?;
        unsafe {
            launch_vadd(self.hc_stream.ptr_mut().cast(), self.ple_v.ptr().cast(), stream_w)?;
        }
        Ok(())
    }

    /// Dilated depthwise conv (kernel 4, dilation 3): taps `{t-9, t-6, t-3, t}` with `w[0..3]`,
    /// then shift rolling history left by 1 token and append `v_norm` at the newest slot.
    fn ple_dilated_conv(&mut self, v_host: &[f32], v_norm: &[f32]) -> Vec<f32> {
        let mut out_host = vec![0.0f32; self.d.hc_stream];
        let rows = ConvRows {
            v_host,
            v_norm,
            out_host: &mut out_host,
        };
        Self::ple_dilated_conv_into(&self.d, &self.ple_conv_w_host, &mut self.ple_conv_hist, rows);
        out_host
    }

    /// [`Self::ple_dilated_conv`] into a caller's row — the chunk path walks a tile's tokens
    /// through one reused buffer, which is the same history shift token by token.
    fn ple_dilated_conv_into(d: &Dims, w_host: &[f32], hist: &mut [f32], rows: ConvRows<'_>) {
        let ConvRows {
            v_host,
            v_norm,
            out_host,
        } = rows;
        let stream_w = d.hc_stream;
        let state_len = d.ple_conv_state_len; // 9
        let dil = d.ple_conv_dilation; // 3
        let taps = d.ple_conv_taps; // 4
        for c in 0..stream_w {
            let w_off = c * taps;
            // Oldest taps from history: index 0 is t-9, 3 is t-6, 6 is t-3; newest is current t.
            let mut acc = 0.0f32;
            for k in 0..(taps - 1) {
                let hist_row = k * dil;
                acc += w_host[w_off + k] * hist[hist_row * stream_w + c];
            }
            acc += w_host[w_off + (taps - 1)] * v_norm[c];
            out_host[c] = v_host[c] + silu(acc);
        }
        hist.copy_within(stream_w..state_len * stream_w, 0);
        hist[(state_len - 1) * stream_w..].copy_from_slice(v_norm);
    }

    /// MoE sublayer: sigmoid-gated shared expert + softmax top-10 renormalised FP8 routed experts.
    fn moe_sublayer(&mut self, l: usize) -> Result<()> {
        // One protection epoch per layer: all of this layer's resolved experts stay pinned until
        // their NULL_STREAM GEMVs have retired; only the next layer may evict them.
        self.pin.pool.begin_batch();
        self.moe_shared_and_router(l)?;
        let sum = self.moe_route(l)?;
        self.moe_routed_experts(l, sum)
    }

    /// Shared expert (bf16) scaled by `sigmoid(shared_expert_gate(x_in))` into `sub`, plus router
    /// logits before `x_in` is quantized in place for the routed experts.
    fn moe_shared_and_router(&mut self, l: usize) -> Result<()> {
        let moe = self.pin.layers[l].moe;
        let (hid, sh_inter) = (self.d.hidden, self.d.shared_inter);
        unsafe {
            bproj(self.x_in.ptr(), moe.shared_gate, self.sh_gate.ptr_mut())?;
            bproj(self.x_in.ptr(), moe.shared_up, self.sh_up.ptr_mut())?;
            launch_swiglu(
                self.sh_gate.ptr().cast(),
                self.sh_up.ptr().cast(),
                sh_inter,
                self.sh_gate.ptr_mut().cast(),
                NULL_STREAM,
            )?;
            bproj(self.sh_gate.ptr(), moe.shared_down, self.tmp_h.ptr_mut())?;
            bproj(
                self.x_in.ptr(),
                moe.shared_expert_gate,
                self.sh_gate_scalar.ptr_mut(),
            )?;
            bproj(self.x_in.ptr(), moe.router, self.router_logits.ptr_mut())?;
        }
        device_sync()?;

        let sg_bytes = self.sh_gate_scalar.copy_out()?;
        let sg_val = f32::from_le_bytes([sg_bytes[0], sg_bytes[1], sg_bytes[2], sg_bytes[3]]);
        let sg = 1.0f32 / (1.0f32 + (-sg_val).exp());
        unsafe {
            rivoli_backend::hip::fill_u32(self.sub.ptr_mut().cast(), 0, hid * size_of::<f32>())?;
            launch_vaxpy(self.sub.ptr_mut().cast(), self.tmp_h.ptr().cast(), sg, hid, NULL_STREAM)?;
        }
        Ok(())
    }

    /// Host softmax router (no bias) -> top-10 -> renormalisation sum (trap T15/T25).
    fn moe_route(&mut self, l: usize) -> Result<f32> {
        let (n_exp, top_k) = (self.d.n_experts, self.d.top_k);
        self.router_logits.copy_out_into(&mut self.router_host)?;
        for (chunk, dst) in self
            .router_host
            .chunks_exact(4)
            .zip(self.scores.iter_mut())
        {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        softmax(&mut self.scores[..n_exp]);
        topk_into(&self.scores[..n_exp], top_k, &mut self.sel);
        let sum: f32 = self.sel.iter().map(|&e| self.scores[e]).sum();
        super::engine::check_router_sum(l, top_k, sum)?;
        Ok(sum)
    }

    /// Stream & execute each selected FP8 block-128 routed expert.
    /// `launch_gemv_fp8_bf16` does not quantize its activation; quantize `x_in` once in place
    /// AFTER the bf16 shared expert and router have finished reading it, and quantize each
    /// expert's SwiGLU output before `slot.down`.
    fn moe_routed_experts(&mut self, l: usize, sum: f32) -> Result<()> {
        let (hid, moe_inter) = (self.d.hidden, self.d.moe_inter);
        unsafe {
            act_quant_f8_inplace(self.x_in.ptr_mut(), hid)?;
        }
        for idx in 0..self.sel.len() {
            let e = self.sel[idx];
            let weight = super::engine::normalized_weight(self.scores[e], sum);
            let slot = self.pin.pool.resolve(l, e)?;
            unsafe {
                fp8_proj(self.x_in.ptr(), slot.gate, self.exp_gate.ptr_mut())?;
                fp8_proj(self.x_in.ptr(), slot.up, self.exp_up.ptr_mut())?;
                launch_swiglu(
                    self.exp_gate.ptr().cast(),
                    self.exp_up.ptr().cast(),
                    moe_inter,
                    self.exp_gate.ptr_mut().cast(),
                    NULL_STREAM,
                )?;
                act_quant_f8_inplace(self.exp_gate.ptr_mut(), moe_inter)?;
                fp8_proj(self.exp_gate.ptr(), slot.down, self.exp_out.ptr_mut())?;
                launch_vaxpy(
                    self.sub.ptr_mut().cast(),
                    self.exp_out.ptr().cast(),
                    weight,
                    hid,
                    NULL_STREAM,
                )?;
            }
        }
        Ok(())
    }

    /// Final 4→1 `hyper_connection_mixer` collapse (no `model.norm`) followed by `lm_head`.
    fn head_tail(&mut self) -> Result<()> {
        let t = std::time::Instant::now();
        self.hc_collapse(self.pin.final_mixer, None)?;
        unsafe {
            bproj(self.x_in.ptr(), self.pin.lm_head, self.logits.ptr_mut())?;
        }
        self.stepped = true;
        self.prof.lap(crate::telemetry::Phase::Head, t);
        Ok(())
    }
}

/// One tile of GDN rows: the layer's weights and persistent state plus the chunk scratch the
/// batched projections write. A struct rather than eight arguments, on `GdnBufs`' argument —
/// every pointer here is a device buffer and no two are interchangeable by type.
struct GdnTile<'a> {
    d: &'a Dims,
    eps: f32,
    w: GdnWeights,
    st: &'a mut GdnState,
    bufs: &'a mut PrefillBufs,
    /// `[rows][hidden]` f32 — the tile's activations (the GR read's output).
    x: *const u8,
    /// `[rows][hidden]` f32 — the tile's attention output.
    out: *mut u8,
    rows: usize,
}

/// Run one tile of GDN rows: the four input projections batched over the tile, then the short
/// conv, the recurrence and the gated head norm **per row in order** (they carry the layer's
/// recurrent state), then `out_proj` batched over the tile's head-normed rows.
///
/// # Safety
/// `t.x` and `t.out` are `rows · hidden` f32 in the chunk's activation buffers, non-aliasing,
/// and every weight pointer in `t.w` is live at its documented shape.
impl GdnTile<'_> {
    /// One row's short conv, GDN recurrence and gated output norm: decode's own three
    /// launches at the tile row's offset. The recurrence walks rows in order, so its state
    /// chain is the token order.
    ///
    /// # Safety
    /// The tile's buffers are `rows`-row sized and `r < rows`; this tile's projections have
    /// already written `gdn_qkv`, `gdn_z`, `gdn_a` and `gdn_b`.
    unsafe fn row(&mut self, r: usize) -> Result<()> {
        let d = self.d;
        let f = size_of::<f32>();
        let (qkv_w, val_w) = (d.gdn_qkv_width, d.gdn_val_width);
        let key_bytes = d.gdn_key_width * f;
        // The head geometry, named once: the row-batched tile and `gdn::run_recurrence` pass the
        // same newtypes, and naming them here is what keeps this call from being a copy of it.
        let (qk, vh) = (HeadCount(d.gdn_qk_heads), HeadCount(d.gdn_v_heads));
        let (dk, dv) = (HeadDim(d.gdn_dk), HeadDim(d.gdn_dv));
        let b = &mut *self.bufs;
        unsafe {
            let conv = b.gdn_conv.ptr_mut().add(r * qkv_w * f);
            launch_short_conv_silu_f32(
                b.gdn_qkv.ptr().add(r * qkv_w * f).cast(),
                self.w.conv1d,
                qkv_w,
                d.gdn_conv_taps,
                self.st.conv_win.ptr_mut().cast(),
                conv.cast(),
                NULL_STREAM,
            )?;
            let bufs = GdnBufs {
                q: conv.cast(),
                k: conv.add(key_bytes).cast(),
                v: conv.add(2 * key_bytes).cast(),
                a: b.gdn_a.ptr().add(r * d.gdn_v_heads * f).cast(),
                b: b.gdn_b.ptr().add(r * d.gdn_v_heads * f).cast(),
                a_log: self.w.a_log,
                dt_bias: self.w.dt_bias,
            };
            launch_gdn_recurrent_f32(
                bufs,
                qk,
                vh,
                dk,
                dv,
                self.st.state.ptr_mut().cast(),
                b.gdn_o.ptr_mut().add(r * val_w * f).cast(),
                NULL_STREAM,
            )?;
            launch_rmsnorm_gate_heads_f32(
                b.gdn_o.ptr().add(r * val_w * f).cast(),
                b.gdn_z.ptr().add(r * val_w * f).cast(),
                self.w.norm,
                HeadCount(d.gdn_v_heads),
                HeadDim(d.gdn_dv),
                self.eps,
                b.gdn_onorm.ptr_mut().add(r * val_w * f).cast(),
                NULL_STREAM,
            )
        }
    }
}

unsafe fn gdn_tile(mut t: GdnTile<'_>) -> Result<()> {
    let (d, rows) = (t.d, t.rows);
    let (hid, qkv_w, val_w) = (d.hidden, d.gdn_qkv_width, d.gdn_val_width);
    // SAFETY: every buffer below is `rows`-row sized (see `ChunkGeom`), `t.x` holds `rows`
    // readable rows and `t.out` `rows` writable ones.
    unsafe {
        let b = &mut *t.bufs;
        launch_gemm_bf16_rows(
            t.x.cast(),
            t.w.in_proj_qkv.packed,
            b.gdn_qkv.ptr_mut().cast(),
            rows,
            qkv_w,
            hid,
            NULL_STREAM,
        )?;
        launch_gemm_bf16_rows(
            t.x.cast(),
            t.w.in_proj_z.packed,
            b.gdn_z.ptr_mut().cast(),
            rows,
            val_w,
            hid,
            NULL_STREAM,
        )?;
        for (w, dst, n) in [
            (t.w.in_proj_a, b.gdn_a.ptr_mut(), d.gdn_v_heads),
            (t.w.in_proj_b, b.gdn_b.ptr_mut(), d.gdn_v_heads),
        ] {
            launch_gemm_bf16_rows(t.x.cast(), w.packed, dst.cast(), rows, n, hid, NULL_STREAM)?;
        }
    }
    for r in 0..rows {
        // SAFETY: `r < rows`, and the projections above wrote this row's inputs.
        unsafe { t.row(r)? };
    }
    // SAFETY: `gdn_onorm` holds `rows` normed rows and `t.out` `rows` writable ones.
    unsafe {
        launch_gemm_bf16_rows(
            t.bufs.gdn_onorm.ptr().cast(),
            t.w.out_proj.packed,
            t.out.cast(),
            rows,
            hid,
            val_w,
            NULL_STREAM,
        )
    }
}

#[derive(Default)]
pub(super) struct PrefillTimes {
    ple: std::time::Duration,
    gr: std::time::Duration,
    gdn: std::time::Duration,
    qsa: std::time::Duration,
    moe: std::time::Duration,
}

impl PrefillTimes {
    pub(super) fn report(&self) {
        tracing::info!(
            "PREFILL BREAKDOWN: ple={:.2}s gr={:.2}s gdn={:.2}s qsa={:.2}s moe={:.2}s",
            self.ple.as_secs_f64(),
            self.gr.as_secs_f64(),
            self.gdn.as_secs_f64(),
            self.qsa.as_secs_f64(),
            self.moe.as_secs_f64()
        );
    }
}

/// One layer's chunked-prefill call: the layer, the chunk's base position, its tokens, and the
/// phase clock the stages charge.
pub(super) struct PrefillCall<'a> {
    pub l: usize,
    pub base: usize,
    pub tokens: &'a [u32],
    pub times: &'a mut PrefillTimes,
}

impl QwenEngine<'_> {
    /// One chunk's layer-major walk for layer `l`: GR read, attention, GR write, GR read, MoE,
    /// GR write — the chunk's rows in that order, so every routed expert of the layer is
    /// resolved once for all of its rows instead of once per row.
    pub(super) fn prefill_layer(&mut self, call: PrefillCall<'_>) -> Result<()> {
        let PrefillCall { l, base, tokens, times } = call;
        let t = std::time::Instant::now();
        if l == self.d.ple_host {
            self.ple_inject_chunk(tokens)?;
        }
        times.ple += t.elapsed();
        self.prefill_attention(PrefillCall { l, base, tokens, times: &mut *times })?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::Attention)?;
        self.prefill_moe(PrefillCall { l, base, tokens, times })
    }

    /// One chunk's attention stage: the GR read, each [`PREFILL_ROWS`] tile's GDN or QSA plus
    /// that tile's GR write, then the stage's GR write.
    fn prefill_attention(&mut self, call: PrefillCall<'_>) -> Result<()> {
        let PrefillCall { l, base, tokens, times } = call;
        let n = tokens.len();
        let attn_hc = self.pin.layers[l].attn_hc;
        let attn_w = self.pin.layers[l].attn;
        let t = std::time::Instant::now();
        self.gr_read_chunk(mixer_of(attn_hc), Some(attn_hc.block_inject), n)?;
        times.gr += t.elapsed();
        for t0 in (0..n).step_by(PREFILL_ROWS) {
            let tile = Tile::at(t0, n);
            let rows = tile.rows;
            let (x_ptr, out_ptr) = (self.chunk.x_in.ptr(), self.chunk.sub_tile.ptr_mut());
            match (attn_w, &mut self.layers[l]) {
                (AttnWeights::Gdn(w), LayerState::Gdn(st)) => {
                    let t = std::time::Instant::now();
                    let tile = GdnTile {
                        d: &self.d,
                        eps: self.cfg.rms_norm_eps as f32,
                        w,
                        st,
                        bufs: &mut self.chunk,
                        x: unsafe { x_ptr.add(t0 * self.d.hidden * size_of::<f32>()) },
                        out: out_ptr,
                        rows,
                    };
                    // SAFETY: the tile's pointers are the chunk's `x_in` and `sub_tile` rows.
                    unsafe { gdn_tile(tile) }?;
                    times.gdn += t.elapsed();
                }
                (AttnWeights::Qsa(w), LayerState::Qsa(st)) => {
                    let t = std::time::Instant::now();
                    let row_bytes = self.d.hidden * size_of::<f32>();
                    let io = QsaTileIo {
                        x_dev: unsafe { x_ptr.add(t0 * row_bytes).cast() },
                        out_dev: out_ptr.cast(),
                        stream: NULL_STREAM,
                    };
                    // SAFETY: the tile's input and output are contiguous `rows · hidden` f32
                    // rows in the chunk buffers; KV append and indexer order stay sequential.
                    let selections = unsafe {
                        st.step_tile(base + t0, rows, QsaTileCall { weights: w, io })?
                    };
                    ensure!(
                        selections.len() == rows,
                        "layer {l}: QSA tile returned {} selections for {rows} rows",
                        selections.len()
                    );
                    times.qsa += t.elapsed();
                }
                _ => bail!("layer {l}: mismatched attention weights and LayerState"),
            }
            let t = std::time::Instant::now();
            self.gr_write(tile, self.chunk.sub_tile.ptr())?;
            times.gr += t.elapsed();
        }
        Ok(())
    }

    /// One chunk's MoE stage: the MLP GR read, the shared and routed experts, then the GR write.
    fn prefill_moe(&mut self, call: PrefillCall<'_>) -> Result<()> {
        let PrefillCall { l, base, tokens, times } = call;
        let n = tokens.len();
        let mlp_hc = self.pin.layers[l].mlp_hc;
        let t = std::time::Instant::now();
        self.gr_read_chunk(mixer_of(mlp_hc), Some(mlp_hc.block_inject), n)?;
        times.gr += t.elapsed();
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::MoeInput)?;
        let t = std::time::Instant::now();
        self.moe_shared_tile(l, Tile { t0: 0, rows: n })?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::Shared)?;
        self.moe_tail(l, base, tokens)?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::MoeOutput)?;
        times.moe += t.elapsed();
        let t = std::time::Instant::now();
        self.gr_write(Tile { t0: 0, rows: n }, self.chunk.moe_out.ptr())?;
        times.gr += t.elapsed();
        Ok(())
    }

    /// One arbitrary tile's GR read, with the tile's outputs at the same chunk offset. The final
    /// head uses this for its single last row; full layers use `gr_read_chunk` below.
    fn gr_read_tile(
        &mut self,
        mixer: FinalMixerWeights,
        inject: Option<Bf16Weight>,
        tile: Tile,
    ) -> Result<()> {
        self.gr_norm(mixer, tile, 0)?;
        self.gr_mix(mixer, inject, tile.rows)?;
        self.gr_collapse(tile)
    }

    /// Gated Residual read stage over one chunk: the norm runs one [`PREFILL_ROWS`] tile per
    /// launch; `mix_down`, the host SiLU, `mix_up` and the collapse run once for all `rows`.
    fn gr_read_chunk(
        &mut self,
        mixer: FinalMixerWeights,
        inject: Option<Bf16Weight>,
        rows: usize,
    ) -> Result<()> {
        for t0 in (0..rows).step_by(PREFILL_ROWS) {
            self.gr_norm(mixer, Tile::at(t0, rows), t0)?;
        }
        self.gr_mix(mixer, inject, rows)?;
        self.gr_collapse(Tile { t0: 0, rows })
    }

    /// The tile's per-branch zero-centred RMSNorm. The collapse norms each branch separately,
    /// so flat row `r·hc + b` must read branch `b`'s weight; `hc_norm` is the `hc`-branch
    /// concatenation, and the cycle kernel's `row mod hc` selects `b` with no per-row copy.
    fn gr_norm(&mut self, mixer: FinalMixerWeights, tile: Tile, out0: usize) -> Result<()> {
        let (hc, hid) = (self.d.hc_count, self.d.hidden);
        let stream_row = self.d.hc_stream * size_of::<f32>();
        let eps = self.cfg.rms_norm_eps as f32;
        // SAFETY: `stream` holds `t0 + rows` rows of `hc_stream` floats, `hc_norm` is the
        // `hc_stream`-wide concatenation the cycle indexes, and `rhat` is `rows · hc_stream`
        // wide at `out0`.
        unsafe {
            cycle_norm(CycleNorm::new(
                CycleRows {
                    x: self.chunk.stream.ptr().add(tile.t0 * stream_row).cast(),
                    w: mixer.hc_norm,
                    y: self.chunk.rhat.ptr_mut().add(out0 * stream_row).cast(),
                    stream: NULL_STREAM,
                },
                CycleShape { rows: tile.rows * hc, n: hid, n_r: hc, eps },
            ))
        }
    }

    /// The tile's `mix_down` -> (optional) `block_inject` -> SiLU scale -> `mix_up`.
    fn gr_mix(&mut self, mixer: FinalMixerWeights, inject: Option<Bf16Weight>, rows: usize) -> Result<()> {
        let (hc, hid, low) = (self.d.hc_count, self.d.hidden, self.d.hc_lowrank);
        // SAFETY: `rhat` is `rows · hc_stream` wide; `low`/`inject`/`mix` are tile-sized; the
        // GEMMs read `hc · hidden` per row and write `low`, `hc`, and `hc · hidden` per row.
        unsafe {
            launch_gemm_bf16_rows(
                self.chunk.rhat.ptr().cast(),
                mixer.mix_down.packed,
                self.chunk.low.ptr_mut().cast(),
                rows,
                low,
                hc * hid,
                NULL_STREAM,
            )?;
            match inject {
                Some(inj) => launch_gemm_bf16_rows(
                    self.chunk.rhat.ptr().cast(),
                    inj.packed,
                    self.chunk.inject.ptr_mut().cast(),
                    rows,
                    hc,
                    hc * hid,
                    NULL_STREAM,
                )?,
                None => fill_u32(
                    self.chunk.inject.ptr_mut().cast(),
                    0,
                    rows * hc * size_of::<f32>(),
                )?,
            }
        }
        // Decode applies SiLU on the host (`hc_collapse`), and OCML's exp differs from the
        // host's by one ULP on real rows. Do the SAME operation here, once per chunk, never a
        // per-token round trip: raw mix_down comes back, `silu(v / hc)` goes back, then mix_up.
        device_sync()?;
        let n = rows * low;
        self.chunk
            .low
            .copy_out_prefix(&mut self.chunk_host.low_bytes, n * size_of::<f32>())?;
        f32_from_le(
            &self.chunk_host.low_bytes,
            &mut self.chunk_host.low[..n],
        )?;
        let inv = 1.0f32 / hc as f32;
        for v in &mut self.chunk_host.low[..n] {
            *v = silu(*v * inv);
        }
        self.chunk
            .low
            .copy_in_at(0, as_le_bytes(&self.chunk_host.low[..n]))?;
        unsafe {
            launch_gemm_bf16_rows(
                self.chunk.low.ptr().cast(),
                mixer.mix_up.packed,
                self.chunk.mix.ptr_mut().cast(),
                rows,
                hc * hid,
                low,
                NULL_STREAM,
            )
        }
    }

    /// The tile's collapse: `rhat`/`mix`/`inject` in, `x_in` and the branch scales out.
    fn gr_collapse(&mut self, tile: Tile) -> Result<()> {
        let (hc, hid) = (self.d.hc_count, self.d.hidden);
        let f = size_of::<f32>();
        // SAFETY: both offsets are inside their chunk buffers (`t0 + rows <= chunk`).
        let (x_dst, scale_dst) = unsafe {
            (
                self.chunk.x_in.ptr_mut().add(tile.t0 * hid * f),
                self.chunk.scale.ptr_mut().add(tile.t0 * hc * f),
            )
        };
        // SAFETY: `rhat`/`mix`/`inject` are tile-sized; `x_dst`/`scale_dst` are the tile's
        // slices of the chunk-sized destinations; none of the four aliases another.
        unsafe {
            launch_gated_residual_collapse_rows_f32(
                self.chunk.rhat.ptr().cast(),
                self.chunk.mix.ptr().cast(),
                self.chunk.inject.ptr().cast(),
                tile.rows,
                hc,
                hid,
                x_dst.cast(),
                scale_dst.cast(),
                NULL_STREAM,
            )
        }
    }

    /// Gated Residual write stage over one tile: `stream[r][b] += scale[r][b] · sub[r]`.
    ///
    /// `sub` is the tile's first row in its own buffer. One launch over the tile's `rows · hc`
    /// stream rows; the kernel selects activation row `row / hc`, so the replication the
    /// row-batched `vaxpy` needed is gone and the multiply-add is still the unfused one decode's
    /// `hc` single-row launches perform.
    fn gr_write(&mut self, tile: Tile, sub: *const u8) -> Result<()> {
        let (hc, hid) = (self.d.hc_count, self.d.hidden);
        let f = size_of::<f32>();
        let stream_row = self.d.hc_stream * f;
        // SAFETY: the tile's `rows · hc` stream rows start at `t0`, `sub` holds the tile's
        // `rows` activation rows, and `scale` holds the `rows · hc` scales the collapse wrote.
        unsafe {
            launch_gated_residual_write_rows(
                self.chunk.stream.ptr_mut().add(tile.t0 * stream_row).cast(),
                sub.cast(),
                self.chunk.scale.ptr().add(tile.t0 * hc * f).cast(),
                tile.rows,
                hc,
                hid,
                NULL_STREAM,
            )
        }
    }

    /// The shared expert and the router logits of one tile: the sigmoid gate's SCALAR logit is
    /// left on the device for the chunk-wide sigmoid, so a tile needs no host round-trip.
    fn moe_shared_tile(&mut self, l: usize, tile: Tile) -> Result<()> {
        let moe = self.pin.layers[l].moe;
        let (hid, inter) = (self.d.hidden, self.d.shared_inter);
        let f = size_of::<f32>();
        let x = unsafe { self.chunk.x_in.ptr().add(tile.t0 * hid * f) };
        // SAFETY: the tile's `x_in` rows are readable, and `sel_gate`/`sel_up` hold
        // `tile.rows · shared_inter` floats each — the shared expert's own scratch, distinct from
        // the routed experts' gathered group which runs after every tile.
        unsafe {
            let (gate, up) = (self.chunk.sel_gate.ptr_mut(), self.chunk.sel_up.ptr_mut());
            for (w, dst) in [(moe.shared_gate, gate), (moe.shared_up, up)] {
                launch_gemm_bf16_rows(
                    x.cast(),
                    w.packed,
                    dst.cast(),
                    tile.rows,
                    inter,
                    hid,
                    NULL_STREAM,
                )?;
            }
            launch_swiglu(gate.cast(), up.cast(), tile.rows * inter, gate.cast(), NULL_STREAM)?;
            let down = self.chunk.tmp_h.ptr_mut().add(tile.t0 * hid * f);
            let sg = self.chunk.sg.ptr_mut().add(tile.t0 * f);
            launch_gemm_bf16_rows(
                gate.cast(),
                moe.shared_down.packed,
                down.cast(),
                tile.rows,
                hid,
                inter,
                NULL_STREAM,
            )?;
            launch_gemm_bf16_rows(
                x.cast(),
                moe.shared_expert_gate.packed,
                sg.cast(),
                tile.rows,
                1,
                hid,
                NULL_STREAM,
            )?;
        }
        Ok(())
    }

    /// The chunk-wide half of the MoE: the shared expert's sigmoid, the router and its top-k,
    /// `x_in`'s one FP8 quantization, the routed experts, and the rank combine.
    fn moe_tail(&mut self, l: usize, base: usize, tokens: &[u32]) -> Result<()> {
        let rows = tokens.len();
        let (hid, top_k) = (self.d.hidden, self.d.top_k);
        let f = size_of::<f32>();
        let bytes = rows * f;
        device_sync()?;
        self.chunk.sg.copy_out_prefix(&mut self.chunk_host.sg_bytes, bytes)?;
        let sg = &mut self.chunk_host.sg[..rows];
        f32_from_le(&self.chunk_host.sg_bytes, sg)?;
        for v in sg.iter_mut() {
            *v = 1.0f32 / (1.0f32 + (-*v).exp());
        }
        self.chunk.sg.copy_in_at(0, as_le_bytes(sg))?;

        self.route_chunk(l, tokens)?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::RouterProbs)?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::RouterWeights)?;
        // SAFETY: `x_in` holds `rows` live `hidden`-wide rows, quantized in place AFTER the
        // shared expert and the router have read them — decode's own order, so each routed
        // expert reads the value decode's single `act_quant` produces for that token.
        let x_src = self.chunk.x_in.ptr();
        let x_dst = self.chunk.x_in.ptr_mut();
        unsafe {
            launch_act_quant_f8_prefix(
                x_src.cast(),
                x_dst.cast(),
                rows,
                hid,
                hid,
                FP8_BLOCK,
                NULL_STREAM,
            )?;
        }
        self.moe_experts_chunk(l, base, rows)?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::ExpertDown)?;
        // SAFETY: `sub` is the shared expert's scaled output, `acc` the per-rank down
        // accumulator, `weights` the rank-ordered fold, `moe_out` a distinct destination.
        unsafe {
            fill_u32(self.chunk.sub.ptr_mut().cast(), 0, rows * hid * f)?;
            launch_vaxpy_rows(
                self.chunk.sub.ptr_mut().cast(),
                self.chunk.tmp_h.ptr().cast(),
                self.chunk.sg.ptr().cast(),
                rows,
                hid,
                NULL_STREAM,
            )?;
            #[cfg(feature = "pred-probe")]
            self.capture(base, tokens, super::probe::ProbeStage::GatedShared)?;
            launch_moe_combine_rows(
                self.chunk.sub.ptr().cast(),
                self.chunk.acc.ptr().cast(),
                self.chunk.weights.ptr().cast(),
                self.chunk.moe_out.ptr_mut().cast(),
                rows,
                hid,
                top_k,
                NULL_STREAM,
            )?;
        }
        Ok(())
    }

    /// Final 4→1 `hyper_connection_mixer` collapse and `lm_head` for the LAST prompt row.
    pub(super) fn head_tail_chunk(&mut self, last_row: usize) -> Result<()> {
        let t = std::time::Instant::now();
        let tile = Tile { t0: last_row, rows: 1 };
        self.gr_read_tile(self.pin.final_mixer, None, tile)?;
        self.lm_head_row(last_row)?;
        self.prof.lap(crate::telemetry::Phase::Head, t);
        self.stepped = true;
        Ok(())
    }

    /// `lm_head` over one `x_in` row, through the row-batched launcher at `rows = 1`.
    fn lm_head_row(&mut self, row: usize) -> Result<()> {
        let f = size_of::<f32>();
        let (vocab, hid) = (self.cfg.vocab, self.d.hidden);
        // SAFETY: `row` is a row of the chunk's `x_in` buffer.
        let x = unsafe { self.chunk.x_in.ptr().add(row * hid * f) };
        // SAFETY: `x` is row `row` of `x_in`; `lm_head` is `[vocab, hidden]`.
        unsafe {
            launch_gemm_bf16_rows(
                x.cast(),
                self.pin.lm_head.packed,
                self.logits.ptr_mut().cast(),
                1,
                vocab,
                hid,
                NULL_STREAM,
            )
        }
    }

    /// One token's PLE conv row, from the engine's own history and the tile's three staging
    /// rows. A method rather than a call with three borrowed arguments: the history, the
    /// widened weights and the staging rows are all fields of this engine, and only a
    /// field-split body borrows them disjointly.
    pub(super) fn ple_conv_row(&mut self, r: usize) {
        let n = self.d.hc_stream;
        let s = r * n;
        let hist = &mut self.ple_conv_hist;
        let (v_host, v_norm) = (
            &self.chunk_host.ple_v[s..s + n],
            &self.chunk_host.ple_vnorm[s..s + n],
        );
        let out = &mut self.chunk_host.ple_out[s..s + n];
        let rows = ConvRows { v_host, v_norm, out_host: out };
        Self::ple_dilated_conv_into(&self.d, &self.ple_conv_w_host, hist, rows);
    }

}

/// A Gated Residual wrapper's weights as the model-level collapse shape (the block-inject
/// branch travels separately, because the final mixer has none).
fn mixer_of(w: GatedResidualWeights) -> FinalMixerWeights {
    FinalMixerWeights {
        hc_norm: w.hc_norm,
        mix_down: w.mix_down,
        mix_up: w.mix_up,
    }
}
