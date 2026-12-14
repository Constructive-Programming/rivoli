//! The routed experts' FP8 block-128 bodies, decode and prefill, and the two arithmetic steps
//! they share: the activation quantizer and the SwiGLU between `gate`/`up` and `down`.

use super::engine::QwenEngine;
use crate::device::as_le_bytes;
use crate::resident::Fp8Weight;
use anyhow::Result;
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    launch_act_quant_f8_prefix, launch_gemm_fp8_bf16_rows, launch_gemv_fp8_bf16, launch_swiglu,
    launch_vaxpy,
};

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

impl QwenEngine<'_> {
    /// In-place FP8 block-128 activation quantization of `rows` contiguous `n`-wide rows on the
    /// null stream — the input of every routed-expert FP8 projection.
    ///
    /// # Safety
    /// `buf` holds `rows · n` live readable/writable f32 on device.
    pub(super) unsafe fn expert_quantise(&self, buf: *mut u8, rows: usize, n: usize) -> Result<()> {
        unsafe {
            launch_act_quant_f8_prefix(buf.cast(), buf.cast(), rows, n, n, FP8_BLOCK, NULL_STREAM)
        }
    }

    /// The routed experts' SwiGLU on the null stream, in place: `g = silu(g) · u` over `n`
    /// elements. The kernel reads `g[i]` and `u[i]` and writes only element `i`, so the output
    /// may be the gate buffer.
    ///
    /// # Safety
    /// `g` holds `n` live readable/writable f32 and `u` holds `n` live f32.
    unsafe fn expert_swiglu(&self, g: *mut u8, u: *const u8, n: usize) -> Result<()> {
        unsafe { launch_swiglu(g.cast_const().cast(), u.cast(), n, g.cast(), NULL_STREAM) }
    }

    /// Stream & execute each selected FP8 block-128 routed expert.
    /// `launch_gemv_fp8_bf16` does not quantize its activation; quantize `x_in` once in place
    /// AFTER the bf16 shared expert and router have finished reading it, and quantize each
    /// expert's SwiGLU output before `slot.down`.
    pub(super) fn moe_routed_experts(&mut self, l: usize, sum: f32) -> Result<()> {
        let (hid, moe_inter) = (self.d.hidden, self.d.moe_inter);
        let x_in = self.x_in.ptr_mut();
        unsafe {
            self.expert_quantise(x_in, 1, hid)?;
        }
        for idx in 0..self.sel.len() {
            let e = self.sel[idx];
            let weight = super::engine::normalized_weight(self.scores[e], sum);
            let slot = self.pin.pool.resolve(l, e)?;
            let gate_dst = self.exp_gate.ptr_mut();
            unsafe {
                fp8_proj(self.x_in.ptr(), slot.gate, self.exp_gate.ptr_mut())?;
                fp8_proj(self.x_in.ptr(), slot.up, self.exp_up.ptr_mut())?;
                self.expert_swiglu(gate_dst, self.exp_up.ptr(), moe_inter)?;
                self.expert_quantise(gate_dst, 1, moe_inter)?;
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

    /// One expert's selected rows: gather, quantize, `gate`/`up` SwiGLU, quantize, `down`, scatter.
    pub(super) fn run_expert_group(
        &mut self,
        l: usize,
        _base: usize,
        group: (usize, &[(u32, u32)]),
    ) -> Result<()> {
        let (e, pairs) = group;
        let (hid, inter) = (self.d.hidden, self.d.moe_inter);
        let n = pairs.len();
        self.chunk.sel_idx.copy_in_at(0, as_le_bytes(pairs))?;
        self.moe_move(true, n)?;
        #[cfg(feature = "pred-probe")]
        if let Some(probe) = &mut self.prefill_probe {
            probe.capture_group_input(super::probe::GroupInput {
                layer: l,
                expert: e,
                base: _base,
                pairs,
                sel_x: &self.chunk.sel_x,
                hidden: hid,
            })?;
        }
        let slot = self.pin.pool.resolve(l, e)?;
        let gate_src = self.chunk.sel_gate.ptr();
        let gate_dst = self.chunk.sel_gate.ptr_mut();
        // SAFETY: `sel_x` holds `n` gathered `hidden`-wide rows. `moe_tail` has already
        // quantized the source `x_in` once for the whole chunk, exactly as decode does before
        // its expert loop; this gather must NOT quantize a second time. The weight grids are
        // the pool's resident slot.
        unsafe {
            for (w, out) in [
                (slot.gate, self.chunk.sel_gate.ptr_mut()),
                (slot.up, self.chunk.sel_up.ptr_mut()),
            ] {
                launch_gemm_fp8_bf16_rows(
                    self.chunk.sel_x.ptr().cast(),
                    w.packed,
                    w.scale,
                    out.cast(),
                    n,
                    inter,
                    hid,
                    FP8_BLOCK,
                    NULL_STREAM,
                )?;
            }
            self.expert_swiglu(gate_dst, self.chunk.sel_up.ptr(), n * inter)?;
            self.expert_quantise(gate_dst, n, inter)?;
            launch_gemm_fp8_bf16_rows(
                gate_src.cast(),
                slot.down.packed,
                slot.down.scale,
                self.chunk.sel_down.ptr_mut().cast(),
                n,
                hid,
                inter,
                FP8_BLOCK,
                NULL_STREAM,
            )?;
        }
        self.moe_move(false, n)
    }
}
