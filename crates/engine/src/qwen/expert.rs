//! The routed experts' FP8 block-128 bodies, decode and prefill, and the two arithmetic steps
//! they share: the activation quantizer and the SwiGLU between `gate`/`up` and `down`.
//!
//! Both steps are the member's data, [`ExpertArith`] (`Dims::expert_arith`, from the member
//! table in `rivoli_artifact::qwen_config::member`), and both are free functions of it so
//! `crates/engine/tests/qwen_expert_chain.rs` scores the helpers themselves, through the
//! launch shapes of the two bodies below. It does not score the bodies' own lines: the buffers,
//! offsets and widths each call site passes (`moe_routed_experts`, `run_expert_group`) and the
//! `QwenEngine::expert_quantise` entry are held only by `tests/qwen-parity.sh` (the sibling)
//! until the member's doors open.

use super::engine::QwenEngine;
use crate::device::as_le_bytes;
use crate::resident::Fp8Weight;
use anyhow::Result;
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_artifact::qwen_config::member::ExpertArith;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    launch_act_quant_f8_amax_prefix, launch_act_quant_f8_prefix, launch_gemm_fp8_bf16_rows,
    launch_gemv_fp8_bf16, launch_silu_mul_bf16, launch_swiglu, launch_vaxpy,
};
use std::ffi::c_void;

/// The prefix quantisers' one parameter list (`launcher_family!`, `ActQuantPrefix`): `src`,
/// `dst`, `rows`, `row_stride`, `n`, `block`, `stream`.
type QuantLaunch =
    unsafe fn(*const f32, *mut f32, usize, usize, usize, usize, *mut c_void) -> Result<()>;

/// The gated combines' one parameter list (`launcher_family!`, `Gate`): `g`, `u`, `n`, `h`,
/// `stream`.
type GateLaunch = unsafe fn(*const f32, *const f32, usize, *mut f32, *mut c_void) -> Result<()>;

/// `launch` in place over `rows` contiguous `n`-wide rows at `FP8_BLOCK`, on the null stream.
///
/// # Safety
/// `buf` holds `rows · n` live readable/writable f32 on device.
unsafe fn quantise_by(launch: QuantLaunch, buf: *mut u8, rows: usize, n: usize) -> Result<()> {
    unsafe { launch(buf.cast_const().cast(), buf.cast(), rows, n, n, FP8_BLOCK, NULL_STREAM) }
}

/// `launch` in place over `n` elements, the gate buffer as output, on the null stream.
///
/// # Safety
/// `g` holds `n` live readable/writable f32 and `u` holds `n` live f32.
unsafe fn gate_by(launch: GateLaunch, g: *mut u8, u: *const u8, n: usize) -> Result<()> {
    unsafe { launch(g.cast_const().cast(), u.cast(), n, g.cast(), NULL_STREAM) }
}

/// In-place FP8 block-128 activation quantise-dequantise of `rows` contiguous `n`-wide rows
/// under `arith`'s scale rule, on the null stream — the input of every routed-expert FP8
/// projection.
///
/// # Safety
/// `buf` holds `rows · n` live readable/writable f32 on device.
pub unsafe fn expert_quantise(
    arith: ExpertArith,
    buf: *mut u8,
    rows: usize,
    n: usize,
) -> Result<()> {
    // Each arm hands its launcher to `quantise_by` by name: `kernel_coverage`'s liveness census
    // counts a launcher passed as a helper's first argument as its production caller, and one
    // picked into a variable first would read as uncalled.
    // SAFETY (both arms): forwarded from this function's contract.
    match arith {
        ExpertArith::Pow2Prescaled => unsafe {
            quantise_by(launch_act_quant_f8_prefix, buf, rows, n)
        },
        ExpertArith::AmaxDivBf16 => unsafe {
            quantise_by(launch_act_quant_f8_amax_prefix, buf, rows, n)
        },
    }
}

/// The routed experts' SwiGLU under `arith`, in place on the null stream: `g = swiglu(g, u)`
/// over `n` elements. Both kernels read `g[i]` and `u[i]` and write only element `i`, so the
/// output may be the gate buffer.
///
/// # Safety
/// `g` holds `n` live readable/writable f32 and `u` holds `n` live f32.
pub unsafe fn expert_swiglu(arith: ExpertArith, g: *mut u8, u: *const u8, n: usize) -> Result<()> {
    // Launchers handed over by name, for the census reason `expert_quantise` gives.
    // SAFETY (both arms): forwarded from this function's contract.
    match arith {
        ExpertArith::Pow2Prescaled => unsafe { gate_by(launch_swiglu, g, u, n) },
        ExpertArith::AmaxDivBf16 => unsafe { gate_by(launch_silu_mul_bf16, g, u, n) },
    }
}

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
    /// The routed experts' FIRST quantise, of `x_in` (`rows` contiguous `n`-wide rows), under
    /// this member's arithmetic. The second, of each expert's SwiGLU output, calls
    /// [`expert_quantise`] directly: the two inputs differ in kind (`x_in` is the residual
    /// collapse's f32, the SwiGLU output is what the SwiGLU kernel stores), so this one entry is
    /// where anything owed to the first input alone belongs.
    ///
    /// # Safety
    /// `buf` holds `rows · n` live readable/writable f32 on device.
    pub(super) unsafe fn expert_quantise(&self, buf: *mut u8, rows: usize, n: usize) -> Result<()> {
        unsafe { expert_quantise(self.d.expert_arith, buf, rows, n) }
    }

    /// Stream & execute each selected FP8 block-128 routed expert.
    /// `launch_gemv_fp8_bf16` does not quantize its activation; quantize `x_in` once in place
    /// AFTER the bf16 shared expert and router have finished reading it, and quantize each
    /// expert's SwiGLU output before `slot.down`.
    pub(super) fn moe_routed_experts(&mut self, l: usize, sum: f32) -> Result<()> {
        let (hid, moe_inter, arith) = (self.d.hidden, self.d.moe_inter, self.d.expert_arith);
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
                expert_swiglu(arith, gate_dst, self.exp_up.ptr(), moe_inter)?;
                expert_quantise(arith, gate_dst, 1, moe_inter)?;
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
        let (hid, inter, arith) = (self.d.hidden, self.d.moe_inter, self.d.expert_arith);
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
            expert_swiglu(arith, gate_dst, self.chunk.sel_up.ptr(), n * inter)?;
            expert_quantise(arith, gate_dst, n, inter)?;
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
