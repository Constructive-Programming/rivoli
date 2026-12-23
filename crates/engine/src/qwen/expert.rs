//! The routed experts' FP8 block-128 bodies, decode and prefill, and the two arithmetic steps
//! they share: the activation quantizer and the SwiGLU between `gate`/`up` and `down`.
//!
//! Both steps are the member's data, [`ExpertArith`] (`Dims::expert_arith`, from the member
//! table in `rivoli_artifact::qwen_config::member`), and both are free functions of it so
//! `crates/engine/tests/qwen_expert_chain.rs` scores the helpers themselves, through the
//! launch shapes of the two bodies below. It does not score the bodies' own lines: the buffers,
//! offsets and widths each call site passes (`moe_routed_experts`, `run_expert_group`) and the
//! `QwenEngine::expert_quantise` entry are held by the two parity gates,
//! `tests/qwen-parity.sh` and `tests/qwen4-moe-parity.sh`.

use super::engine::QwenEngine;
use crate::device::as_le_bytes;
use crate::resident::{Fp8Weight, Shape};
use anyhow::Result;
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_artifact::qwen_config::member::ExpertArith;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    launch_act_quant_f8_amax_prefix, launch_act_quant_f8_prefix, launch_bf16_scale_inplace_f32,
    launch_gemm_fp8_bf16_rows, launch_gemv_fp8_bf16, launch_silu_mul_bf16, launch_swiglu,
    launch_vaxpy,
};
use std::ffi::c_void;

/// The prefix quantisers' one parameter list (`launcher_family!`, `ActQuantPrefix`): `src`,
/// `dst`, `rows`, `row_stride`, `n`, `block`, `stream`.
type QuantLaunch =
    unsafe fn(*const f32, *mut f32, usize, usize, usize, usize, *mut c_void) -> Result<()>;

/// The gated combines' one parameter list (`launcher_family!`, `Gate`): `g`, `u`, `n`, `h`,
/// `stream`.
type GateLaunch = unsafe fn(*const f32, *const f32, usize, *mut f32, *mut c_void) -> Result<()>;

/// Activation rows on the device, quantised in place: `shape.nrow` contiguous rows of
/// `shape.i_dim` f32 from `buf`.
#[derive(Clone, Copy)]
pub struct DeviceRows {
    pub buf: *mut u8,
    pub shape: Shape,
}

/// `launch` in place over `rows` at `FP8_BLOCK`, on the null stream.
///
/// # Safety
/// `rows` is live readable/writable device memory.
unsafe fn quantise_by(launch: QuantLaunch, rows: DeviceRows) -> Result<()> {
    let (buf, Shape { i_dim, nrow }) = (rows.buf, rows.shape);
    unsafe { launch(buf.cast_const().cast(), buf.cast(), nrow, i_dim, i_dim, FP8_BLOCK, NULL_STREAM) }
}

/// `launch` in place over `n` elements, the gate buffer as output, on the null stream.
///
/// # Safety
/// `g` holds `n` live readable/writable f32 and `u` holds `n` live f32.
unsafe fn gate_by(launch: GateLaunch, g: *mut u8, u: *const u8, n: usize) -> Result<()> {
    unsafe { launch(g.cast_const().cast(), u.cast(), n, g.cast(), NULL_STREAM) }
}

/// The routed experts' quantise under `arith`, in place on the null stream, for any input: on
/// [`ExpertArith::AmaxDivBf16`] the rows are rounded to bf16 first (`rbf16(rbf16(x)·1)`), then
/// both arms run [`expert_quantise_on_grid`]; the sibling's launches are unchanged.
///
/// First-party's quantiser reads a bf16 tensor (the W8A8 anchor's path gate 6r is GREEN in every
/// vendored golden) and the engine's `x_in` is the residual collapse's unrounded f32, so `x_in`
/// takes this entry. The rounding writes `x_in` after its other readers: decode's
/// `moe_shared_and_router` runs before `moe_routed_experts`, and prefill's `moe_shared_tile` and
/// `route_chunk` before `moe_tail` quantises.
///
/// PROVISIONAL ruling on plan DE6 (coordinator, 2026-12-16): this makes the member's quantiser
/// exact on first-party's input, but the engine's residual is f32 where first-party's is bf16
/// end to end, so at model level the rounding can move the member toward first-party or away.
/// The plan's model-level measurement (rounding on/off paired dNLL with an A-vs-A control, and
/// the per-layer MoE-input tap against a first-party bf16 tap) is owed at member parity; the
/// alternative placement is upstream, in the residual collapse.
///
/// # Safety
/// `rows` is live readable/writable device memory.
pub unsafe fn expert_quantise(arith: ExpertArith, rows: DeviceRows) -> Result<()> {
    let len = rows.shape.nrow * rows.shape.i_dim;
    // SAFETY: forwarded from this function's contract; the rounding touches the same words.
    unsafe {
        if arith == ExpertArith::AmaxDivBf16 {
            launch_bf16_scale_inplace_f32(rows.buf.cast(), len, 1.0, NULL_STREAM)?;
        }
        expert_quantise_on_grid(arith, rows)
    }
}

/// FP8 block-128 activation quantise-dequantise of `rows` in place under `arith`'s scale rule,
/// on the null stream, with no rounding first. Precondition: on [`ExpertArith::AmaxDivBf16`] the
/// input already holds bf16 values, as first-party's quantiser input does. Both callers meet it:
/// each quantises the SwiGLU output (`moe_routed_experts`, `run_expert_group`), which
/// `silu_mul_bf16` stores rounded to bf16.
///
/// # Safety
/// `rows` is live readable/writable device memory.
pub unsafe fn expert_quantise_on_grid(arith: ExpertArith, rows: DeviceRows) -> Result<()> {
    // Each arm hands its launcher to `quantise_by` by name: `kernel_coverage`'s liveness census
    // counts a launcher passed as a helper's first argument as its production caller, and one
    // picked into a variable first would read as uncalled.
    // SAFETY (both arms): forwarded from this function's contract.
    match arith {
        ExpertArith::Pow2Prescaled => unsafe { quantise_by(launch_act_quant_f8_prefix, rows) },
        ExpertArith::AmaxDivBf16 => unsafe { quantise_by(launch_act_quant_f8_amax_prefix, rows) },
    }
}

/// The routed experts' SwiGLU under `arith`, in place on the null stream: `g = swiglu(g, u)`
/// over `n` elements. Both kernels read `g[i]` and `u[i]` and write only element `i`, so the
/// output may be the gate buffer.
///
/// # Safety
/// `g` holds `n` live readable/writable f32 and `u` holds `n` live f32.
pub unsafe fn expert_swiglu(arith: ExpertArith, g: *mut u8, u: *const u8, n: usize) -> Result<()> {
    // Launchers handed over by name, for the census reason `expert_quantise_on_grid` gives.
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
    /// [`expert_quantise`] under this member's arithmetic, over `rows` contiguous `n`-wide rows
    /// of `x_in`.
    ///
    /// # Safety
    /// `buf` holds `rows · n` live readable/writable f32 on device.
    pub(super) unsafe fn expert_quantise(&self, buf: *mut u8, rows: usize, n: usize) -> Result<()> {
        let shape = Shape { i_dim: n, nrow: rows };
        unsafe { expert_quantise(self.d.expert_arith, DeviceRows { buf, shape }) }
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
                let shape = Shape { i_dim: moe_inter, nrow: 1 };
                expert_quantise_on_grid(arith, DeviceRows { buf: gate_dst, shape })?;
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
            let shape = Shape { i_dim: inter, nrow: n };
            expert_quantise_on_grid(arith, DeviceRows { buf: gate_dst, shape })?;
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
