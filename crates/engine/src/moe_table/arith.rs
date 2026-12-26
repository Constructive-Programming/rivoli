//! The two arithmetic steps an fp8 MLP runs between its projections: the activation quantiser and
//! the SwiGLU between `gate`/`up` and `down`.
//!
//! Both steps are the checkpoint's data, [`ExpertArith`], and both are free functions of it so
//! `crates/engine/tests/qwen_expert_chain.rs` scores the helpers themselves, through the launch
//! shapes of [`super::decode`] and [`super::tile`]. It does not score those bodies' own lines:
//! the buffers, offsets and widths each call site passes are held by the parity gates,
//! `tests/qwen-parity.sh` and `tests/qwen4-moe-parity.sh`.

use crate::resident::Shape;
use anyhow::Result;
use rivoli_artifact::quant::{ExpertArith, FP8_BLOCK};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    launch_act_quant_f8_amax_prefix, launch_act_quant_f8_prefix, launch_bf16_scale_inplace_f32,
    launch_silu_mul_bf16, launch_silu_mul_clamped_bf16, launch_swiglu, launch_swiglu_clamped_bf16,
};
use std::ffi::c_void;

/// The prefix quantisers' one parameter list (`launcher_family!`, `ActQuantPrefix`): `src`,
/// `dst`, `rows`, `row_stride`, `n`, `block`, `stream`.
type QuantLaunch =
    unsafe fn(*const f32, *mut f32, usize, usize, usize, usize, *mut c_void) -> Result<()>;

/// The gated combines' one parameter list (`launcher_family!`, `Gate`): `g`, `u`, `n`, `h`,
/// `stream`.
type GateLaunch = unsafe fn(*const f32, *const f32, usize, *mut f32, *mut c_void) -> Result<()>;

/// The clamped combines': [`GateLaunch`]'s with the clamp after `n`.
type ClampLaunch =
    unsafe fn(*const f32, *const f32, usize, f32, *mut f32, *mut c_void) -> Result<()>;

/// Activation rows on the device, quantised in place: `shape.nrow` contiguous rows of
/// `shape.i_dim` f32 from `buf`, one scale per `block` elements, launched on `stream`.
#[derive(Clone, Copy)]
pub struct DeviceRows {
    pub buf: *mut u8,
    pub shape: Shape,
    pub block: usize,
    pub stream: *mut c_void,
}

impl DeviceRows {
    /// `nrow` rows of `i_dim` from `buf` as fp8 matrices read them, on the null stream.
    pub(crate) fn fp8(buf: *mut u8, [nrow, i_dim]: [usize; 2]) -> Self {
        Self {
            buf,
            shape: Shape { i_dim, nrow },
            block: FP8_BLOCK,
            stream: NULL_STREAM,
        }
    }
}

/// `launch` in place over `rows`.
///
/// # Safety
/// `rows` is live readable/writable device memory.
unsafe fn quantise_by(launch: QuantLaunch, rows: DeviceRows) -> Result<()> {
    let (buf, Shape { i_dim, nrow }) = (rows.buf, rows.shape);
    unsafe {
        launch(
            buf.cast_const().cast(),
            buf.cast(),
            nrow,
            i_dim,
            i_dim,
            rows.block,
            rows.stream,
        )
    }
}

/// `launch` in place over every element of `g`, the gate buffer as output.
///
/// # Safety
/// `g` is live readable/writable device memory and `u` holds as many live f32.
unsafe fn gate_by(launch: GateLaunch, g: DeviceRows, u: *const u8) -> Result<()> {
    let (gate, n) = (g.buf, g.shape.nrow * g.shape.i_dim);
    unsafe { launch(gate.cast_const().cast(), u.cast(), n, gate.cast(), g.stream) }
}

/// [`gate_by`] for a combine that clamps its operands at `limit`.
///
/// # Safety
/// [`gate_by`]'s.
unsafe fn clamped_by(
    launch: ClampLaunch,
    (g, u): (DeviceRows, *const u8),
    limit: f32,
) -> Result<()> {
    let (gate, n) = (g.buf.cast::<f32>(), g.shape.nrow * g.shape.i_dim);
    unsafe { launch(gate.cast_const(), u.cast(), n, limit, gate, g.stream) }
}

/// The routed experts' quantise under `arith`, in place, for any input: where
/// the scale divides by the amax the rows are rounded to bf16 first (`rbf16(rbf16(x)·1)`), then
/// every arm runs [`expert_quantise_on_grid`].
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
        if arith.divides_by_amax() {
            launch_bf16_scale_inplace_f32(rows.buf.cast(), len, 1.0, rows.stream)?;
        }
        expert_quantise_on_grid(arith, rows)
    }
}

/// [`expert_quantise`] under first-party W8A8's rule for any fp8 weight's input: `x`,
/// `[nrow][i_dim]`, in place on `stream`, one scale per `block` elements.
///
/// # Safety
/// `x` is live readable/writable device f32 of that extent.
pub(crate) unsafe fn w8a8_quantise(
    x: *mut f32,
    (nrow, i_dim): (usize, usize),
    block: usize,
    stream: *mut c_void,
) -> Result<()> {
    let rows = DeviceRows {
        buf: x.cast(),
        shape: Shape { i_dim, nrow },
        block,
        stream,
    };
    // SAFETY: the caller's contract.
    unsafe { expert_quantise(ExpertArith::AmaxDivBf16, rows) }
}

/// FP8 activation quantise-dequantise of `rows` in place under `arith`'s scale rule, with no
/// rounding first. Precondition: on [`ExpertArith::AmaxDivBf16`] the input already holds bf16
/// values, as first-party's quantiser input does. [`expert_activation`] meets it: it quantises
/// the SwiGLU output, which `silu_mul_bf16` stores rounded to bf16.
///
/// # Safety
/// `rows` is live readable/writable device memory.
pub unsafe fn expert_quantise_on_grid(arith: ExpertArith, rows: DeviceRows) -> Result<()> {
    // Each arm hands its launcher to `quantise_by` by name: `kernel_coverage`'s liveness census
    // counts a launcher passed as a helper's first argument as its production caller, and one
    // picked into a variable first would read as uncalled.
    // SAFETY (both arms): forwarded from this function's contract.
    unsafe {
        if arith.divides_by_amax() {
            quantise_by(launch_act_quant_f8_amax_prefix, rows)
        } else {
            quantise_by(launch_act_quant_f8_prefix, rows)
        }
    }
}

/// The routed experts' SwiGLU under `arith`, in place: `g = swiglu(g, u)` over every element of
/// `g`. The kernels read `g[i]` and `u[i]` and write only element `i`, so the output may be the
/// gate buffer.
///
/// # Safety
/// `g` is live readable/writable device memory and `u` holds as many live f32.
pub unsafe fn expert_swiglu(arith: ExpertArith, g: DeviceRows, u: *const u8) -> Result<()> {
    // Launchers handed over by name, for the census reason `expert_quantise_on_grid` gives.
    // SAFETY (every arm): forwarded from this function's contract.
    match arith {
        ExpertArith::Pow2Prescaled => unsafe { gate_by(launch_swiglu, g, u) },
        ExpertArith::AmaxDivBf16 => unsafe { gate_by(launch_silu_mul_bf16, g, u) },
        ExpertArith::Pow2Clamped { limit } => unsafe {
            clamped_by(launch_swiglu_clamped_bf16, (g, u), limit)
        },
        ExpertArith::AmaxClamped { limit } => unsafe {
            clamped_by(launch_silu_mul_clamped_bf16, (g, u), limit)
        },
    }
}

/// What an fp8 down projection reads: [`expert_swiglu`] of the gate rows `g`, then
/// [`expert_quantise_on_grid`], in place in `g`.
///
/// # Safety
/// `g` is live readable/writable device memory and `u` holds as many live f32.
pub(crate) unsafe fn expert_activation(
    arith: ExpertArith,
    g: DeviceRows,
    u: *const u8,
) -> Result<()> {
    // SAFETY: the caller's contract.
    unsafe {
        expert_swiglu(arith, g, u)?;
        expert_quantise_on_grid(arith, g)
    }
}
