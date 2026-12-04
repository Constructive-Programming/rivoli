//! GatedDeltaNet (GDN) sublayer for Qwen3.8-Flash-Next's 36 `linear_attention` layers.
//!
//! Uses the exact S3-anchored launchers:
//! - `launch_short_conv_silu_f32` over the fused `[Q(2048) | K(2048) | V(6144)]` projection
//!   (kernel 4, newest tap last, SiLU after conv — trap T2/T3).
//! - `launch_gdn_recurrent_f32` with `GdnBufs`, asymmetric `16` QK / `48` V heads, `[key][value]`
//!   f32 state, fused softplus decay and sigmoid write gate (trap T17/T18/T20).
//! - `launch_rmsnorm_gate_heads_f32` with ones-centred `norm.weight` and sigmoid output gate
//!   `in_proj_z` (trap T1/T5/T22).

use super::geometry::Dims;
use crate::device::DeviceBuf;
use crate::resident::{Bf16Weight, bproj};
use anyhow::Result;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    GdnBufs, HeadCount, HeadDim, fill_u32, launch_gdn_recurrent_f32,
    launch_rmsnorm_gate_heads_f32, launch_short_conv_silu_f32,
};

/// Resident device weights for one GatedDeltaNet layer.
#[derive(Clone, Copy)]
pub struct GdnWeights {
    /// `[10240, 2560]` bf16 — fused `[Q(2048) | K(2048) | V(6144)]`.
    pub in_proj_qkv: Bf16Weight,
    /// `[6144, 2560]` bf16 — output gate `z` (pre-sigmoid).
    pub in_proj_z: Bf16Weight,
    /// `[48, 2560]` bf16 — decay projection `a`.
    pub in_proj_a: Bf16Weight,
    /// `[48, 2560]` bf16 — write-gate projection `b`.
    pub in_proj_b: Bf16Weight,
    /// `[10240, 4]` widened f32 depthwise conv kernel (newest tap last).
    pub conv1d: *const f32,
    /// `[48]` widened f32 per-V-head decay rate.
    pub a_log: *const f32,
    /// `[48]` widened f32 per-V-head decay bias.
    pub dt_bias: *const f32,
    /// `[128]` widened f32 ones-centred output norm weight (trap T1: bare `w * xhat`).
    pub norm: *const f32,
    /// `[2560, 6144]` bf16 output projection.
    pub out_proj: Bf16Weight,
}

/// Persistent per-layer device state for one GDN layer.
pub struct GdnState {
    /// `[v_heads][dk][dv]` f32, `[key][value]` axis order (trap T18).
    pub state: DeviceBuf,
    /// `[gdn_qkv_width][taps]` f32 pre-conv, pre-SiLU rolling window.
    pub conv_win: DeviceBuf,
    state_floats: usize,
    conv_floats: usize,
}

impl GdnState {
    /// Allocate zeroed recurrent state and conv window for one GDN layer.
    pub fn new(d: &Dims) -> Result<Self> {
        let state_floats = d.gdn_v_heads * d.gdn_dk * d.gdn_dv;
        let conv_floats = d.gdn_qkv_width * d.gdn_conv_taps;
        let mut s = Self {
            state: DeviceBuf::new(state_floats * size_of::<f32>())?,
            conv_win: DeviceBuf::new(conv_floats * size_of::<f32>())?,
            state_floats,
            conv_floats,
        };
        s.reset()?;
        Ok(s)
    }

    /// Zero recurrent state and conv window between independent sequences.
    pub fn reset(&mut self) -> Result<()> {
        // SAFETY: both buffers are valid device allocations of their recorded float lengths.
        unsafe {
            fill_u32(
                self.state.ptr_mut().cast(),
                0,
                self.state_floats * size_of::<f32>(),
            )?;
            fill_u32(
                self.conv_win.ptr_mut().cast(),
                0,
                self.conv_floats * size_of::<f32>(),
            )?;
        }
        Ok(())
    }
}

/// Shared GDN per-token scratch buffers (reused across all 36 GDN layers).
pub struct GdnScratch {
    pub qkv: DeviceBuf,
    pub qkv_conv: DeviceBuf,
    pub z: DeviceBuf,
    pub a: DeviceBuf,
    pub b: DeviceBuf,
    pub o: DeviceBuf,
    pub onorm: DeviceBuf,
}

impl GdnScratch {
    pub fn new(d: &Dims) -> Result<Self> {
        let f = size_of::<f32>();
        Ok(Self {
            qkv: DeviceBuf::new(d.gdn_qkv_width * f)?,
            qkv_conv: DeviceBuf::new(d.gdn_qkv_width * f)?,
            z: DeviceBuf::new(d.gdn_val_width * f)?,
            a: DeviceBuf::new(d.gdn_v_heads * f)?,
            b: DeviceBuf::new(d.gdn_v_heads * f)?,
            o: DeviceBuf::new(d.gdn_val_width * f)?,
            onorm: DeviceBuf::new(d.gdn_val_width * f)?,
        })
    }
}

/// Per-token geometry, weights, and device I/O pointers for [`step_token`].
#[derive(Clone, Copy)]
pub struct GdnStep<'a> {
    pub d: &'a Dims,
    pub eps: f32,
    pub w: GdnWeights,
    pub x_dev: *const f32,
    pub out_dev: *mut f32,
}

/// Execute one GDN token step, writing `out_proj` (`hidden` f32) into `step.out_dev`.
///
/// # Safety
/// `step.x_dev` holds `hidden` readable f32, `step.out_dev` holds `hidden` writable f32
/// (non-aliasing), and all pointers in `step.w` are live device weights at their documented shapes.
pub unsafe fn step_token(
    step: GdnStep<'_>,
    st: &mut GdnState,
    sc: &mut GdnScratch,
) -> Result<()> {
    unsafe {
        project_inputs(step.x_dev, step.w, sc)?;
        launch_short_conv_silu_f32(
            sc.qkv.ptr().cast(),
            step.w.conv1d,
            step.d.gdn_qkv_width,
            step.d.gdn_conv_taps,
            st.conv_win.ptr_mut().cast(),
            sc.qkv_conv.ptr_mut().cast(),
            NULL_STREAM,
        )?;
        run_recurrence(step.d, step.w, st, sc)?;
        // Ones-centred gated head norm with sigmoid output gate (trap T1, T5, T22).
        launch_rmsnorm_gate_heads_f32(
            sc.o.ptr().cast(),
            sc.z.ptr().cast(),
            step.w.norm,
            HeadCount(step.d.gdn_v_heads),
            HeadDim(step.d.gdn_dv),
            step.eps,
            sc.onorm.ptr_mut().cast(),
            NULL_STREAM,
        )?;
        bproj(sc.onorm.ptr(), step.w.out_proj, step.out_dev.cast())?;
    }
    Ok(())
}

/// Project `x_dev` into fused QKV, output gate `z`, decay `a`, and write gate `b`.
unsafe fn project_inputs(x_dev: *const f32, w: GdnWeights, sc: &mut GdnScratch) -> Result<()> {
    let x = x_dev.cast::<u8>();
    unsafe {
        bproj(x, w.in_proj_qkv, sc.qkv.ptr_mut())?;
        bproj(x, w.in_proj_z, sc.z.ptr_mut())?;
        bproj(x, w.in_proj_a, sc.a.ptr_mut())?;
        bproj(x, w.in_proj_b, sc.b.ptr_mut())?;
    }
    Ok(())
}

/// Split the convolved QKV buffer into `[Q | K | V]` and run the GDN recurrent step (trap T3/T18).
unsafe fn run_recurrence(
    d: &Dims,
    w: GdnWeights,
    st: &mut GdnState,
    sc: &mut GdnScratch,
) -> Result<()> {
    let key_bytes = d.gdn_key_width * size_of::<f32>();
    unsafe {
        let q_ptr = sc.qkv_conv.ptr().cast::<f32>();
        let k_ptr = sc.qkv_conv.ptr().add(key_bytes).cast::<f32>();
        let v_ptr = sc.qkv_conv.ptr().add(2 * key_bytes).cast::<f32>();
        let bufs = GdnBufs {
            q: q_ptr,
            k: k_ptr,
            v: v_ptr,
            a: sc.a.ptr().cast(),
            b: sc.b.ptr().cast(),
            a_log: w.a_log,
            dt_bias: w.dt_bias,
        };
        launch_gdn_recurrent_f32(
            bufs,
            HeadCount(d.gdn_qk_heads),
            HeadCount(d.gdn_v_heads),
            HeadDim(d.gdn_dk),
            HeadDim(d.gdn_dv),
            st.state.ptr_mut().cast(),
            sc.o.ptr_mut().cast(),
            NULL_STREAM,
        )
    }
}
