//! GatedDeltaNet (GDN) sublayer for Qwen3.8-Flash-Next's 36 `linear_attention` layers.
//!
//! Uses the exact S3-anchored launchers:
//! - `launch_short_conv_silu_f32` over the fused `[Q(2048) | K(2048) | V(6144)]` projection
//!   (kernel 4, newest tap last, SiLU after conv — trap T2/T3).
//! - `launch_gdn_recurrent_f32` with `GdnBufs`, asymmetric `16` QK / `48` V heads, `[key][value]`
//!   f32 state, fused softplus decay and sigmoid write gate (trap T17/T18/T20).
//! - `launch_rmsnorm_gate_heads_f32` with ones-centred `norm.weight` and sigmoid output gate
//!   `in_proj_z` (trap T1/T5/T22).

use super::geometry::{Dims, STEP_ROWS};
use crate::device::DeviceBuf;
use crate::resident::{Bf16Weight, bproj_rows};
use anyhow::{Context as _, Result, ensure};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    GdnBufs, HeadCount, HeadDim, fill_u32, launch_gdn_recurrent_f32, launch_rmsnorm_gate_heads_f32,
    launch_short_conv_silu_f32, memcpy_dtod_async,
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
    /// The four input projections above, one weight.
    pub in_proj: Bf16Weight,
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

/// What a GDN layer carries from token to token.
struct Carry {
    /// `[v_heads][dk][dv]` f32, `[key][value]` axis order (trap T18).
    state: DeviceBuf,
    /// `[gdn_qkv_width][taps]` f32 pre-conv, pre-SiLU rolling window.
    conv_win: DeviceBuf,
}

impl Carry {
    fn new(d: &Dims) -> Result<Self> {
        let f = size_of::<f32>();
        Ok(Self {
            state: DeviceBuf::new(d.gdn_v_heads * d.gdn_dk * d.gdn_dv * f)?,
            conv_win: DeviceBuf::new(d.gdn_qkv_width * d.gdn_conv_taps * f)?,
        })
    }

    /// Queue a copy of `from` into `self`.
    fn copy_from(&mut self, from: &Carry) -> Result<()> {
        for (dst, src) in [
            (&mut self.state, &from.state),
            (&mut self.conv_win, &from.conv_win),
        ] {
            // SAFETY: two live allocations of one length, ordered by the null stream.
            unsafe { memcpy_dtod_async(dst.ptr_mut(), src.ptr(), src.len(), NULL_STREAM)? };
        }
        Ok(())
    }
}

/// Persistent per-layer device state for one GDN layer.
pub struct GdnState {
    live: Carry,
    /// The carry after the FIRST row of the last multi-row step: that row is always kept, so every
    /// rollback starts here.
    first: Option<Carry>,
    /// `[STEP_ROWS][qkv | z | a | b]`, the stacked input projection of the last step's rows; a
    /// rollback replays the kept ones from it.
    proj: DeviceBuf,
}

impl GdnState {
    /// Allocate zeroed recurrent state and conv window for one GDN layer; `speculative` adds what
    /// [`Self::keep`] needs.
    pub fn new(d: &Dims, speculative: bool) -> Result<Self> {
        let mut s = Self {
            live: Carry::new(d)?,
            first: speculative.then(|| Carry::new(d)).transpose()?,
            proj: DeviceBuf::new(STEP_ROWS * proj_width(d) * size_of::<f32>())?,
        };
        s.reset()?;
        Ok(s)
    }

    /// Zero recurrent state and conv window between independent sequences.
    pub fn reset(&mut self) -> Result<()> {
        for buf in [&mut self.live.state, &mut self.live.conv_win] {
            let len = buf.len();
            // SAFETY: a live device allocation of `len` bytes.
            unsafe { fill_u32(buf.ptr_mut().cast(), 0, len)? };
        }
        Ok(())
    }

    /// Bring the carry back to what the first `kept` of the last step's rows leave. A no-op unless
    /// that step had more.
    ///
    /// # Safety
    /// `step` is the last [`step_rows`] call's, its weights still live.
    pub unsafe fn keep(
        &mut self,
        kept: usize,
        step: GdnStep<'_>,
        sc: &mut GdnScratch,
    ) -> Result<()> {
        ensure!(
            (1..=step.rows).contains(&kept),
            "cannot keep {kept} of {} rows",
            step.rows
        );
        if kept == step.rows {
            return Ok(());
        }
        let first = self
            .first
            .as_mut()
            .context("a GDN rollback without a saved carry")?;
        std::mem::swap(&mut self.live, first);
        for r in 1..kept {
            // SAFETY: the caller's contract; `proj` still holds the step's rows.
            unsafe { self.advance(step, r, sc)? };
        }
        Ok(())
    }

    /// Row `r`'s short conv and recurrence over `proj`: the carry moves one token, `sc.o` holds the
    /// row's heads.
    ///
    /// # Safety
    /// `step.w` is live and `proj` holds row `r`.
    unsafe fn advance(&mut self, step: GdnStep<'_>, r: usize, sc: &mut GdnScratch) -> Result<()> {
        // SAFETY: row `r` of the projection, whose four parts lie at the offsets below.
        unsafe {
            let row = self.proj.ptr().cast::<f32>().add(r * proj_width(step.d));
            let a = row.add(step.d.gdn_qkv_width + step.d.gdn_val_width);
            step_carry(
                step.d,
                step.w,
                GdnRow {
                    qkv: row,
                    a,
                    b: a.add(step.d.gdn_v_heads),
                    conv: sc.qkv_conv.ptr_mut().cast(),
                    o: sc.o.ptr_mut().cast(),
                },
                self,
            )
        }
    }
}

/// Width of the stacked input projection `[qkv | z | a | b]`.
pub(super) fn proj_width(d: &Dims) -> usize {
    d.gdn_qkv_width + d.gdn_val_width + 2 * d.gdn_v_heads
}

/// One token's operands of [`step_carry`]: its projections, and where its convolved QKV and its
/// heads go.
pub(super) struct GdnRow {
    pub qkv: *const f32,
    pub a: *const f32,
    pub b: *const f32,
    pub conv: *mut f32,
    pub o: *mut f32,
}

/// Shared GDN scratch buffers (reused across all GDN layers).
pub struct GdnScratch {
    pub qkv_conv: DeviceBuf,
    pub o: DeviceBuf,
    /// `[STEP_ROWS][gdn_val_width]`.
    pub onorm: DeviceBuf,
}

impl GdnScratch {
    pub fn new(d: &Dims) -> Result<Self> {
        let f = size_of::<f32>();
        Ok(Self {
            qkv_conv: DeviceBuf::new(d.gdn_qkv_width * f)?,
            o: DeviceBuf::new(d.gdn_val_width * f)?,
            onorm: DeviceBuf::new(STEP_ROWS * d.gdn_val_width * f)?,
        })
    }
}

/// Geometry, weights, and device I/O pointers for [`step_rows`].
#[derive(Clone, Copy)]
pub struct GdnStep<'a> {
    pub d: &'a Dims,
    pub eps: f32,
    pub w: GdnWeights,
    pub x_dev: *const f32,
    pub out_dev: *mut f32,
    pub rows: usize,
}

/// Execute `step.rows` consecutive tokens, writing their `out_proj` rows into `step.out_dev`. The
/// projections run once for all rows; the recurrence walks them in order.
///
/// # Safety
/// `step.x_dev` holds `rows · hidden` readable f32, `step.out_dev` as many writable f32
/// (non-aliasing), and all pointers in `step.w` are live device weights at their documented shapes.
pub unsafe fn step_rows(step: GdnStep<'_>, st: &mut GdnState, sc: &mut GdnScratch) -> Result<()> {
    let (d, rows) = (step.d, step.rows);
    ensure!(
        (1..=STEP_ROWS).contains(&rows),
        "{rows} rows in one GDN step"
    );
    unsafe {
        bproj_rows(step.x_dev.cast(), step.w.in_proj, st.proj.ptr_mut(), rows)?;
        for r in 0..rows {
            st.advance(step, r, sc)?;
            if r == 0 && rows > 1 {
                let first = st
                    .first
                    .as_mut()
                    .context("a multi-row GDN step without a rollback")?;
                first.copy_from(&st.live)?;
            }
            // Ones-centred gated head norm with sigmoid output gate (trap T1, T5, T22).
            launch_rmsnorm_gate_heads_f32(
                sc.o.ptr().cast(),
                st.proj
                    .ptr()
                    .cast::<f32>()
                    .add(r * proj_width(d) + d.gdn_qkv_width),
                step.w.norm,
                HeadCount(d.gdn_v_heads),
                HeadDim(d.gdn_dv),
                step.eps,
                sc.onorm.ptr_mut().cast::<f32>().add(r * d.gdn_val_width),
                NULL_STREAM,
            )?;
        }
        bproj_rows(sc.onorm.ptr(), step.w.out_proj, step.out_dev.cast(), rows)
    }
}

/// One token through the short conv and the recurrent step (trap T3/T18): the convolved QKV splits
/// into `[Q | K | V]`.
///
/// # Safety
/// `row`'s pointers are live at the widths of `d`, `conv` and `o` writable.
pub(super) unsafe fn step_carry(
    d: &Dims,
    w: GdnWeights,
    row: GdnRow,
    st: &mut GdnState,
) -> Result<()> {
    unsafe {
        launch_short_conv_silu_f32(
            row.qkv,
            w.conv1d,
            d.gdn_qkv_width,
            d.gdn_conv_taps,
            st.live.conv_win.ptr_mut().cast(),
            row.conv,
            NULL_STREAM,
        )?;
        let q = row.conv.cast_const();
        launch_gdn_recurrent_f32(
            GdnBufs {
                q,
                k: q.add(d.gdn_key_width),
                v: q.add(2 * d.gdn_key_width),
                a: row.a,
                b: row.b,
                a_log: w.a_log,
                dt_bias: w.dt_bias,
            },
            HeadCount(d.gdn_qk_heads),
            HeadCount(d.gdn_v_heads),
            HeadDim(d.gdn_dk),
            HeadDim(d.gdn_dv),
            st.live.state.ptr_mut().cast(),
            row.o,
            NULL_STREAM,
        )
    }
}
