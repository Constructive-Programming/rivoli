//! The chain's launches.

use super::KdaGeom;
use crate::device::DeviceBuf;
use crate::recurrent_carry::Carry;
use anyhow::{Result, ensure};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    DeltaInputs, GatedDelta, GatedDeltaRows, HeadCount, HeadDim, ShortConv, ShortConvRows,
    launch_gated_delta_recurrent_f32, launch_gated_delta_recurrent_rows_f32,
    launch_rmsnorm_gate_heads_f32, launch_short_conv_silu_f32, launch_short_conv_silu_rows_f32,
};
use std::ops::Range;

/// A layer's weights inside the chain, all f32 on device.
#[derive(Clone, Copy)]
pub struct KdaWeights {
    /// `[channels][taps]` for q, k and v, newest tap last.
    pub conv: [*const f32; 3],
    /// `[heads]`.
    pub a_log: *const f32,
    /// `[heads][head_dim]`.
    pub dt_bias: *const f32,
    /// `[head_dim]`, shared by the heads.
    pub norm: *const f32,
}

/// A step's projected rows, every one raw: no activation, norm or bias applied.
#[derive(Clone, Copy)]
pub struct KdaProjected {
    /// q, k and v: rows of `channels`, `qkv_stride` floats apart.
    pub qkv: [*const f32; 3],
    pub qkv_stride: usize,
    /// The forget gate's projection, `[rows][channels]`.
    pub decay: *const f32,
    /// The write gate's projection: rows of `heads`, `beta_stride` floats apart.
    pub beta: *const f32,
    pub beta_stride: usize,
    /// The output gate's projection, `[rows][channels]`.
    pub gate: *const f32,
}

/// One layer's operands over a step.
#[derive(Clone, Copy)]
pub struct KdaStep {
    pub geom: KdaGeom,
    pub w: KdaWeights,
    pub x: KdaProjected,
}

/// The chain's buffers, reused across layers. Each row has its own place in them.
pub struct KdaScratch {
    rows: usize,
    /// `[q | k | v][rows][channels]`, convolved.
    conv: DeviceBuf,
    /// `[rows][channels]`, the recurrence's output.
    heads: DeviceBuf,
    /// `[rows][channels]`, normed and gated.
    normed: DeviceBuf,
}

impl KdaScratch {
    /// Room for steps of up to `rows` rows.
    pub fn new(geom: &KdaGeom, rows: usize) -> Result<Self> {
        let tile = rows * geom.channels() * size_of::<f32>();
        Ok(Self {
            rows,
            conv: DeviceBuf::new(3 * tile)?,
            heads: DeviceBuf::new(tile)?,
            normed: DeviceBuf::new(tile)?,
        })
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        self.conv.len() + self.heads.len() + self.normed.len()
    }

    /// The step's output rows, `[rows][channels]`, once [`gated_norm`] has run.
    pub fn normed(&self) -> *const u8 {
        self.normed.ptr()
    }

    fn holds(&self, rows: usize) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&rows),
            "{rows} rows in a delta attention scratch of {}",
            self.rows
        );
        Ok(())
    }
}

/// Rows `rows` of `step` through the convolutions and the recurrence: `carry` moves over them and
/// `sc` holds their heads for [`gated_norm`].
///
/// # Safety
/// `step`'s pointers are live device f32 at the shapes of [`KdaWeights`] and [`KdaProjected`] for
/// every row in `rows`; `carry` has `step.geom`'s sizes.
pub unsafe fn advance(
    step: &KdaStep,
    rows: Range<usize>,
    carry: &mut Carry,
    sc: &mut KdaScratch,
) -> Result<()> {
    sc.holds(rows.end)?;
    ensure!(!rows.is_empty(), "a delta attention step over no rows");
    let mut pass = Pass {
        step,
        first: rows.start,
        rows: rows.len(),
        carry,
        sc,
    };
    // SAFETY: the caller's contract, and `sc` holds `rows.end` rows.
    unsafe {
        for part in 0..3 {
            pass.convolve(part)?;
        }
        pass.recur()
    }
}

/// [`advance`]'s operands, checked: `rows` rows from row `first`.
struct Pass<'a> {
    step: &'a KdaStep,
    first: usize,
    rows: usize,
    carry: &'a mut Carry,
    sc: &'a mut KdaScratch,
}

impl Pass<'_> {
    /// Where the pass's first row of convolved part `part` lies in the scratch, in floats.
    fn convolved(&self, part: usize) -> usize {
        (part * self.sc.rows + self.first) * self.step.geom.channels()
    }

    /// One of q, k and v: `part < 3`.
    ///
    /// # Safety
    /// [`advance`]'s.
    unsafe fn convolve(&mut self, part: usize) -> Result<()> {
        let KdaStep { geom, w, x } = self.step;
        let (channels, taps) = (geom.channels(), geom.taps);
        let at = self.convolved(part);
        // SAFETY: part `part` and row `first` of buffers that hold both.
        unsafe {
            let one = ShortConv {
                cur: x.qkv[part].add(self.first * x.qkv_stride),
                w: w.conv[part],
                win: (self.carry.windows.ptr_mut().cast::<f32>()).add(part * channels * taps),
                out: self.sc.conv.ptr_mut().cast::<f32>().add(at),
                channels: channels as i32,
                taps: taps as i32,
            };
            if self.rows == 1 {
                let ShortConv {
                    cur, w, win, out, ..
                } = one;
                return launch_short_conv_silu_f32(cur, w, channels, taps, win, out, NULL_STREAM);
            }
            let tile = ShortConvRows {
                one,
                rows: self.rows as i32,
                cur_stride: x.qkv_stride as i32,
            };
            launch_short_conv_silu_rows_f32(tile, NULL_STREAM)
        }
    }

    /// The recurrence over the convolved rows. It applies the L2 norms, the write gate's sigmoid
    /// and the decay itself.
    ///
    /// # Safety
    /// [`advance`]'s, after [`Self::convolve`] has written the three parts.
    unsafe fn recur(&mut self) -> Result<()> {
        let KdaStep { geom, w, x } = self.step;
        let conv = [0, 1, 2].map(|part| self.convolved(part));
        let at = self.first * geom.channels();
        // SAFETY: row `first` of each operand.
        unsafe {
            let [q, k, v] = conv.map(|at| self.sc.conv.ptr().cast::<f32>().add(at));
            let inp = DeltaInputs {
                q,
                k,
                v,
                decay: x.decay.add(at),
                beta: x.beta.add(self.first * x.beta_stride),
                a_log: w.a_log,
                dt_bias: w.dt_bias,
            };
            let state = self.carry.state.ptr_mut().cast();
            let out = self.sc.heads.ptr_mut().cast::<f32>().add(at);
            if self.rows == 1 {
                return launch_gated_delta_recurrent_f32(
                    inp.q,
                    inp.k,
                    inp.v,
                    inp.decay,
                    inp.beta,
                    inp.a_log,
                    inp.dt_bias,
                    HeadCount(geom.heads),
                    HeadDim(geom.head_dim),
                    geom.lower_bound,
                    state,
                    out,
                    NULL_STREAM,
                );
            }
            let tile = GatedDeltaRows {
                one: GatedDelta {
                    inp,
                    state,
                    out,
                    head_dim: geom.head_dim as i32,
                    lower_bound: geom.lower_bound,
                },
                heads: geom.heads as i32,
                rows: self.rows as i32,
                beta_stride: x.beta_stride as i32,
            };
            launch_gated_delta_recurrent_rows_f32(tile, NULL_STREAM)
        }
    }
}

/// Norm the first `rows` rows of heads that [`advance`] left, THEN gate them, into
/// [`KdaScratch::normed`].
///
/// # Safety
/// `step`'s gate and norm weight are live at their shapes for `rows` rows.
pub unsafe fn gated_norm(step: &KdaStep, rows: usize, sc: &mut KdaScratch) -> Result<()> {
    sc.holds(rows)?;
    let g = &step.geom;
    // SAFETY: forwarded; the kernel takes one block per head, so a tile is `rows` times the heads.
    unsafe {
        launch_rmsnorm_gate_heads_f32(
            sc.heads.ptr().cast(),
            step.x.gate,
            step.w.norm,
            HeadCount(rows * g.heads),
            HeadDim(g.head_dim),
            g.eps,
            sc.normed.ptr_mut().cast(),
            NULL_STREAM,
        )
    }
}
