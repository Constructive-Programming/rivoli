//! One routed expert over the rows of a prefill chunk that selected it: gather, the fp8 SwiGLU
//! body, and the scatter into each row's rank slot.

use super::arith::{DeviceRows, expert_activation};
use crate::resident::{Fp8Mlp, Fp8Weight, Shape};
use anyhow::Result;
use rivoli_artifact::quant::ExpertArith;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    launch_gemm_fp8_bf16_rows, launch_moe_gather_rows, launch_moe_scatter_rows,
};
use std::ffi::c_void;

/// The pair-list movers' one parameter list: `src`, `dst`, `pairs`, `n`, `hidden`, `top_k`,
/// `stream`.
type MoveLaunch =
    unsafe fn(*const f32, *mut f32, *const u32, usize, usize, usize, *mut c_void) -> Result<()>;

/// The device buffers of one expert group, on the null stream, which orders the next group's use of
/// them behind this group's.
#[derive(Clone, Copy)]
pub(crate) struct ExpertTile {
    /// `[rows][hidden]`: the chunk's activations, already quantised.
    pub x: *const f32,
    /// `[n]` `(row, rank)`, the group's selections.
    pub pairs: *const u32,
    /// `[n][hidden]`: the gathered rows.
    pub sel_x: *mut f32,
    /// `[n][inter]` each.
    pub gate: *mut f32,
    pub up: *mut f32,
    /// `[n][hidden]`.
    pub down: *mut f32,
    /// `[rows][top_k][hidden]`, what [`super::decode::RankFold`] folds.
    pub ranks: *mut f32,
    pub hidden: usize,
    pub top_k: usize,
}

impl ExpertTile {
    /// The same buffers for the group whose pairs start at pair `at`.
    pub(crate) fn group(self, at: usize) -> Self {
        Self {
            pairs: self.pairs.wrapping_add(2 * at),
            ..self
        }
    }

    /// Gather the `n` selected activation rows.
    ///
    /// # Safety
    /// Every buffer is live at the shape its field names for `n` rows.
    pub(crate) unsafe fn gather(&self, n: usize) -> Result<()> {
        unsafe { move_rows(launch_moe_gather_rows, self, (self.x, self.sel_x), n) }
    }

    /// Run the expert `w` over the gathered rows and scatter its output into their rank slots.
    ///
    /// # Safety
    /// [`Self::gather`]'s contract, and `w` stays resident until the null stream has run this.
    pub(crate) unsafe fn run(&self, arith: ExpertArith, w: Fp8Mlp, n: usize) -> Result<()> {
        let gate = DeviceRows {
            buf: self.gate.cast(),
            shape: Shape {
                i_dim: w.gate.o_dim,
                nrow: n,
            },
            block: w.down.block,
            stream: NULL_STREAM,
        };
        // SAFETY: the caller's contract.
        unsafe {
            for (w, out) in [(w.gate, self.gate), (w.up, self.up)] {
                project(self.sel_x, w, out, n)?;
            }
            expert_activation(arith, gate, self.up.cast_const().cast())?;
            project(self.gate, w.down, self.down, n)?;
            move_rows(launch_moe_scatter_rows, self, (self.down, self.ranks), n)
        }
    }
}

/// `out = x · wᵀ` over `n` rows.
///
/// # Safety
/// `x` holds `n · i_dim` live f32, `out` `n · o_dim`, and `w` is resident.
unsafe fn project(x: *const f32, w: Fp8Weight, out: *mut f32, n: usize) -> Result<()> {
    let (packed, scale) = (w.packed, w.scale);
    unsafe {
        launch_gemm_fp8_bf16_rows(
            x,
            packed,
            scale,
            out,
            n,
            w.o_dim,
            w.i_dim,
            w.block,
            NULL_STREAM,
        )
    }
}

/// One launch for both pair-list movers. The launcher is the helper's first argument because
/// the liveness census recognizes that form.
///
/// # Safety
/// [`ExpertTile::gather`]'s contract.
unsafe fn move_rows(
    launch: MoveLaunch,
    t: &ExpertTile,
    (src, dst): (*const f32, *mut f32),
    n: usize,
) -> Result<()> {
    unsafe { launch(src, dst, t.pairs, n, t.hidden, t.top_k, NULL_STREAM) }
}
