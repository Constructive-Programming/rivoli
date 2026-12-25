//! The projections of a sparse layer beside the arm's own: fp8 weights over quantised rows, and
//! bf16 ones a slice per head.

use crate::resident::{Bf16Weight, Fp8Weight};
use crate::v4::engine::{Cores, Fp8Bf16Gemv};
use anyhow::Result;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::launch_gemm_bf16_grouped;
use std::ops::Range;

/// Rows `rows` of `w` as a weight of their own.
pub(super) fn weight_rows(w: Bf16Weight, rows: Range<usize>) -> Bf16Weight {
    Bf16Weight {
        packed: w.packed.wrapping_add(rows.start * w.i_dim),
        o_dim: rows.len(),
        ..w
    }
}

/// `out = x · wᵀ` over quantised rows, rounded to bf16. The matrix cores are out: they read the
/// activation as bf16, which `code · amax/448` does not fit.
///
/// # Safety
/// `x` is `[rows][w.i_dim]` and `out` `[rows][w.o_dim]` live device f32, not aliasing.
pub(super) unsafe fn project_fp8(x: *const f32, w: Fp8Weight, rows: usize, out: *mut f32) -> Result<()> {
    let from = Fp8Bf16Gemv::on_null(x, (rows, w.i_dim), w.block);
    // SAFETY: the caller's contract.
    unsafe { from.grouped((w, Cores::Never), (w.o_dim, 1), out) }
}

/// Each head's slice of `x`, `[rows][heads][w.i_dim]`, through its own rows of `w`; unrounded.
///
/// # Safety
/// `x` and `out`, `[rows][w.o_dim]`, are live device f32, not aliasing.
pub(super) unsafe fn project_heads(
    x: *const f32,
    w: Bf16Weight,
    (rows, heads): (usize, usize),
    out: *mut f32,
) -> Result<()> {
    let (n, k) = (w.o_dim, w.i_dim);
    // SAFETY: the caller's contract.
    unsafe { launch_gemm_bf16_grouped(x, w.packed, out, rows, n, k, heads, NULL_STREAM) }
}
