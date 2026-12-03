//! The Gated Residual's prefill kernels: one launch for a tile's stream write, one for the
//! branch-cycled zero-centred norm.
//!
//! [`gated_residual_write_rows`] is `vaxpy_rows`'s body — `x[row][j] += alpha[row] · y[row][j]`,
//! a multiply and an add, never fused — with the activation row chosen as `row / n_r` instead
//! of replicated into a row per branch. [`rmsnorm_centered_cycle_rows`] is
//! `rmsnorm_centered_rows_f32`'s body with the weight row at `(row mod n_r) · n` instead of
//! `row · n`. Both are scored bitwise against those operations by
//! `crates/engine/tests/kernel_qwen_prefill_gr.rs`.
//!
//! The helpers are split out rather than spelled inline because the two kernels would
//! otherwise be line-for-line copies of the kernels they twin; the arithmetic in them is the
//! twins' arithmetic, and the differential gate is what holds it.

use crate::gpu::{bid, fma, for_i32, lds, tid};
use crate::prelude::reduce::block_sum_lds;
use core::intrinsics::{sqrt, unchecked_div, unchecked_rem};
use rivoli_abi::geom::{ELEMENTWISE_BLOCK, ROW_BLOCK};
use rivoli_abi::prefill_gr::{GatedResidualWriteRows, RmsNormCenteredCycleRows};

/// This thread's `ROW_BLOCK`-strided sum of squares of one row — the centred norm's leaf sum,
/// fused per term as hipcc fuses `local += v * v`.
#[inline(always)]
unsafe fn leaf_sum(x: *const f32, n: i32) -> f32 {
    let mut acc = 0.0f32;
    for_i32(tid(), n, ROW_BLOCK, |i| acc = fma(*x.add(i), *x.add(i), acc));
    acc
}

/// `1 / sqrt(mean + eps)` from the block's leaf sum — the centred norm's inverse RMS.
#[inline(always)]
unsafe fn centered_cycle_inv(leaf: f32, n: i32, eps: f32) -> f32 {
    let mean = block_sum_lds(leaf, lds(), tid() as usize, ROW_BLOCK as usize) / n as f32;
    1.0 / sqrt(mean + eps)
}

/// `gated_residual_write_rows` — one block per stream row `r · n_r + b`, `ELEMENTWISE_BLOCK`
/// threads striding `dim`. The activation row is `row / n_r`, so a token's `n_r` branches all
/// read the SAME `sub` row: the replication the shipped path copied is now an index.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gated_residual_write_rows(a: GatedResidualWriteRows) {
    let row = bid() as usize;
    let dim = a.dim as usize;
    let alpha = *a.scale.add(row);
    // `row / n_r` in `i32`, the C's int division: the launcher's product guard keeps both in
    // range, and a 64-bit divide per block is a long sequence on gfx11.
    let sub = a.sub.add(unchecked_div(row as i32, a.n_r) as usize * dim);
    let x = a.x.add(row * dim);
    for_i32(tid(), a.dim, ELEMENTWISE_BLOCK, |j| {
        *x.add(j) += alpha * *sub.add(j)
    });
}

/// `rmsnorm_centered_cycle_rows` — one block per row of `n`, the rows norm's `ROW_BLOCK`
/// strided sum, LDS tree and `(x · inv) · (1 + w)` write, with the weight row cycled by
/// `row mod n_r`. `y` may alias `x`: `block_sum_lds`' trailing barrier separates every read of
/// the row from every write.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn rmsnorm_centered_cycle_rows(a: RmsNormCenteredCycleRows) {
    let (row, n) = (bid() as usize, a.norm.n);
    let at = row * n as usize;
    let w = a.norm.w.add(unchecked_rem(row as i32, a.n_r) as usize * n as usize);
    let (x, y) = (a.norm.x.add(at), a.norm.y.add(at));
    let inv = centered_cycle_inv(leaf_sum(x, n), n, a.norm.eps);
    // `y[i] = (x[i] · inv) · (1 + w[i])`, the centred norm's association, with `w` already
    // advanced to the cycled weight row.
    for_i32(tid(), n, ROW_BLOCK, |k| {
        *y.add(k) = *x.add(k) * inv * (1.0 + *w.add(k))
    });
}
