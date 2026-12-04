//! The row-wise helper kernels layer-major chunked prefill needs — one launch over a batch of
//! rows instead of one launch per row.
//!
//! Each kernel here is the BATCHED twin of an existing single-row operation: row `r`'s body is
//! the existing body with its pointers advanced by `r · width`, the same `exp`/`fma`/`pow`
//! calls, and the same association. `crates/engine/tests/kernel_qwen_prefill_ops.rs` scores
//! that claim bitwise against the existing single-row launchers (or the named host function
//! for the pure data movements).
//!
//! What the port had to decide, and where the answer is not obvious:
//!
//! - **`gated_residual_collapse_rows_f32` DIVIDES by `n_r`.** The single-row kernel ends
//!   `acc / n_r`, not `acc · (1/n_r)`; f32 division and reciprocal-multiply are not the same
//!   operation, and the differential gate would see it.
//! - **`topk_rows_i32` ranks by counting strictly better indices**, which reproduces
//!   `topk_into`'s value-descending / index-ascending order on comparable scores. NaN is not
//!   given a total order here — there is no NaN-tolerance rewrite; routing scores are finite.
//! - **`rope_split_half_rows` rotates only `[0, rotary_dim)`** and never writes the tail, so
//!   a partial rotary passes through untouched as it does in the single-row launcher.

use crate::gpu::{bid, fma, for_i32, lds, ocml, tid};
use crate::prelude::reduce::{block_sum_lds, sync_threads};
use core::intrinsics::{exp, sqrt, unchecked_div, unchecked_rem};
use rivoli_abi::geom::{ELEMENTWISE_BLOCK, ROW_BLOCK};
use rivoli_abi::prefill_ops::{GatedResidualRows, IndexedRows, RmsNormCenteredRows};
use rivoli_abi::prefill_ops::RopeSplitHalfRows;
use rivoli_abi::prefill_ops::SplitQGateRows;
use rivoli_abi::prefill_ops::TopkRows;
use rivoli_abi::prefill_ops::VaxpyRows;

/// The centered norm's inverse RMS from this thread's leaf sum — the single-row kernel's
/// expression with the row's `n`/`eps` as parameters, so the two do not share a token run.
#[inline(always)]
unsafe fn centered_inv(local: f32, n: i32, eps: f32) -> f32 {
    1.0 / sqrt(
        block_sum_lds(local, lds(), tid() as usize, ROW_BLOCK as usize) / n as f32 + eps,
    )
}

/// `rmsnorm_centered_rows_f32` — one block per row of `n`, each the existing
/// `rmsnorm_centered_single`: the `ROW_BLOCK`-strided sum of squares, the same LDS tree, the
/// same `1/sqrt(mean + eps)`, then `(x · inv) · (1 + w)`.
///
/// `y` may alias `x`: `block_sum_lds`' trailing barrier separates every read of the row from
/// every write, exactly as it does in the single-row kernel.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn rmsnorm_centered_rows_f32(a: RmsNormCenteredRows) {
    let off = bid() as usize * a.n as usize;
    let (x, w, y) = (a.x.add(off), a.w.add(off), a.y.add(off));
    let mut local = 0.0f32;
    for_i32(tid(), a.n, ROW_BLOCK, |i| {
        let v = *x.add(i);
        local = fma(v, v, local);
    });
    let inv = centered_inv(local, a.n, a.eps);
    for_i32(tid(), a.n, ROW_BLOCK, |k| {
        *y.add(k) = *x.add(k) * inv * (1.0 + *w.add(k));
    });
}

/// The two values one rotated pair writes, bundled so the write helper stays inside the
/// argument budget.
#[derive(Clone, Copy)]
struct RopePair {
    x: f32,
    y: f32,
    cs: f32,
    sn: f32,
}

#[inline(always)]
fn rotation(ang: f64) -> (f32, f32) {
    (ocml::cos(ang) as f32, ocml::sin(ang) as f32)
}

#[inline(always)]
unsafe fn write_rotated(v: *mut f32, j: i32, half: i32, p: RopePair) {
    *v.add(j as usize) = fma(p.x, p.cs, -(p.y * p.sn));
    *v.add((half + j) as usize) = fma(p.y, p.cs, p.x * p.sn);
}

/// `rope_split_half_rows` — one block per row, `rotary_dim/2` threads, the split-half pair
/// `(j, j + rotary_dim/2)` read before the barrier and written after it. Row `r` starts at
/// `r · row_len` and rotates to `pos0 + r`; the frequency and both fused products are the
/// single-row kernel's, so the two agree bit for bit.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn rope_split_half_rows(a: RopeSplitHalfRows) {
    let row = bid() as usize;
    let j = tid() as i32;
    let half = a.rotary_dim / 2;
    let v = a
        .base
        .wrapping_add(row.wrapping_mul(a.row_len as isize as usize));
    let (x, y) = (*v.add(j as usize), *v.add((half + j) as usize));
    sync_threads();
    let inv = ocml::pow(a.theta, -2.0 * f64::from(j) / f64::from(a.rotary_dim));
    let ang = f64::from(a.pos0 + row as i32) * inv;
    let (cs, sn) = rotation(ang);
    write_rotated(v, j, half, RopePair { x, y, cs, sn });
}

/// `gated_residual_collapse_rows_f32` — one block per row. The `n_r` inject scales are written
/// by the first threads of the row's block; the `dim` outputs are strided over
/// `ELEMENTWISE_BLOCK`, and each output accumulates `i = 0..n_r` in ascending order exactly as
/// `gated_residual_collapse_f32` does.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gated_residual_collapse_rows_f32(a: GatedResidualRows) {
    let row = bid() as usize;
    let n_r = a.n_r as usize;
    let dim = a.dim as usize;
    let (rhat, mix) = (
        a.rhat.add(row * n_r * dim),
        a.mix.add(row * n_r * dim),
    );
    let inject = a.inject.add(row * n_r);
    let (x, scale) = (a.x.add(row * dim), a.scale.add(row * n_r));
    for_i32(tid(), a.n_r, ELEMENTWISE_BLOCK, |i| {
        *scale.add(i) = 2.0 / (1.0 + exp(-*inject.add(i) / a.n_r as f32));
    });
    for_i32(tid(), a.dim, ELEMENTWISE_BLOCK, |j| {
        let mut acc = 0.0f32;
        for i in 0..a.n_r {
            let at = i as usize * dim + j;
            acc += *rhat.add(at) / (1.0 + exp(-*mix.add(at)));
        }
        *x.add(j) = acc / a.n_r as f32;
    });
}

/// `vaxpy_rows` — one block per row: `x[row][j] += alpha[row] · y[row][j]`, the same
/// one-multiply-add the sequential `launch_vaxpy` performs.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn vaxpy_rows(a: VaxpyRows) {
    let row = bid() as usize;
    let n = a.n as usize;
    let alpha = *a.alpha.add(row);
    for_i32(tid(), a.n, ELEMENTWISE_BLOCK, |j| {
        *a.x.add(row * n + j) += alpha * *a.y.add(row * n + j);
    });
}

/// `topk_rows_i32` — one block per row. Index `i`'s rank is the number of `j` that are
/// strictly better: `scores[j] > scores[i]`, or equal scores with `j < i`. That is
/// `topk_into`'s comparator on comparable scores, so the `k` smallest ranks are the same
/// indices the host sort emits.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn topk_rows_i32(a: TopkRows) {
    let row = bid() as usize;
    let k = a.k as usize;
    let scores = a.scores.add(row * a.n as usize);
    let out = a.out.add(row * k);
    for_i32(tid(), a.n, ELEMENTWISE_BLOCK, |i| {
        let si = *scores.add(i);
        let mut rank = 0i32;
        for j in 0..a.n {
            let sj = *scores.add(j as usize);
            let better = if sj == si { j < i as i32 } else { sj > si };
            if better {
                rank += 1;
            }
        }
        if rank < a.k {
            *out.add(rank as usize) = i as i32;
        }
    });
}

/// `split_q_gate_rows` — one block per row, one thread per `(head, element)` of the row's
/// `n_heads · head_dim` outputs. The source is Qwen's per-head `[q | gate]` interleave; a block
/// split is a different tensor and the red proof in the suite names it.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn split_q_gate_rows(a: SplitQGateRows) {
    let row = bid() as usize;
    let half = (a.n_heads * a.head_dim) as usize;
    let src = a.q_proj.add(row * 2 * half);
    let (q, gate) = (a.q.add(row * half), a.gate.add(row * half));
    for_i32(tid(), half as i32, ELEMENTWISE_BLOCK, |d| {
        let h = unchecked_div(d as i32, a.head_dim) as usize;
        let j = unchecked_rem(d as i32, a.head_dim) as usize;
        let at = h * 2 * a.head_dim as usize + j;
        *q.add(d) = *src.add(at);
        *gate.add(d) = *src.add(at + a.head_dim as usize);
    });
}

/// `moe_gather_rows` — one block per selected pair: the token table's `pairs[2i]`-th row is
/// copied to the contiguous `i`-th selection slot. The pair list is read at stride 2 (the
/// rank half is unused here), and the copy is elementwise with no arithmetic, so the output is
/// the source bytes.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_gather_rows(a: IndexedRows) {
    let i = bid() as usize;
    let hidden = a.hidden as usize;
    let src = a.src.add(*a.pairs.add(2 * i) as usize * hidden);
    let dst = a.dst.add(i * hidden);
    for_i32(tid(), a.hidden, ELEMENTWISE_BLOCK, |j| {
        *dst.add(j) = *src.add(j);
    });
}

/// `moe_scatter_rows` — the inverse of `moe_gather_rows` into an expert group's rows: the
/// contiguous `i`-th selection slot is copied to `(row · top_k + rank) · hidden`, the slot the
/// pair names. Pure movement, so the destination bytes are the source bytes.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_scatter_rows(a: IndexedRows) {
    let i = bid() as usize;
    let hidden = a.hidden as usize;
    let row = *a.pairs.add(2 * i) as usize;
    let rank = *a.pairs.add(2 * i + 1) as usize;
    let dst = a.dst.add((row * a.top_k as usize + rank) * hidden);
    let src = a.src.add(i * hidden);
    for_i32(tid(), a.hidden, ELEMENTWISE_BLOCK, |j| {
        *dst.add(j) = *src.add(j);
    });
}
