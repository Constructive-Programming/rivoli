//! The row-batched prefill twins of `gemm_bf16`, `gemv_fp8_bf16` and the `vaxpy` MoE fold.
//!
//! A prefill has `rows` tokens, and the decode kernels take one row per launch (or, for the
//! GEMM, one row per launch at `m = 1`). These three kernels batch the rows in ONE dispatch
//! while keeping the decode arithmetic bit for bit — the row count is a runtime argument, not
//! a new summation order. `crates/engine/tests/kernel_qwen_prefill_gemm.rs` is the gate: every
//! output element is compared against the shipped kernel run on its own row, bitwise, with NaN
//! compared as a class.
//!
//! - [`gemm_bf16_rows`] is `gemm_bf16` at `m = 1` for each row: one wave per `(row, output)`,
//!   the same lane-strided `fma` chain, the same `wave_sum` ladder, the same store.
//! - [`gemm_fp8_bf16_rows`] is `gemv_fp8_bf16` at `m = 1`/`groups = 1`: one wave per
//!   `(row, output)`, the same `dot_fp8_wave_r::<1, FP8_SINGLE_ROW_UNROLL>` (dword pass, scalar
//!   tail, `wave_sum`) and the same scale-grid row `j >> log2(block)`.
//! - [`moe_combine_rows`] is `top_k` sequential `launch_vaxpy` calls per token: one thread per
//!   output element, ranks folded in rank order. **The fold is a multiply and an add, not an
//!   FMA**, because the shipped `vaxpy` body is `x += alpha * y` and this crate never contracts
//!   (the crate doc's FMA rule: "Rust never contracts"; `activation.rs` spells no `fma` there).
//!   A fused fold rounds once where the shipped pair rounds twice, and the differential gate
//!   would redden on the last bit — the red proof in the test file measures exactly that.

use crate::gpu::{bid, elementwise, fma, fp8_lut, tid};
use crate::prelude::dot_fp8::{FP8_SINGLE_ROW_UNROLL, Fp8Row, dot_fp8_wave_r};
use crate::prelude::formats::{bf16f, rbf16};
use crate::prelude::reduce::{ROWS_PER_BLOCK, WAVE, wave_sum};
use crate::prelude::rowview::{RowsView, blk_shift, for_strided};
use core::intrinsics::unchecked_div;
use rivoli_abi::geom::{GEMM_BF16_BLOCK, WAVE as WAVE32};
use rivoli_abi::kernarg::{GemmBf16, GemvFp8Bf16};
use rivoli_abi::prefill_gemm::MoeCombineRows;

/// How many of a lane's loads [`bf16_wave_dot`] keeps in flight. One at a time, as the C wrote
/// it, each wave waits out a memory round trip per 32 columns.
const BF16_DOT_UNROLL: usize = 8;

/// The wave's answer on one bf16 dot: lane-strided `fma` over `k`, then the fixed ladder. The
/// unroll moves the loads, never the fold order, so the bits are the C's.
#[inline(always)]
pub(crate) unsafe fn bf16_wave_dot(xr: *const f32, wr: *const u16, k: usize, lane: usize) -> f32 {
    let mut acc = 0.0f32;
    for_strided::<BF16_DOT_UNROLL>(lane, k, WAVE, |i| {
        acc = fma(*xr.add(i), bf16f(*wr.add(i)), acc)
    });
    wave_sum(acc)
}

/// `out[r][c] = x[r][:] · w[c][:]` for `rows` activation rows.
///
/// One wave per output, indexed exactly as `gemm_bf16` indexes its `m · n` outputs at `m = 1`:
/// wave `gw = r · n + c` takes lane `tid % WAVE` over `k` in steps of `WAVE` with `fma`, then
/// `wave_sum`'s fixed ladder, then lane 0 stores. Nothing here depends on `rows` except the
/// bound and the row base, so each element is the single-row result.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gemm_bf16_rows(a: GemmBf16) {
    let gw = (bid().wrapping_mul(GEMM_BF16_BLOCK).wrapping_add(tid()) / WAVE32) as usize;
    let lane = tid() as usize % WAVE;
    let n = a.n as usize;
    if gw >= a.m as usize * n {
        return;
    }
    let xr = a.x.add((gw / n) * a.k as usize);
    let wr = a.w.add((gw % n) * a.k as usize);
    let acc = bf16_wave_dot(xr, wr, a.k as usize, lane);
    if lane == 0 {
        *a.out.add(gw) = acc;
    }
}

/// `out[r][j] = bf16(x[r][:] · w[j][:])` for `rows` activation rows, `groups = 1`.
///
/// One wave per output, indexed as `gemv_fp8_bf16` indexes its `m · n_out` outputs: wave
/// `id = r · n_out + j`, lane `tid & (WAVE - 1)`, the LUT built once per block in LDS, the
/// scale row `j >> log2(block)` of the `ceil(n_out/block) · ceil(k/block)` grid, and the single
/// fp8 dot at its measured unroll. `groups = 1` makes the group term a constant 0, so the
/// activation row base is `r · k` for every output.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gemm_fp8_bf16_rows(a: GemvFp8Bf16) {
    let lut = fp8_lut();
    let id = bid() as usize * ROWS_PER_BLOCK + tid() as usize / WAVE;
    let n_out = a.n_out as usize;
    let outputs = a.m as usize * n_out;
    if id >= outputs {
        return;
    }
    let (r, j) = (id / n_out, id % n_out);
    let k = a.k as usize;
    let lane = tid() as usize & (WAVE - 1);
    // `tiles(k, block)` is `ceil(k / block)`; the kernel's `int` arithmetic, as shipped.
    let scale = a
        .wscale
        .add((j >> blk_shift(a.block)) * unchecked_div(a.k + a.block - 1, a.block) as usize);
    let x = RowsView {
        x: a.x.add(r * k),
        stride: 0,
    };
    let w = Fp8Row {
        lut,
        w: a.w.add(j * k),
        scale,
        i_dim: k,
        block: a.block,
    };
    let [acc] = dot_fp8_wave_r::<1, FP8_SINGLE_ROW_UNROLL>(x, w, lane);
    if lane != 0 {
        return;
    }
    *a.out.add(id) = rbf16(acc);
}

/// The MoE rank fold for `rows` tokens: token `r` starts from its `sub` and folds
/// `rank = 0 .. top_k - 1` in order, one multiply and one add per rank.
///
/// One thread per `(row, hidden)` element, so a token's fold is sequential in its own thread and
/// no two tokens touch the same destination. The arithmetic is `sub + weight · acc`, which is
/// what ten sequential `vaxpy` launches compute — `vaxpy` is `x += alpha * y` with no `fma` in
/// its body, and this crate never contracts, so a fused form here would differ in the last bit.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn moe_combine_rows(a: MoeCombineRows) {
    let hidden = a.hidden as usize;
    let top_k = a.top_k as usize;
    elementwise(a.rows * a.hidden, |i| {
        let (r, c) = (i / hidden, i % hidden);
        let mut sub = *a.sub.add(i);
        for rank in 0..top_k {
            let slot = r * top_k + rank;
            sub = sub + *a.weights.add(slot) * *a.acc.add(slot * hidden + c);
        }
        *a.out.add(i) = sub;
    });
}
