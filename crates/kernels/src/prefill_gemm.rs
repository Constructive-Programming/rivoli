//! The row-batched prefill twins of `gemm_bf16`, `gemv_fp8_bf16` and the `vaxpy` MoE fold.
//!
//! A prefill has `rows` tokens, and the decode kernels take one row per launch (or, for the
//! GEMM, one row per launch at `m = 1`). These three kernels batch the rows in ONE dispatch
//! while keeping the decode arithmetic bit for bit — the row count is a runtime argument, not
//! a new summation order. `crates/engine/tests/kernel_qwen_prefill_gemm.rs` is the gate: every
//! output element is compared against the shipped kernel run on its own row, bitwise, with NaN
//! compared as a class.
//!
//! - [`gemm_bf16_outputs`] is the body of `gemm_bf16` (`kvcompress.rs`), which takes a tile of rows as
//!   it takes one; [`gemm_bf16_grouped`] is the same body over per-group activation slices.
//! - [`gemm_fp8_bf16_rows`] is `gemv_fp8_bf16` at `m = 1`/`groups = 1`: one wave per
//!   `(row, output)`, the same `dot_fp8_wave_r::<1, FP8_SINGLE_ROW_UNROLL>` (dword pass, scalar
//!   tail, `wave_sum`) and the same scale-grid row `j >> log2(block)`.
//! - [`moe_combine_rows`] is `top_k` sequential `launch_vaxpy` calls per token: one thread per
//!   output element, ranks folded in rank order. **The fold is a multiply and an add, not an
//!   FMA**, because the shipped `vaxpy` body is `x += alpha * y` and this crate never contracts
//!   (the crate doc's FMA rule: "Rust never contracts"; `activation.rs` spells no `fma` there).
//!   A fused fold rounds once where the shipped pair rounds twice, and the differential gate
//!   would redden on the last bit — the red proof in the test file measures exactly that.

use crate::gpu::{bid, elementwise, fma, fp8_lut, lds, tid};
use crate::prelude::dot_fp8::{FP8_SINGLE_ROW_UNROLL, Fp8Row, dot_fp8_wave_r};
use crate::prelude::formats::{bf16f, rbf16};
use crate::prelude::reduce::{ROWS_PER_BLOCK, WAVE, sync_threads, wave_sum};
use crate::prelude::rowview::{Align16, RowsView, aligned_base, blk_shift, for_strided};
use core::intrinsics::{unchecked_div, unchecked_rem};
use rivoli_abi::geom::{GEMM_BF16_BLOCK, GEMM_BF16_ROWS, GEMM_BF16_WINDOW};
use rivoli_abi::kernarg::{GemmBf16, GemmBf16Grouped, GemvFp8Bf16};
use rivoli_abi::prefill_gemm::MoeCombineRows;

/// Columns of one window: eight contiguous columns to a lane, two cache lines of weights to a wave.
const WINDOW: usize = GEMM_BF16_WINDOW as usize;
/// Activation rows a block folds against the weight rows it reads.
const ROWS: usize = GEMM_BF16_ROWS as usize;
/// Outputs of one block, a wave each.
const OUTPUTS: usize = GEMM_BF16_BLOCK as usize / WAVE;

/// The [`ROWS`] activation rows a wave folds: the first of them, and the end of those there are,
/// zero for a wave past the last output.
#[derive(Clone, Copy)]
struct RowGroup {
    r0: usize,
    m: usize,
}

impl RowGroup {
    #[inline(always)]
    fn live(self, q: usize) -> bool {
        self.r0 + q < self.m
    }
}

/// Where a step's activations and this wave's weights are parked in LDS.
#[derive(Clone, Copy)]
struct Parked {
    x: *const f32,
    w: *const u16,
}

/// Fold this lane's eight columns of the window at `h` into each live row's accumulator, ascending.
#[inline(always)]
unsafe fn fold_window(p: Parked, h: usize, g: RowGroup, acc: [&mut f32; ROWS]) {
    let lane = tid() as usize % WAVE;
    // Spelled out: iterated as arrays, the weights go through scratch memory.
    let w = |j: usize| bf16f(*p.w.add(h + lane + j * WAVE));
    let w = [w(0), w(1), w(2), w(3), w(4), w(5), w(6), w(7)];
    let row = |q: usize, acc: &mut f32| {
        if g.live(q) {
            let x = |j: usize| *p.x.add(q * 2 * WINDOW + h + lane + j * WAVE);
            *acc = fma(x(0), w[0], *acc);
            *acc = fma(x(1), w[1], *acc);
            *acc = fma(x(2), w[2], *acc);
            *acc = fma(x(3), w[3], *acc);
            *acc = fma(x(4), w[4], *acc);
            *acc = fma(x(5), w[5], *acc);
            *acc = fma(x(6), w[6], *acc);
            *acc = fma(x(7), w[7], *acc);
        }
    };
    let [a0, a1, a2, a3] = acc;
    row(0, a0);
    row(1, a1);
    row(2, a2);
    row(3, a3);
}

/// How many of the `k` columns are folded by whole windows. Rows that start on an odd bf16 cannot
/// take dword loads, so none are. One answer for the whole block, whose waves must meet at the
/// same barriers.
#[inline(always)]
unsafe fn windowed(w: *const u16, k: usize) -> usize {
    if k % 2 == 0 {
        aligned_base(w.cast(), k, WINDOW)
    } else {
        0
    }
}

/// `out[r][c] = x[r][:] · w[c][:]` for `a.m` activation rows and `a.n` bf16 weight rows, the body of
/// `gemm_bf16`, which decode launches at one to four rows and prefill at a tile of them.
///
/// **The fold is the C's; the loads are not.** The C gives column `i` to lane `i % 32`, folds each
/// lane ascending with `fma`, then runs `wave_sum`'s ladder. Loading a lane's own columns means
/// one 2-byte load per column (~130 GB/s of the part's ~235, gfx1151, 2026-12-24). Here a lane loads
/// eight CONTIGUOUS columns at a time, parks them in LDS, and folds its own `i % 32` columns out of
/// there. Same operands, same order, same bits.
///
/// One block computes [`OUTPUTS`] outputs of [`ROWS`] activation rows: each wave reads its weight
/// row once for all of them, and the block reads the activations once for all its waves. They swap
/// between two parks, so ONE barrier a window orders both: a wave that has passed it knows every
/// other has finished folding the park it is about to overwrite.
///
/// `x_row(r, cb)` is the row of `a.x` that activation row `r` reads for the `cb`-th [`OUTPUTS`]
/// outputs: a block's eight waves share it. `gemm_bf16` passes `r`.
#[inline(always)]
pub(crate) unsafe fn gemm_bf16_outputs(a: GemmBf16, x_row: impl Fn(usize, usize) -> usize) {
    let t = tid() as usize;
    let (wave, lane) = (t / WAVE, t % WAVE);
    let (m, n, k) = (a.m as usize, a.n as usize, a.k as usize);
    let groups = m.div_ceil(ROWS);
    // SAFETY: `m > 0` (1001).
    let (cb, r) = (
        unchecked_div(bid() as usize, groups),
        unchecked_rem(bid() as usize, groups),
    );
    let c = cb * OUTPUTS + wave;
    let r0 = r * ROWS;
    // A wave past the last output loads the last one's weights and folds nothing.
    let g = RowGroup {
        r0,
        m: if c < n { m } else { 0 },
    };
    let wr = a.w.add(c.min(n - 1) * k);
    let px = lds::<f32>();
    let pw = px
        .add(4 * ROWS * WINDOW)
        .cast::<u16>()
        .add(wave * 2 * WINDOW);
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let wide = windowed(a.w, k);
    // This thread's share of a window's activations: four columns of one row.
    let (xq, xc) = (t / (WINDOW / 4), t % (WINDOW / 4) * 4);
    let x_mine = a.x.add(x_row((r0 + xq).min(m - 1), cb) * k);
    let mut base = 0;
    while base < wide {
        let px = px.add(base / (2 * WINDOW) % 2 * ROWS * 2 * WINDOW);
        // The second window of a step, unless the row ends at the first.
        let two = base + WINDOW < wide;
        let next = if two { WINDOW } else { 0 };
        let load = |h: usize| {
            let i = base + h;
            (
                *wr.add(i + lane * 8).cast::<[u32; 4]>(),
                *x_mine.add(i + xc).cast::<[f32; 4]>(),
            )
        };
        let store = |h: usize, (w, x): ([u32; 4], [f32; 4])| {
            // SAFETY: `xc` is a multiple of 4 and `lane * 8` of 8: both parks are 16-byte aligned.
            *pw.add(h + lane * 8).cast() = Align16(w);
            *px.add(xq * 2 * WINDOW + h + xc).cast() = Align16(x);
        };
        let (s0, s1) = (load(0), load(next));
        store(next, s1);
        store(0, s0);
        sync_threads();
        let parked = Parked { x: px, w: pw };
        fold_window(parked, 0, g, [&mut a0, &mut a1, &mut a2, &mut a3]);
        if two {
            fold_window(parked, WINDOW, g, [&mut a0, &mut a1, &mut a2, &mut a3]);
        }
        base += 2 * WINDOW;
    }
    // The columns past the last whole window, then the ladder.
    let finish = |q: usize, mut acc: f32| {
        if g.live(q) {
            let xr = a.x.add(x_row(r0 + q, cb) * k);
            for_strided::<8>(wide + lane, k, WAVE, |i| {
                acc = fma(*xr.add(i), bf16f(*wr.add(i)), acc)
            });
            let sum = wave_sum(acc);
            if lane == 0 {
                *a.out.add((r0 + q) * n + c) = sum;
            }
        }
    };
    finish(0, a0);
    finish(1, a1);
    finish(2, a2);
    finish(3, a3);
}

/// `gemm_bf16` over `[m][groups][k]` activations: output `c` reads slice `c / (n / groups)`, as
/// `gemv_fp8_bf16`'s grouped rows do. One launch over a per-head weight is every head's product:
/// GLM-5.3-Flash's latent attention absorbs its queries through the K half of `kv_b` and reads its
/// values through the V half (`modeling_glm5_next.py:1207-1212`). `out` is unrounded, as
/// `gemm_bf16`'s is.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gemm_bf16_grouped(a: GemmBf16Grouped) {
    let groups = a.groups as usize;
    // SAFETY (both): `groups > 0` (1001) divides `n` (1004), and the quotient is a multiple of
    // `OUTPUTS` (1005), so it is nonzero and a block's outputs lie in one group.
    let per_group = unchecked_div(a.gemm.n as usize, groups);
    gemm_bf16_outputs(a.gemm, |r, cb| {
        r * groups + unchecked_div(cb * OUTPUTS, per_group)
    });
}

/// One fp8 weight matrix: `k` columns to a row, `block`-square scale tiles.
#[derive(Clone, Copy)]
pub(crate) struct Fp8Matrix {
    pub w: *const u8,
    pub scale: *const f32,
    pub k: i32,
    pub block: i32,
}

/// One output of an fp8 projection by one wave: `x · m[j]` at `gemv_fp8_bf16`'s single-row dot,
/// stored bf16-rounded at `out` by lane 0.
#[inline(always)]
pub(crate) unsafe fn fp8_output(
    x: *const f32,
    m: Fp8Matrix,
    (j, lut): (usize, *const f32),
    out: *mut f32,
) {
    // `ceil(k / block)`; the kernel's `int` arithmetic, as shipped.
    let tiles = unchecked_div(m.k + m.block - 1, m.block) as usize;
    let w = Fp8Row {
        lut,
        w: m.w.add(j * m.k as usize),
        scale: m.scale.add((j >> blk_shift(m.block)) * tiles),
        i_dim: m.k as usize,
        block: m.block,
    };
    let lane = tid() as usize & (WAVE - 1);
    let [acc] = dot_fp8_wave_r::<1, FP8_SINGLE_ROW_UNROLL>(RowsView { x, stride: 0 }, w, lane);
    if lane == 0 {
        *out = rbf16(acc);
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
    let m = Fp8Matrix {
        w: a.w,
        scale: a.wscale,
        k: a.k,
        block: a.block,
    };
    fp8_output(a.x.add(r * a.k as usize), m, (j, lut), a.out.add(id));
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
