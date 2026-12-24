//! MLA's absorb/value projections through the fp8 `kv_b`, and V4's attention-side helpers — the
//! twins of `kernels/mla.hip` at tag `archive/hip-kernels`. That file carries the contracts: why
//! the absorb is one thread per i-QUAD (one cache line per wave, measured 1.40×) and must not be
//! re-shaped into the value's wave-per-row form (that reassociates), the shift-not-divide tile
//! index, the fallback branch's two triggers, the `R`-row token batching, the prefix quantizer's
//! in-place contract, V4's bf16 QK-norm statistic, and the adjacent-pair RoPE.
//!
//! **Half this file is `contract(off)`, and that decides the bits.** The C's
//! `#pragma clang fp contract(off)` sits before `act_quant_f8_prefix` at FILE scope, so it
//! governs every kernel after it — `rmsnorm_batch`, `qk_norm`, `rope_adjacent` and
//! `gemv_fp8_bf16`'s own arithmetic carry no `contract` flags in hipcc's IR (`rmsnorm_batch`:
//! `%mul7 = fmul %8, %8; %add = fadd %p, %mul7`). So:
//! - the absorb's and value's dot accumulators are `v_fmac` (before the pragma), the absorb's
//!   `a += qd · (lut · s)` with `lut · s` hoisted and rounded first (the C's parenthesisation);
//! - `rmsnorm_batch`'s `Σ x²` and `rope_adjacent`'s rotation are plain products and sums — a
//!   first draft fused both, out of the habit of every other norm and RoPE in this tree; the ISA
//!   census caught it (hipcc `rope_adjacent`: 4 `v_mul`, 1 `v_add`, 1 `v_sub`, no `v_fma`);
//! - `gemv_fp8_bf16`'s dot is the prelude's (`dot_fp8.hpp` is included BEFORE the pragma, so it
//!   keeps its fused sites, and the census matches: 38 fma each).
//!
//! blockDim is never read: each block size is a `geom` constant its launcher launches with.

use crate::gpu::{bid, elementwise_id, fma, for_i32, for_usize, fp8_lut, lds, tid};
use crate::prelude::actquant::{ACT_QUANT_AMAX_FLOOR, act_quant_roundtrip_by};
use crate::prelude::dot_fp8::{FP8_SINGLE_ROW_UNROLL, Fp8Row, dot_fp8_wave_r};
use crate::prelude::formats::rbf16;
use crate::prelude::group_scale::{self, GroupScale};
use crate::prelude::llvm::maxnum;
use crate::prelude::reduce::{ROWS_PER_BLOCK, WAVE, block_sum_lds, sync_threads, wave_max};
use crate::prelude::rowview::{RowsView, blk_shift};
use core::intrinsics::{sqrt, unchecked_div, unchecked_rem};
use rivoli_abi::geom::{ROW_BLOCK, absorb_nquad, fp8_tiles};
use rivoli_abi::kernarg::{
    ActQuantPrefix, GemvFp8Bf16, MlaAbsorb, MlaValue, QkNorm, RmsNormRows, RopeAdjacent,
};

/// Scale-tile columns of an `n`-column fp8 weight, `ceil(n / block)` — `geom::fp8_tiles`,
/// the one spelling of the grid, so `gemv_fp8_bf16` at V4.1's block 32 and V4's 128 cannot
/// disagree about a row's scale offset.
///
/// `n > 0` and `block > 0`: every caller's launcher refuses both (1001).
#[inline(always)]
fn tiles(n: i32, block: i32) -> usize {
    fp8_tiles(n as u32, block as u32) as usize
}

/// One absorb thread's place: the LUT, its head, its quad's first column, the head's `kv_b` row
/// base `head · (nope + vh)`, and the two extents both paths index by.
struct Quad {
    lut: *const f32,
    head: usize,
    i0: i32,
    rbase: usize,
    /// `kvl` as an index, the tile shift `blk_shift(block)`, and the scale grid's columns —
    /// computed once per thread, not per `d`.
    kvl: usize,
    bsh: usize,
    sc_cols: usize,
}

/// The absorb's fallback (`kvl & 3` leaves rows unaligned for the dword load; `block < 4` splits
/// a quad across tiles): column by column, the C's `#pragma unroll 1` loop.
#[inline(always)]
unsafe fn absorb_columns<const R: usize>(
    a: &MlaAbsorb,
    q: &Quad,
    qrow: impl Fn(usize, usize) -> f32,
) {
    let (k, kvl, bsh) = (&a.kvb, q.kvl, q.bsh);
    let mut kk = 0;
    while kk < 4 && q.i0 + kk < k.kvl {
        let col = (q.i0 + kk) as usize;
        let mut acc = [0.0f32; R];
        for d in 0..k.nope as usize {
            let byte = *k.w.add((q.rbase + d) * kvl + col);
            let tile = ((q.rbase + d) >> bsh) * q.sc_cols + (col >> bsh);
            let ws = *q.lut.add(usize::from(byte)) * *k.scale.add(tile);
            for r in 0..R {
                acc[r] = fma(qrow(r, d), ws, acc[r]);
            }
        }
        let out = a.qabs.add(q.head * kvl + col);
        for r in 0..R {
            *out.add(r * k.h as usize * kvl) = acc[r];
        }
        kk += 1;
    }
}

/// `R` rows of four column accumulators to `out`, the rows `row_stride` apart. Its own function so
/// the quad path's loop nest stays shallow (CodeScene's bumpy-road finding, 2026-11-19).
#[inline(always)]
unsafe fn store_quads<const R: usize>(out: *mut f32, row_stride: usize, acc: [[f32; 4]; R]) {
    for r in 0..R {
        for c in 0..4 {
            *out.add(r * row_stride + c) = acc[r][c];
        }
    }
}

/// The absorb's fast path: one dword of `kv_b` (four columns, one scale tile) per `d`, the
/// products `lut · s` hoisted and rounded before they meet `q` — the C's parenthesisation. (Its
/// parameter order differs from `absorb_columns`' only because the identical signatures were a
/// jscpd clone.)
#[inline(always)]
unsafe fn absorb_quads<const R: usize>(
    q: &Quad,
    qrow: impl Fn(usize, usize) -> f32,
    a: &MlaAbsorb,
) {
    let (kvl, k) = (q.kvl, &a.kvb);
    let bsh = q.bsh;
    let sc_col = (q.i0 >> bsh) as usize;
    let mut w4 = k.w.add(q.rbase * kvl + q.i0 as usize).cast::<u32>();
    let mut acc = [[0.0f32; 4]; R];
    for d in 0..k.nope as usize {
        let p = *w4;
        let s = *k.scale.add(((q.rbase + d) >> bsh) * q.sc_cols + sc_col);
        let ls = |b: u32| *q.lut.add((b & 0xff) as usize) * s;
        let l = [ls(p), ls(p >> 8), ls(p >> 16), ls(p >> 24)];
        for r in 0..R {
            let qd = qrow(r, d);
            acc[r] = core::array::from_fn(|c| fma(qd, l[c], acc[r][c]));
        }
        w4 = w4.add(kvl >> 2);
    }
    store_quads(
        a.qabs.add(q.head * kvl + q.i0 as usize),
        k.h as usize * kvl,
        acc,
    );
}

/// One thread per (head, i-quad), `R` token rows through one read of `kv_b`.
#[inline(always)]
unsafe fn absorb<const R: usize>(a: MlaAbsorb) {
    let lut = fp8_lut();
    let k = &a.kvb;
    let nquad = absorb_nquad(k.kvl) as usize;
    // The C's `(size_t)blockIdx.x * blockDim.x + threadIdx.x` (its launcher's grid is elementwise).
    let idx = elementwise_id() as u32 as usize;
    if idx >= k.h as usize * nquad {
        return;
    }
    // SAFETY: `kvl > 0` (1001), so `nquad = (kvl + 3) >> 2 >= 1`.
    let head = unchecked_div(idx, nquad);
    let q = Quad {
        lut,
        head,
        i0: (unchecked_rem(idx, nquad) as i32) << 2,
        rbase: head * (k.nope + k.vh) as usize,
        kvl: k.kvl as usize,
        bsh: blk_shift(k.block) as usize,
        sc_cols: tiles(k.kvl, k.block),
    };
    let qh = a.q.add(head * a.qh as usize);
    let qrow = |r: usize, d: usize| *qh.add(r * k.h as usize * a.qh as usize + d);
    if (k.kvl & 3) != 0 || k.block < 4 {
        absorb_columns::<R>(&a, &q, qrow);
    } else {
        absorb_quads::<R>(&q, qrow, &a);
    }
}

kernels! {
    mla_absorb_fp8(a: MlaAbsorb) => absorb::<1>(a);
    mla_absorb_fp8_r2(a: MlaAbsorb) => absorb::<2>(a);
}

/// One WAVE per `kv_b` value row, `R` token rows (the prelude's R-row fp8 dot, un-unrolled as the
/// C's `dot_fp8_wave_r` is; R = 1 is bit-identical to the single-row form by construction).
#[inline(always)]
unsafe fn value<const R: usize>(a: MlaValue) {
    let lut = fp8_lut();
    let k = &a.kvb;
    let lane = tid() as usize & (WAVE - 1);
    let r = bid() as usize * ROWS_PER_BLOCK + tid() as usize / WAVE;
    let (h, vh, kvl) = (k.h as usize, k.vh as usize, k.kvl as usize);
    if r >= h * vh {
        return;
    }
    // SAFETY: `vh > 0` (1001). `head < h`, `j < vh` and `nope + vh` are the C's `int`s, so
    // LLVM multiplies 32×32→64 as hipcc does, not 64×64 (prologue VALU per wave 125 → 115,
    // rust-kernels.md §5 "Perf follow-up").
    let (head, j) = (
        unchecked_div(r, vh) as i32 as usize,
        unchecked_rem(r, vh) as i32 as usize,
    );
    let row = head * (k.nope + k.vh) as usize + k.nope as usize + j;
    let w = Fp8Row {
        w: k.w.add(row * kvl),
        scale: k
            .scale
            .add((row >> blk_shift(k.block)) * tiles(k.kvl, k.block)),
        lut,
        i_dim: kvl,
        block: k.block,
    };
    let x = RowsView {
        x: a.clat.add(head * kvl),
        stride: h * kvl,
    };
    let acc = dot_fp8_wave_r::<R, 1>(x, w, lane);
    if lane == 0 {
        for rr in 0..R {
            *a.ctx.add(rr * h * vh + head * vh + j) = acc[rr];
        }
    }
}

kernels! {
    mla_value_fp8(a: MlaValue) => value::<1>(a);
    mla_value_fp8_r2(a: MlaValue) => value::<2>(a);
}

/// One WAVE per `block`-wide group of a row's first `n`; `src` may be `dst`: every lane's amax
/// reads are done before `wave_max` hands any lane the group's amax, and after it a lane touches
/// only its own elements. Generic over the scale rule: the group's amax starts at `seed`, and
/// `scales(amax)` gives the divisor and multiplier of the round trip.
///
/// The C and this kernel until 2026-12-24 ran one THREAD per group, `2 · block` loads one after
/// another: 44 us for one 512-wide row. `maxnum` is exactly associative and commutative over
/// these magnitudes, so the wave's reduction gives the same amax bit for bit.
#[inline(always)]
unsafe fn act_quant_prefix(a: ActQuantPrefix, seed: f32, scales: impl Fn(f32) -> GroupScale) {
    // SAFETY: `block > 0`, `n > 0` and `n % block == 0` (1001, 1004), so `nb >= 1`.
    let nb = unchecked_div(a.n, a.block) as usize;
    // `as u32 as usize`: the unsigned 32-bit index widened, which equals the C's `size_t` product
    // for every grid under 2^32 threads (the launcher's `dim3` is 32-bit too).
    let t = elementwise_id() as u32 as usize;
    let (id, lane) = (t / WAVE, t % WAVE);
    if id >= a.rows as usize * nb {
        return;
    }
    let off =
        unchecked_div(id, nb) * a.row_stride as usize + unchecked_rem(id, nb) * a.block as usize;
    let (seg, out) = (a.src.add(off), a.dst.add(off));
    let (mut amax, block) = (seed, a.block as usize);
    for_usize(lane, block, WAVE, |i| amax = maxnum(amax, (*seg.add(i)).abs()));
    let g = scales(wave_max(amax));
    for_usize(lane, block, WAVE, |i| *out.add(i) = act_quant_roundtrip_by(*seg.add(i), g));
}

kernels! {
    /// `kernel.py::act_quant`'s rule: amax floored at 1e-4, one power-of-two scale both ways.
    /// V4, V4.1, DSpark and the Qwen3.8 sibling's experts (`docs/reference/kernel-inventory.md`).
    act_quant_f8_prefix(a: ActQuantPrefix) => act_quant_prefix(a, ACT_QUANT_AMAX_FLOOR, group_scale::pow2_scales);
    /// First-party W8A8's rule (`group_scale::amax_div_scales`): amax from zero, `s = amax / 448`,
    /// divide by `max(s, 1e-12)`, multiply back by `s`. Same kernarg and guard as the entry above.
    /// Qwen4-35B-A3B's routed experts. Scored bitwise against
    /// `rivoli_oracles::tileq::AS_WRITTEN` by `kernel_act_quant_amax.rs`.
    act_quant_f8_amax_prefix(a: ActQuantPrefix) => act_quant_prefix(a, 0.0, group_scale::amax_div_scales);
}

/// `row`'s block-wide `Σ term(x)` through the `red` tree (`block_sum_lds`).
#[inline(always)]
unsafe fn row_sum(row: *const f32, d: i32, term: impl Fn(f32, f32) -> f32) -> f32 {
    let mut p = 0.0f32;
    for_i32(tid(), d, ROW_BLOCK, |i| p = term(*row.add(i), p));
    block_sum_lds(p, lds(), tid() as usize, ROW_BLOCK as usize)
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn rmsnorm_batch(a: RmsNormRows) {
    let row = a.x.add(bid() as usize * a.d as usize);
    let sum = row_sum(row, a.d, |v, p| p + v * v);
    let rs = 1.0 / sqrt(sum / a.d as f32 + a.eps);
    for_i32(tid(), a.d, ROW_BLOCK, |i| {
        *row.add(i) = rbf16(*a.w.add(i) * (*row.add(i) * rs))
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn qk_norm(a: QkNorm) {
    let row = a.q.add(bid() as usize * a.d as usize);
    let var = rbf16(row_sum(row, a.d, |v, p| p + rbf16(v * v)) / a.d as f32);
    let rs = rbf16(1.0 / sqrt(rbf16(var + a.eps)));
    for_i32(tid(), a.d, ROW_BLOCK, |i| {
        *row.add(i) = rbf16(*row.add(i) * rs)
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn rope_adjacent(a: RopeAdjacent) {
    let b = bid() as i32;
    let row = a.x.add(b as usize * a.row_len as usize);
    let seg = row.add((a.row_len - a.rd) as usize);
    let t = a
        .tbl
        // SAFETY: `rows_per_pos > 0` (1001).
        .add((a.pos0 + unchecked_div(b, a.rows_per_pos)) as usize * a.rd as usize);
    for_i32(tid(), a.rd / 2, ROW_BLOCK, |i| {
        let c = *t.add(2 * i);
        let s = if a.inverse != 0 {
            -*t.add(2 * i + 1)
        } else {
            *t.add(2 * i + 1)
        };
        let (x, y) = (*seg.add(2 * i), *seg.add(2 * i + 1));
        *seg.add(2 * i) = x * c - y * s;
        *seg.add(2 * i + 1) = y * c + x * s;
    });
    sync_threads();
    for_i32(tid(), a.row_len, ROW_BLOCK, |i| {
        *row.add(i) = rbf16(*row.add(i))
    });
}

/// `R` token rows through ONE read of `w[j]` (bf16-rounded output).
///
/// Each wave folds `R` consecutive rows `[r0 .. r0 + R)` for output `j` via `dot_fp8_wave_r`,
/// keeping the exact per-row ascending fold order of `R = 1` so every row is bit-identical to
/// `gemv_fp8_bf16` while reading weights once per `R` rows instead of `R` times.
#[inline(always)]
unsafe fn gemv_fp8_bf16_impl<const R: usize, const U: usize>(a: GemvFp8Bf16) {
    let lut = fp8_lut();
    let id = bid() as usize * ROWS_PER_BLOCK + tid() as usize / WAVE;
    let n_out = a.n_out as usize;
    let m_chunks = unchecked_div(a.m as usize, R);
    if id >= m_chunks * n_out {
        return;
    }
    // SAFETY: `n_out > 0`, `groups > 0`, `n_out % groups == 0` (1001, 1004).
    let (chunk, j) = (unchecked_div(id, n_out), unchecked_rem(id, n_out));
    let r0 = chunk * R;
    let k = a.k as usize;
    let groups = a.groups as usize;
    // The C's `int` division, `(size_t)(j / (n_out / groups))`.
    let group = unchecked_div(j as i32, unchecked_div(a.n_out, a.groups)) as usize;
    let x = RowsView {
        x: a.x.add((r0 * groups + group) * k),
        stride: groups * k,
    };
    let w = Fp8Row {
        w: a.w.add(j * k),
        scale: a
            .wscale
            .add((j >> blk_shift(a.block)) * tiles(a.k, a.block)),
        lut,
        i_dim: k,
        block: a.block,
    };
    let lane = tid() as usize & (WAVE - 1);
    let accs = dot_fp8_wave_r::<R, U>(x, w, lane);
    if lane == 0 {
        for (t, &acc) in accs.iter().enumerate() {
            *a.out.add((r0 + t) * n_out + j) = rbf16(acc);
        }
    }
}

/// Unroll depth of the `R`-row `gemv_fp8_bf16`, indexed by `R`. Unrolling only issues more
/// dword loads before the folds; each lane's chain stays ascending, so every depth is
/// bit-identical. Measured 2026-12-09 at V4.1's trunk shapes with weights rotated past the
/// MALL (cold, as in decode): on gfx1151 depth 1 held the long-`k` rows (`wo_b` k = 8192,
/// `wo_a` k = 4096) at ~115 GB/s for every `R >= 2`, against 167 at `R = 1`; depth 4 lifts
/// `R = 2, 3` to ~153, and `R = 4, 5` peak at depths 3 and 2 (143 / 132 GB/s; depth 4 there
/// fell back to ~113, and 8 at `R = 2` to ~119). gfx1010 is best at depth 1 for every `R` (its
/// `R = 5` `wo_b` falls 108 -> 89 GB/s at depth 2), so the drafter's schedule is unchanged.
#[cfg(not(feature = "gfx10"))]
const FP8_ROWS_UNROLL: [usize; 6] = [0, FP8_SINGLE_ROW_UNROLL, 4, 4, 3, 2];
#[cfg(feature = "gfx10")]
const FP8_ROWS_UNROLL: [usize; 6] = [0, FP8_SINGLE_ROW_UNROLL, 1, 1, 1, 1];

kernels! {
    /// One WAVE per output; `x`'s row for output `j` is its group's (`groups` query heads sharing a
    /// weight slice); the single-row fp8 dot at its measured unroll; the store bf16-rounded.
    gemv_fp8_bf16(a: GemvFp8Bf16) => gemv_fp8_bf16_impl::<1, FP8_SINGLE_ROW_UNROLL>(a);

    /// Multi-row `gemv_fp8_bf16` (`R = 2..=4`): reads each fp8 weight row once for `R` token rows,
    /// at [`FP8_ROWS_UNROLL`]'s depth for `R`.
    gemv_fp8_bf16_r2(a: GemvFp8Bf16) => gemv_fp8_bf16_impl::<2, { FP8_ROWS_UNROLL[2] }>(a);
    gemv_fp8_bf16_r3(a: GemvFp8Bf16) => gemv_fp8_bf16_impl::<3, { FP8_ROWS_UNROLL[3] }>(a);
    gemv_fp8_bf16_r4(a: GemvFp8Bf16) => gemv_fp8_bf16_impl::<4, { FP8_ROWS_UNROLL[4] }>(a);

    /// `R = 5`: the DSpark draft block in one weight read, where `r4` + an `r1` tail read every
    /// weight twice (the tail alone was ~0.64 ms of each 5-6 ms drafter layer on gfx1010,
    /// rocprofv3 2026-12-08).
    gemv_fp8_bf16_r5(a: GemvFp8Bf16) => gemv_fp8_bf16_impl::<5, { FP8_ROWS_UNROLL[5] }>(a);
}
