//! The fp8-e4m3 TILE-scaled dot and the LDS LUT it decodes through. Port of `dot_fp8.hpp` at
//! tag `archive/hip-kernels`.
//!
//! fp8's scale is a tile grid shared by `block` output rows, so the CALLER picks the scale
//! row and the loop indexes it by `i >> blk_shift(block)`.
//!
//! **Fused sites, read from hipcc's gfx1151 ISA:** the quad is `rowview::quad`; the
//! accumulator is `fma(s, quad, acc)`; a tail column is `fma(x·l, s, acc)` (`v_mul` +
//! `v_fmac`).
//!
//! The C++ single-row `fp8_dot_strided` (unroll 8) and `fp8_dot_strided_r` (no unroll) were
//! one loop written twice; their own note says R=1 is bit-identical to the single form. Here
//! they are ONE function with the unroll depth a parameter, so each caller keeps the
//! schedule C++ measured for it.

use core::array::from_fn;
use core::intrinsics::fmuladd;

use super::formats::e4m3f;
use super::reduce::{WAVE, wave_sum, wave_total};
use super::rowview::{LaneSpan, Rows, RowsView, blk_shift, for_strided, quad};

/// Fill a 256-float LDS table with `e4m3f(byte)`. The caller passes its thread index and
/// barriers before use; a block of >= 256 threads fills it whole.
///
/// # Safety
/// `lut` must point at 256 writable floats.
#[inline(always)]
pub unsafe fn e4m3_lut_build(lut: *mut f32, tid: usize) {
    if tid < 256 {
        // SAFETY: `tid < 256`.
        unsafe { *lut.add(tid) = e4m3f(tid as u8) };
    }
}

/// One packed fp8 weight row: `w` = `packed[o*i_dim..]`, `scale` = the caller-picked tile
/// scale row, `lut` the block's `e4m3_lut_build` table. Element `i` is
/// `lut[w[i]] * scale[i >> blk_shift(block)]`.
#[derive(Clone, Copy)]
pub struct Fp8Row {
    pub w: *const u8,
    pub scale: *const f32,
    pub lut: *const f32,
    pub i_dim: usize,
    pub block: i32,
}

/// Unroll depth of the single-row split dot (`gemv_fp8_bf16` via `dot_fp8_wave`), M7
/// (`docs/investigations/v4-decode-decomposition.md` §M7 in the archive tree): un-unrolled,
/// each wave held one 128-B weight request in flight and the kernel ran at 2–2.8× its bytes;
/// depth 8 puts 1 KB in flight at VGPR 86 (= 96/wave, 16 waves/SIMD). The next granule
/// (> 96) drops to 12 waves, so a change that grows this body must re-read the ISA's VGPR
/// count. The R-row `gemv_fp8_bf16` picks its own depth per `R` and arch
/// (`mla.rs::FP8_ROWS_UNROLL`), because R multiplies the register cost.
pub const FP8_SINGLE_ROW_UNROLL: usize = 8;

/// Strided fp8 dot of R activation rows against one weight row, NO cross-thread reduction:
/// Σ over this thread's columns of `x·lut[w]·scale`. A dword (4 columns, one tile scale)
/// per step while the tile is at least 4 wide, a per-column tail after.
///
/// **gfx1010, R = 1, U = 1:** the single-dword step holds one `global_load_dword` in flight
/// at a time and caps the kernel at ~305 GB/s of the part's 436. `fp8_dword_pair` issues TWO
/// dwords' loads before consuming either, in the same ascending order, so the result stays
/// bit-identical to gfx1151's while the GDDR6 latency is hidden at ~30 VGPRs. A deeper `U`
/// keeps its own measured schedule, and so does gfx1151 — which is what
/// `tests/bit-identity.sh` scores against the tagged reference.
///
/// # Safety
/// `w.w`, `w.scale`, `w.lut` and the `R` rows of `x` must be readable over `w.i_dim`
/// columns; `w.w` must be 4-byte aligned when `w.block >= 4`; `w.block` a power of two.
#[inline(always)]
pub unsafe fn fp8_dot_strided_r<const R: usize, const U: usize>(
    x: RowsView,
    w: Fp8Row,
    span: LaneSpan,
) -> [f32; R] {
    // SAFETY: the caller's contract; `O = 1` is this function's own instantiation, and one
    // weight row is one row of the `O`-row form.
    unsafe { fp8_dot_strided_rows::<R, 1, U>(x, &[w], span)[0] }
}

/// Strided fp8 dot of `R` activation rows against `O` weight rows through ONE read of `x`:
/// `acc[k][r]` is `Σ_j s_k(j)·quad(x[r][4j..], lut[w_k[4j..]])` folded ascending in `j`, which
/// is [`fp8_dot_strided_r`]'s chain for every `(k, r)` — `O` adds independent accumulators and
/// ONE shared activation load, exactly as `R` does.
///
/// **Why `O` exists (measured on gfx1151, 2026-12-05).** At `O = 1` a block folds one weight
/// row and re-reads the whole `x` (`R·i_dim` f32) for it, so the L1-refill traffic is
/// `4R = 32` bytes per weight byte. `gemv_fp8_splitk_r8` ran at 72 GB/s, which is `2.3 TB/s /
/// 32` — the part's L1-refill ceiling, not a DRAM limit — and the same ratio reads off the
/// row-per-wave `gemv_fp8_r8`'s 139 GB/s at its `4` bytes per weight byte. `O` divides the
/// ratio by `O` and touches no fold order, so every row stays bit-identical to `O = 1`.
///
/// # Safety
/// As [`fp8_dot_strided_r`], for all `R` rows of `x` and every `w[k]`; the `O` weight rows must
/// share `i_dim` and `block`.
#[inline(always)]
pub unsafe fn fp8_dot_strided_rows<const R: usize, const O: usize, const U: usize>(
    x: RowsView,
    w: &[Fp8Row; O],
    span: LaneSpan,
) -> [[f32; R]; O] {
    let (n4, _) = fp8_steps(&w[0]);
    #[cfg(not(feature = "gfx10"))]
    let mut acc = unsafe { fp8_dword_pass::<R, O, U>(x, w, span, n4) };
    #[cfg(feature = "gfx10")]
    let mut acc = if (R, O, U) == (1, 1, 1) {
        let mut a = [[0.0f32; R]; O];
        // SAFETY: the caller's contract.
        a[0][0] = unsafe { fp8_dword_pair(x, w[0], span, n4) };
        a
    } else {
        // SAFETY: the caller's contract. R > 1, O > 1 or a deeper `U` keeps the C's measured
        // schedule: R and O multiply the register cost and those callers were measured at
        // budget.
        unsafe { fp8_dword_pass::<R, O, U>(x, w, span, n4) }
    };
    // SAFETY: the caller's obligation; `i < i_dim` keeps the byte and its tile scale in
    // bounds.
    unsafe { fp8_tail(x, w, span, &mut acc) };
    acc
}

/// `w`'s `(dword count, tile shift)`: the dword pass stops at `n4` dwords — at block 1 or 2 a
/// quad would straddle tiles and get `i0`'s scale, so the tail is correct there — and the tile
/// scale is indexed by `i >> bsh`.
#[inline(always)]
fn fp8_steps(w: &Fp8Row) -> (usize, u32) {
    let n4 = if w.block >= 4 { w.i_dim >> 2 } else { 0 };
    (n4, blk_shift(w.block) as u32)
}

/// The per-column tail after the dword pass, for every one of `O` weight rows: one column at a
/// time, ascending, `fma(x·l, s, acc)` — the C's scalar tail.
///
/// # Safety
/// As [`fp8_dot_strided_rows`].
#[inline(always)]
unsafe fn fp8_tail<const R: usize, const O: usize>(
    x: impl Rows,
    w: &[Fp8Row; O],
    span: LaneSpan,
    acc: &mut [[f32; R]; O],
) {
    let (n4, bsh) = fp8_steps(&w[0]);
    // SAFETY: the caller's obligation; `i < i_dim` keeps the byte and its tile scale in
    // bounds.
    unsafe {
        for_strided::<1>((n4 << 2) + span.start, w[0].i_dim, span.stride, |i| {
            for (a, wk) in acc.iter_mut().zip(w) {
                let l = *wk.lut.add(usize::from(*wk.w.add(i)));
                let s = *wk.scale.add(i >> bsh);
                for (r, v) in a.iter_mut().enumerate() {
                    *v = fmuladd(*x.at(r, i) * l, s, *v);
                }
            }
        });
    }
}

/// One dword's tile scale and its four LUT-decoded weights.
///
/// # Safety
/// `j` is a dword inside `w`'s row (`j < i_dim >> 2`), so the four bytes and the tile scale
/// are readable.
#[inline(always)]
unsafe fn fp8_meta(w: Fp8Row, j: usize, bsh: u32) -> (f32, [f32; 4]) {
    // SAFETY: the caller's contract.
    unsafe {
        let p = *w.w.cast::<u32>().add(j);
        let s = *w.scale.add((j << 2) >> bsh);
        (s, fp8_decode(w.lut, p))
    }
}

/// The four weights packed in `p`.
///
/// # Safety
/// `lut` is a block's built decode table.
#[inline(always)]
unsafe fn fp8_decode(lut: *const f32, p: u32) -> [f32; 4] {
    // SAFETY: a byte indexes the table's 256 entries.
    let at = |b: u32| unsafe { *lut.add((b & 0xff) as usize) };
    [at(p), at(p >> 8), at(p >> 16), at(p >> 24)]
}

/// Four activation columns of row `r`, from column `i0`.
///
/// # Safety
/// `i0 + 3` is inside row `r` of `x`.
#[inline(always)]
unsafe fn fp8_x(x: impl Rows, r: usize, i0: usize) -> [f32; 4] {
    // SAFETY: the caller's contract.
    unsafe {
        let p = x.at(r, i0);
        from_fn(|k| *p.add(k))
    }
}

/// The dword pass on its own: `U` dwords an iteration, ascending, `O` weight rows folded into
/// one read of `x`'s `R` rows, no cross-thread reduction.
///
/// One body for both arches because `fp8_dword_pair` is a different SCHEDULE of the same
/// arithmetic, not a different sum; a second spelling of this loop would be the clone the
/// duplication gate exists to catch.
///
/// # Safety
/// As [`fp8_dot_strided_r`], with `n4 = i_dim >> 2` its dword count.
#[inline(always)]
unsafe fn fp8_dword_pass<const R: usize, const O: usize, const U: usize>(
    x: RowsView,
    w: &[Fp8Row; O],
    span: LaneSpan,
    n4: usize,
) -> [[f32; R]; O] {
    let bsh = blk_shift(w[0].block) as u32;
    let mut acc = [[0.0f32; R]; O];
    // SAFETY: the caller's obligation; `j < n4` keeps the dword read and `i0 + 3 < i_dim` in
    // bounds.
    unsafe {
        for_strided::<U>(span.start, n4, span.stride, |j| {
            // The activation columns are the SAME for every weight row: load them once, then
            // fold each row's dword into them. `O = 1` is the old body, operation for
            // operation.
            let xs: [[f32; 4]; R] = from_fn(|r| fp8_x(x, r, j << 2));
            for (a, wk) in acc.iter_mut().zip(w) {
                let (s, l) = fp8_meta(*wk, j, bsh);
                for (r, v) in a.iter_mut().enumerate() {
                    *v = fmuladd(s, quad(xs[r], l), *v);
                }
            }
        });
    }
    acc
}

/// The gfx1010 single-row dword pass, TWO dwords in flight.
///
/// gfx1151's LLVM keeps the unrolled loop's loads moving; gfx1010's allocates ~30 VGPRs and
/// emits `3 loads -> s_waitcnt vmcnt(0) -> 8 FMAs` per dword. Loading both dwords (and their
/// scales, LUT entries and activations) before folding either lets the scheduler overlap two
/// GDDR6 round trips at once; the folds are ascending, so the f32 sum is unchanged bit for
/// bit.
///
/// # Safety
/// As [`fp8_dot_strided_r`], with `n4 = i_dim >> 2` its dword count.
#[cfg(feature = "gfx10")]
#[inline(always)]
unsafe fn fp8_dword_pair(x: RowsView, w: Fp8Row, span: LaneSpan, n4: usize) -> f32 {
    let bsh = blk_shift(w.block) as u32;
    let (start, stride) = (span.start, span.stride);
    let mut acc = 0.0f32;
    let mut j = start;
    // SAFETY: the caller's obligation; every index below is inside `w`'s row and `x`'s
    // columns, and `j < n4` keeps `i0 + 3 < i_dim`.
    unsafe {
        while j + stride < n4 {
            let j1 = j + stride;
            let (s0, l0) = fp8_meta(w, j, bsh);
            let (s1, l1) = fp8_meta(w, j1, bsh);
            let x0 = fp8_x(x, 0, j << 2);
            let x1 = fp8_x(x, 0, j1 << 2);
            acc = fmuladd(s0, quad(x0, l0), acc);
            acc = fmuladd(s1, quad(x1, l1), acc);
            j += stride * 2;
        }
        if j < n4 {
            let (s, l) = fp8_meta(w, j, bsh);
            acc = fmuladd(s, quad(fp8_x(x, 0, j << 2), l), acc);
        }
    }
    acc
}

/// One WAVE reduces one row for R activation rows: the strided dot over the wave's lanes,
/// then `wave_sum` (result on lane 0). `U` as `fp8_dot_strided_r`.
///
/// # Safety
/// As `fp8_dot_strided_r`; every lane of the wave must call it.
#[inline(always)]
pub unsafe fn dot_fp8_wave_r<const R: usize, const U: usize>(
    x: RowsView,
    w: Fp8Row,
    lane: usize,
) -> [f32; R] {
    // SAFETY: forwarded.
    let acc = unsafe {
        fp8_dot_strided_r::<R, U>(
            x,
            w,
            LaneSpan {
                start: lane,
                stride: WAVE,
            },
        )
    };
    acc.map(wave_sum)
}

/// Bytes of a cache line.
const LINE: usize = 128;

/// Ask for every cache line of the wave's weight rows at once, a line to a lane, and wait for none
/// of them. Waves that walk their rows in step otherwise stream from the same few pages and
/// channels (rows of a power-of-two width start at one offset): one activation row against a
/// 2048x4096 matrix took 65 us without this and 49 with it (gfx1151, 2026-12-25).
///
/// # Safety
/// Every row of `w` is readable over its columns.
#[inline(always)]
unsafe fn touch_rows<const O: usize>(w: &[Fp8Row; O], lane: usize) {
    for_strided::<1>(lane * LINE, w[0].i_dim, WAVE * LINE, |i| {
        // SAFETY: `i < i_dim`; the asm is empty, and keeps the loads from being dropped.
        unsafe {
            let any = w.iter().fold(0, |any, row| any | u32::from(*row.w.add(i)));
            core::arch::asm!("/* {0} */", in(vgpr32) any, options(nomem, nostack, preserves_flags));
        }
    });
}

/// `R` activation rows against `O` weight rows by one wave, reduced: `acc[o][r]` on every lane has
/// on lane 0 the bits [`dot_fp8_wave_r`] gives that pair. The same columns a lane, folded in the
/// same order at the same fused sites, and `wave_total` pairs lane 0's partials as `wave_sum`
/// does; a decoded weight serves `R` rows and a loaded activation `O` outputs. A lane loads `D`
/// dwords of each weight row before it folds them.
///
/// # Safety
/// As [`fp8_dot_strided_r`] for every row of `x` and of `w`; every lane of the wave calls it; and
/// where `block >= 4` the rows of `w` share one scale row.
#[inline(always)]
pub unsafe fn dot_fp8_tile<const R: usize, const O: usize, const D: usize>(
    x: impl Rows,
    w: [Fp8Row; O],
    lane: usize,
) -> [[f32; R]; O] {
    let (n4, bsh) = fp8_steps(&w[0]);
    let (lut, scale) = (w[0].lut, w[0].scale);
    let mut acc = [[0.0f32; R]; O];
    // SAFETY: the caller's contract; a dword is loaded or folded only at `j < n4`.
    unsafe {
        touch_rows(&w, lane);
        let load = |j: usize| w.map(|row| *row.w.cast::<u32>().add(j));
        let mut fold = |j: usize, packed: [u32; O]| {
            let xs: [[f32; 4]; R] = from_fn(|r| fp8_x(x, r, j << 2));
            let s = *scale.add((j << 2) >> bsh);
            acc = from_fn(|o| {
                let l = fp8_decode(lut, packed[o]);
                from_fn(|r| fmuladd(s, quad(xs[r], l), acc[o][r]))
            });
        };
        let mut j = lane;
        while j + (D - 1) * WAVE < n4 {
            let packed: [_; D] = from_fn(|d| load(j + d * WAVE));
            for_strided::<D>(0, D, 1, |d| fold(j + d * WAVE, packed[d]));
            j += D * WAVE;
        }
        for_strided::<1>(j, n4, WAVE, |j| fold(j, load(j)));
        let span = LaneSpan {
            start: lane,
            stride: WAVE,
        };
        fp8_tail(x, &w, span, &mut acc);
    }
    from_fn(|o| from_fn(|r| wave_total(acc[o][r])))
}
