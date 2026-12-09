//! `gemv_fp8_r4` / `gemv_bf16_r4` and their eight-row twins — the multi-token-row GEMVs a
//! verify block runs, scored on the device against as many single-row launches of the kernel
//! they widen.
//!
//! **The comparison is bitwise (`to_bits`), not relative, and that is the contract.** Every
//! `_rN` kernel is the `R = 1` dot's chain with `R` independent accumulators: the fp8 dword
//! pass folds its columns in the same ascending order for every row, the split-K route folds
//! the same wave partials in the same ascending order, and the bf16 pair-of-dwords schedule is
//! unchanged per row. So a caller that swaps `N × gemv_fp8(nrow = 1)` for one `gemv_fp8_rN` (or
//! `gemv_bf16` for `gemv_bf16_rN`) gets the SAME logits — which is what lets a speculative
//! verify pass reproduce single-token decode exactly instead of approximately.
//!
//! **Both fp8 routes are swept.** `i_dim = 1536` takes the rowwise kernel and `4096` / the
//! Glimmer hidden width take split-K, at the same `GEMV_SPLITK_MIN_IDIM` threshold the
//! single-row launcher uses — the threshold is shared, so the comparison is like for like.
//!
//! **The bf16 row-alignment condition is stated, not assumed.** At `R > 1` the vector path
//! needs `i_dim % 4 == 0` (every row's `x + r·i_dim` 16-byte aligned, the same rule
//! `gemv_i8_rows` carries); a ragged `i_dim` takes the scalar path for all rows, which is a
//! re-association rather than the `R = 1` bytes, so that case is scored with the suite's
//! relative tolerance instead.
//!
//! Run on the device under `flock /var/run/sys-gpu.lock`, single-threaded (`--test-threads=1`).

#![cfg(feature = "rocm")]

mod common;

use common::Lcg;
use common::{assert_guard, assert_rel, back, dev, draws, f32b, f32v, ok, u16b, zeros};
use rivoli_backend::hip::{
    launch_gemv_bf16, launch_gemv_bf16_r4, launch_gemv_bf16_r8, launch_gemv_fp8,
    launch_gemv_fp8_r4, launch_gemv_fp8_r8,
};
use rivoli_core::num::f32_to_bf16;

/// The two verify-block widths the tree launches: four rows (the historical block) and eight
/// (a DFlash2 step, whose drafter drafts seven tokens against one anchor — so the target's
/// 25.8 GB of projections is read ONCE per step rather than twice).
const WIDTHS: [usize; 2] = [4, 8];

/// The relative floor for the one shape that is a re-association rather than a byte match —
/// `kernel_gemv_bf16.rs`'s measured provenance (1.85e-7 of `max |y|` at the widest case).
const TOL: f32 = 1e-5;

/// A GEMV's two extents, named so a call site cannot transpose two interchangeable `usize`s
/// and so [`single_row_output`] strides by one bundle instead of taking another `usize`.
#[derive(Clone, Copy, Debug)]
struct Extents {
    o_dim: usize,
    i_dim: usize,
}

impl Extents {
    const fn new(o_dim: usize, i_dim: usize) -> Self {
        Self { o_dim, i_dim }
    }
}

/// One fp8 shape: the two extents and the tile scale's block width.
#[derive(Clone, Copy, Debug)]
struct Fp8Case {
    o_dim: usize,
    i_dim: usize,
    block: usize,
}

impl Fp8Case {
    const fn new(o_dim: usize, i_dim: usize, block: usize) -> Self {
        Self {
            o_dim,
            i_dim,
            block,
        }
    }

    /// The two extents [`single_row_output`] strides by; the tile width stays this case's own.
    const fn extents(self) -> Extents {
        Extents::new(self.o_dim, self.i_dim)
    }
}

/// Rowwise first (1536 and a tile-4 shape with a ragged 1000-wide column count), then split-K
/// (exactly 4096, and Glimmer's 6656 `hidden`).
const FP8_CASES: [Fp8Case; 4] = [
    Fp8Case::new(20, 1536, 128),
    Fp8Case::new(8, 1000, 4),
    Fp8Case::new(9, 4096, 128),
    Fp8Case::new(5, 6656, 128),
];

/// The bf16 shapes, all `i_dim % 4 == 0` or below one wave step so the bit match is the
/// contract: one wave step (256), a step plus a tail (272), Glimmer's `hidden` (6656), a
/// width the single-row kernel also reduces scalar-only (16), and 260 — `i_dim % 8 == 4`, so
/// the two weight rows `gemv_bf16_r4`'s waves pair disagree on 16-byte alignment and the pair
/// runs one row at a time — at an odd `o_dim`, whose last wave owns one row.
const BF16_CASES: [Extents; 5] = [
    Extents::new(17, 16),
    Extents::new(17, 256),
    Extents::new(384, 272),
    Extents::new(128, 6656),
    Extents::new(33, 260),
];

/// `n` fp8-e4m3 codes from `r`'s stream, with the two NaN codes (`0x7f`, `0xff`) moved to
/// finite neighbours so the byte comparison scores the accumulation rather than NaN payload
/// propagation.
fn fp8_codes(r: &mut Lcg, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| {
            let v = (r.f() * 128.0) as i32 as u8;
            if v & 0x7f == 0x7f { v - 1 } else { v }
        })
        .collect()
}

/// `rows` single-row launches into a fresh `rows · o_dim` buffer, returned as bytes.
///
/// One body for both GEMVs rather than two near-identical loops — the launchers differ only in
/// the call, which is the closure.
fn single_row_output(
    x: *const f32,
    e: Extents,
    rows: usize,
    launch: impl Fn(*const f32, *mut f32) -> anyhow::Result<()>,
) -> rivoli_engine::device::DeviceBuf {
    let mut y = zeros(rows * e.o_dim * 4);
    for row in 0..rows {
        // SAFETY: `row < rows`, so both offsets stay inside the caller's allocations.
        let (xr, yr) = unsafe {
            (
                x.add(row * e.i_dim),
                (y.ptr_mut() as *mut f32).add(row * e.o_dim),
            )
        };
        ok(launch(xr, yr), "single-row launch");
    }
    y
}

/// One `_rN` launch's `rows · o_dim` output, returned as bytes.
fn batched_output(
    e: Extents,
    rows: usize,
    launch: impl FnOnce(*mut f32) -> anyhow::Result<()>,
) -> rivoli_engine::device::DeviceBuf {
    let mut y = zeros(rows * e.o_dim * 4);
    ok(launch(y.ptr_mut() as *mut f32), "batched launch");
    y
}

/// Element-for-element `to_bits` equality, naming the first disagreement.
fn bit_eq(want: &[f32], got: &[f32], label: &str) {
    assert_eq!(want.len(), got.len(), "{label}: length");
    for (k, (w, g)) in want.iter().zip(got).enumerate() {
        assert_eq!(w.to_bits(), g.to_bits(), "{label}: element {k}: {w} vs {g}");
    }
}

/// One fp8 case end to end at `rows` rows: the single-row launches, one `_rN`, then the bytes.
fn check_fp8(c: Fp8Case, rows: usize, salt: u64) {
    let Fp8Case {
        o_dim,
        i_dim,
        block,
    } = c;
    let mut r = Lcg(salt);
    let packed_codes = fp8_codes(&mut r, o_dim * i_dim);
    let x = draws(&mut r, rows * i_dim);
    let scale = draws(&mut r, o_dim.div_ceil(block) * i_dim.div_ceil(block));
    let (xb, pb, sb) = (dev(&f32b(&x)), dev(&packed_codes), dev(&f32b(&scale)));
    let (xp, wp, sp) = (xb.ptr() as *const f32, pb.ptr(), sb.ptr() as *const f32);
    let want = single_row_output(xp, c.extents(), rows, |xr, yr| unsafe {
        launch_gemv_fp8(xr, wp, sp, o_dim, i_dim, block, 1, yr)
    });
    // SAFETY: `x` is `rows·i_dim` f32, `y` is `rows·o_dim` writable f32, neither aliasing `w`;
    // all three outlive the null-stream launch.
    let got = batched_output(c.extents(), rows, |out| unsafe {
        launch_fp8_batch(rows, (xp, wp, sp, out), c)
    });
    bit_eq(
        &f32v(&back(&want)),
        &f32v(&back(&got)),
        &format!("fp8 {rows} rows {c:?}"),
    );
}

unsafe fn launch_fp8_batch(
    rows: usize,
    (x, w, s, out): (*const f32, *const u8, *const f32, *mut f32),
    c: Fp8Case,
) -> anyhow::Result<()> {
    if rows == 8 {
        unsafe { launch_gemv_fp8_r8(x, w, s, c.o_dim, c.i_dim, c.block, out) }
    } else {
        unsafe { launch_gemv_fp8_r4(x, w, s, c.o_dim, c.i_dim, c.block, out) }
    }
}

/// One bf16 shape end to end at `rows` rows: the single-row launches, one `_rN`, then the bytes.
fn check_bf16(e: Extents, rows: usize, salt: u64) {
    let Extents { o_dim, i_dim } = e;
    let mut r = Lcg(salt);
    let codes: Vec<u16> = draws(&mut r, o_dim * i_dim)
        .into_iter()
        .map(f32_to_bf16)
        .collect();
    let x = draws(&mut r, rows * i_dim);
    let (xb, wb) = (dev(&f32b(&x)), dev(&u16b(&codes)));
    let (xp, wp) = (xb.ptr() as *const f32, wb.ptr() as *const u16);
    let want = single_row_output(xp, e, rows, |xr, yr| unsafe {
        launch_gemv_bf16(xr, wp, o_dim, i_dim, 1, yr, std::ptr::null_mut())
    });
    // SAFETY: `x` is `rows·i_dim` f32, `y` `rows·o_dim` writable f32, `w` `o_dim·i_dim` u16;
    // none alias, and all outlive the null-stream launch.
    let got = batched_output(e, rows, |out| unsafe {
        if rows == 8 {
            launch_gemv_bf16_r8(xp, wp, o_dim, i_dim, out, std::ptr::null_mut())
        } else {
            launch_gemv_bf16_r4(xp, wp, o_dim, i_dim, out, std::ptr::null_mut())
        }
    });
    let (want, got) = (f32v(&back(&want)), f32v(&back(&got)));
    let label = format!("bf16 {rows} rows o={o_dim} i={i_dim}");
    if i_dim & 3 == 0 {
        bit_eq(&want, &got, &label);
    } else {
        assert_rel(&want, &got, &label, TOL);
    }
}

/// Every fp8 case at four rows: both routes, every row bit-identical to its single-row launch.
#[test]
fn gemv_fp8_r4_rows_are_bit_identical_to_nrow_1() {
    for (k, &c) in FP8_CASES.iter().enumerate() {
        check_fp8(c, WIDTHS[0], 0x5eed + k as u64);
    }
}

/// The same at eight rows — the DFlash2 verify width, where the split-K route's LDS carve is
/// `gemv_fp8_splitk_lds_bytes(8)` and every row must still be the single-row bytes.
#[test]
fn gemv_fp8_r8_rows_are_bit_identical_to_nrow_1() {
    for (k, &c) in FP8_CASES.iter().enumerate() {
        check_fp8(c, WIDTHS[1], 0x8eed + k as u64);
    }
}

/// Every bf16 case at four rows, bit for bit; plus the ragged width, which is the scalar
/// fallback and is scored relative because its association intentionally differs from the
/// vectorized row.
#[test]
fn gemv_bf16_r4_rows_are_bit_identical_to_single_row_launches() {
    for (k, &e) in BF16_CASES.iter().enumerate() {
        check_bf16(e, WIDTHS[0], 0xbf16 + k as u64);
    }
    check_bf16(Extents::new(17, 257), WIDTHS[0], 0x5a77);
}

/// The same at eight rows, ragged width included.
#[test]
fn gemv_bf16_r8_rows_are_bit_identical_to_single_row_launches() {
    for (k, &e) in BF16_CASES.iter().enumerate() {
        check_bf16(e, WIDTHS[1], 0x8b16 + k as u64);
    }
    check_bf16(Extents::new(17, 257), WIDTHS[1], 0x5a78);
}

/// The launchers' refusals at both widths: the fp8 triple in the C's order (extents/tile 1001,
/// then a non-power-of-two tile 1003) reached without an `nrow` parameter, and the bf16
/// family's extent pair. Every buffer is eight rows; a refused launch dereferences none of them.
#[test]
fn gemv_verify_geometry_is_guarded() {
    let (xb, pb, sb) = (dev(&f32b(&[1.0; 8])), dev(&[0u8; 8]), dev(&f32b(&[1.0])));
    let (wb, mut yb) = (dev(&u16b(&[0u16; 8])), zeros(8 * 8 * 4));
    let (xp, wp, sp) = (xb.ptr() as *const f32, pb.ptr(), sb.ptr() as *const f32);
    let bw = wb.ptr() as *const u16;
    let out = yb.ptr_mut() as *mut f32;
    let fp8 = |rows, o_dim, i_dim, block| unsafe {
        launch_fp8_batch(rows, (xp, wp, sp, out), Fp8Case::new(o_dim, i_dim, block))
    };
    let bf16 = |rows, o_dim, i_dim| unsafe {
        if rows == 8 {
            launch_gemv_bf16_r8(xp, bw, o_dim, i_dim, out, std::ptr::null_mut())
        } else {
            launch_gemv_bf16_r4(xp, bw, o_dim, i_dim, out, std::ptr::null_mut())
        }
    };
    for rows in WIDTHS {
        assert_guard(fp8(rows, 0, 4, 128), Some(1001), "fp8 o_dim = 0");
        assert_guard(fp8(rows, 4, 0, 128), Some(1001), "fp8 i_dim = 0");
        assert_guard(fp8(rows, 4, 4, 0), Some(1001), "fp8 block = 0");
        assert_guard(fp8(rows, 4, 4, 3), Some(1003), "fp8 block = 3");
        assert_guard(bf16(rows, 0, 4), Some(1001), "bf16 o_dim = 0");
        assert_guard(bf16(rows, 4, 0), Some(1001), "bf16 i_dim = 0");
    }
}
