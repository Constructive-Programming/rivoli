//! **The k-row GEMVs against k single-row launches, BIT-FOR-BIT** — `launch_gemv_fp8` at
//! `nrow` 2..=4 against `nrow = 1`, and `launch_gemv_bf16` likewise — the `nrow = 1` launch
//! being the serial decode's own; and the fixed-width verify launchers (`launch_gemv_fp8_r4`/
//! `_r8`, `launch_gemv_bf16_r4`/`_r8`) against the same single-row launches.
//!
//! **Why bitwise, and why that is honest here.** The speculative verify's gate is "decoded ids
//! identical to serial greedy", made true by construction (owner decision): each row of a
//! `k`-row launch must be the very bits the single-row kernel produces for that row. Each
//! kernel's per-row chain is the same code at every `R` (the `R` loop adds rows, never
//! reorders one — the notes at `dot_fp8.rs::fp8_dot_strided_r` and `linalg.rs::dot_bf16_wave_r`),
//! so this is a property of the arithmetic, and the comparison is `to_bits` with NaN as a class.
//! There is no tolerance to give provenance to.
//!
//! **What would hide a defect, and what stops it.** A kernel that writes nothing compares its
//! output buffer against the single run's: every single-row output is therefore asserted
//! FINITE first, so an unwritten or NaN k-row output cannot match it. A kernel that leaks one
//! row into another passes a fixture whose rows agree: each row is a different
//! `common::RowKind` (sign, magnitude, dynamic range, cancellation) and the single-row outputs
//! are asserted pairwise different. Each case counts the elements it actually compared, prints
//! the count, and fails if it is zero.
//!
//! **The shapes are Mini's** (`/var/db/rivoli/inkling-2-mini-fp8-f4-art`, resident header
//! read 2026-12-01): fp8-e4m3 block-128 `k`/`v` `[1024, 2304]`, `q`/`o_gate` `[3072, 2304]`,
//! `o` `[2304, 3072]`; bf16 lm_head `[200058, 2304]`, router `[128, 2304]`, rel-bias `[384,
//! 2304]`, sink `[24, 2304]`, sconv weight-proj `[32, 2304]`, message-gate down `[64, 4608]`
//! and forget/message `[2304, 64]` — plus the paths those do not reach (a tail-only width, a
//! one-step-plus-tail width, an unaligned row, a sub-quad fp8 tile, a ragged fp8 width). The
//! fixed widths add split-K at 4096 and Glimmer's 6656 (the `nrow` launcher stops at 2 rows
//! there), a tile-4 fp8 shape, and the one comparison here that is NOT bitwise: a ragged bf16
//! `i_dim` at `R > 1` takes the scalar path for every row — a re-association, not the `R = 1`
//! bytes — so it is scored relative at [`RAGGED_TOL`] (moved from `kernel_gemv_r4.rs`,
//! 2026-12-10).
//!
//! Run on the device under `flock /var/run/sys-gpu.lock`, single-threaded (`--test-threads=1`).
#![cfg(feature = "rocm")]

use rivoli_backend::hip::{
    launch_gemv_bf16, launch_gemv_bf16_r4, launch_gemv_bf16_r8, launch_gemv_fp8,
    launch_gemv_fp8_bf16, launch_gemv_fp8_r4, launch_gemv_fp8_r8,
};

mod common;
use common::{
    Mix, NROWS, RowCase as Case, Verdict, assert_guard, dev, f32b, pair_weights,
    score_rows as score, zeros,
};
use rivoli_engine::device::as_le_bytes;

/// The fixed-width verify launchers' two widths: four rows (the historical block) and eight (a
/// DFlash2 step, whose drafter drafts seven tokens against one anchor — so the target's 25.8 GB
/// of projections is read ONCE per step rather than twice).
const WIDTHS: [usize; 2] = [4, 8];

/// The relative floor for the ragged bf16 width, the one shape that is a re-association rather
/// than a byte match — `kernel_gemv_bf16.rs`'s measured provenance (1.85e-7 of `max |y|` at the
/// widest case, kernel against an f64 fold on uniform draws). It is carried over with
/// `kernel_gemv_r4.rs`'s case, not re-measured for this kernel-against-kernel comparison: the
/// device arm's `assert_rel` report prints the observed error, and that figure is owed here.
const RAGGED_TOL: f32 = 1e-5;

/// fp8 weights for one shape: codes with the two NaN codes stepped to their finite neighbours,
/// paired columns, and positive tile scales over `2^-10..2^1`.
fn fp8_weights(o_dim: usize, i_dim: usize, block: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut m = Mix(seed ^ 0xf8);
    let mut codes: Vec<u8> = (0..o_dim * i_dim)
        .map(|_| {
            let b = m.next() as u8;
            if b & 0x7f == 0x7f { b - 1 } else { b }
        })
        .collect();
    pair_weights(&mut codes, i_dim);
    let tiles = o_dim.div_ceil(block) * i_dim.div_ceil(block);
    let scales = (0..tiles)
        .map(|_| (1.5 + m.unit() * 0.5) * 2f32.powi((m.next() % 12) as i32 - 10))
        .collect();
    (codes, scales)
}

/// Mini's fp8 projections (o_dim, i_dim, block) — every one below the split-K bound, so every
/// one is on the row-grid route that has R = 3/4 — and two paths they do not reach: a ragged
/// width (a scalar tail after the quads) and a tile of 2 (no quads at all).
///
/// The ragged width is ONE output row: `fp8_dot_strided_r` reads dwords of the weight row,
/// which must be 4-byte aligned at `block >= 4`, and weight row `o` starts `o·301` bytes in —
/// aligned only at `o = 0` (`bit_identity/linalg.rs` uses `o_dim = 1` for the same reason).
const FP8_SHAPES: [(usize, usize, usize); 5] = [
    (1024, 2304, 128),
    (3072, 2304, 128),
    (2304, 3072, 128),
    (1, 301, 128),
    (9, 130, 2),
];

#[test]
fn gemv_fp8_k_rows_are_bit_identical_to_single_rows() {
    let mut examined = 0;
    for (s, &(o_dim, i_dim, block)) in FP8_SHAPES.iter().enumerate() {
        let (codes, scales) = fp8_weights(o_dim, i_dim, block, s as u64);
        let (wb, sb) = (dev(&codes), dev(&f32b(&scales)));
        let (w, sc) = (wb.ptr(), sb.ptr() as *const f32);
        // SAFETY (both): `x` is `nrow·i_dim` live f32, `y` `nrow·o_dim` writable, the weight and
        // scale grid sized for the shape; the null-stream launch completes before `back` reads.
        let launch =
            |x, nrow, y| unsafe { launch_gemv_fp8(x, w, sc, o_dim, i_dim, block, nrow, y) };
        for nrow in NROWS {
            for seed in [0x51, 0x52] {
                let c = Case::aligned(o_dim, i_dim, nrow, seed);
                examined += score(c, "gemv_fp8", &launch, Verdict::Bits);
            }
        }
    }
    println!("gemv_fp8: {examined} outputs examined in all");
}

/// Row counts past `common::NROWS` only `gemv_fp8_bf16` instantiates: `R = 5`, the DSpark
/// draft block (the census reads this literal, `kernel_coverage`'s `ROW_SUITES`).
const NROWS_WIDE: [usize; 1] = [5];

/// V4.1 / DSpark `gemv_fp8_bf16` multi-row chunks (`R = 2..=5`, `m = 9` chunk + R = 5 tail, `groups > 1`)
/// compared bit-for-bit against single-row `m = 1` launches.
#[test]
fn gemv_fp8_bf16_k_rows_are_bit_identical_to_single_rows() {
    let mut examined = 0;
    let null = std::ptr::null_mut();
    for (s, &(o_dim, i_dim, block, groups)) in [
        (256usize, 512usize, 128usize, 1usize),
        (128, 384, 128, 4),
        (1, 301, 128, 1),
    ]
    .iter()
    .enumerate()
    {
        let (codes, scales) = fp8_weights(o_dim, i_dim, block, 0x41 ^ s as u64);
        let (wb, sb) = (dev(&codes), dev(&f32b(&scales)));
        let (w, sc) = (wb.ptr(), sb.ptr() as *const f32);
        let run_case = |nrow: usize, seed: u64| {
            // SAFETY: `x` holds `nrow · groups · i_dim` f32, `y` holds `nrow · o_dim` f32.
            let launch = |x, m, y| unsafe {
                launch_gemv_fp8_bf16(x, w, sc, m, o_dim, i_dim, block, groups, y, null)
            };
            let c = Case::aligned(o_dim, groups * i_dim, nrow, seed);
            score(c, "gemv_fp8_bf16", &launch, Verdict::Bits)
        };
        for nrow in NROWS {
            examined += run_case(nrow, 0x41);
        }
        // `m = 5` (one R = 5 launch, DSpark's block) and `m = 9` (R = 4 then R = 5).
        for nrow in NROWS_WIDE {
            examined += run_case(nrow, 0x45);
        }
        examined += run_case(9, 0x49);
    }
    println!("gemv_fp8_bf16: {examined} outputs examined in all");
}

/// fp8 at the fixed verify widths, both routes: the row grid (1536, and a tile-4 shape with a
/// ragged 1000-wide column count) and split-K (exactly 4096, and Glimmer's 6656 `hidden`) —
/// the multi-row split-K path the `nrow` launcher refuses past two rows. The launcher shares
/// the single-row `i_dim` threshold, so the comparison is route-for-route.
const FP8_VERIFY_SHAPES: [(usize, usize, usize); 4] = [
    (20, 1536, 128),
    (8, 1000, 4),
    (9, 4096, 128),
    (5, 6656, 128),
];

#[test]
fn gemv_fp8_verify_widths_are_bit_identical_to_single_rows() {
    let mut examined = 0;
    for (s, &(o_dim, i_dim, block)) in FP8_VERIFY_SHAPES.iter().enumerate() {
        let (codes, scales) = fp8_weights(o_dim, i_dim, block, 0x84 ^ s as u64);
        let (wb, sb) = (dev(&codes), dev(&f32b(&scales)));
        let (w, sc) = (wb.ptr(), sb.ptr() as *const f32);
        // SAFETY: as `gemv_fp8_k_rows…` — `x` `nrow·i_dim`, `y` `nrow·o_dim`, the weight and
        // scale grid sized for the shape; `nrow` is 1 or one of [`WIDTHS`].
        let launch = |x, nrow, y| unsafe {
            match nrow {
                1 => launch_gemv_fp8(x, w, sc, o_dim, i_dim, block, 1, y),
                4 => launch_gemv_fp8_r4(x, w, sc, o_dim, i_dim, block, y),
                8 => launch_gemv_fp8_r8(x, w, sc, o_dim, i_dim, block, y),
                n => panic!("no fp8 verify launcher at {n} rows"),
            }
        };
        for nrow in WIDTHS {
            let c = Case::aligned(o_dim, i_dim, nrow, 0x84);
            examined += score(c, "gemv_fp8_rN", &launch, Verdict::Bits);
        }
    }
    println!("gemv_fp8_rN: {examined} outputs examined in all");
}

/// bf16 codes over `2^-127..2^1` with both signs (no Inf/NaN exponent), paired columns.
fn bf16_weights(o_dim: usize, i_dim: usize, seed: u64) -> Vec<u16> {
    let mut m = Mix(seed ^ 0xbf);
    let mut w = Vec::with_capacity(o_dim * i_dim);
    while w.len() < o_dim * i_dim {
        let r = m.next();
        w.extend((0..4).map(|k| ((r >> (16 * k)) as u16) & 0xbfff));
    }
    w.truncate(o_dim * i_dim);
    pair_weights(&mut w, i_dim);
    w
}

/// Which bf16 launcher a shape's k-row cases run. The single rows always run the `nrow`
/// launcher at 1.
#[derive(Clone, Copy, PartialEq)]
enum Route {
    /// The `nrow` launcher at [`NROWS`], bitwise.
    Nrow,
    /// The fixed-width launchers at [`WIDTHS`], bitwise (`i_dim % 4 == 0`, or below one step).
    Fixed,
    /// The fixed-width launchers at a ragged `i_dim`: the scalar fallback, relative.
    Ragged,
}

/// Every bf16 case at one shape, `x_offs` the row offsets to run (`[0]`, or also an unaligned
/// one). The weight is uploaded once per shape — lm_head's is 922 MB.
fn bf16_shape(o_dim: usize, i_dim: usize, x_offs: &[usize], route: Route) -> usize {
    let wb = dev(as_le_bytes(&bf16_weights(o_dim, i_dim, o_dim as u64)));
    let w = wb.ptr() as *const u16;
    let null = std::ptr::null_mut();
    // SAFETY: as the fp8 case — `x` `nrow·i_dim`, `y` `nrow·o_dim`, `w` `o_dim·i_dim`.
    let launch = |x, nrow, y| unsafe {
        match (route, nrow) {
            (Route::Nrow, _) | (_, 1) => launch_gemv_bf16(x, w, o_dim, i_dim, nrow, y, null),
            (_, 4) => launch_gemv_bf16_r4(x, w, o_dim, i_dim, y, null),
            (_, 8) => launch_gemv_bf16_r8(x, w, o_dim, i_dim, y, null),
            (_, n) => panic!("no bf16 verify launcher at {n} rows"),
        }
    };
    let (rows, label, verdict): (&[usize], _, _) = match route {
        Route::Nrow => (&NROWS, "gemv_bf16", Verdict::Bits),
        Route::Fixed => (&WIDTHS, "gemv_bf16_rN", Verdict::Bits),
        Route::Ragged => (&WIDTHS, "gemv_bf16_rN", Verdict::Rel(RAGGED_TOL)),
    };
    let mut examined = 0;
    for &x_off in x_offs {
        for &nrow in rows {
            for seed in [0xb1, 0xb2] {
                let c = Case {
                    x_off,
                    ..Case::aligned(o_dim, i_dim, nrow, seed)
                };
                examined += score(c, label, &launch, verdict);
            }
        }
    }
    examined
}

/// Mini's small bf16 projections, then the paths they leave out: tail only (16), one vector
/// step plus a 16-column tail (272) — each also with every row one float off alignment.
#[test]
fn gemv_bf16_k_rows_are_bit_identical_to_single_rows() {
    let mut examined = 0;
    for (o_dim, i_dim) in [(128, 2304), (384, 2304), (24, 2304), (32, 2304), (64, 4608)] {
        examined += bf16_shape(o_dim, i_dim, &[0], Route::Nrow);
    }
    examined += bf16_shape(2304, 64, &[0, 1], Route::Nrow);
    examined += bf16_shape(17, 16, &[0, 1], Route::Nrow);
    examined += bf16_shape(17, 272, &[0, 1], Route::Nrow);
    examined += bf16_shape(5, 2304, &[1], Route::Nrow);
    println!("gemv_bf16: {examined} outputs examined in all");
}

/// The fixed-width launchers: tail only (16), one wave step (256), a step plus a tail (272),
/// Glimmer's `hidden` (6656), and 260 — `i_dim % 8 == 4`, so the two weight rows
/// `gemv_bf16_r4`'s waves pair disagree on 16-byte alignment and the pair runs one row at a
/// time — at an odd `o_dim`, whose last wave owns one row, all bit for bit; then the ragged 257,
/// the scalar fallback, relative.
#[test]
fn gemv_bf16_verify_widths_match_single_rows() {
    let mut examined = 0;
    for (o_dim, i_dim) in [(17, 16), (17, 256), (384, 272), (128, 6656), (33, 260)] {
        examined += bf16_shape(o_dim, i_dim, &[0], Route::Fixed);
    }
    examined += bf16_shape(17, 257, &[0], Route::Ragged);
    println!("gemv_bf16_rN: {examined} outputs examined in all");
}

/// Mini's lm_head, `[200058, 2304]` (live rows only, T14) — its own test so its 922 MB weight
/// is held for no longer than its own cases.
#[test]
fn gemv_bf16_k_rows_lm_head_is_bit_identical_to_single_rows() {
    let examined = bf16_shape(200_058, 2304, &[0], Route::Nrow);
    println!("gemv_bf16 lm_head: {examined} outputs examined");
}

/// The row-count rules: fp8 accepts `1..=4` on the row-grid route and `1..=2` on split-K
/// (`i_dim >= 4096`), refusing the rest with 1004; bf16 accepts `1..=4` and refuses 0, 5,
/// and `nrow > 1` at an `i_dim` that is not a multiple of 4 (1004). The buffers are sized for
/// the largest accepted launch, so an accepted row really runs.
#[test]
fn k_row_launchers_guard_nrow() {
    let (i_dim, o_dim) = (4096usize, 8usize);
    let xb = dev(&f32b(&vec![0.5; 4 * i_dim]));
    let wb = dev(&vec![0x38u8; o_dim * i_dim * 2]);
    let sb = dev(&f32b(&vec![1.0; 64]));
    let mut yb = zeros(4 * o_dim * 4);
    let (x, w, s, y) = (
        xb.ptr() as *const f32,
        wb.ptr(),
        sb.ptr() as *const f32,
        yb.ptr_mut() as *mut f32,
    );
    // SAFETY (all): every buffer covers the largest accepted launch at these extents; a refused
    // one returns before any device access.
    let fp8 = |i, nrow| unsafe { launch_gemv_fp8(x, w, s, o_dim, i, 128, nrow, y) };
    let null = std::ptr::null_mut();
    let bf16 = |i, nrow| unsafe { launch_gemv_bf16(x, w.cast(), o_dim, i, nrow, y, null) };
    for nrow in 1..=4 {
        assert_guard(fp8(2304, nrow), None, &format!("fp8 row grid nrow {nrow}"));
        assert_guard(bf16(2304, nrow), None, &format!("bf16 nrow {nrow}"));
    }
    for nrow in [0, 5] {
        assert_guard(
            fp8(2304, nrow),
            Some(1004),
            &format!("fp8 row grid nrow {nrow}"),
        );
        assert_guard(bf16(2304, nrow), Some(1004), &format!("bf16 nrow {nrow}"));
    }
    for nrow in 1..=2 {
        assert_guard(fp8(i_dim, nrow), None, &format!("fp8 split-K nrow {nrow}"));
    }
    for nrow in [0, 3, 4, 5] {
        assert_guard(
            fp8(i_dim, nrow),
            Some(1004),
            &format!("fp8 split-K nrow {nrow}"),
        );
    }
    assert_guard(bf16(18, 1), None, "bf16 nrow 1 at i_dim 18");
    assert_guard(bf16(18, 2), Some(1004), "bf16 nrow 2 at i_dim 18");
    assert_guard(bf16(0, 2), Some(1001), "bf16 i_dim 0 (extents first)");
}

/// The fixed-width launchers' refusals at both widths: the fp8 triple in the C's order
/// (extents/tile 1001, then a non-power-of-two tile 1003), reached without an `nrow` parameter,
/// and the bf16 family's extent pair. Every buffer is eight rows; a refused launch dereferences
/// none of them.
#[test]
fn verify_width_launchers_guard_geometry() {
    let (xb, pb, sb) = (dev(&f32b(&[1.0; 8])), dev(&[0u8; 8]), dev(&f32b(&[1.0])));
    let (wb, mut yb) = (dev(as_le_bytes(&[0u16; 8])), zeros(8 * 8 * 4));
    let (x, w, s) = (xb.ptr() as *const f32, pb.ptr(), sb.ptr() as *const f32);
    let (bw, y, null) = (
        wb.ptr() as *const u16,
        yb.ptr_mut() as *mut f32,
        std::ptr::null_mut(),
    );
    // SAFETY (all): every launch here is refused before any device access.
    let fp8 = |rows, o, i, block| unsafe {
        match rows {
            4 => launch_gemv_fp8_r4(x, w, s, o, i, block, y),
            8 => launch_gemv_fp8_r8(x, w, s, o, i, block, y),
            n => panic!("no fp8 verify launcher at {n} rows"),
        }
    };
    let bf16 = |rows, o, i| unsafe {
        match rows {
            4 => launch_gemv_bf16_r4(x, bw, o, i, y, null),
            8 => launch_gemv_bf16_r8(x, bw, o, i, y, null),
            n => panic!("no bf16 verify launcher at {n} rows"),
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
