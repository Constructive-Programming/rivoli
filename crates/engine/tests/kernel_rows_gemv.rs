//! **The k-row GEMVs against k single-row launches, BIT-FOR-BIT** — `launch_gemv_fp8` at
//! `nrow` 2..=4 against `nrow = 1`, and `launch_gemv_bf16` likewise — the `nrow = 1` launch
//! being the serial decode's own.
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
//! one-step-plus-tail width, an unaligned row, a sub-quad fp8 tile, a ragged fp8 width).
//!
//! Run on the device under `flock /var/run/sys-gpu.lock`, single-threaded (`--test-threads=1`).
#![cfg(feature = "rocm")]

use rivoli_backend::hip::{launch_gemv_bf16, launch_gemv_fp8, launch_gemv_fp8_bf16};

mod common;
use common::{
    Mix, NROWS, assert_bits, assert_guard, assert_rows_pairwise_distinct, back, dev, f32b, f32v,
    pair_weights, token_rows, zeros,
};
use rivoli_engine::device::as_le_bytes;

/// One launch at a shape: `(x, nrow, y)`, returning the launcher's own result. A case runs it
/// once at `nrow` and `nrow` times at 1.
type Launch<'a> = &'a dyn Fn(*const f32, usize, *mut f32) -> anyhow::Result<()>;

/// One case's geometry: `nrow` token rows of `i_dim` into `o_dim` outputs, `x` starting
/// `x_off` floats into its buffer (a non-zero offset unaligns every row).
#[derive(Clone, Copy, Debug)]
struct Case {
    o_dim: usize,
    i_dim: usize,
    nrow: usize,
    x_off: usize,
    seed: u64,
}

/// The case end to end: the k-row launch once, each row alone through the single-row launch
/// over the SAME addresses (so row `r`'s alignment is what it is in the k-row buffer), then
/// the refusals of vacuity, then the bitwise comparison. Returns the elements compared.
fn score(c: Case, label: &str, launch: Launch<'_>) -> usize {
    let x = token_rows(c.nrow, c.i_dim, c.seed);
    let mut xh = vec![0f32; c.x_off];
    xh.extend(&x);
    let xb = dev(&f32b(&xh));
    // SAFETY: `x_off` floats are inside the buffer, which holds `x_off + nrow·i_dim`.
    let x0 = unsafe { (xb.ptr() as *const f32).add(c.x_off) };
    let mut yk = zeros(c.nrow * c.o_dim * 4);
    common::ok(launch(x0, c.nrow, yk.ptr_mut() as *mut f32), label);
    let got = f32v(&back(&yk));
    let single: Vec<f32> = (0..c.nrow)
        .flat_map(|r| {
            let mut y = zeros(c.o_dim * 4);
            // SAFETY: row `r` is inside the token buffer.
            let xr = unsafe { x0.add(r * c.i_dim) };
            common::ok(launch(xr, 1, y.ptr_mut() as *mut f32), label);
            f32v(&back(&y))
        })
        .collect();
    let tag = format!("{label} {c:?}");
    assert!(
        single.iter().all(|v| v.is_finite()),
        "{tag}: a single-row reference is not finite — a NaN reference would let a NaN kernel \
         through"
    );
    assert_rows_pairwise_distinct(&single, c.o_dim, &tag);
    let mut examined = 0;
    for (r, (row, want)) in got.chunks(c.o_dim).zip(single.chunks(c.o_dim)).enumerate() {
        assert_bits(want, row, &format!("{tag} row {r}"));
        examined += row.len();
    }
    assert!(examined > 0, "{tag}: examined nothing");
    println!(
        "{label} {c:?}: {examined} outputs over {} rows, bit-identical",
        c.nrow
    );
    examined
}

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
                let c = Case {
                    o_dim,
                    i_dim,
                    nrow,
                    x_off: 0,
                    seed,
                };
                examined += score(c, "gemv_fp8", &launch);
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
            let c = Case {
                o_dim,
                i_dim: groups * i_dim,
                nrow,
                x_off: 0,
                seed,
            };
            score(c, "gemv_fp8_bf16", &launch)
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

/// Every bf16 case at one shape, `x_offs` the row offsets to run (`[0]`, or also an unaligned
/// one). The weight is uploaded once per shape — lm_head's is 922 MB.
fn bf16_shape(o_dim: usize, i_dim: usize, x_offs: &[usize]) -> usize {
    let wb = dev(as_le_bytes(&bf16_weights(o_dim, i_dim, o_dim as u64)));
    let w = wb.ptr() as *const u16;
    let null = std::ptr::null_mut();
    // SAFETY: as the fp8 case — `x` `nrow·i_dim`, `y` `nrow·o_dim`, `w` `o_dim·i_dim`.
    let launch = |x, nrow, y| unsafe { launch_gemv_bf16(x, w, o_dim, i_dim, nrow, y, null) };
    let mut examined = 0;
    for &x_off in x_offs {
        for nrow in NROWS {
            for seed in [0xb1, 0xb2] {
                let c = Case {
                    o_dim,
                    i_dim,
                    nrow,
                    x_off,
                    seed,
                };
                examined += score(c, "gemv_bf16", &launch);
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
        examined += bf16_shape(o_dim, i_dim, &[0]);
    }
    examined += bf16_shape(2304, 64, &[0, 1]);
    examined += bf16_shape(17, 16, &[0, 1]);
    examined += bf16_shape(17, 272, &[0, 1]);
    examined += bf16_shape(5, 2304, &[1]);
    println!("gemv_bf16: {examined} outputs examined in all");
}

/// Mini's lm_head, `[200058, 2304]` (live rows only, T14) — its own test so its 922 MB weight
/// is held for no longer than its own cases.
#[test]
fn gemv_bf16_k_rows_lm_head_is_bit_identical_to_single_rows() {
    let examined = bf16_shape(200_058, 2304, &[0]);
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
