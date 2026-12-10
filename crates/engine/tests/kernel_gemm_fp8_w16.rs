//! **`launch_gemm_fp8_bf16_w16` (the prefill fp8 GEMM on the matrix cores) against an f64
//! oracle: every output must be the bf16 rounding of a value within the matrix core's MEASURED
//! accumulator bound of the exact dot.**
//!
//! The kernel's products are exact (an e4m3 weight and an `act_quant` activation are both bf16
//! values, `crates/kernels/src/wmma.rs`), so it differs from the exact `Σ_g s_g · Σ q·x` only
//! through summation. Per 32-wide group: two chained WMMAs, at most `2ε · Σ|terms|` with
//! [`WMMA_EPS`] the measured one-WMMA worst `2^-22.06` rounded up a binade (`bound.cpp`,
//! gfx1151, 2026-12-09 — the provenance `kernel_moe_f4_w16.rs` cites); then one f32 multiply
//! by the group's scale and one f32 add into the running sum, each under `2^-24` of a magnitude
//! no larger than `M = Σ|s·q·x|`. So `|out_pre_round − d| ≤ B = (2ε + 2·groups·2^-24)·M`, and
//! the gate demands `bf16↓(d − B) ≤ out ≤ bf16↑(d + B)` per output, with directed f64→f32
//! rounding so the interval is never narrower than the bound.
//!
//! **Vacuity refusals:** every exact output finite, a nonzero output per row, the guard rows
//! past `m` still holding their sentinel (an unmasked tail store reddens), the examined count
//! printed and refused at zero, and the GEMV's flips printed beside the kernel's.
//!
//! **Shapes:** an `m` tail (not a multiple of 16), a short band and a full band plus a short one
//! (the kernel walks bands of 8 row tiles), `k` with and without a one-group tail after the
//! 2-group burst, `block` 32 (V4.1's resident fp8) and 128 (V4), an `n_out` that is not
//! a whole number of scale tiles, and `groups = 4` (the grouped `wo_a`). Rows are
//! `common::token_rows`' adversarial kinds, act-quantized as the engine quantizes them.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
// The panic-on-failure idiom: a failed launch or a missing refusal is the test failing.
#![allow(clippy::expect_used)]

mod common;
use common::{Mix, back, dev, f32b, f32v, token_rows};
use rivoli_backend::hip::{gemm_fp8_w16_fits, launch_gemm_fp8_bf16_w16, launch_gemv_fp8_bf16};
use rivoli_oracles::v4oracle::numerics::{
    act_quant_inplace, bf16_decode, bf16_encode, e4m3_decode,
};
use std::ptr::{null, null_mut};

/// One WMMA's error over its terms' magnitudes (module header).
const WMMA_EPS: f64 = 1.0 / (1u64 << 21) as f64;
/// One IEEE f32 multiply or add: half an ulp of `2^-23`.
const F32_EPS: f64 = 1.0 / (1u64 << 24) as f64;
/// Written past row `m` before the launch; must survive it.
const SENTINEL: f32 = -12345.0;

/// `(m, n_out, k, block, groups)`.
const SHAPES: [(usize, usize, usize, usize, usize); 6] = [
    (37, 256, 1024, 128, 1),
    (16, 192, 288, 32, 1),
    (33, 320, 640, 128, 1),
    (20, 512, 256, 128, 4),
    (50, 64, 4128, 32, 1),
    (150, 128, 256, 32, 1),
];
const SEEDS: [u64; 2] = [0x8101, 0x8102];

fn rbf16(x: f32) -> f32 {
    bf16_decode(bf16_encode(x))
}

/// `x` rounded to f32 toward −∞ (`down`) or +∞.
fn f32_dir(x: f64, down: bool) -> f32 {
    let f = x as f32;
    match (down, f64::from(f).partial_cmp(&x)) {
        (true, Some(std::cmp::Ordering::Greater)) => f.next_down(),
        (false, Some(std::cmp::Ordering::Less)) => f.next_up(),
        _ => f,
    }
}

/// One draw: fp8 codes (NaN codes stepped to their finite neighbours), tile scales over
/// `2^-10..2^1` that are not powers of two, and act-quantized activation rows.
struct Draw {
    codes: Vec<u8>,
    scales: Vec<f32>,
    x: Vec<f32>,
}

fn draw((m, n_out, k, block, groups): (usize, usize, usize, usize, usize), seed: u64) -> Draw {
    let mut r = Mix(seed);
    let codes = (0..n_out * k)
        .map(|_| {
            let b = r.next() as u8;
            if b & 0x7f == 0x7f { b - 1 } else { b }
        })
        .collect();
    let tiles = n_out.div_ceil(block) * k.div_ceil(block);
    let scales = (0..tiles)
        .map(|_| (1.1 + r.unit() * 0.8) * 2f32.powi((r.next() % 12) as i32 - 10))
        .collect();
    let mut x = token_rows(m, groups * k, seed);
    x.chunks_mut(groups * k)
        .for_each(|row| act_quant_inplace(row, 128, true));
    Draw { codes, scales, x }
}

/// Per output: the exact dot and the bound `B` (module header).
fn oracle(s: (usize, usize, usize, usize, usize), d: &Draw) -> Vec<(f64, f64)> {
    let (m, n_out, k, block, groups) = s;
    let b = 2.0 * WMMA_EPS + 2.0 * (k / 32) as f64 * F32_EPS;
    let kt = k.div_ceil(block);
    let mut v = Vec::with_capacity(m * n_out);
    for r in 0..m {
        for j in 0..n_out {
            let xr = &d.x[(r * groups + j / (n_out / groups)) * k..][..k];
            let (mut dot, mut mag) = (0.0f64, 0.0f64);
            for (c, &xv) in xr.iter().enumerate() {
                let w = f64::from(e4m3_decode(d.codes[j * k + c]))
                    * f64::from(d.scales[(j / block) * kt + c / block]);
                dot += w * f64::from(xv);
                mag += (w * f64::from(xv)).abs();
            }
            v.push((dot, b * mag));
        }
    }
    v
}

/// What one launch produced, scored: outputs outside the bound, flips, examined.
struct Score {
    outside: usize,
    flips: usize,
    examined: usize,
}

fn score(want: &[(f64, f64)], got: &[f32]) -> Score {
    let mut s = Score {
        outside: 0,
        flips: 0,
        examined: 0,
    };
    for (&(d, b), &o) in want.iter().zip(got) {
        let (lo, hi) = (rbf16(f32_dir(d - b, true)), rbf16(f32_dir(d + b, false)));
        s.outside += usize::from(!(lo <= o && o <= hi));
        s.flips += usize::from(o != rbf16(d as f32));
        s.examined += 1;
    }
    s
}

/// The w16 launcher (or the GEMV, `w16 = false`) over the draw with 16 guard rows of [`SENTINEL`] past `m`; the outputs, and whether
/// every guard survived.
fn run(w16: bool, s: (usize, usize, usize, usize, usize), d: &Draw) -> (Vec<f32>, bool) {
    let (m, n_out, k, block, groups) = s;
    let (x, w, sc) = (dev(&f32b(&d.x)), dev(&d.codes), dev(&f32b(&d.scales)));
    let mut out = dev(&f32b(&vec![SENTINEL; (m + 16) * n_out]));
    let dst = out.ptr_mut().cast();
    let (xp, sp) = (x.ptr().cast(), sc.ptr().cast());
    // SAFETY: `x` is `m·groups·k` f32, `w` `n_out·k` bytes, `sc` the scale grid, `dst`
    // `(m + 16)·n_out` f32; `back` synchronizes before reading.
    let launch = if w16 {
        launch_gemm_fp8_bf16_w16
    } else {
        launch_gemv_fp8_bf16
    };
    let rc = unsafe { launch(xp, w.ptr(), sp, m, n_out, k, block, groups, dst, null_mut()) };
    rc.expect("launch");
    let mut all = f32v(&back(&out));
    let guards = all[m * n_out..].iter().all(|&g| g == SENTINEL);
    all.truncate(m * n_out);
    (all, guards)
}

#[test]
fn w16_outputs_lie_within_the_measured_bound_of_the_exact_dot() {
    let (mut examined, mut red) = (0, vec![]);
    for &s in &SHAPES {
        let (m, n_out, k, block, groups) = s;
        assert!(gemm_fp8_w16_fits(n_out, k, block, groups), "{s:?} must fit");
        for seed in SEEDS {
            let d = draw(s, seed);
            let want = oracle(s, &d);
            assert!(
                want.iter().all(|w| w.0.is_finite()),
                "{s:?}: exact output not finite"
            );
            for r in 0..m {
                assert!(
                    want[r * n_out..][..n_out].iter().any(|w| w.0 != 0.0),
                    "{s:?} row {r}: all-zero exact row"
                );
            }
            let (got, guards) = run(true, s, &d);
            let w16 = score(&want, &got);
            let gemv = score(&want, &run(false, s, &d).0);
            println!(
                "{s:?} seed {seed:#x}: w16 outside {} flips {} | gemv outside {} flips {} | of {}",
                w16.outside, w16.flips, gemv.outside, gemv.flips, w16.examined
            );
            if w16.outside > 0 || !guards {
                red.push(format!(
                    "{s:?} {seed:#x}: {} outside, guards {guards}",
                    w16.outside
                ));
            }
            examined += w16.examined;
        }
    }
    println!("gemm_fp8_bf16_w16: {examined} outputs examined");
    assert!(examined > 0, "VACUOUS: nothing examined");
    assert!(red.is_empty(), "outside the bound: {red:?}");
}

/// The refusals past `gemv_fp8_bf16`'s: a shape [`gemm_fp8_w16_fits`] rejects is 1005.
#[test]
fn w16_refuses_shapes_it_cannot_tile() {
    for (n_out, k, block, groups) in [
        (72, 256, 128, 1),
        (128, 272, 128, 1),
        (128, 256, 16, 1),
        (96, 256, 128, 4),
    ] {
        assert!(!gemm_fp8_w16_fits(n_out, k, block, groups));
        // SAFETY: refused before launch; no pointer is dereferenced.
        let e = unsafe {
            launch_gemm_fp8_bf16_w16(
                null(),
                null(),
                null(),
                16,
                n_out,
                k,
                block,
                groups,
                null_mut(),
                null_mut(),
            )
        }
        .expect_err("must refuse");
        assert!(format!("{e:#}").contains("1005"), "{e:#}");
    }
}
