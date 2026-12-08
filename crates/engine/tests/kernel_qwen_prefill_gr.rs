//! **The Gated Residual's direct write and cyclic-weight norm, scored bitwise against the
//! operations they replace.**
//!
//! `gated_residual_write_rows` replaces `hc` device-to-device copies per tile row plus
//! `launch_vaxpy_rows`. The copies moved bytes and never rounded, so the reference here builds
//! the same replicated activation table on the HOST and runs the shipped `vaxpy_rows`; the
//! kernel must match it bit for bit.
//!
//! `rmsnorm_centered_cycle_rows` replaces a per-row weight broadcast plus
//! `launch_rmsnorm_centered_rows_f32`. The reference replicates the `n_r` weight rows on the
//! host — one copy per row, exactly the table the broadcast produced — and runs the shipped
//! rows norm.
//!
//! Each family's red-proof test plants a wrong row, a wrong branch/cycle and a dropped row, and
//! asserts the FIXTURE sees each one before the kernel is compared: a plant that refuses to
//! differ is evidence about the fixture, not about the kernel.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use common::{assert_bits, assert_guard, back, dev, f32b, f32v, fill, ok, zeros};
use rivoli_backend::hip::{
    launch_gated_residual_write_rows, launch_rmsnorm_centered_cycle_rows,
    launch_rmsnorm_centered_rows_f32, launch_vaxpy_rows,
};
use std::ffi::c_void;

/// The null stream every launch uses.
const NULL: *mut c_void = std::ptr::null_mut();
/// The row counts the gate names: the singletons (`1/2/7`), a power of two either side of a
/// wave (`8/16`) and a non-power-of-two larger case (`33`).
const ROWS: [usize; 6] = [1, 2, 7, 8, 16, 33];
/// The real hidden width — ten exact `ROW_BLOCK`s — beside one whose strided loop leaves a
/// 196-element tail.
const WIDTHS: [usize; 2] = [2560, 2500];
/// The Gated Residual's branch count.
const HC: usize = 4;
const EPS: f32 = 1e-6;

/// A salted draw with boundary values stamped into every 97th element: both zeros, the unit
/// pair, a subnormal-scale value and ±1e30 — the values a scale, sign or eps defect shows up
/// on. The draw itself is `fill`'s, so a case's random remainder is unchanged by the stamp.
fn drawn(n: usize, salt: u64) -> Vec<f32> {
    const EDGE: [f32; 7] = [1e30, -1e30, 0.0, -0.0, 1.0, -1.0, 1e-30];
    let mut v = fill(n, salt, 4.0);
    for (k, x) in v.iter_mut().enumerate().step_by(97) {
        *x = EDGE[(k / 97) % EDGE.len()];
    }
    v
}

/// A loop that examined nothing is a FAILURE, and the expected total is derived from the row
/// list rather than remembered, so a truncated loop cannot pass either.
fn counted(examined: usize, per_row: usize, what: &str) {
    assert_eq!(
        examined,
        ROWS.iter().sum::<usize>() * per_row,
        "{what}: census"
    );
    assert!(examined > 0, "{what}: zero cases examined");
}

/// A plant is only a proof if the fixture can SEE it; a variant that matches the reference
/// would pass the plant and say nothing.
fn see_defect(plant: &[f32], want: &[f32], what: &str) {
    let differing = plant
        .iter()
        .zip(want)
        .filter(|(p, w)| p.to_bits() != w.to_bits())
        .count();
    assert_eq!(plant.len(), want.len(), "{what}: length");
    assert!(differing > 0, "{what}: the fixture cannot see this defect");
}

/// One write case's shape.
#[derive(Clone, Copy)]
struct WriteSpec {
    rows: usize,
    n_r: usize,
    dim: usize,
}

/// The activation table the shipped path replicated with `hc` D2D copies per tile row: flat
/// row `r · n_r + b` holds `sub[r]`. Copies moved bytes and never rounded, so this IS the
/// operand the old launch read.
fn replicated(sub: &[f32], spec: WriteSpec) -> Vec<f32> {
    let mut out = vec![0.0f32; spec.rows * spec.n_r * spec.dim];
    for r in 0..spec.rows {
        let row = &sub[r * spec.dim..(r + 1) * spec.dim];
        for b in 0..spec.n_r {
            let at = (r * spec.n_r + b) * spec.dim;
            out[at..at + spec.dim].copy_from_slice(row);
        }
    }
    out
}

/// The operand rows an arm uploads, in the order its launcher takes them.
type Operands<'a, const N: usize> = [&'a [f32]; N];

/// Upload each operand, hand the device pointers to `launch`, and join the readback of the
/// buffer at `out` — the trip every arm makes, so only the launcher differs between them.
fn run_arm<const N: usize>(
    operands: Operands<'_, N>,
    out: usize,
    launch: impl FnOnce([*mut f32; N]) -> anyhow::Result<()>,
) -> Vec<f32> {
    let mut bufs = operands.map(|b| dev(&f32b(b)));
    let ptrs = bufs.each_mut().map(|b| b.ptr_mut().cast());
    ok(launch(ptrs), "arm");
    f32v(&back(&bufs[out]))
}

/// `x` after the shipped `rows · n_r`-row `vaxpy`: the old write stage, minus the copies.
fn write_reference(op: Operands<'_, 3>, spec: WriteSpec) -> Vec<f32> {
    let rep = replicated(op[1], spec);
    run_arm([op[0], &rep, op[2]], 0, |[xp, sp, ap]| unsafe {
        launch_vaxpy_rows(xp, sp, ap, spec.rows * spec.n_r, spec.dim, NULL)
    })
}

/// `x` after the direct write kernel.
fn write_direct(op: Operands<'_, 3>, spec: WriteSpec) -> Vec<f32> {
    run_arm(op, 0, |[xp, sp, ap]| unsafe {
        launch_gated_residual_write_rows(xp, sp, ap, spec.rows, spec.n_r, spec.dim, NULL)
    })
}

#[test]
fn direct_write_matches_the_replicated_vaxpy() {
    let mut cases = 0;
    for rows in ROWS {
        for dim in WIDTHS {
            let spec = WriteSpec { rows, n_r: HC, dim };
            let x = drawn(rows * HC * dim, 0x11 + rows as u64 + dim as u64);
            let sub = drawn(rows * dim, 0x21 + rows as u64 + dim as u64);
            let scale = drawn(rows * HC, 0x31 + rows as u64);
            let want = write_reference([&x, &sub, &scale], spec);
            let got = write_direct([&x, &sub, &scale], spec);
            assert_bits(&want, &got, &format!("write rows={rows} dim={dim}"));
            cases += rows;
        }
    }
    counted(cases, WIDTHS.len(), "gated_residual_write_rows");
}

/// Each token's branch scales rotated one branch — the wrong-branch plant.
fn rotated(scale: &[f32], spec: WriteSpec) -> Vec<f32> {
    scale
        .chunks_exact(spec.n_r)
        .flat_map(|row| row[1..].iter().chain(row[..1].iter()))
        .copied()
        .collect()
}

#[test]
fn direct_write_red_proofs() {
    let spec = WriteSpec {
        rows: 4,
        n_r: HC,
        dim: WIDTHS[0],
    };
    let (x, sub) = (drawn(4 * HC * spec.dim, 0x41), drawn(4 * spec.dim, 0x42));
    let scale = drawn(4 * HC, 0x43);
    let want = write_reference([&x, &sub, &scale], spec);
    // Wrong row: every token reads token 0's activation.
    let mut first = Vec::with_capacity(spec.rows * spec.dim);
    for _ in 0..spec.rows {
        first.extend_from_slice(&sub[..spec.dim]);
    }
    let wrong_row = write_reference([&x, &first, &scale], spec);
    see_defect(&wrong_row, &want, "write wrong row");
    // Wrong branch: each token's scales rotated one branch.
    let rot = rotated(&scale, spec);
    let wrong_branch = write_reference([&x, &sub, &rot], spec);
    see_defect(&wrong_branch, &want, "write wrong branch");
    // Dropped row: token 1 left as its input.
    let mut dropped = want.clone();
    dropped[spec.dim..2 * spec.dim].copy_from_slice(&x[spec.dim..2 * spec.dim]);
    see_defect(&dropped, &want, "write dropped row");
    let got = write_direct([&x, &sub, &scale], spec);
    assert_bits(&want, &got, "write correct direct output");
}

/// One norm case's shape.
#[derive(Clone, Copy)]
struct NormSpec {
    rows: usize,
    n: usize,
    n_r: usize,
}

/// The weight table the shipped path copied once per row: flat row `i` reads weight row
/// `i mod n_r`.
fn cycled(w: &[f32], spec: NormSpec) -> Vec<f32> {
    (0..spec.rows)
        .flat_map(|i| w[(i % spec.n_r) * spec.n..][..spec.n].iter().copied())
        .collect()
}

/// The shipped rows norm over the replicated weight table.
fn norm_reference(op: Operands<'_, 2>, spec: NormSpec) -> Vec<f32> {
    let rep = cycled(op[1], spec);
    let dst = vec![0.0f32; spec.rows * spec.n];
    run_arm([op[0], &rep, &dst], 2, |[xp, wp, yp]| unsafe {
        launch_rmsnorm_centered_rows_f32(xp, wp, spec.rows, spec.n, EPS, yp, NULL)
    })
}

/// The cyclic-weight norm kernel.
fn norm_cycle(op: Operands<'_, 2>, spec: NormSpec) -> Vec<f32> {
    let dst = vec![0.0f32; spec.rows * spec.n];
    run_arm([op[0], op[1], &dst], 2, |[xp, wp, yp]| unsafe {
        launch_rmsnorm_centered_cycle_rows(xp, wp, yp, spec.rows, spec.n, spec.n_r, EPS, NULL)
    })
}

#[test]
fn cycle_norm_matches_the_replicated_rows_norm() {
    let mut cases = 0;
    for rows in ROWS {
        for n in WIDTHS {
            for n_r in [1, HC] {
                let spec = NormSpec { rows, n, n_r };
                let x = drawn(rows * n, 0x51 + rows as u64 + n as u64);
                let w = drawn(n_r * n, 0x61 + n_r as u64 + n as u64);
                let want = norm_reference([&x, &w], spec);
                let got = norm_cycle([&x, &w], spec);
                assert_bits(&want, &got, &format!("cycle rows={rows} n={n} n_r={n_r}"));
                cases += rows;
            }
        }
    }
    counted(cases, WIDTHS.len() * 2, "rmsnorm_centered_cycle_rows");
}

#[test]
fn cycle_norm_red_proofs() {
    let spec = NormSpec {
        rows: 4,
        n: WIDTHS[0],
        n_r: HC,
    };
    let x = drawn(spec.rows * spec.n, 0x71);
    let w = drawn(spec.n_r * spec.n, 0x72);
    let want = norm_reference([&x, &w], spec);
    // Wrong cycle: flat row `i` reads weight row `i + 1`.
    let mut shifted = w.clone();
    shifted.rotate_left(spec.n);
    let wrong_cycle = norm_reference([&x, &shifted], spec);
    see_defect(&wrong_cycle, &want, "norm wrong cycle");
    // Dropped row: row 1 left as its input.
    let mut dropped = want.clone();
    dropped[spec.n..2 * spec.n].copy_from_slice(&x[spec.n..2 * spec.n]);
    see_defect(&dropped, &want, "norm dropped row");
    let got = norm_cycle([&x, &w], spec);
    assert_bits(&want, &got, "norm correct cycled output");
}

#[test]
fn cycle_norm_guards_refuse_bad_eps_and_extents() {
    const BAD_EPS: [f32; 4] = [0.0, -1.0, f32::INFINITY, f32::NAN];
    let (rows, n) = (2, 64);
    let (x, w) = (drawn(rows * n, 0x81), drawn(n, 0x82));
    let xb = dev(&f32b(&x));
    let wb = dev(&f32b(&w));
    let mut yb = zeros(rows * n * 4);
    let (xp, wp, yp) = (xb.ptr().cast(), wb.ptr().cast(), yb.ptr_mut().cast());
    let cycle = |rows, n, n_r, eps| unsafe {
        launch_rmsnorm_centered_cycle_rows(xp, wp, yp, rows, n, n_r, eps, NULL)
    };
    for eps in BAD_EPS {
        assert_guard(cycle(rows, n, 1, eps), Some(1002), "cycle eps");
    }
    for (rows, n, n_r) in [(0, 64, 1), (2, 0, 1), (2, 64, 0)] {
        assert_guard(cycle(rows, n, n_r, EPS), Some(1001), "cycle extents");
    }
}

#[test]
fn direct_write_guards_refuse_bad_extents_and_width() {
    let (x, s, a) = (drawn(128, 0x91), drawn(32, 0x92), drawn(8, 0x93));
    let mut xb = dev(&f32b(&x));
    let sb = dev(&f32b(&s));
    let ab = dev(&f32b(&a));
    let (xp, sp, ap) = (xb.ptr_mut().cast(), sb.ptr().cast(), ab.ptr().cast());
    let write = |rows, n_r, dim| unsafe {
        launch_gated_residual_write_rows(xp, sp, ap, rows, n_r, dim, NULL)
    };
    for (rows, n_r, dim) in [(0usize, HC, 8usize), (1, 0, 8), (1, HC, 0)] {
        assert_guard(write(rows, n_r, dim), Some(1001), "write extents");
    }
    assert_guard(write(1, 65, 8), Some(1003), "write width cap");
}
