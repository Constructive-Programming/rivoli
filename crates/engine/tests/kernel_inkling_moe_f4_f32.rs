//! **Inkling-2's fp32-latent MXFP4 routed-expert range on the device** —
//! `launch_moe_expert_range_f4_situ_f32` scored against an f64 reference that keeps both the
//! between-pass `h` activation and the pass-2 `dv` output in fp32 (no K3 `rbf16` store).
//!
//! No C twin (owner direction 2026-11-24): validated through `ORACLE_VALIDATED` in
//! `crates/cli/tests/kernel_coverage.rs`.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;
mod k3;
mod v4_moe;

use common::{assert_rel, moe::words};
use k3::{Lcg, back, dev, f32b, ok, zeros};
use rivoli_backend::hip::{ExpertDescF4, launch_moe_expert_range_f4_situ_f32};
use rivoli_oracles::inkling::{fixed44, softcap_swiglu};
use rivoli_oracles::v4oracle::layer::ExpertW;
use rivoli_oracles::v4oracle::weights::WMat;
use v4_moe::{F4Experts, Wiring, f4_matrix, f4_row};

const FIXED_SCALE: f32 = 1.0 / (1u64 << 44) as f32;
const BETAS: (f32, f32) = (4.0, 25.0);

/// `w1` gate and `w3` up `[inter, hidden]`, `w2` down `[hidden, inter]`: the K3 suite's fixture
/// type and upload (`v4_moe::F4Experts`), so the descriptor wiring is the one argued there.
struct F4Case {
    experts: Vec<ExpertW>,
    x: Vec<f32>,
    weights: Vec<f32>,
    hidden: usize,
    inter: usize,
}

/// `m[row] · x` in f64 over the oracle crate's own FP4 row decode.
fn dot_f4_row(m: &WMat, row: usize, x: &[f32]) -> f32 {
    let sum: f64 = f4_row(m, row)
        .iter()
        .zip(x)
        .map(|(&w, &xv)| w * f64::from(xv))
        .sum();
    sum as f32
}

fn host_f4_f32(case: &F4Case) -> Vec<f32> {
    let mut acc = vec![0i64; case.hidden];
    for (e, &w) in case.experts.iter().zip(&case.weights) {
        if w == 0.0 {
            continue;
        }
        let mid: Vec<f32> = (0..case.inter)
            .map(|j| {
                let g = dot_f4_row(&e.w1, j, &case.x);
                let u = dot_f4_row(&e.w3, j, &case.x);
                softcap_swiglu(g, u, BETAS.0, BETAS.1)
            })
            .collect();
        for (o, slot) in acc.iter_mut().enumerate() {
            let dv = dot_f4_row(&e.w2, o, &mid);
            *slot = slot.wrapping_add(fixed44(f64::from(dv * w)));
        }
    }
    fixed44_to_f32(acc)
}

/// A fixed-point accumulator in value units.
fn fixed44_to_f32(acc: Vec<i64>) -> Vec<f32> {
    acc.into_iter().map(|v| v as f32 * FIXED_SCALE).collect()
}

fn run_device(case: &F4Case) -> Vec<f32> {
    let refs: Vec<&ExpertW> = case.experts.iter().collect();
    let e = F4Experts::upload(&refs, Wiring::Correct);
    let xb = dev(&f32b(&case.x));
    let wb = dev(&f32b(&case.weights));
    let count = case.experts.len();
    let mut hb = zeros(count * case.inter * 4);
    let mut ab = zeros(case.hidden * 8);
    let stream = ok(rivoli_backend::Stream::compute(), "stream");
    // SAFETY: buffers are sized for `(count, hidden, inter)` and outlive `device_sync`.
    let rc = unsafe {
        launch_moe_expert_range_f4_situ_f32(
            xb.ptr() as *const f32,
            case.hidden,
            case.inter,
            0,
            count,
            count,
            e.descs.ptr() as *const ExpertDescF4,
            wb.ptr() as *const f32,
            BETAS.0,
            BETAS.1,
            hb.ptr_mut() as *mut f32,
            ab.ptr_mut() as *mut u64,
            1,
            stream.raw(),
        )
    };
    ok(rc, "moe_expert_range_f4_situ_f32");
    ok(rivoli_backend::device_sync(), "sync");
    fixed44_to_f32(words(&back(&ab)))
}

#[test]
fn f4_situ_f32_matches_fp32_host_oracle_without_bf16_rounding() {
    let mut r = Lcg(0x44f32);
    for &(ne, hidden, inter) in &[(2usize, 512usize, 256usize), (3, 64, 32)] {
        let experts = (0..ne)
            .map(|_| {
                // gate, up, down: the draw order the fixture has always used.
                let (w1, w3, w2) = (
                    f4_matrix(&mut r, inter, hidden),
                    f4_matrix(&mut r, inter, hidden),
                    f4_matrix(&mut r, hidden, inter),
                );
                ExpertW { w1, w2, w3 }
            })
            .collect();
        let x = (0..hidden).map(|_| r.f()).collect();
        let mut weights: Vec<f32> = (0..ne).map(|i| 0.25 + 0.15 * i as f32).collect();
        if ne >= 3 {
            weights[1] = 0.0;
        }
        let case = F4Case {
            experts,
            x,
            weights,
            hidden,
            inter,
        };
        let got = run_device(&case);
        let want = host_f4_f32(&case);
        let tol = (inter + hidden) as f32 * f32::EPSILON;
        assert_rel(
            &want,
            &got,
            &format!("f4_f32 ne={ne} h={hidden} i={inter}"),
            tol,
        );
    }
}
