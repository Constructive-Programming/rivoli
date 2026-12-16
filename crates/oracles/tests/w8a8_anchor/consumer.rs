//! **S1: candidate A's consumer, emulated on the CPU and scored against the vendored goldens**
//! (port doc §14 E2, the bound route). Candidate A quantises with `tileq`'s rule as T0 selected it
//! and multiplies each code back by its scale, `fl(code · a_s)`; the engine's untouched
//! `gemv_fp8_bf16` (`crates/kernels/src/mla.rs:333`, and `gemm_fp8_bf16_rows` in
//! `prefill_gemm.rs:72`, which runs the same `dot_fp8_wave_r` and store) consumes the fp32 row
//! through `rivoli_oracles::fp8_consumer::Fp8Dot`, the one host model of that fold, which
//! `crates/engine/tests/kernel_v4_quant.rs` holds bitwise to the shipped kernel on the device.
//!
//! **What S1 can and cannot catch.** Given T0 (A's inputs are the device's, bitwise) and T1
//! (`|acc_golden − d| <= B_oracle`), E2's headline `|acc_A − acc_golden| <= B_oracle + B_engine`
//! follows from `|acc_A − d| <= B_engine` by the triangle inequality, and every flip is then
//! explained by monotone rounding without the golden's `out` being read: as E2 words it, S1 cannot
//! fail for an association reason, only for a wrong rounding count, an underflow, or inputs T0
//! already pins. So both are asserted, and what moves under a changed association is measured
//! and pinned instead: the flips against the golden `out` actually read, per family, the count of
//! outputs off `fl(d)`, and the worst `|acc_A − d| / B_engine` per family inside
//! [`FLOOR_WINDOW`] of its record.
//!
//! The taps: each module case's `up.` input (the regenerated `x`, repeated over its routed rows)
//! against `{draw}.up.acc`/`out`; `{draw}.h` against `{draw}.down.acc`/`out`; each row set's
//! `.rows` against its `{draw}.acc`/`out`. O5's real-weight rows are NOT EXAMINED (no vendored
//! golden records one), and the test prints so on every run.

use super::draws::{BLOCK, Weights};
use super::scored::{self, FLOOR_WINDOW, Routed, Scored};
use super::spec;
use super::w8a8_s1::S1_MODULE_FLIPS;
use rivoli_core::num::e4m3_to_f32;
use rivoli_oracles::fp8_consumer::{Fp8Dot, WAVE};
use rivoli_oracles::tileq::{self, AS_WRITTEN, Bf16, Projection};
use std::collections::BTreeMap;

/// One fp32 rounding, relative.
const U: f64 = 1.0 / (1u64 << 24) as f64;

/// S1 per `(family, draw)`, both salts: the flips against the golden's `out` and the worst
/// `|acc_A − d| / B_engine`, 4 figures. PROVISIONAL: generated 2026-12-16 by an exact-fma numpy
/// replay of [`Fp8Dot`] over the vendored bytes (`tmp/rev/s1var.py`, `VAR=clean`), whose totals
/// (140 flips, 510,680 outputs off `fl(d)`, worst 0.38821) equal the coordinator's first Rust run
/// (`receipts/round5/s1-run1.log`); confirmed when this test's own run repeats them.
const S1_PINS: [(&str, &str, usize, f64); 10] = [
    ("adv.h", "gauss", 0, 6.106e-2),
    ("adv.h", "uniform", 2, 1.459e-1),
    ("adv.x", "gauss", 7, 1.046e-1),
    ("adv.x", "uniform", 5, 1.622e-1),
    ("cancel.down", "gauss", 9, 2.708e-1),
    ("cancel.down", "uniform", 11, 3.882e-1),
    ("cancel.up", "gauss", 8, 1.224e-1),
    ("cancel.up", "uniform", 10, 1.773e-1),
    (
        "module",
        S1_MODULE_FLIPS[0].0,
        S1_MODULE_FLIPS[0].1,
        1.069e-1,
    ),
    (
        "module",
        S1_MODULE_FLIPS[1].0,
        S1_MODULE_FLIPS[1].1,
        2.143e-1,
    ),
];

/// The flips over every family, which [`S1_PINS`] must sum to (same provenance).
const S1_FLIPS: usize = 140;

/// Outputs where `acc_A` is not `fl(d)` (same provenance): far from zero, so the model is not the
/// exact value rounded, and moved by any changed association even where no flip moves.
const S1_OFF_EXACT: usize = 510_680;

/// `B_engine = γ_n · M`, `γ_n = n·u / (1 − n·u)`, `u = 2^-24`, `M` the per-tile mass
/// `Σ_t a_s·b_s·Σ |a8·w8|` of [`Projection`] — the form of `B_oracle` over the engine's own
/// instruction count. `n` is the most fp32 roundings any one exact term `a8·a_s·w8·b_s` meets
/// on its way to `acc`, read off [`Fp8Dot::wave`]:
/// * 1 in candidate A's store `fl(code · a_s)` (the weight decode and `b_s` are exact);
/// * 4 in the quad: the `x1·l1` product, then three fused steps, each one rounding;
/// * `c` in the lane's chain, `c = k / (4·WAVE)` dwords a lane (16 at k = 2048, 4 at k = 512):
///   the dword folded first meets every one of the `c` fused accumulates;
/// * 5 in the wave ladder, its depth: lane 16's sum is added at every one of the five steps.
///
/// So `n = c + 10`, and `|acc − d| <= γ_n · M` by the standard model with no underflow, which
/// [`assert_no_underflow`] checks per row. A count, not a fitted constant: nothing here was
/// read off the goldens.
fn b_engine(p: &Projection) -> f64 {
    let chain = p.tiles * BLOCK / (4 * WAVE);
    let n = (chain + 10) as f64;
    n * U / (1.0 - n * U) * p.mass
}

/// The fp32 exponent of the least nonzero magnitude of `v`, every nonzero entry normal.
fn least_exponent(v: &[f32]) -> Option<i32> {
    v.iter()
        .filter(|x| **x != 0.0)
        .map(|x| {
            assert!(x.is_normal(), "{x:e} is not a normal fp32");
            i32::try_from((x.to_bits() >> 23) & 0xff).unwrap() - 127
        })
        .min()
}

/// The standard model's precondition for [`b_engine`], on one row: every `x` is a multiple of
/// `2^(ex − 23)`, every decode of `2^-9`, every scale of the expert's of `2^(es − 23)`, so every
/// product, partial sum and reduction the consumer forms is a multiple of `2^(ex + es − 55)`, and
/// when that is at least `2^-126` no rounding is a subnormal one. On the vendored rows the least
/// is `2^-125` (`adv` rows, `ex = −57`, against `es = −13`), one binade clear.
fn assert_no_underflow(x: &[f32], w_block: &[f32], what: &str) {
    if let (Some(ex), Some(es)) = (least_exponent(x), least_exponent(w_block)) {
        assert!(
            ex + es - 55 >= -126,
            "{what}: lattice 2^{} reaches the subnormals",
            ex + es - 55
        );
    }
}

/// The decode table the kernel stages in LDS.
fn e4m3_lut() -> Vec<f32> {
    (0..=255).map(e4m3_to_f32).collect()
}

/// [`Fp8Dot::wave`] at the W8A8 tile width: one output of `x` against weight row `w`.
fn consume(x: &[f32], w: &[u8], scales: &[f32], lut: &[f32]) -> f32 {
    Fp8Dot {
        x,
        w,
        scales,
        lut,
        block: BLOCK,
    }
    .wave()
}

/// S1 over one projection: candidate A's quantisation of `r.x` (`AS_WRITTEN`, T0's bitwise
/// selection), each code multiplied back by its scale, through [`Fp8Dot::wave`], against the
/// golden's `acc` and `out`. `worst` is the worst `|acc_A − d| / B_engine`; `off_exact` counts the
/// outputs off `fl(d)`.
fn score(r: &Routed, w: &Weights, what: &str, off_exact: &mut usize) -> Scored {
    let (k, n_out, tiles) = (w.proj.k, w.proj.n, w.proj.k / BLOCK);
    let out = super::bf16s(r.out);
    let lut = e4m3_lut();
    let (mut s, mut headline, mut off) = (Scored::default(), 0.0f64, 0);
    s.examined = r.each_row(w, what, |row, expert, a| {
        let x = tileq::qdq_rows(&r.x[row * k..(row + 1) * k], AS_WRITTEN).dequantised(BLOCK);
        assert_no_underflow(&x, &expert.block, what);
        for n in 0..n_out {
            let dot = expert.dot(a, n);
            let d = dot.clean().expect("the row's codes are NaN-free");
            let scales = &expert.block[(n / BLOCK) * tiles..];
            let acc = consume(&x, dot.w_codes, scales, &lut);
            let (at, be) = (row * n_out + n, b_engine(&d));
            let bound = d.bound() + be;
            let golden = f64::from(r.acc[at]);
            let err = (f64::from(acc) - golden).abs();
            assert!(
                err <= bound,
                "{what} row {row} n {n}: S1 |acc_A - acc_g| = {err:e} > B_o + B_e = {bound:e}"
            );
            let derr = (f64::from(acc) - d.value).abs();
            assert!(
                derr <= be,
                "{what} row {row} n {n}: |acc_A - d| = {derr:e} > B_engine = {be:e}"
            );
            let mine = Bf16::from_f32(acc);
            if mine != out[at] {
                assert!(
                    spec::bracketed_around(mine, golden, bound),
                    "{what} row {row} n {n}: unexplained flip {:#06x} against {:#06x}",
                    mine.0,
                    out[at].0
                );
                s.flips += 1;
            }
            off += usize::from(acc.to_bits() != (d.value as f32).to_bits());
            headline = headline.max(err / bound);
            s.worst = s.worst.max(derr / be);
        }
    });
    assert!(s.examined > 0, "{what}: S1 examined nothing");
    eprintln!(
        "{what}: S1 {} outputs, worst |acc_A - acc_g|/(B_o + B_e) = {headline:.4e}, \
         worst |acc_A - d|/B_e = {:.4e}, flips against the golden out {}, acc_A != fl(d) {off}",
        s.examined, s.worst, s.flips
    );
    *off_exact += off;
    s
}

#[test]
fn s1_candidate_a_through_the_shipped_consumer_lands_inside_both_bounds() {
    eprintln!("S1: O5's real-weight rows NOT EXAMINED: no vendored golden records one");
    let mut per = BTreeMap::<(String, &str), Scored>::new();
    let mut off_exact = 0;
    scored::each_draw(|d| {
        let each =
            scored::each_projection(d, &mut |r, wp, what| score(r, wp, what, &mut off_exact));
        for (family, s) in each {
            per.entry((family, d.name)).or_default().add(s);
        }
    });
    let got: Vec<(&str, &str, usize)> = per
        .iter()
        .map(|(k, s)| (k.0.as_str(), k.1, s.flips))
        .collect();
    let want: Vec<(&str, &str, usize)> = S1_PINS.iter().map(|p| (p.0, p.1, p.2)).collect();
    assert_eq!(got, want, "S1 flip counts per (family, draw)");
    for &(family, draw, _, floor) in &S1_PINS {
        let worst = per[&(family.to_owned(), draw)].worst;
        assert!(
            (worst / floor - 1.0).abs() <= FLOOR_WINDOW,
            "{family}/{draw}: worst |acc_A - d|/B_e = {worst:.4e}, recorded {floor:.4e}"
        );
    }
    let pinned: usize = S1_PINS.iter().map(|p| p.2).sum();
    assert_eq!(pinned, S1_FLIPS, "the pinned flips' sum");
    assert_eq!(off_exact, S1_OFF_EXACT, "outputs where acc_A is not fl(d)");
}

/// The model is not `fl(exact)` (the guard on S1's independence): one 128-column row, lane 0
/// alone nonzero, `x = [1, 3·2^-26, 3·2^-26, 3·2^-26]` against weights 1.0 (code 0x38) at scale 1.
/// Each small term is 0.375 ulp of 1 and the quad rounds it away at every step, so `acc = 1`;
/// the exact value `1 + 9·2^-26` is 1.125 ulp above 1 and rounds to `1 + 2^-23`. Both lie inside
/// `B_engine` (11 roundings at one dword a lane).
#[test]
fn the_model_differs_bitwise_from_the_exact_value_rounded() {
    let small = 3.0 * 2f32.powi(-26);
    let mut x = vec![0.0f32; BLOCK];
    x[..4].copy_from_slice(&[1.0, small, small, small]);
    let mut w = vec![0u8; BLOCK];
    w[..4].fill(0x38);
    let acc = consume(&x, &w, &[1.0], &e4m3_lut());
    let exact = 1.0 + 9.0 * 2f64.powi(-26);
    assert_eq!(acc, 1.0, "the quad rounds each small term away");
    assert_eq!(
        exact as f32,
        1.0 + 2f32.powi(-23),
        "fl(exact) is one ulp up"
    );
    let p = Projection {
        value: exact,
        mass: exact,
        tiles: 1,
    };
    assert!(
        (f64::from(acc) - exact).abs() <= b_engine(&p),
        "inside B_engine"
    );
}
