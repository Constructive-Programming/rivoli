//! **Every plant of the defect matrix changes the tap it targets, on the regenerated rows, before
//! any golden exists** (port doc §14 O6). A plant that changes nothing on the data could never
//! redden a gate; one that changes an UPSTREAM tap would redden the wrong row. Deviceless.

use super::draws::{self, HIDDEN, SALTS, TOPK, UP};
use super::spec::{self, COMBINES, Dot, DotInput, Gate};
use super::tolerance::W8A8_ACC;
use super::{Case, Expert, pins, route_index, route_weight, x_f32};
use rivoli_core::num::silu;
use rivoli_oracles::golden::bits_differ;
use rivoli_oracles::tileq::{self, AS_WRITTEN, Bf16, Projection, Qdq, Quantiser, TiledRow, Width};

/// Differing `(scales, codes)` between a clean quantisation and a planted one of the same rows;
/// a planted tile wider than the clean one has its scale compared at each clean tile it covers.
fn diff(clean: &Qdq, planted: &Qdq) -> (usize, usize) {
    let per = clean.scales.len() / planted.scales.len();
    let scales: Vec<f32> = planted
        .scales
        .iter()
        .flat_map(|&s| std::iter::repeat_n(s, per))
        .collect();
    let codes = clean
        .codes
        .iter()
        .zip(&planted.codes)
        .filter(|(x, y)| x != y)
        .count();
    (bits_differ(&clean.scales, &scales), codes)
}

/// O6's quantiser plants: `(name, plant, reddens the scale tap, reddens the codes tap)`; a
/// `false` on the scale is "holds" (the scale is upstream of the codes), a `false` on the codes of
/// a scale plant is "not asserted" (downstream of a changed scale).
fn t0_plants() -> [(&'static str, Quantiser, bool, bool); 6] {
    let cast = |cast: fn(f32) -> u8| Quantiser { cast, ..AS_WRITTEN };
    [
        (
            "scale-recip",
            Quantiser::with_rules(tileq::amax_scale_recip, tileq::div_true),
            true,
            false,
        ),
        (
            "div-recip",
            Quantiser::with_rules(tileq::amax_scale, tileq::div_recip),
            false,
            true,
        ),
        (
            "pow2-scale",
            Quantiser::with_rules(spec::pow2_scale, tileq::div_true),
            true,
            false,
        ),
        ("truncate", cast(spec::e4m3_truncate), false, true),
        ("half-away", cast(spec::e4m3_half_away), false, true),
        (
            "per-row",
            Quantiser {
                tile: Width(HIDDEN),
                ..AS_WRITTEN
            },
            true,
            true,
        ),
    ]
}

#[test]
fn every_quantiser_plant_changes_its_tap_and_holds_upstream() {
    let floored = Quantiser::with_rules(spec::floored_scale, tileq::div_true);
    for salt in SALTS {
        let x = x_f32(salt, Case::Prefill);
        let clean = tileq::qdq_rows(&x, AS_WRITTEN);
        for (name, plant, scale_red, codes_red) in t0_plants() {
            let (scales, codes) = diff(&clean, &tileq::qdq_rows(&x, plant));
            eprintln!("{salt} {name}: {scales} scales, {codes} codes differ");
            assert_eq!(scales > 0, scale_red, "{salt} {name}: scale tap");
            assert!(
                !codes_red || codes > 0,
                "{salt} {name}: codes tap never changes"
            );
        }
        // The 1e-4 floor must HOLD on the drawn rows (their amax is >= 2^-8) and redden only where
        // the guard is reached: a zero tile and a 2^-40 tile.
        assert_eq!(
            diff(&clean, &tileq::qdq_rows(&x, floored)),
            (0, 0),
            "{salt}: floor on drawn rows"
        );
    }
    for tiny in [0.0f32, 2f32.powi(-40)] {
        let row = vec![tiny; HIDDEN];
        let (scales, _) = diff(
            &tileq::qdq_rows(&row, AS_WRITTEN),
            &tileq::qdq_rows(&row, floored),
        );
        assert_eq!(
            scales,
            HIDDEN / draws::BLOCK,
            "floor at amax {tiny:e}: every tile's scale"
        );
    }
}

/// One token's routed rows of the first salt's decode case against `w`'s experts, `n` strided.
fn decode_dots(w: &draws::Weights, mut each: impl FnMut(&DotInput)) {
    let salt = SALTS[0];
    let a = tileq::qdq_rows(&x_f32(salt, Case::Decode), AS_WRITTEN);
    let row = TiledRow {
        codes: &a.codes,
        scales: &a.scales,
    };
    for e in route_index(salt, Case::Decode) {
        let expert = Expert::new(w, e);
        for n in (0..w.proj.n).step_by(8) {
            each(&expert.dot(row, n));
        }
    }
}

/// Spec against spec, never against a golden: each `Dot` plant must move some output further
/// from the clean value than `(1 + f)·B`, `f` the worst measured `|acc − d| / B` of any family
/// ([`W8A8_ACC`]). A kernel carrying the plant lands within `f·B'` of the planted value (its own
/// rounding, `B'` the planted bound, about `B`), so it would still leave B of the clean value, and
/// T1 would redden on it: the margin is what makes the spec-only plant evidence about the gate.
#[test]
fn every_dot_plant_leaves_the_bound_by_the_measured_floor_and_the_control_does_not() {
    let w = pins::weights(SALTS[0], UP, "uniform");
    let plants = [
        Dot::ScaleIndexTransposed,
        Dot::ScaleAfterLoop,
        Dot::DropTile,
        Dot::CodeFlip,
    ];
    let floor = W8A8_ACC.iter().map(|r| r.2).fold(0.0, f64::max);
    let mut outside = [0usize; 4];
    let (mut outputs, mut control_worst) = (0usize, 0f64);
    decode_dots(&w, |d| {
        let clean = d.clean().expect("decode rows are NaN-free");
        let bound = clean.bound();
        assert_eq!(
            d.value(Dot::Clean),
            clean.value,
            "Dot::Clean is the clean projection"
        );
        for (count, &p) in outside.iter_mut().zip(&plants) {
            *count += usize::from((d.value(p) - clean.value).abs() > (1.0 + floor) * bound);
        }
        control_worst = control_worst.max((d.reassociated() - clean.value).abs() / bound);
        outputs += 1;
    });
    eprintln!(
        "{outputs} outputs; outside (1 + {floor})B: {plants:?} = {outside:?}; control worst |err|/B = {control_worst:.3e}"
    );
    assert_eq!(outputs, TOPK * UP.n / 8, "scored outputs");
    assert!(
        outside.iter().all(|&c| c > 0),
        "a Dot plant never leaves (1 + f)B: {outside:?}"
    );
    assert!(
        control_worst <= 1.0,
        "the reassociation control leaves B: {control_worst}"
    );
}

#[test]
fn every_gate_weight_and_combine_plant_changes_its_output() {
    let xs = draws::x_rows(SALTS[0], Case::Prefill.tokens());
    let (gate, up) = xs.split_at(xs.len() / 2);
    for plant in [Gate::SingleRounding, Gate::Swapped] {
        let changed = gate
            .iter()
            .zip(up)
            .filter(|&(&g, &u)| {
                spec::swiglu(g, u, plant, &silu) != spec::swiglu(g, u, Gate::Clean, &silu)
            })
            .count();
        assert!(changed > 0, "{plant:?} never changes h");
    }
    let wts = route_weight(SALTS[0], Case::Prefill);
    let changed = xs
        .iter()
        .zip(wts.iter().cycle())
        .filter(|&(&d, &w)| spec::weighted(d, w, true) != spec::weighted(d, w, false))
        .count();
    assert!(
        changed > 0,
        "fp32 routing weights never change the weighted tap"
    );
    let terms = draws::x_rows(SALTS[1], TOPK);
    for (i, &a) in COMBINES.iter().enumerate() {
        for &b in &COMBINES[i + 1..] {
            let differ = (0..HIDDEN)
                .filter(|&c| {
                    let col: Vec<Bf16> = (0..TOPK).map(|s| terms[s * HIDDEN + c]).collect();
                    spec::combine(&col, a) != spec::combine(&col, b)
                })
                .count();
            assert!(
                differ > 0,
                "{a:?} and {b:?} never disagree on 8 drawn slots"
            );
        }
    }
}

/// T2's bracket around 1.5 (bf16 0x3FC0, mantissa 0x40, so two steps of 2^-7 either way stay in
/// [1, 2)): at B = 0 it holds 1.5 and refuses both neighbours; at B = 0.9 steps it admits one step
/// each way, `bf16_down(d − B)` and `bf16_up(d + B)`, and refuses the second.
#[test]
fn the_bracket_admits_exactly_the_directed_neighbours() {
    use spec::Toward::{Down, Up};
    let v = Bf16(0x3FC0);
    let at = |mass| Projection {
        value: 1.5,
        mass,
        tiles: 0,
    };
    let (up1, down1) = (spec::bf16_step(v, Up), spec::bf16_step(v, Down));
    let (up2, down2) = (spec::bf16_step(up1, Up), spec::bf16_step(down1, Down));
    let zero = at(0.0);
    assert!(
        spec::bracketed(v, &zero),
        "the bracket refuses its own centre"
    );
    assert!(
        !spec::bracketed(up1, &zero) && !spec::bracketed(down1, &zero),
        "the B = 0 bracket admits a neighbour"
    );
    let wide = at(0.9 * 2f64.powi(-7) / at(1.0).bound());
    assert!(
        spec::bracketed(up1, &wide) && spec::bracketed(down1, &wide),
        "the 0.9-step bracket refuses a directed neighbour"
    );
    assert!(
        !spec::bracketed(up2, &wide) && !spec::bracketed(down2, &wide),
        "the 0.9-step bracket admits a second step"
    );
}
