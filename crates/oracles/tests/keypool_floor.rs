//! The fp32 floors of `rivoli_oracles::keypool`, and proof that its references refuse the wrong
//! kernels. Deviceless: the clean side of every comparison is host f32.
//!
//! The device suites (`crates/engine/tests/kernel_{gemm_bf16_grouped,layernorm_rows,softmax_pool4}.rs`)
//! hold the kernels to these references at `HEADROOM` times these floors.

use rivoli_oracles::keypool::{
    Affine, DOT_FLOOR, Exact, KEY_NORM_EPS, KEY_WIDTH, LAYER_NORM_FLOOR, NORM_ROW_KINDS, POOL,
    SOFTMAX_FLOOR, Window, dot, layer_norm, norm_affine, norm_row, windows,
};
use rivoli_oracles::tileq::Bf16;
use rivoli_oracles::v4oracle::weights::{draw, fixed_bf16};

const DRAWS: u64 = 8;

/// `cited` is the worst of the per-draw measurements, to two significant figures.
fn hold_floor(what: &str, cited: f64, draws: &[f64]) {
    let worst = draws.iter().copied().fold(0.0, f64::max);
    println!("{what}: worst {worst:.4} units, by draw {draws:.3?}");
    assert!(
        worst <= cited && worst >= 0.95 * cited,
        "{what}: the floor is cited as {cited} and measures {worst}"
    );
}

/// The worst finite [`Exact::units`] of `got` against `want`.
fn worst_units(want: &[Exact], got: &[f32]) -> f64 {
    assert_eq!(want.len(), got.len());
    let units = want.iter().zip(got).map(|(w, &g)| w.units(g));
    units.filter(|u| u.is_finite()).fold(0.0, f64::max)
}

#[test]
fn the_dot_floor_is_what_it_is_cited_as() {
    let one = |seed: u64| {
        let row = |k: usize| {
            (0..64).map(move |r| {
                let x = draw(&format!("dot x {k} {r} {seed}"), k, 4.0);
                let w = fixed_bf16(&format!("dot w {k} {r} {seed}"), k, 0.1);
                let single = x.iter().zip(&w).fold(0.0f32, |s, (&x, &w)| x.mul_add(w, s));
                dot(&x, &w).units(single)
            })
        };
        row(256).chain(row(512)).fold(0.0, f64::max)
    };
    let draws: Vec<f64> = (0..DRAWS).map(one).collect();
    hold_floor("dot", DOT_FLOOR, &draws);
}

/// A LayerNorm that is not the reference.
#[derive(Clone, Copy, Debug, PartialEq)]
enum NormDefect {
    Clean,
    NoCentre,
    NoBias,
    NoEps,
    EpsOutsideRoot,
    SampleVariance,
}

/// `step` folded over 256 lanes that meet in a halving tree, the order of a reduction over a block.
/// One lane is not enough: it rounds the squares of a constant row of 700 into a `var` below `-eps`.
fn laned(x: &[f32], step: fn(f32, f32) -> f32) -> f32 {
    let mut lanes = [0.0f32; 256];
    for (i, &v) in x.iter().enumerate() {
        lanes[i % 256] = step(lanes[i % 256], v);
    }
    let mut half = 128;
    while half > 0 {
        for t in 0..half {
            lanes[t] += lanes[t + half];
        }
        half /= 2;
    }
    lanes[0]
}

fn norm_f32(x: &[f32], [w, b]: &[Vec<f32>; 2], defect: NormDefect) -> Vec<f32> {
    let is = |d| defect == d;
    let n = x.len() as f32;
    let mean = laned(x, |s, v| s + v) / n;
    let square = laned(x, |s, v| v.mul_add(v, s)) / n;
    let mut var = (-mean).mul_add(mean, square);
    if is(NormDefect::SampleVariance) {
        var *= n / (n - 1.0);
    }
    let root = match defect {
        NormDefect::NoEps => var.sqrt(),
        NormDefect::EpsOutsideRoot => var.sqrt() + KEY_NORM_EPS,
        _ => (var + KEY_NORM_EPS).sqrt(),
    };
    let mean = if is(NormDefect::NoCentre) { 0.0 } else { mean };
    let bias = |b: f32| if is(NormDefect::NoBias) { 0.0 } else { b };
    let inv = 1.0 / root;
    let rows = x.iter().zip(w).zip(b);
    rows.map(|((&x, &w), &b)| ((x - mean) * inv).mul_add(w, bias(b)))
        .collect()
}

/// `(exact, f32 under defect)` over every row kind of one seed, `width` wide.
fn norm_cases(width: usize, seed: u64, defect: NormDefect) -> (Vec<Exact>, Vec<f32>) {
    let affine = norm_affine(width, seed);
    let (mut want, mut got) = (Vec::new(), Vec::new());
    for kind in 0..NORM_ROW_KINDS {
        let x = norm_row(kind, width, seed);
        let a = Affine {
            weight: &affine[0],
            bias: &affine[1],
        };
        want.extend(layer_norm(&x, a, KEY_NORM_EPS));
        got.extend(norm_f32(&x, &affine, defect));
    }
    (want, got)
}

#[test]
fn the_layer_norm_floor_is_what_it_is_cited_as() {
    let one = |seed| {
        let (want, got) = norm_cases(KEY_WIDTH, seed, NormDefect::Clean);
        worst_units(&want, &got)
    };
    let draws: Vec<f64> = (0..DRAWS).map(one).collect();
    hold_floor("layer norm", LAYER_NORM_FLOOR, &draws);
}

/// bf16-stored words of `got` outside the reference's range, NaN as a class.
fn norm_misses(want: &[Exact], got: &[f32]) -> usize {
    let bad = |(w, &g): (&Exact, &f32)| {
        let [low, high] = w.bf16_range(LAYER_NORM_FLOOR);
        let g = Bf16::from_f32(g).to_f32();
        !(low <= g && g <= high || w.value.is_nan() && g.is_nan())
    };
    want.iter().zip(got).filter(|&p| bad(p)).count()
}

/// The clean f32 formula is inside the reference at every width the device suite runs.
#[test]
fn the_layer_norm_reference_admits_the_clean_norm_at_every_width() {
    for width in [1, 255, 256, 700] {
        for seed in 0..64 {
            let (want, got) = norm_cases(width, seed, NormDefect::Clean);
            assert_eq!(norm_misses(&want, &got), 0, "width {width} seed {seed}");
        }
    }
}

#[test]
fn the_layer_norm_reference_refuses_the_wrong_norms() {
    use NormDefect::*;
    for defect in [
        Clean,
        NoCentre,
        NoBias,
        NoEps,
        EpsOutsideRoot,
        SampleVariance,
    ] {
        let misses: usize = (0..DRAWS)
            .map(|s| {
                let (want, got) = norm_cases(KEY_WIDTH, s, defect);
                norm_misses(&want, &got)
            })
            .sum();
        println!("layer norm {defect:?}: {misses} words outside");
        assert_eq!(misses == 0, defect == Clean, "{defect:?}: {misses}");
    }
}

/// A pooling that is not the reference.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PoolDefect {
    Clean,
    WeightUnrounded,
    ProductUnrounded,
    SumUnrounded,
    NoEmbedding,
    Mean,
    MaskedIsZero,
}

fn softmax_f32(w: &Window) -> [f32; POOL] {
    let z = w.scores();
    let top = z.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let e = z.map(|z| (z - top).exp());
    let sum = e[0] + e[1] + e[2] + e[3];
    e.map(|e| e / sum)
}

fn pool_f32(w: &Window, defect: PoolDefect) -> f32 {
    let round = |skip: PoolDefect, v: f32| {
        if defect == skip {
            v
        } else {
            Bf16::from_f32(v).to_f32()
        }
    };
    let mut seen = *w;
    if defect == PoolDefect::NoEmbedding {
        seen.ape = [0.0; POOL];
    }
    let mut p = softmax_f32(&seen);
    if defect == PoolDefect::Mean {
        p = [0.25; POOL];
    }
    if defect == PoolDefect::MaskedIsZero && p.iter().any(|p| p.is_nan()) {
        return 0.0;
    }
    let term = |j: usize| {
        let weight = round(PoolDefect::WeightUnrounded, p[j]);
        round(PoolDefect::ProductUnrounded, weight * w.key[j])
    };
    round(
        PoolDefect::SumUnrounded,
        (0..POOL).fold(0.0, |s, j| s + term(j)),
    )
}

#[test]
fn the_softmax_floor_is_what_it_is_cited_as() {
    let one = |seed| {
        let of = |w: &Window| worst_units(&w.softmax(), &softmax_f32(w));
        windows(16, KEY_WIDTH, seed)
            .iter()
            .map(of)
            .fold(0.0, f64::max)
    };
    let draws: Vec<f64> = (0..DRAWS).map(one).collect();
    hold_floor("softmax", SOFTMAX_FLOOR, &draws);
}

#[test]
fn the_pooling_reference_refuses_the_wrong_poolings() {
    use PoolDefect::*;
    let all: Vec<Window> = (0..DRAWS).flat_map(|s| windows(16, KEY_WIDTH, s)).collect();
    let sharp = all.iter().filter(|w| w.admissible().len() == 1).count();
    println!("pooling: {sharp} of {} windows admit one value", all.len());
    assert!(sharp * 100 >= all.len() * 98, "the reference is loose");
    for defect in [
        Clean,
        WeightUnrounded,
        ProductUnrounded,
        SumUnrounded,
        NoEmbedding,
        Mean,
        MaskedIsZero,
    ] {
        let wrong = |w: &&Window| !w.admits(pool_f32(w, defect));
        let misses = all.iter().filter(wrong).count();
        println!("pooling {defect:?}: {misses} of {} refused", all.len());
        assert_eq!(misses == 0, defect == Clean, "{defect:?}: {misses}");
    }
}
