//! **T0: the device's bitwise quantiser taps select the quantiser rule** (port doc §14 O5 row
//! T0). Every set of rows the device quantised (token rows, each draw's `h`, the adversarial and
//! cancellation rows, the cast sweep) is requantised under each candidate rule; a rule survives
//! only if it reproduces every code and every scale bit. Golden-armed.

use super::draws::{self, SALTS};
use super::golden_read::float;
use super::w8a8_real::{self, RealLayer};
use super::{CASES, DRAWS, GoldenSet, ROW_SETS, golden, quantised, sorted, x_f32};
use rivoli_core::num::e4m3_to_f32;
use rivoli_oracles::golden::bits_differ;
use rivoli_oracles::tileq::{self, Quantiser, TiledRow};

/// The four quantiser rules T0 decides between.
fn t0_candidates() -> [(&'static str, Quantiser); 4] {
    [
        (
            "true/true",
            Quantiser::with_rules(tileq::amax_scale, tileq::div_true),
        ),
        (
            "true/recip",
            Quantiser::with_rules(tileq::amax_scale, tileq::div_recip),
        ),
        (
            "recip/true",
            Quantiser::with_rules(tileq::amax_scale_recip, tileq::div_true),
        ),
        (
            "recip/recip",
            Quantiser::with_rules(tileq::amax_scale_recip, tileq::div_recip),
        ),
    ]
}

/// One set of rows the device quantised, with its codes, scales and (where recorded) one-hot
/// `qdq` tap and that tap's row width.
struct Tap {
    name: String,
    x: Vec<f32>,
    codes: Vec<u8>,
    scales: Vec<f32>,
    qdq: Option<(usize, Vec<f32>)>,
}

/// The one-hot tap's population against `fl(code · a_s)` over one salt, or over the real rows.
#[derive(Debug, Default, PartialEq)]
struct Drift {
    /// Elements of the rows free of NaN codes.
    examined: usize,
    /// Of those, the elements off `fl(code · a_s)`.
    misses: usize,
    /// The largest ordered fp32 distance `fl(code · a_s) − qdq` among them.
    max: i64,
    /// Rows holding a NaN code, every element of which must be NaN.
    nan_rows: usize,
}

/// The ordered fp32 distance bound, measured on the salted goldens: 42,833 finite misses over both
/// salts, 39,162 one step and 3,671 two steps below `fl(code · a_s)`, none above it and none
/// further.
const QDQ_STEPS: i64 = 2;

/// [`Drift`] per salt, then of the real rows, each measured with numpy on the vendored bytes
/// before this gate read them.
const QDQ_DRIFT: [Drift; 3] = [
    Drift::to_two_steps(110_592, 21_426, 1),
    Drift::to_two_steps(110_592, 21_407, 1),
    Drift::to_two_steps(122_880, 32_358, 0),
];

impl Drift {
    /// A population whose worst miss is two steps.
    const fn to_two_steps(examined: usize, misses: usize, nan_rows: usize) -> Self {
        Self {
            examined,
            misses,
            max: 2,
            nan_rows,
        }
    }
}

/// `x` as a point on the fp32 line in order, ±0 one point.
fn ordered(x: f32) -> i64 {
    let magnitude = i64::from(x.to_bits() & 0x7fff_ffff);
    if x.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

impl Tap {
    /// `{prefix}codes`, `{prefix}scale` and the `qdq` record out of `g`, against rows `x`;
    /// named `<golden case>/<prefix>` for failure messages.
    fn read(g: &GoldenSet, x: Vec<f32>, prefix: &str, qdq: Option<&str>) -> Self {
        let (codes, scales) = quantised(g, prefix);
        let tap = Self {
            name: format!("{}/{prefix}", g.meta_get("case").unwrap_or("real")),
            x,
            codes,
            scales,
            qdq: qdq.map(|q| {
                let (shape, v) = float(g, q);
                (shape[shape.len() - 1], v.to_vec())
            }),
        };
        let n = tap.x.len();
        assert!(
            n > 0 && tap.codes.len() == n && tap.scales.len() * draws::BLOCK == n,
            "{}: {n} rows, {} codes, {} scales",
            tap.name,
            tap.codes.len(),
            tap.scales.len()
        );
        tap
    }

    /// Whether rule `q` requantises the rows to exactly the device's codes and scale bits.
    fn reproduced_by(&self, q: Quantiser) -> bool {
        let got = tileq::qdq_rows(&self.x, q);
        got.codes == self.codes && bits_differ(&got.scales, &self.scales) == 0
    }

    /// O4's one-hot tap against `fl(code · a_s)`: every element of a NaN-free row at most
    /// [`QDQ_STEPS`] ordered fp32 steps below it and never above; every element of a row
    /// holding a NaN code NaN.
    fn qdq_drift(&self, width: usize, qdq: &[f32], d: &mut Drift) {
        let tiles = width / draws::BLOCK;
        let rows = self
            .codes
            .chunks_exact(width)
            .zip(self.scales.chunks_exact(tiles));
        for (row, ((codes, scales), out)) in rows.zip(qdq.chunks_exact(width)).enumerate() {
            if (TiledRow { codes, scales }).nan_free().is_err() {
                assert!(
                    out.iter().all(|v| v.is_nan()),
                    "{} row {row}: a NaN code must reach the whole row",
                    self.name
                );
                d.nan_rows += 1;
                continue;
            }
            for (i, (&c, &q)) in codes.iter().zip(out).enumerate() {
                let model = e4m3_to_f32(c) * scales[i / draws::BLOCK];
                let steps = ordered(model) - ordered(q);
                assert!(
                    (0..=QDQ_STEPS).contains(&steps),
                    "{} row {row} col {i}: qdq {q:e} is {steps} steps below code x scale {model:e}",
                    self.name
                );
                d.misses += usize::from(steps > 0);
                d.max = d.max.max(steps);
            }
            d.examined += width;
        }
    }
}

/// Every set of rows the device quantised under `salt`.
fn quantised_taps(salt: &str) -> Vec<Tap> {
    let mut taps = Vec::new();
    for case in CASES {
        let g = golden(case.name(), salt);
        let x = x_f32(salt, case);
        taps.push(Tap::read(&g, x, "up.", Some("qdq.up")));
        for draw in DRAWS {
            let h = float(&g, &format!("{draw}.h")).1.to_vec();
            let (prefix, qdq) = (format!("{draw}.down."), format!("{draw}.qdq.down"));
            taps.push(Tap::read(&g, h, &prefix, Some(&qdq)));
        }
    }
    let g = golden("tables", salt);
    for t in g.floats.iter().filter_map(|r| r.0.strip_suffix(".rows")) {
        let rows = float(&g, &format!("{t}.rows")).1.to_vec();
        let (prefix, qdq) = (format!("{t}."), format!("{t}.qdq"));
        taps.push(Tap::read(&g, rows, &prefix, Some(&qdq)));
    }
    let sweep = float(&g, "cast.in").1.to_vec();
    taps.push(Tap::read(&g, sweep, "cast.", None));
    taps
}

/// Every set of rows the device quantised in the real-weight golden: each layer's token rows and
/// its `h`.
fn real_taps() -> Vec<Tap> {
    let g = w8a8_real::golden();
    let mut taps = Vec::new();
    for RealLayer { tap, .. } in RealLayer::all(&g) {
        for (proj, input) in [("up", "x"), ("down", "h")] {
            let rows = float(&g, &format!("{tap}.{input}")).1.to_vec();
            let (prefix, qdq) = (format!("{tap}.{proj}."), format!("{tap}.qdq.{proj}"));
            taps.push(Tap::read(&g, rows, &prefix, Some(&qdq)));
        }
    }
    taps
}

/// The taps [`quantised_taps`] must return, by name: each case's token rows and both draws' `h`,
/// the tables golden's row sets, the cast sweep.
fn expected_taps() -> Vec<String> {
    let modules = CASES.iter().flat_map(|c| {
        let downs = DRAWS.iter().map(move |d| format!("{c}/{d}.down."));
        std::iter::once(format!("{c}/up.")).chain(downs)
    });
    let rows = ROW_SETS.iter().map(|t| format!("tables/{t}."));
    sorted(modules.chain(rows).chain(["tables/cast.".to_owned()]))
}

/// T0 PINS the surviving set to exactly the as-written rule. Two survivors would be a finding,
/// not a pass: the taps carry inputs on which the division rules give different codes (meta
/// `div_hits`: `div_vs_recip` and `div_vs_recip_rscale`, the adversarial rows 8 and 9), so the
/// golden can tell all four apart, and a gate that accepted two would no longer say which rule
/// the device runs. Predicted from the vendored bytes before this test first ran (a numpy model
/// of the four rules over the table taps): only true/true reproduces both salts; the other three
/// die on `adv.x`. The real rows are held to the same rule.
#[test]
fn t0_the_bitwise_taps_select_one_quantiser_rule() {
    let mut alive = t0_candidates().to_vec();
    let mut tiles = 0;
    let mut hold = |tap: Tap| {
        alive.retain(|&(_, q)| tap.reproduced_by(q));
        tiles += tap.scales.len();
    };
    for salt in SALTS {
        let taps = quantised_taps(salt);
        let names = sorted(taps.iter().map(|t| t.name.clone()));
        assert_eq!(names, expected_taps(), "{salt}: the quantised taps");
        taps.into_iter().for_each(&mut hold);
    }
    real_taps().into_iter().for_each(hold);
    let names: Vec<&str> = alive.iter().map(|c| c.0).collect();
    eprintln!("T0: {tiles} tiles; rules consistent with every tap: {names:?}");
    assert_eq!(
        names,
        ["true/true"],
        "the taps must select exactly the as-written rule"
    );
}

/// O4's one-hot claim, as a measured bound. The `qdq` tap is a MATMUL OUTPUT (the device's own
/// kernel against a one-hot weight), not the dequantiser, so it is not held to `fl(code · a_s)`
/// bitwise: it lands 0 to [`QDQ_STEPS`] ordered steps below it, never above, and its drift is not
/// a function of (code, scale) — equal codes in one tile come back with different bits. Every
/// population is pinned per golden set ([`QDQ_DRIFT`]) so a moved count reddens, not only a
/// breached bound. SCOPE: this tap only witnesses that the device's inline codes are the
/// standalone codes; the engine is held to codes and scales bitwise (T0 above) and to every `acc`
/// within B (T1).
#[test]
fn t0_every_one_hot_qdq_element_is_within_two_steps_below_code_times_scale() {
    let [one, two] = SALTS.map(|salt| (salt, quantised_taps(salt)));
    let sets = [one, two, ("real rows", real_taps())];
    for ((set, taps), want) in sets.into_iter().zip(QDQ_DRIFT) {
        let mut d = Drift::default();
        for tap in taps {
            if let Some((width, qdq)) = &tap.qdq {
                tap.qdq_drift(*width, qdq, &mut d);
            }
        }
        eprintln!("{set}: qdq drift {d:?}");
        assert_eq!(d, want, "{set}: the qdq tap's measured population");
    }
}
