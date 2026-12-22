//! **T1-T5: every module tap scored against the host spec** (port doc §14 O5): the accumulators
//! inside `B_oracle` and at its measured floor (T1), each bf16 output inside its directed bracket
//! (T2), and the SwiGLU, weighting and slot combine reproduced through the device's own measured
//! tables (T3-T5), with each O6 plant shown to redden against the golden. Golden-armed.

use super::draws::{self, DOWN, ExpertId, HIDDEN, SALTS, TOPK, UP, Weights};
use super::golden_read::{float, ints, meta_json};
use super::spec::{self, COMBINES, Gate};
use super::tolerance::W8A8_ACC;
use super::w8a8_real::{self, RealLayer};
use super::{
    CASES, Case, DRAWS, Expert, GoldenSet, ROW_SETS, bf16_tap, bf16s, golden, pins, quantised,
    route_index, route_weight, x_f32,
};
use rivoli_oracles::tileq::{self, Bf16, RowError, TiledRow};
use std::collections::BTreeMap;

/// How far T1's recomputed floor may sit from [`W8A8_ACC`]'s record, relative. It is the same f64
/// arithmetic over the same bytes, so it differs from the record only by the record's 4-figure
/// rounding (under 0.05%) and summation order (near 1e-11); 1% admits both and reddens a change
/// to B larger than that: the reviewed 8x plants on either side, or a dropped rounding term (at
/// least 4.5% of B at 4 tiles).
const FLOOR_WINDOW: f64 = 0.01;

/// `got`, a worst error over its bound, sits within [`FLOOR_WINDOW`] of its measured record.
pub(super) fn at_floor(got: f64, floor: f64, what: &str) {
    assert!(
        (got / floor - 1.0).abs() <= FLOOR_WINDOW,
        "{what} = {got:.4e}, recorded {floor:.4e}"
    );
}

/// What one projection's rows put through a scorer (T1 and T2, or S1).
#[derive(Default)]
pub(super) struct Scored {
    /// Outputs scored, NaN-code rows excluded.
    pub(super) examined: usize,
    /// The worst error over its bound among them (a `B = 0` output, `0 / 0`, never raises it).
    pub(super) worst: f64,
    /// Outputs whose bf16 differs from the golden's (S1 counts them; T1 leaves 0).
    pub(super) flips: usize,
}

impl Scored {
    pub(super) fn add(&mut self, other: Scored) {
        self.examined += other.examined;
        self.worst = self.worst.max(other.worst);
        self.flips += other.flips;
    }
}

/// One projection's scored rows: the activation input per routed row, the device's codes and
/// scales of it, the expert of each.
pub(super) struct Routed<'a> {
    /// The activation rows the device quantised, fp32.
    pub(super) x: Vec<f32>,
    a_codes: Vec<u8>,
    a_scales: Vec<f32>,
    experts: Vec<ExpertId>,
    pub(super) acc: &'a [f32],
    pub(super) out: &'a [f32],
    acc_shape: &'a [usize],
    /// Rows the golden's `adversarial` stamp marks `nonfinite`, which no scorer examines.
    nan_rows: usize,
}

impl<'a> Routed<'a> {
    /// The quantisation at `{quant}codes`/`{quant}scale`, the device's projection of it at
    /// `{taps}acc` (fp32) and `{taps}out` (bf16), no row marked nonfinite; its input arrives by
    /// [`Routed::with_x`].
    fn read(g: &'a GoldenSet, quant: &str, taps: &str, experts: Vec<ExpertId>) -> Self {
        let (a_codes, a_scales) = quantised(g, quant);
        let (acc_shape, acc) = float(g, &format!("{taps}acc"));
        Self {
            x: Vec::new(),
            a_codes,
            a_scales,
            experts,
            acc,
            out: float(g, &format!("{taps}out")).1,
            acc_shape,
            nan_rows: 0,
        }
    }

    /// These rows against `w` through `score`, the examined count held to the records.
    fn check(&self, score: &mut Scorer, w: &Weights, label: &str) -> Scored {
        let s = score(self, w, label);
        assert_eq!(s.examined, self.examinable(w.proj.n), "{label}: examined");
        s
    }

    /// These rows with the activation input the device quantised, `x`.
    fn with_x(self, x: Vec<f32>) -> Self {
        Self { x, ..self }
    }

    /// The outputs `acc` holds at `n` a row, less those of the nonfinite rows: the count a
    /// scorer must examine, derived from the records rather than from the scorer.
    fn examinable(&self, n: usize) -> usize {
        assert!(
            n > 0 && self.acc_shape == [self.acc.len() / n, n],
            "acc shape {:?} against n = {n}",
            self.acc_shape
        );
        self.acc.len() - self.nan_rows * n
    }

    /// `f(row, expert, a)` for every routed row free of NaN codes, `a` the device's quantisation
    /// of it; a row holding one is held to [`Routed::nan_row`] instead. The outputs examined.
    pub(super) fn each_row(
        &self,
        w: &Weights,
        what: &str,
        mut f: impl FnMut(usize, &Expert, TiledRow),
    ) -> usize {
        let (k, tiles) = (w.proj.k, w.proj.k / draws::BLOCK);
        let mut examined = 0;
        for (row, &e) in self.experts.iter().enumerate() {
            let expert = Expert::new(w, e);
            let a = TiledRow {
                codes: &self.a_codes[row * k..(row + 1) * k],
                scales: &self.a_scales[row * tiles..(row + 1) * tiles],
            };
            if let Err(RowError::NanCode(code)) = expert.dot(a, 0).clean() {
                self.nan_row(w.proj.n, row, &format!("{what} ({code:#04x})"));
                continue;
            }
            f(row, &expert, a);
            examined += w.proj.n;
        }
        examined
    }

    /// T1 and T2 over every output: `|acc − d| <= B` and `out` inside the directed bracket.
    pub(super) fn score(&self, w: &Weights, what: &str) -> Scored {
        let out = bf16s(self.out);
        let mut worst = 0.0f64;
        let examined = self.each_row(w, what, |row, expert, a| {
            for n in 0..w.proj.n {
                let d = expert
                    .dot(a, n)
                    .clean()
                    .expect("the row's codes are NaN-free");
                let at = row * w.proj.n + n;
                let err = (f64::from(self.acc[at]) - d.value).abs();
                assert!(
                    err <= d.bound(),
                    "{what} row {row} n {n}: |acc - d| = {err:e} > B = {:e}",
                    d.bound()
                );
                assert!(
                    spec::bracketed(out[at], &d),
                    "{what} row {row} n {n}: out outside the bracket"
                );
                worst = worst.max(err / d.bound());
            }
        });
        let s = Scored {
            examined,
            worst,
            flips: 0,
        };
        eprintln!(
            "{what}: {} outputs, worst |acc - d|/B = {:.4e}",
            s.examined, s.worst
        );
        s
    }

    /// A row whose activation holds an e4m3 NaN code has no bound (tileq refuses it); what the
    /// device claims there instead is that the NaN reaches every output of the row, acc and out
    /// (`adv.x` row 13, ±inf and NaN inputs: 1024 of 1024 NaN in both draws, both salts).
    fn nan_row(&self, n: usize, row: usize, what: &str) {
        let span = row * n..(row + 1) * n;
        let mut outputs = self.acc[span.clone()].iter().chain(&self.out[span]);
        let all_nan = outputs.all(|v| v.is_nan());
        assert!(
            all_nan,
            "{what} row {row}: a NaN code must reach every output"
        );
    }
}

fn repeat_rows<T: Copy>(v: &[T], width: usize, times: usize) -> Vec<T> {
    v.chunks_exact(width)
        .flat_map(|row| std::iter::repeat_n(row, times).flatten().copied())
        .collect()
}

/// The rows of row set `tensor` the golden's `adversarial` stamp marks `nonfinite`.
fn nonfinite_rows(g: &GoldenSet, tensor: &str) -> usize {
    let stamps = meta_json(g, "adversarial");
    stamps
        .as_object()
        .unwrap()
        .iter()
        .filter(|(key, s)| key.ends_with(":nonfinite") && s["tensor"] == tensor)
        .count()
}

/// A scorer of one projection's rows against its weights, under a label; [`each_projection`]
/// holds its examined count to the records.
pub(super) type Scorer<'s> = dyn FnMut(&Routed, &Weights, &str) -> Scored + 's;

/// One weight draw under one salt: its name and both projections' weights, held to their pins.
pub(super) struct Draw {
    salt: &'static str,
    pub(super) name: &'static str,
    w: [Weights; 2],
}

/// One routed module's records in a golden, with the inputs they were computed from.
pub(super) struct ModuleTaps<'a> {
    pub(super) g: &'a GoldenSet,
    /// The prefix of the up input's quantisation, which the weight draws of a golden share.
    pub(super) up_quant: &'a str,
    /// The prefix of every other record: a weight draw, or a layer of the real rows.
    pub(super) prefix: &'a str,
    /// The token rows.
    pub(super) x: Vec<f32>,
    /// The expert of each routed row, a whole number of them per token.
    pub(super) experts: Vec<ExpertId>,
}

impl ModuleTaps<'_> {
    /// Both projections through `score`: the up projection of each token repeated over its routed
    /// rows, the down projection of each routed row (its input the golden's `h`).
    pub(super) fn score(&self, w: &[Weights; 2], label: &str, score: &mut Scorer) -> Scored {
        let slots = self.experts.len() * HIDDEN / self.x.len();
        let up_taps = format!("{}.up.", self.prefix);
        let mut up = Routed::read(self.g, self.up_quant, &up_taps, self.experts.clone())
            .with_x(repeat_rows(&self.x, HIDDEN, slots));
        up.a_codes = repeat_rows(&up.a_codes, HIDDEN, slots);
        up.a_scales = repeat_rows(&up.a_scales, HIDDEN / draws::BLOCK, slots);
        let down_taps = format!("{}.down.", self.prefix);
        let h = float(self.g, &format!("{}.h", self.prefix)).1.to_vec();
        let down = Routed::read(self.g, &down_taps, &down_taps, self.experts.clone()).with_x(h);
        let mut scored = Scored::default();
        for (w, r, taps) in [(&w[0], up, up_taps), (&w[1], down, down_taps)] {
            scored.add(r.check(score, w, &format!("{label}/{taps}")));
        }
        scored
    }
}

/// The module taps of both cases under one draw.
fn module_rows(d: &Draw, score: &mut Scorer) -> Scored {
    let mut scored = Scored::default();
    for case in CASES {
        let g = golden(case.name(), d.salt);
        let taps = ModuleTaps {
            g: &g,
            up_quant: "up.",
            prefix: d.name,
            x: x_f32(d.salt, case),
            experts: route_index(d.salt, case),
        };
        scored.add(taps.score(&d.w, &format!("{}/{case}", d.salt), score));
    }
    scored
}

/// The adversarial and cancellation rows (a cancellation row is drawn for one weight draw only),
/// each with its family: `adv.x`, `adv.h`, `cancel.up`, `cancel.down`.
fn adversarial_rows(d: &Draw, score: &mut Scorer) -> Vec<(String, Scored)> {
    let (salt, draw) = (d.salt, d.name);
    let g = golden("tables", salt);
    let mut all: Vec<&str> = g
        .floats
        .iter()
        .filter_map(|r| r.0.strip_suffix(".rows"))
        .collect();
    all.sort_unstable();
    assert_eq!(all, ROW_SETS, "{salt}: the tables golden's row sets");
    let mut scored = Vec::new();
    for name in all {
        if name.starts_with("cancel.") && !name.ends_with(draw) {
            continue;
        }
        let proj = usize::from(!(name == "adv.x" || name.starts_with("cancel.up.")));
        let experts = ints(&g, &format!("{name}.experts"));
        let experts = experts.iter().map(|&e| ExpertId::from_record(e)).collect();
        let taps = format!("{name}.{draw}.");
        let rows = float(&g, &format!("{name}.rows")).1.to_vec();
        let routed = Routed {
            nan_rows: nonfinite_rows(&g, name),
            ..Routed::read(&g, &format!("{name}."), &taps, experts).with_x(rows)
        };
        let s = routed.check(score, &d.w[proj], &format!("{salt}/{taps}"));
        let family = name.strip_suffix(&format!(".{draw}")).unwrap_or(name);
        scored.push((family.to_owned(), s));
    }
    let families: Vec<&str> = scored.iter().map(|f| f.0.as_str()).collect();
    assert_eq!(
        families,
        ["adv.h", "adv.x", "cancel.down", "cancel.up"],
        "{salt}/{draw}: the row sets scored"
    );
    scored
}

/// Every projection one draw puts through the bound under `salt`, each through `score` with its
/// examined count held to the records: family `module` (both cases' module taps), then each row
/// set's family.
pub(super) fn each_projection(d: &Draw, score: &mut Scorer) -> Vec<(String, Scored)> {
    let module = ("module".to_owned(), module_rows(d, score));
    std::iter::once(module)
        .chain(adversarial_rows(d, score))
        .collect()
}

/// The eight weight draws, salt by salt and draw by draw, held to their pins as they are drawn.
pub(super) fn each_draw(mut each: impl FnMut(&Draw)) {
    for salt in SALTS {
        for name in DRAWS {
            let w = [
                pins::weights(salt, UP, name),
                pins::weights(salt, DOWN, name),
            ];
            each(&Draw { salt, name, w });
        }
    }
}

/// T1 and T2 over every module tap and row set, both salts, both draws. Each family's worst
/// `|acc − d| / B`, max over the salts, must sit within [`FLOOR_WINDOW`] of its measured record in
/// [`W8A8_ACC`]: B is analytic in form, so a B scaled either way would still hold every output
/// and only the floor sees it move.
#[test]
fn t1_t2_every_accumulator_inside_b_at_its_measured_floor_and_every_output_in_its_bracket() {
    let mut worst = BTreeMap::<(String, &str), f64>::new();
    each_draw(|d| {
        for (family, s) in each_projection(d, &mut |r, wp, what| r.score(wp, what)) {
            let at = worst.entry((family, d.name)).or_default();
            *at = at.max(s.worst);
        }
    });
    let recorded: Vec<(String, &str)> = W8A8_ACC
        .iter()
        .map(|&(f, d, _)| (f.to_owned(), d))
        .collect();
    assert_eq!(
        worst.keys().cloned().collect::<Vec<_>>(),
        recorded,
        "the families scored"
    );
    for &(family, draw, floor) in W8A8_ACC {
        let got = worst[&(family.to_owned(), draw)];
        at_floor(got, floor, &format!("{family}/{draw}: worst |acc - d|/B"));
    }
}

/// `each(case, golden, draw)` for both cases' goldens under `salt` and both weight draws.
fn each_module(salt: &str, mut each: impl FnMut(Case, &GoldenSet, &str)) {
    for case in CASES {
        let g = golden(case.name(), salt);
        for draw in DRAWS {
            each(case, &g, draw);
        }
    }
}

/// O6's verdict on one stage: the clean model reproduces every element, the plant misses some.
fn clean_and_planted(off_clean: usize, off_planted: usize, what: &str) {
    assert_eq!(off_clean, 0, "{what}: clean model against the golden");
    assert!(
        off_planted > 0,
        "{what}: the plant holds against the golden"
    );
}

/// T3 on the module records under `prefix`: `h` from the golden's own `up.out` halves through
/// `act`, with O6's two SwiGLU plants.
fn h_obeys(g: &GoldenSet, prefix: &str, act: &dyn Fn(f32) -> f32, what: &str) {
    let up = bf16_tap(g, &format!("{prefix}.up.out"));
    let h = bf16_tap(g, &format!("{prefix}.h"));
    let model = |plant| -> usize {
        let rows = up
            .chunks_exact(2 * draws::INTER)
            .zip(h.chunks_exact(draws::INTER));
        rows.map(|(gu, hr)| {
            let (gate, upv) = gu.split_at(draws::INTER);
            (0..draws::INTER)
                .filter(|&i| spec::swiglu(gate[i], upv[i], plant, act) != hr[i])
                .count()
        })
        .sum()
    };
    for plant in [Gate::SingleRounding, Gate::Swapped] {
        let what = format!("{what}/{prefix}: h, {plant:?}");
        clean_and_planted(model(Gate::Clean), model(plant), &what);
    }
}

#[test]
fn t3_h_is_the_measured_act_table_applied_twice_rounded() {
    let real = w8a8_real::golden();
    for salt in SALTS {
        let table = bf16_tap(&golden("tables", salt), "act_fn.out");
        let act = tileq::table_act(&table);
        each_module(salt, |case, g, draw| {
            h_obeys(g, draw, &act, &format!("{salt}/{case}"));
        });
        for layer in RealLayer::all(&real) {
            h_obeys(&real, &layer.tap, &act, &format!("{salt}/real"));
        }
    }
}

/// Elements of `{prefix}.weighted` that are not `{prefix}.down.out` times its row's weight in `w`,
/// kept fp32 or not.
fn weighted_off(g: &GoldenSet, prefix: &str, w: &[f32], keep_fp32: bool) -> usize {
    let down = bf16_tap(g, &format!("{prefix}.down.out"));
    let got = bf16_tap(g, &format!("{prefix}.weighted"));
    assert!(
        !w.is_empty() && down.len() == w.len() * HIDDEN && got.len() == down.len(),
        "{prefix}: {} weights, down.out {}, weighted {}",
        w.len(),
        down.len(),
        got.len()
    );
    (0..down.len())
        .filter(|&i| spec::weighted(down[i], w[i / HIDDEN], keep_fp32) != got[i])
        .count()
}

/// The real rows are held to the clean product only: the model's router hands its weights over in
/// bf16 already, so on them the fp32 plant is the clean product.
#[test]
fn t4_weighting_is_one_bf16_product_with_the_bf16_routing_weight() {
    for salt in SALTS {
        let t = golden("tables", salt);
        let n = usize::try_from(meta_json(&t, "tables")["prod_n"].as_u64().unwrap()).unwrap();
        let a = draws::bf16_row(salt, "tables/prod.a", n, draws::ACT_EXP);
        let b = draws::bf16_row(salt, "tables/prod.b", n, (-8, -1));
        let prod = bf16_tap(&t, "prod.out");
        assert!(
            n > 0 && prod.len() == n,
            "{salt}: prod table of {} against prod_n {n}",
            prod.len()
        );
        let off = (0..n)
            .filter(|&i| Bf16::from_f32(a[i].to_f32() * b[i].to_f32()) != prod[i])
            .count();
        assert_eq!(off, 0, "{salt}: prod table against one RNE product");
        each_module(salt, |case, g, draw| {
            let w = route_weight(salt, case);
            let wb: Vec<Bf16> = w.iter().map(|&x| Bf16::from_f32(x)).collect();
            assert_eq!(bf16_tap(g, "w.bf16"), wb, "{salt}/{case}: w.bf16");
            let what = format!("{salt}/{case}/{draw}: weighted, fp32 weight");
            let model = |keep| weighted_off(g, draw, &w, keep);
            clean_and_planted(model(false), model(true), &what);
        });
    }
    let real = w8a8_real::golden();
    for RealLayer { tap, .. } in RealLayer::all(&real) {
        let w = float(&real, &format!("{tap}.weight")).1;
        let off = weighted_off(&real, &tap, w, false);
        assert_eq!(off, 0, "real/{tap}: weighted against the golden");
    }
}

/// Whether `want[tok][c]` is `model` over the slots `v[tok][s][c]` for every token; the slots per
/// token are the lengths' ratio.
fn combines_to(model: spec::Combine, v: &[Bf16], want: &[Bf16]) -> bool {
    let slots = v.len() / want.len();
    assert_eq!(v.len(), slots * want.len(), "whole slots per token");
    (0..want.len()).all(|i| {
        let (tok, c) = (i / HIDDEN, i % HIDDEN);
        let col: Vec<Bf16> = (0..slots)
            .map(|s| v[(tok * slots + s) * HIDDEN + c])
            .collect();
        spec::combine(&col, model) == want[i]
    })
}

/// The tokens of `{prefix}.out` if every one is `model` over its slots of `{prefix}.weighted`.
fn combined_tokens(g: &GoldenSet, prefix: &str, model: spec::Combine) -> Option<usize> {
    let weighted = bf16_tap(g, &format!("{prefix}.weighted"));
    let out = bf16_tap(g, &format!("{prefix}.out"));
    combines_to(model, &weighted, &out).then_some(out.len() / HIDDEN)
}

/// The real rows route two experts a token, where the three models are one addition: they hold the
/// module's output, and only the slot table and the eight-slot modules tell the models apart.
#[test]
fn t5_the_slot_table_selects_the_combine_and_the_module_output_obeys_it() {
    let real = w8a8_real::golden();
    for salt in SALTS {
        let t = golden("tables", salt);
        let shape = meta_json(&t, "tables")["slot_shape"].clone();
        let toks = usize::try_from(shape[0].as_u64().unwrap()).unwrap();
        let n = toks * TOPK * HIDDEN;
        let terms = draws::bf16_row(salt, "tables/slot.terms", n, draws::ACT_EXP);
        let sums = bf16_tap(&t, "slot.out");
        assert_eq!(sums.len(), toks * HIDDEN, "{salt}: slot table shape");
        let chosen: Vec<_> = COMBINES
            .iter()
            .copied()
            .filter(|&m| combines_to(m, &terms, &sums))
            .collect();
        eprintln!("{salt}: slot table selects {chosen:?}");
        assert_eq!(
            chosen.len(),
            1,
            "{salt}: the slot table must select exactly one combine model"
        );
        each_module(salt, |case, g, draw| {
            assert_eq!(
                combined_tokens(g, draw, chosen[0]),
                Some(case.tokens()),
                "{salt}/{case}/{draw}: out against {:?}",
                chosen[0]
            );
        });
        for RealLayer { tap, .. } in RealLayer::all(&real) {
            let tokens = float(&real, &format!("{tap}.x")).0[0];
            assert_eq!(
                combined_tokens(&real, &tap, chosen[0]),
                Some(tokens),
                "real/{tap}: out against {:?}",
                chosen[0]
            );
        }
    }
}
