//! **T1-T5: every module tap scored against the host spec** (port doc §14 O5): the accumulators
//! inside `B_oracle` and at its measured floor (T1), each bf16 output inside its directed bracket
//! (T2), and the SwiGLU, weighting and slot combine reproduced through the device's own measured
//! tables (T3-T5), with each O6 plant shown to redden against the golden. Golden-armed.

use super::draws::{self, DOWN, ExpertId, HIDDEN, SALTS, TOPK, UP, Weights};
use super::golden_read::{float, ints, meta_json};
use super::spec::{self, COMBINES, Gate};
use super::tolerance::W8A8_ACC;
use super::{
    CASES, Case, DRAWS, Expert, GoldenSet, ROW_SETS, bf16_tap, bf16s, golden, pins, quantised,
    route_index, route_weight,
};
use rivoli_oracles::tileq::{Bf16, RowError, TiledRow};
use std::collections::BTreeMap;

/// How far T1's recomputed floor may sit from [`W8A8_ACC`]'s record, relative. It is the same f64
/// arithmetic over the same bytes, so it differs from the record only by the record's 4-figure
/// rounding (under 0.05%) and summation order (near 1e-11); 1% admits both and reddens a change
/// to B larger than that: the reviewed 8x plants on either side, or a dropped rounding term (at
/// least 4.5% of B at 4 tiles).
const FLOOR_WINDOW: f64 = 0.01;

/// What one projection's rows put through T1 and T2.
#[derive(Default)]
struct Scored {
    /// Outputs scored, NaN-code rows excluded.
    examined: usize,
    /// The worst `|acc − d| / B` among them (a `B = 0` output, `0 / 0`, never raises it).
    worst: f64,
}

impl Scored {
    fn add(&mut self, other: Scored) {
        self.examined += other.examined;
        self.worst = self.worst.max(other.worst);
    }
}

/// One projection's scored rows: activation codes and scales per routed row, the expert of each.
struct Routed<'a> {
    a_codes: Vec<u8>,
    a_scales: Vec<f32>,
    experts: Vec<ExpertId>,
    acc: &'a [f32],
    out: &'a [f32],
}

impl<'a> Routed<'a> {
    /// The quantised activation at `{quant}codes`/`{quant}scale`, the device's projection of it at
    /// `{taps}acc` (fp32) and `{taps}out` (bf16).
    fn read(g: &'a GoldenSet, quant: &str, taps: &str, experts: Vec<ExpertId>) -> Self {
        let (a_codes, a_scales) = quantised(g, quant);
        Self {
            a_codes,
            a_scales,
            experts,
            acc: float(g, &format!("{taps}acc")).1,
            out: float(g, &format!("{taps}out")).1,
        }
    }

    /// T1 and T2 over every output: `|acc − d| <= B` and `out` inside the directed bracket.
    fn score(&self, w: &Weights, what: &str) -> Scored {
        let (k, tiles) = (w.proj.k, w.proj.k / draws::BLOCK);
        let out = bf16s(self.out);
        let mut s = Scored::default();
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
                s.worst = s.worst.max(err / d.bound());
            }
            s.examined += w.proj.n;
        }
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

/// The outputs `acc` holds, less those of `nan_rows` rows: the count T1 must examine, derived
/// from the records rather than from the scorer.
fn examinable(g: &GoldenSet, acc: &str, n: usize, nan_rows: usize) -> usize {
    let (shape, v) = float(g, acc);
    assert!(
        n > 0 && shape == [v.len() / n, n],
        "{acc}: shape {shape:?} against n = {n}"
    );
    v.len() - nan_rows * n
}

/// The module taps of both cases under one draw: the up projection of each token repeated over
/// its `TOPK` routed rows, the down projection of each routed row.
fn module_rows(salt: &str, w: &[Weights; 2], draw: &str) -> Scored {
    let mut scored = Scored::default();
    for case in CASES {
        let g = golden(case.name(), salt);
        let experts = route_index(salt, case);
        let mut up = Routed::read(&g, "up.", &format!("{draw}.up."), experts.clone());
        up.a_codes = repeat_rows(&up.a_codes, HIDDEN, TOPK);
        up.a_scales = repeat_rows(&up.a_scales, HIDDEN / draws::BLOCK, TOPK);
        let down_taps = format!("{draw}.down.");
        let down = Routed::read(&g, &down_taps, &down_taps, experts);
        for (r, wp, taps) in [(up, &w[0], format!("{draw}.up.")), (down, &w[1], down_taps)] {
            let s = r.score(wp, &format!("{salt}/{case}/{taps}"));
            let want = examinable(&g, &format!("{taps}acc"), wp.proj.n, 0);
            assert_eq!(s.examined, want, "{salt}/{case}/{taps}: examined");
            scored.add(s);
        }
    }
    scored
}

/// The adversarial and cancellation rows (a cancellation row is drawn for one weight draw only),
/// each with its family: `adv.x`, `adv.h`, `cancel.up`, `cancel.down`.
fn adversarial_rows(salt: &str, w: &[Weights; 2], draw: &str) -> Vec<(String, Scored)> {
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
        let routed = Routed::read(&g, &format!("{name}."), &taps, experts);
        let s = routed.score(&w[proj], &format!("{salt}/{taps}"));
        let nan_rows = nonfinite_rows(&g, name);
        let want = examinable(&g, &format!("{taps}acc"), w[proj].proj.n, nan_rows);
        assert_eq!(s.examined, want, "{salt}/{taps}: examined");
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

/// T1 and T2 over every module tap and row set, both salts, both draws; the eight weight draws
/// held to their pins as they are drawn. Each family's worst `|acc − d| / B`, max over the salts,
/// must sit within [`FLOOR_WINDOW`] of its measured record in [`W8A8_ACC`]: B is analytic in form,
/// so a B scaled either way would still hold every output and only the floor sees it move.
#[test]
fn t1_t2_every_accumulator_inside_b_at_its_measured_floor_and_every_output_in_its_bracket() {
    let mut worst = BTreeMap::<(String, &str), f64>::new();
    for salt in SALTS {
        for draw in DRAWS {
            let w = [
                pins::weights(salt, UP, draw),
                pins::weights(salt, DOWN, draw),
            ];
            let module = ("module".to_owned(), module_rows(salt, &w, draw));
            for (family, s) in std::iter::once(module).chain(adversarial_rows(salt, &w, draw)) {
                let at = worst.entry((family, draw)).or_default();
                *at = at.max(s.worst);
            }
        }
    }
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
        assert!(
            (got / floor - 1.0).abs() <= FLOOR_WINDOW,
            "{family}/{draw}: worst |acc - d|/B = {got:.4e}, recorded floor {floor:.4e}"
        );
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

#[test]
fn t3_h_is_the_measured_act_table_applied_twice_rounded() {
    for salt in SALTS {
        let table = bf16_tap(&golden("tables", salt), "act_fn.out");
        let act = spec::table_act(&table);
        each_module(salt, |case, g, draw| {
            let up = bf16_tap(g, &format!("{draw}.up.out"));
            let h = bf16_tap(g, &format!("{draw}.h"));
            let model = |plant| -> usize {
                let rows = up
                    .chunks_exact(2 * draws::INTER)
                    .zip(h.chunks_exact(draws::INTER));
                rows.map(|(gu, hr)| {
                    let (gate, upv) = gu.split_at(draws::INTER);
                    (0..draws::INTER)
                        .filter(|&i| spec::swiglu(gate[i], upv[i], plant, &act) != hr[i])
                        .count()
                })
                .sum()
            };
            for plant in [Gate::SingleRounding, Gate::Swapped] {
                let what = format!("{salt}/{case}/{draw}: h, {plant:?}");
                clean_and_planted(model(Gate::Clean), model(plant), &what);
            }
        });
    }
}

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
            let down = bf16_tap(g, &format!("{draw}.down.out"));
            let got = bf16_tap(g, &format!("{draw}.weighted"));
            let model = |keep| {
                (0..down.len())
                    .filter(|&i| spec::weighted(down[i], w[i / HIDDEN], keep) != got[i])
                    .count()
            };
            let what = format!("{salt}/{case}/{draw}: weighted, fp32 weight");
            clean_and_planted(model(false), model(true), &what);
        });
    }
}

/// Whether `want[tok][c]` is `model` over the `TOPK` slots `v[tok][s][c]` for every token.
fn combines_to(model: spec::Combine, v: &[Bf16], want: &[Bf16]) -> bool {
    (0..want.len()).all(|i| {
        let (tok, c) = (i / HIDDEN, i % HIDDEN);
        let col: Vec<Bf16> = (0..TOPK)
            .map(|s| v[(tok * TOPK + s) * HIDDEN + c])
            .collect();
        spec::combine(&col, model) == want[i]
    })
}

#[test]
fn t5_the_slot_table_selects_the_combine_and_the_module_output_obeys_it() {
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
            let weighted = bf16_tap(g, &format!("{draw}.weighted"));
            let out = bf16_tap(g, &format!("{draw}.out"));
            assert_eq!(
                out.len(),
                case.tokens() * HIDDEN,
                "{salt}/{case}: out shape"
            );
            assert!(
                combines_to(chosen[0], &weighted, &out),
                "{salt}/{case}/{draw}: out against {:?}",
                chosen[0]
            );
        });
    }
}
