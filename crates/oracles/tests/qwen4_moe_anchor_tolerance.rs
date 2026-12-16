//! **The Qwen4-35B-A3B tolerance rows are their measurement, the measurement is of these goldens,
//! and a kernel oracle scoring under them reddens where it should and holds where it should.**
//!
//! Deviceless. `common/tolerance.rs`'s `QWEN4_MOE` table states what a kernel may differ from a
//! CPU anchor golden's `report` record by; `tests/qwen4_moe_anchor_floors.py` measured it and wrote
//! `qwen4-moe-anchor-tolerance.json` (the pin). What each test holds, against what:
//! * the pin against the bytes it measured: the sha256 of every vendored golden and of
//!   `qwen4_moe_anchor_floors.py`, so a re-vendor or an edit to that script reddens here until it
//!   is re-run. Only that script is stamped, not the sibling harness modules it imports (taps,
//!   tiny, draws, golden, class, env, parse): the fp32 side is already bound to the vendored bytes,
//!   because the script holds every vendored record bit-equal to its recapture before scoring, so
//!   a sibling edit can move a pinned number only through the float64 twin or a defect's plant,
//!   and that is caught by re-running the script and comparing its pin byte for byte, not here;
//! * each table row against the pin: its floor the max and its weakest defect the min of the pin's
//!   per-draw, per-run cells (both draws, both runs present), each transcribed to five significant
//!   figures, its policy the pin's; and the table against `tolerances_leave_room`;
//! * the population: every report record of every golden has exactly one row through the pin's
//!   role map, every pinned role is some record's, and each row's per-golden count is the pin's;
//! * the scoring path's refusals: a non-report record, a report record under any row but its own,
//!   and a candidate of another length (the empty-record refusal lives in `qwen4_moe_report.rs`,
//!   the only place a `Scored` can be built);
//! * the oracle matrix: every report record perturbed and scored under its row through
//!   [`RowMap::report`], the one path to a report record's values through `ClassedGolden`, with
//!   the scorer's bound held to the table's. The bound itself (`Scored::admits`) is what a kernel oracle will call.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

#[path = "common/qwen4_moe_anchor_read.rs"]
mod read;

use read::tolerance::{self, Policy, QWEN4_MOE, Tol};
use read::{
    ClassedGolden, GOLDENS, RecordClass, RowMap, Scored, Vendored, object_keys, run_and_salt,
    sha256_of,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

const PIN: &str = include_str!("qwen4-moe-anchor-tolerance.json");
const SCRIPT: &[u8] = include_bytes!("qwen4_moe_anchor_floors.py");
const RUNS: [&str; 2] = ["prefill", "decode"];
/// The table writes floors and weakest defects to five significant figures: half a unit of the
/// fifth figure is at most 5e-5 of the value, and the f32 literal adds at most one epsilon.
const FIFTH_FIGURE: f64 = 5e-5 + f32::EPSILON as f64;

fn pin() -> Value {
    serde_json::from_str(PIN).expect("the tolerance pin is JSON")
}

#[test]
fn the_pin_measured_these_goldens_with_this_script() {
    let p = pin();
    assert_eq!(
        p["script_sha256"],
        sha256_of(SCRIPT).as_str(),
        "qwen4_moe_anchor_floors.py changed since the pin was written: re-run it and re-vendor"
    );
    let measured = p["goldens"].as_object().unwrap();
    assert_eq!(
        measured.len(),
        GOLDENS.len(),
        "goldens measured: {measured:?}"
    );
    for v in GOLDENS {
        assert_eq!(
            p["goldens"][format!("qwen4-moe-anchor-{}.bin", v.name).as_str()],
            sha256_of(v.bytes).as_str(),
            "{}: re-vendored since the pin was measured; re-run the script, and every red proof \
             measured against the old bytes",
            v.name
        );
    }
}

/// Every `cells[salt][run]` over both draws and both runs, refusing a cell set of any other shape.
fn cells(per_draw: &Value) -> Vec<f64> {
    let salts: BTreeSet<&str> = GOLDENS.iter().map(|v| run_and_salt(v).1).collect();
    let keys = object_keys(per_draw, "cells");
    assert_eq!(
        keys, salts,
        "cells for draws {keys:?}, the goldens are {salts:?}"
    );
    salts
        .iter()
        .flat_map(|s| RUNS.map(|r| per_draw[*s][r].as_f64().expect("a measured cell")))
        .collect()
}

/// `(floor, weakest defect)` from the cells, held to the pin's own reductions.
fn measured(row: &Value) -> (f64, f64) {
    let floor = cells(&row["floor"]).into_iter().fold(0.0, f64::max);
    let weakest = cells(&row["defect"]["signal"])
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    assert_eq!(row["floor_max"].as_f64(), Some(floor), "floor_max");
    assert_eq!(row["defect"]["weakest"].as_f64(), Some(weakest), "weakest");
    (floor, weakest)
}

fn transcribed(written: f32, measured: f64) -> bool {
    ((f64::from(written) - measured) / measured).abs() <= FIFTH_FIGURE
}

fn hold_row(t: &Tol, row: &Value) {
    let (floor, weakest) = measured(row);
    let op = t.operator;
    assert!(
        transcribed(t.floor, floor),
        "{op}: floor {} is not the pinned {floor:e}",
        t.floor
    );
    assert!(
        transcribed(t.weakest_defect, weakest),
        "{op}: weakest defect {} is not the pinned {weakest:e}",
        t.weakest_defect
    );
    let policy = row["policy"].as_str();
    match t.policy {
        Policy::Rel(tol) => {
            assert_eq!(policy, Some("rel"), "{op}");
            let pinned = row["tolerance_at_10x"].as_f64().map(|x| x as f32);
            assert_eq!(
                Some(tol),
                pinned,
                "{op}: the tolerance is not the pin's 10x floor"
            );
        }
        Policy::ExactOnly => assert_eq!(policy, Some("exact_only"), "{op}"),
    }
}

#[test]
fn every_row_is_the_measurement_its_pin_records() {
    let p = pin();
    let names: Vec<&str> = object_keys(&p["rows"], "rows").into_iter().collect();
    tolerance::table_covers_exactly(QWEN4_MOE, &names);
    tolerance::tolerances_leave_room(QWEN4_MOE);
    for t in QWEN4_MOE {
        hold_row(t, &p["rows"][t.operator]);
    }
}

/// Every report record of `g` under its row by the pin's role map, and the roles used.
fn by_row<'g>(
    g: &'g ClassedGolden,
    map: &RowMap,
) -> (BTreeMap<String, Vec<&'g str>>, BTreeSet<String>) {
    let mut rows: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    let mut used = BTreeSet::new();
    for name in g.names_of(RecordClass::Report) {
        let row = map.row_of(name).unwrap();
        rows.entry(row.to_owned()).or_default().push(name);
        used.insert(map.role(name).unwrap());
    }
    (rows, used)
}

fn row_map() -> RowMap {
    RowMap::from_pin(&pin()).expect("the pin's role map")
}

#[test]
fn every_report_record_has_one_row_and_each_row_its_pinned_count() {
    let p = pin();
    let map = row_map();
    let pinned_rows = p["rows"].as_object().unwrap();
    let mut used = BTreeSet::new();
    for v in GOLDENS {
        let (run, salt) = run_and_salt(v);
        let golden = ClassedGolden::vendored(v);
        let (rows, roles) = by_row(&golden, &map);
        used.extend(roles);
        let extra: Vec<&String> = rows
            .keys()
            .filter(|r| !pinned_rows.contains_key(*r))
            .collect();
        assert!(
            extra.is_empty(),
            "{}: rows {extra:?} the pin does not have",
            v.name
        );
        for (row, want) in pinned_rows {
            let got = rows.get(row).map_or(0, Vec::len) as u64;
            assert!(got > 0, "{}: row {row} has no report record", v.name);
            assert_eq!(
                Some(got),
                want["records"][salt][run].as_u64(),
                "{}: row {row}",
                v.name
            );
        }
        eprintln!(
            "{}: {} report records in {} rows",
            v.name,
            rows.values().map(Vec::len).sum::<usize>(),
            rows.len()
        );
    }
    let used: BTreeSet<&str> = used.iter().map(String::as_str).collect();
    assert_eq!(
        used,
        object_keys(&p["roles"], "roles"),
        "the pin's roles and the goldens' report roles differ"
    );
}

// ---------------------------------------------------------------------------------------------
// The scoring path's refusals.

fn refusal(r: anyhow::Result<Scored<'_>>) -> String {
    match r {
        Ok(_) => String::from("scored"),
        Err(e) => format!("{e:#}"),
    }
}

/// One request to score a record: the record, the row asked for, and the refusal it must name.
type Request = (String, &'static Tol, String);

/// For every golden, each request `requests` builds refuses, naming its fragment, and at least one
/// is tried; the count is printed.
fn every_golden_refuses(what: &str, requests: impl Fn(&ClassedGolden, &RowMap) -> Vec<Request>) {
    let map = row_map();
    for v in GOLDENS {
        let g = ClassedGolden::vendored(v);
        let tried = requests(&g, &map);
        for (name, row, fragment) in &tried {
            let got = refusal(map.report(&g, name, row));
            assert!(
                got.contains(fragment.as_str()),
                "{}: {name} under {}: {got}",
                v.name,
                row.operator
            );
        }
        eprintln!("{}: {} {what} refused", v.name, tried.len());
        assert!(!tried.is_empty(), "{}: no {what} examined", v.name);
    }
}

/// Every non-report record of every golden refuses to be scored, by the class check, under the
/// first table row (any row will do: the class is checked before the row).
#[test]
fn only_a_report_record_is_scored() {
    every_golden_refuses("non-report records", |g, _| {
        let refused_by = "only a report record is scored";
        RecordClass::ALL
            .into_iter()
            .filter(|c| *c != RecordClass::Report)
            .flat_map(|class| g.names_of(class))
            .map(|name| (name.to_owned(), &QWEN4_MOE[0], String::from(refused_by)))
            .collect()
    });
}

/// A record's own table row.
fn own_row(map: &RowMap, name: &str) -> &'static Tol {
    let own = map.row_of(name).unwrap();
    QWEN4_MOE.iter().find(|t| t.operator == own).unwrap()
}

/// Every report record of every golden refuses every row but its own.
#[test]
fn a_report_record_is_scored_only_under_its_own_row() {
    every_golden_refuses("wrong-row requests", |g, map| {
        g.names_of(RecordClass::Report)
            .flat_map(|name| {
                let own = own_row(map, name).operator;
                QWEN4_MOE
                    .iter()
                    .filter(move |t| t.operator != own)
                    .map(move |t| {
                        let refused_by = format!("belongs to row {own}, not {}", t.operator);
                        (name.to_owned(), t, refused_by)
                    })
            })
            .collect()
    });
}

/// Every report record of every golden refuses a candidate one value short and one value long:
/// the score zips the two sides, so without the length check a short candidate would be scored on
/// its prefix and a long one on all but its tail.
#[test]
fn a_candidate_of_another_length_is_refused() {
    let map = row_map();
    let mut refused = 0;
    for v in GOLDENS {
        let g = ClassedGolden::vendored(v);
        for name in g.names_of(RecordClass::Report) {
            let s = map.report(&g, name, own_row(&map, name)).unwrap();
            let n = s.values().len();
            let long = [s.values(), &[0.0]].concat();
            for got in [&s.values()[..n - 1], &long[..]] {
                let said = s.score(got).map_err(|e| e.to_string());
                let want = format!("{} values against a golden of {n}", got.len());
                assert_eq!(said, Err(want), "{}: {name}", v.name);
                refused += 1;
            }
        }
    }
    eprintln!("{refused} candidates of another length refused");
    assert!(refused > 0, "no candidate examined");
}

// ---------------------------------------------------------------------------------------------
// The oracle matrix.

/// How a perturbation's verdicts must fall.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Expect {
    /// Inside the bound on every record it changes.
    Holds,
    /// Outside the bound on every record it changes.
    Reddens,
    /// Outside on every record it changes except exactly the pinned number per row, and outside on
    /// at least one record of the row in every golden. A precision defect is caught by a row's
    /// population: a few-element record's rounding can land anywhere under the bound.
    PassesThrough(&'static [(&'static str, usize)]),
}

/// Records bf16 storage leaves inside the bound, per row, over all four goldens; every row not
/// named passes none. This matrix measures the count (it prints `stored as bf16: red/examined` per
/// row; projection reads 1760/1764 on the vendored goldens, its four passes decode records of 1 to
/// 28 elements under projection's one-record floor) and this table pins it exactly, so a looser
/// oracle (more pass) and a stricter one (fewer) both redden.
const BF16_PASSES: &[(&str, usize)] = &[("projection", 4)];

/// All-zero report records per row, over all four goldens; every row not named has none. This
/// matrix counts them (it prints `all-zero records` per row): the eight are `compress_groups`'
/// `out.1` and `in.tail` at layer 3's indexer decode calls #2 and #6, in both draws. A relative
/// error is undefined there, so [`Scored::score`] holds them exactly, which `zero_held_exactly`
/// checks on each.
const ZERO_RECORDS: &[(&str, usize)] = &[("compress_groups", 8)];

fn pinned(table: &[(&str, usize)], op: &str) -> usize {
    table
        .iter()
        .find(|(row, _)| *row == op)
        .map_or(0, |(_, n)| *n)
}

/// The table's own bound for a row: what the matrix holds the scorer's bound to and moves by.
fn table_bound(t: &Tol) -> f64 {
    match t.policy {
        Policy::Rel(tol) => f64::from(tol),
        Policy::ExactOnly => 0.0,
    }
}

/// A record under a perturbation: its scorer and the row's table bound, which the matrix moves by.
struct Case<'s, 'g> {
    s: &'s Scored<'g>,
    bound: f64,
}

/// `exhaustive`: the perturbation changes every record of more than one element that is not all
/// zero, so its examined count is derived, not just required to be nonzero.
struct Perturbation {
    what: &'static str,
    apply: fn(&Case) -> Vec<f32>,
    expect: Expect,
    exhaustive: bool,
}

const fn perturbation(
    what: &'static str,
    apply: fn(&Case) -> Vec<f32>,
    expect: Expect,
) -> Perturbation {
    Perturbation {
        what,
        apply,
        expect,
        exhaustive: false,
    }
}

/// `p`, declared to change every record of two or more elements that is not all zero.
const fn everywhere(p: Perturbation) -> Perturbation {
    Perturbation {
        exhaustive: true,
        ..p
    }
}

fn largest(x: &[f32]) -> usize {
    (0..x.len())
        .max_by(|&a, &b| x[a].abs().total_cmp(&x[b].abs()))
        .unwrap_or(0)
}

/// The largest element replaced by `to(it)`.
fn with_largest(s: &Scored, to: impl Fn(f32) -> f32) -> Vec<f32> {
    let mut y = s.values().to_vec();
    if let Some(v) = y.get_mut(largest(s.values())) {
        *v = to(*v);
    }
    y
}

/// The largest element moved away from zero by `factor` times the table bound, so the score is
/// `factor x bound` up to the f32 rounding of the moved element: at most half an ulp of the record's
/// largest magnitude, 2^-24 (6.0e-8) of the scale, against a smallest table bound of 4.27e-6.
fn moved(c: &Case, factor: f64) -> Vec<f32> {
    with_largest(c.s, |v| {
        v + (factor * c.bound * f64::from(v.abs())) as f32 * v.signum()
    })
}

fn one_ulp_out(c: &Case) -> Vec<f32> {
    let away = |v: &f32| {
        let nonzero = v.to_bits() & 0x7fff_ffff != 0;
        if nonzero {
            f32::from_bits(v.to_bits() + 1)
        } else {
            *v
        }
    };
    c.s.values().iter().map(away).collect()
}

/// 0.9 and 1.1 sit a tenth of the bound either side of it: 4.3e-7 of the scale at the smallest
/// bound, seven times the 6.0e-8 rounding `moved` can add, so neither verdict is rounding's. That
/// tenth is also the rows' resolution: a scorer loose or strict by under a tenth of the bound
/// passes both.
fn just_inside(c: &Case) -> Vec<f32> {
    moved(c, 0.9)
}

fn just_outside(c: &Case) -> Vec<f32> {
    moved(c, 1.1)
}

/// The smallest-magnitude element, never the largest on a record of two or more elements (the
/// first minimum and the last maximum differ even when all magnitudes tie), raised by `factor`
/// times the table bound times the record's scale: a scorer that reads only the largest element
/// passes every other perturbation here, and fails this one. The result is at most the scale, so
/// its f32 rounding is again at most 2^-24 of the scale. A one-element or all-zero record is left
/// unchanged.
fn moved_elsewhere(c: &Case, factor: f64) -> Vec<f32> {
    let x = c.s.values();
    let mut y = x.to_vec();
    let at = (0..x.len()).min_by(|&a, &b| x[a].abs().total_cmp(&x[b].abs()));
    let scale = x.get(largest(x)).map_or(0.0, |v| f64::from(v.abs()));
    if let Some(at) = at.filter(|&at| at != largest(x)) {
        y[at] += (factor * c.bound * scale) as f32;
    }
    y
}

fn elsewhere_inside(c: &Case) -> Vec<f32> {
    moved_elsewhere(c, 0.9)
}

fn elsewhere_outside(c: &Case) -> Vec<f32> {
    moved_elsewhere(c, 1.1)
}

/// The largest element negated. A zero is left alone: -0.0 changes the bytes and not the value, so
/// an all-zero record would be counted examined under a perturbation that did nothing to it.
fn sign_flipped(c: &Case) -> Vec<f32> {
    with_largest(c.s, |v| if v == 0.0 { v } else { -v })
}

/// Every value one row later along the last axis: an off-by-one position or head.
fn shifted_a_row(c: &Case) -> Vec<f32> {
    let mut y = c.s.values().to_vec();
    let width = c.s.shape().last().copied().unwrap_or(1);
    if y.len() > width {
        y.rotate_right(width);
    }
    y
}

/// Every value stored as bf16, round to nearest even.
fn stored_bf16(c: &Case) -> Vec<f32> {
    let round = |v: &f32| {
        let b = v.to_bits();
        f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    };
    c.s.values().iter().map(round).collect()
}

/// A NaN in place of the largest element: a max that skips NaN would read it as agreement.
fn a_nan(c: &Case) -> Vec<f32> {
    with_largest(c.s, |_| f32::NAN)
}

fn an_infinity(c: &Case) -> Vec<f32> {
    with_largest(c.s, |_| f32::INFINITY)
}

const PERTURBATIONS: [Perturbation; 10] = [
    perturbation(
        "every element one ulp away from zero",
        one_ulp_out,
        Expect::Holds,
    ),
    perturbation(
        "the largest element moved by 0.9x the table bound",
        just_inside,
        Expect::Holds,
    ),
    perturbation(
        "the largest element moved by 1.1x the table bound",
        just_outside,
        Expect::Reddens,
    ),
    everywhere(perturbation(
        "the smallest element moved by 0.9x the table bound of the scale",
        elsewhere_inside,
        Expect::Holds,
    )),
    everywhere(perturbation(
        "the smallest element moved by 1.1x the table bound of the scale",
        elsewhere_outside,
        Expect::Reddens,
    )),
    perturbation(
        "the largest element's sign flipped",
        sign_flipped,
        Expect::Reddens,
    ),
    perturbation(
        "shifted one row along the last axis",
        shifted_a_row,
        Expect::Reddens,
    ),
    perturbation(
        "stored as bf16",
        stored_bf16,
        Expect::PassesThrough(BF16_PASSES),
    ),
    perturbation("the largest element NaN", a_nan, Expect::Reddens),
    perturbation("the largest element +inf", an_infinity, Expect::Reddens),
];
const KINDS: usize = PERTURBATIONS.len();

#[derive(Default, Clone, Copy, Debug)]
struct Tally {
    examined: usize,
    red: usize,
}

/// `Some(red)` for a perturbation that changes the record's bytes, `None` when it changes nothing
/// (an all-zero record, a one-row record under the shift): not examined.
fn verdict(c: &Case, p: &Perturbation) -> Option<bool> {
    let y = (p.apply)(c);
    let same = y
        .iter()
        .zip(c.s.values())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    (!same).then(|| !c.s.admits(&y).unwrap())
}

/// An all-zero record is held exactly: the smallest subnormal anywhere in it is outside the bound.
/// Returns whether `s` is such a record, for the census.
fn zero_held_exactly(name: &str, s: &Scored) -> bool {
    let zero = s.values().iter().all(|v| *v == 0.0);
    if zero {
        let mut y = s.values().to_vec();
        y[0] = f32::from_bits(1);
        assert!(
            !s.admits(&y).unwrap(),
            "{name}: an all-zero golden admits a subnormal"
        );
    }
    zero
}

/// A row's records that are all zero, and those of two or more elements that are not.
#[derive(Default, Clone, Copy, Debug)]
struct Census {
    zeros: usize,
    multi: usize,
}

/// One golden's records of one row, each scored clean and under every perturbation, and their
/// census. The scorer's bound is held to the table's before anything is scored.
fn tally_golden(
    g: &ClassedGolden,
    map: &RowMap,
    t: &Tol,
    names: &[&str],
) -> ([Tally; KINDS], Census) {
    let mut tally = [Tally::default(); KINDS];
    let mut census = Census::default();
    let bound = table_bound(t);
    for name in names {
        let s = map.report(g, name, t).unwrap();
        assert_eq!(
            s.bound(),
            bound,
            "{name}: the scorer's bound is not the table's"
        );
        assert_eq!(
            s.score(s.values()).unwrap(),
            0.0,
            "{name}: the golden against itself"
        );
        let zero = zero_held_exactly(name, &s);
        census.zeros += usize::from(zero);
        census.multi += usize::from(!zero && s.values().len() > 1);
        let case = Case { s: &s, bound };
        for (k, p) in PERTURBATIONS.iter().enumerate() {
            if let Some(red) = verdict(&case, p) {
                tally[k].examined += 1;
                tally[k].red += usize::from(red);
            }
        }
    }
    (tally, census)
}

fn judge(op: &str, p: &Perturbation, tally: Tally, census: Census) {
    eprintln!("{op}: {}: {}/{} red", p.what, tally.red, tally.examined);
    assert!(tally.examined > 0, "{op}: {}: no record examined", p.what);
    if p.exhaustive {
        assert_eq!(tally.examined, census.multi, "{op}: {}: examined", p.what);
    }
    let want = match p.expect {
        Expect::Holds => 0,
        Expect::Reddens => tally.examined,
        Expect::PassesThrough(table) => tally.examined - pinned(table, op),
    };
    assert_eq!(tally.red, want, "{op}: {} ({:?})", p.what, p.expect);
}

/// **Both columns, every row, every vendored golden.** Holds: each record against itself, one ulp
/// everywhere, and 0.9x the table bound on its largest element and (of the scale) on its smallest.
/// Reddens: 1.1x the table bound on either, a
/// sign flip, an off-by-one row, a NaN and an infinity on every record they change; bf16 storage on
/// all but the pinned pass-throughs, and somewhere in every row of every golden. The scorer's bound
/// equals the table's on every record. All-zero records are held exactly and counted against their
/// pin. Populations are the goldens' own report records filed by the pin's role map.
#[test]
fn the_kernel_oracle_matrix_reddens_where_it_should_and_holds_where_it_should() {
    let map = row_map();
    let goldens: Vec<(&Vendored, ClassedGolden)> = GOLDENS
        .iter()
        .map(|v| (v, ClassedGolden::vendored(v)))
        .collect();
    for t in QWEN4_MOE {
        let mut total = [Tally::default(); KINDS];
        let mut census = Census::default();
        for (v, g) in &goldens {
            let (mut rows, _) = by_row(g, &map);
            let names = rows.remove(t.operator).unwrap_or_default();
            let (tally, per_golden) = tally_golden(g, &map, t, &names);
            census.zeros += per_golden.zeros;
            census.multi += per_golden.multi;
            for (k, per) in tally.iter().enumerate() {
                let by_population = matches!(PERTURBATIONS[k].expect, Expect::PassesThrough(_));
                assert!(
                    !by_population || per.red > 0,
                    "{}: {}: {} holds on every record",
                    v.name,
                    t.operator,
                    PERTURBATIONS[k].what
                );
                total[k].examined += per.examined;
                total[k].red += per.red;
            }
        }
        let op = t.operator;
        eprintln!("{op}: {census:?}");
        assert_eq!(
            census.zeros,
            pinned(ZERO_RECORDS, op),
            "{op}: all-zero records"
        );
        for (perturbation, tally) in PERTURBATIONS.iter().zip(total) {
            judge(op, perturbation, tally, census);
        }
    }
}
