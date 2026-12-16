//! **`silu_mul_bf16` against first-party W8A8's SwiGLU, bit for bit** — candidate A's SwiGLU of
//! the first-party W8A8 route (`docs/investigations/qwen4-35b-a3b-port.md` §14 E2, X1 commit 4).
//!
//! First-party computes `act_fn(gate) * up` on bf16 tensors (transformers
//! `integrations/finegrained_fp8.py:821`): a bf16 SiLU, then a bf16 product, two roundings. The
//! references here are first-party's own device output wherever it exists, and
//! `rivoli_oracles::tileq::silu_mul_bf16` through first-party's measured SiLU table elsewhere:
//!
//! - every bf16 gate times `u = 1`, against the vendored `act_fn.out` table of both salts (the
//!   device's bf16 SiLU over all 65,536 patterns, `w8a8-anchor-tables-*.bin`);
//! - the golden `h` tap, recomputed from the golden's own `up.out` (gate half, up half) for both
//!   salts, both cases and both weight draws;
//! - random bf16 pattern pairs and constructed edges (product ties, the round-to-infinity edge,
//!   infinities and NaN, subnormal products, signed zeros), against `tileq` through the table.
//!   `tileq`'s two-rounding model is itself scored against the golden `h` tap (T3,
//!   `crates/oracles/tests/w8a8_anchor/scored.rs`).
//!
//! Every step on both sides is one correctly rounded operation or a table read, so there is no
//! tolerance: one differing word is a defect. NaN is compared as a class (owner decision
//! 2026-11-18), every other word bit for bit, `-0.0` against `0.0` included. Each population
//! counts the words it examines (those not NaN on both sides) and refuses zero (VACUOUS), runs
//! as a copy and in place over `g` and over `u`, with each aliased run held BIT-IDENTICAL to the
//! copy, and carries a block of sentinel words past `n` that no launch may write. A non-bf16
//! input is outside the operator (the launcher's precondition) and is printed as a datum.
//!
//! The goldens are read through the anchor's own list (`oracles/tests/common/w8a8_goldens.rs`).
//! This suite checks no pin: the anchor gate holds each file to its `len` and `fnv` there and to
//! the sha256s of `w8a8_anchor/provenance.json`. Plants: `docs/measurement/gate-red-proofs.md`
//! §36-bis.
#![cfg(feature = "rocm")]
// Tests: a failed launch, readback or golden read is the failure being reported, and the goldens
// are pinned fixtures whose absence must be loud rather than threaded out as a `Result`; the
// `#[path]`-included golden reader unwraps on the same argument.
#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;
#[path = "../../oracles/tests/common/golden_read.rs"]
mod golden_read;
#[path = "../../oracles/tests/common/w8a8_goldens.rs"]
mod w8a8_goldens;

use common::{
    Census, Got, UNTOUCHED, Want, assert_censuses, assert_guards, back, dev, f32b, f32v,
    guard_words_written, labels_where, nan_class_diff, rbf16, stream,
};
use golden_read::{GoldenSet, float, read_member};
use rivoli_backend::hip::launch_silu_mul_bf16;
use rivoli_core::legality::Arch;
use rivoli_oracles::golden::bits_differ;
use rivoli_oracles::tileq::{self, Bf16, GateUp};
use rivoli_oracles::v4oracle::weights::NamedRng;
use std::cmp::Ordering;
use w8a8_goldens::{SALTS, golden_bytes};

/// The goldens' two weight draws.
const DRAWS: [&str; 2] = ["uniform", "gauss"];

/// The member's expert width: `up.out` rows are `[gate | up]`, each this wide.
const INTER: usize = 512;

/// Every bf16 bit pattern.
const PATTERNS: usize = 1 << 16;

/// Words past every launch, which no thread may write: one whole 256-thread block
/// (`ELEMENTWISE_BLOCK`), so every idle thread of the grid's last block lands on a sentinel.
const TAIL: usize = 256;

/// The random population's length: three short of a whole number of 256-thread blocks
/// (`ELEMENTWISE_BLOCK`), so the grid's last block has three idle threads.
const RANDOM_N: usize = 1024 * 256 - 3;

/// The f32 value of bf16 pattern `p`.
fn bf(p: u16) -> f32 {
    Bf16(p).to_f32()
}

/// The golden of `kind` (`decode`, `prefill` or `tables`) and `salt`.
fn golden(kind: &str, salt: &str) -> GoldenSet {
    read_member(Arch::Qwen4Moe, golden_bytes(kind, salt)).expect("vendored W8A8 golden")
}

/// One salt's measured `act_fn` table, indexed by bf16 pattern.
fn table(salt: &str) -> Vec<f32> {
    let t = float(&golden("tables", salt), "act_fn.out").1.to_vec();
    assert_eq!(t.len(), PATTERNS, "{salt}: act_fn.out");
    t
}

/// The first salt's table as bf16 patterns, for `tileq::table_act` (the two salts' tables are
/// one device function; `every_bf16_gate_reproduces_the_measured_silu_table` scores both).
fn act_table() -> Vec<Bf16> {
    table(SALTS[0]).iter().map(|&v| Bf16::from_f32(v)).collect()
}

/// `tileq::silu_mul_bf16` through the measured table, element by element.
fn spec(g: &[f32], u: &[f32], table: &[Bf16]) -> Vec<f32> {
    let act = tileq::table_act(table);
    let one = |(&gate, &up): (&f32, &f32)| {
        let pair = GateUp {
            gate: Bf16::from_f32(gate),
            up: Bf16::from_f32(up),
        };
        tileq::silu_mul_bf16(pair, &act).to_f32()
    };
    g.iter().zip(u).map(one).collect()
}

/// One scored population: the operands and the reference.
struct Pop {
    label: String,
    g: Vec<f32>,
    u: Vec<f32>,
    want: Vec<f32>,
}

impl Pop {
    /// `pairs` against [`spec`].
    fn of_spec(label: &str, pairs: &[(f32, f32)], table: &[Bf16]) -> Self {
        let (g, u): (Vec<f32>, Vec<f32>) = pairs.iter().copied().unzip();
        let want = spec(&g, &u, table);
        Self {
            label: label.to_owned(),
            g,
            u,
            want,
        }
    }
}

/// Where a launch writes `h`.
#[derive(Clone, Copy, Debug)]
enum Out {
    Fresh,
    OnGate,
    OnUp,
}

/// `v` followed by [`TAIL`] sentinel words, as bytes.
fn padded(v: &[f32]) -> Vec<u8> {
    let tail = [UNTOUCHED.0; TAIL];
    f32b(&v.iter().copied().chain(tail).collect::<Vec<f32>>())
}

/// The device's `h` for `(g, u)` with the output placed by `out`; the words past `n` are checked
/// untouched and dropped.
fn run_as(out: Out, g: &[f32], u: &[f32]) -> Vec<f32> {
    let n = g.len();
    let (mut gb, mut ub) = (dev(&padded(g)), dev(&padded(u)));
    let mut hb = dev(&padded(&vec![UNTOUCHED.0; n]));
    let h = match out {
        Out::Fresh => hb.ptr_mut(),
        Out::OnGate => gb.ptr_mut(),
        Out::OnUp => ub.ptr_mut(),
    };
    let s = stream();
    // SAFETY: each buffer holds `n + TAIL` f32 and the launch covers `n`; `h` is one of them or
    // the fresh third, which the kernel allows (`activation.rs::silu_mul_bf16`); `back` joins
    // the device before any buffer or the stream drops.
    unsafe { launch_silu_mul_bf16(gb.ptr().cast(), ub.ptr().cast(), n, h.cast(), s.raw()) }
        .expect("launch");
    let written = match out {
        Out::Fresh => &hb,
        Out::OnGate => &gb,
        Out::OnUp => &ub,
    };
    let mut got = f32v(&back(written));
    let touched = guard_words_written(Got(&got[n..]), UNTOUCHED);
    assert_eq!(
        touched, 0,
        "{out:?}: {touched} words past n = {n} were written"
    );
    got.truncate(n);
    got
}

/// `p` on the device: the copy against the reference, and the in-place runs over `g` and over
/// `u`, in that order, against the copy.
fn measure(p: &Pop) -> Census {
    let copy = run_as(Out::Fresh, &p.g, &p.u);
    let [on_g, on_u] = [Out::OnGate, Out::OnUp].map(|o| run_as(o, &p.g, &p.u));
    Census::measure(&p.label, Want(&p.want), Got(&copy), &[&on_g, &on_u])
}

/// Every population measured, then held: none without an examined word, none with a word off its
/// reference, none whose in-place runs differ from its copy.
fn score_all(pops: Vec<Pop>) {
    let ms: Vec<(String, Census)> = pops.iter().map(|p| (p.label.clone(), measure(p))).collect();
    let examined: usize = ms.iter().map(|(_, m)| m.examined()).sum();
    println!("{} populations, {examined} words examined", ms.len());
    assert!(examined > 0, "VACUOUS: no word examined");
    let vacuous = labels_where(&ms, |m| m.examined() == 0);
    assert!(vacuous.is_empty(), "VACUOUS populations: {vacuous:?}");
    assert_censuses(&ms);
}

/// Every bf16 gate times `u = 1` against one salt's table: `rbf16(rbf16(silu(g)) · 1)` is
/// `rbf16(silu(g))`, the table's own entry.
fn table_pop(salt: &str) -> Pop {
    Pop {
        label: format!("{salt} act_fn table, u = 1"),
        g: (0..=u16::MAX).map(bf).collect(),
        u: vec![1.0; PATTERNS],
        want: table(salt),
    }
}

#[test]
fn every_bf16_gate_reproduces_the_measured_silu_table() {
    score_all(SALTS.into_iter().map(table_pop).collect());
}

/// One salt's golden `h` taps, each against the gate and up halves of the same golden's `up.out`.
fn golden_pops(salt: &str) -> Vec<Pop> {
    let mut pops = Vec::new();
    for case in ["decode", "prefill"] {
        let g = golden(case, salt);
        for draw in DRAWS {
            let up = float(&g, &format!("{draw}.up.out")).1;
            let h = float(&g, &format!("{draw}.h")).1;
            assert!(
                !h.is_empty() && h.len().is_multiple_of(INTER) && up.len() == 2 * h.len(),
                "{salt} {case} {draw}: up.out {} against h {}",
                up.len(),
                h.len()
            );
            let rows = up.chunks_exact(2 * INTER);
            pops.push(Pop {
                label: format!("{salt} {case} {draw}: golden h tap"),
                g: rows
                    .clone()
                    .flat_map(|r| r[..INTER].iter().copied())
                    .collect(),
                u: rows.flat_map(|r| r[INTER..].iter().copied()).collect(),
                want: h.to_vec(),
            });
        }
    }
    pops
}

#[test]
fn the_golden_h_tap_is_reproduced_from_its_gate_and_up() {
    score_all(SALTS.into_iter().flat_map(golden_pops).collect());
}

/// Words of `p` where the single-rounding model `rbf16(silu(g) · u)` (f32 SiLU) and where the
/// unrounded product `rbf16(silu(g)) · u` differ from the reference: a population with zero of
/// either cannot tell the kernel from that defect.
fn separations(p: &Pop, table: &[Bf16]) -> [usize; 2] {
    let act = tileq::table_act(table);
    let single = |g: f32, u: f32| rbf16(rivoli_core::num::silu(g) * u);
    let unrounded = |g: f32, u: f32| act(g) * u;
    let models: [&dyn Fn(f32, f32) -> f32; 2] = [&single, &unrounded];
    models.map(|m| {
        let got: Vec<f32> = p.g.iter().zip(&p.u).map(|(&g, &u)| m(g, u)).collect();
        nan_class_diff(Want(&p.want), Got(&got)).differing
    })
}

#[test]
fn random_bf16_pairs_are_bitwise_the_spec() {
    let table = act_table();
    let mut r = NamedRng::new("silu-mul-random");
    let mut pattern = || bf(r.below(PATTERNS) as u16);
    let pairs: Vec<(f32, f32)> = (0..RANDOM_N).map(|_| (pattern(), pattern())).collect();
    let pop = Pop::of_spec("random bf16 pairs", &pairs, &table);
    let seps = separations(&pop, &table);
    println!("words the single-rounding and unrounded-product models miss: {seps:?}");
    assert!(
        seps.iter().all(|&c| c > 0),
        "the draws separate no defect: {seps:?}"
    );
    score_all(vec![pop]);
}

/// Every `(g, u)` with `g` from `gates` and `u` from `ups`, gates outermost.
fn grid(gates: impl IntoIterator<Item = u16>, ups: &[u16]) -> Vec<(f32, f32)> {
    let row = |g: u16| ups.iter().map(move |&u| (bf(g), bf(u)));
    gates.into_iter().flat_map(row).collect()
}

/// Up to `cap` pairs of `scan` per class, in scan order, where `class` sorts the bits of the
/// f32 product `act(g) · u` (or rejects the pair); the pairs kept and the count per class.
fn pick<const K: usize>(
    scan: Vec<(f32, f32)>,
    act: &dyn Fn(f32) -> f32,
    cap: usize,
    class: fn(u32) -> Option<usize>,
) -> (Vec<(f32, f32)>, [usize; K]) {
    let (mut pairs, mut found) = (Vec::new(), [0usize; K]);
    for (g, u) in scan {
        if let Some(c) = class((act(g) * u).to_bits()).filter(|&c| found[c] < cap) {
            found[c] += 1;
            pairs.push((g, u));
        }
    }
    (pairs, found)
}

/// Exact bf16 midpoints of `sb · u` (`sb` the table's SiLU), 64 rounding to an even neighbour
/// and 64 to an odd one, scanning gates in `[1, 4)` and ups in `[1, 2)`.
fn ties(table: &[Bf16]) -> Pop {
    let ups: Vec<u16> = (0x3f80..0x4000).collect();
    let tie = |p: u32| (p & 0xffff == 0x8000).then_some(((p >> 16) & 1) as usize);
    let (pairs, found) = pick::<2>(
        grid(0x3f80..0x4080, &ups),
        &tileq::table_act(table),
        64,
        tie,
    );
    assert_eq!(found, [64, 64], "product ties found (even, odd)");
    Pop::of_spec("product ties", &pairs, table)
}

/// Products at bf16's round-to-infinity edge (f32 `0x7f7f_xxxx`), up to 8 each below, at and
/// above the midpoint, plus three whose f32 product overflows.
fn inf_edge(table: &[Bf16]) -> Pop {
    let ups: Vec<u16> = (0x7f00..0x7f80).collect();
    let edge = |p: u32| {
        (p >> 16 == 0x7f7f).then_some(match (p & 0xffff).cmp(&0x8000) {
            Ordering::Less => 0,
            Ordering::Equal => 1,
            Ordering::Greater => 2,
        })
    };
    let act = tileq::table_act(table);
    let (mut pairs, found) = pick::<3>(grid(0x3f80..0x4000, &ups), &act, 8, edge);
    println!("round-to-infinity edge (below, at, above the midpoint): {found:?}");
    assert!(
        found[0] > 0 && found[2] > 0,
        "edge classes found: {found:?}"
    );
    let overflows = [(0x7f00, 0x4000), (0x7f00, 0xc000), (0x7f7f, 0x7f7f)];
    pairs.extend(overflows.map(|(g, u)| (bf(g), bf(u))));
    let pop = Pop::of_spec("round-to-infinity edge", &pairs, table);
    for inf in [f32::INFINITY, f32::NEG_INFINITY] {
        assert!(pop.want.contains(&inf), "no {inf} in the edge row");
    }
    pop
}

/// Every pair of +inf, -inf, NaN, +0, -0 and 1.
fn non_finite(table: &[Bf16]) -> Pop {
    const V: [u16; 6] = [0x7f80, 0xff80, 0x7fc0, 0x0000, 0x8000, 0x3f80];
    let pop = Pop::of_spec("infinities, NaN and zeros", &grid(V, &V), table);
    assert!(
        pop.want.iter().any(|w| w.is_nan()),
        "no NaN in the non-finite row"
    );
    assert!(
        pop.want.iter().any(|w| w.is_infinite()),
        "no infinity in the non-finite row"
    );
    pop
}

/// Every subnormal gate, both signs, times five ups: products deep in f32's subnormal range,
/// where with `u = 0x3401` (`2^-23 · (1 + 2^-7)`) the f32 multiply itself rounds. That rounding
/// never moves the bf16 result (a product of 16 significant bits cannot lie within 2^-150 of a
/// bf16 midpoint without lying on it), so the words where it would are printed as a datum, not
/// asserted. Every product here is below 2^-125, where bf16's spacing is 2^-133.
fn subnormal(table: &[Bf16]) -> Pop {
    let pairs = grid(
        (0x0001..0x0080).chain(0x8001..0x8080),
        &[0x3f80, 0x3fc0, 0x3a80, 0x3fab, 0x3401],
    );
    let act = tileq::table_act(table);
    let spacing = 2f64.powi(-133);
    let exact = |(g, u): (f32, f32)| f64::from(act(g)) * f64::from(u);
    let in_f32 = |(g, u): (f32, f32)| act(g) * u;
    let inexact = pairs.iter().filter(|&&p| f64::from(in_f32(p)) != exact(p));
    let once = |p| (exact(p) / spacing).round_ties_even() * spacing;
    let moved = pairs
        .iter()
        .filter(|&&p| f64::from(rbf16(in_f32(p))) != once(p));
    let (inexact, moved) = (inexact.count(), moved.count());
    println!("subnormal row: {inexact} f32 products round, {moved} bf16 results move (datum)");
    assert!(inexact > 0, "no subnormal product rounds in f32");
    Pop::of_spec("subnormal products", &pairs, table)
}

/// Gates `+0`, `-0`, `-128` and `-200` (whose SiLU underflows to `-0`) times `±1`, `±3`.
fn signed_zero(table: &[Bf16]) -> Pop {
    let pairs = grid(
        [0x0000, 0x8000, 0xc300, 0xc348],
        &[0x3f80, 0xbf80, 0x4040, 0xc040],
    );
    let pop = Pop::of_spec("signed zeros", &pairs, table);
    for zero in [0.0f32, -0.0] {
        let has = pop.want.iter().any(|w| w.to_bits() == zero.to_bits());
        assert!(has, "the signed-zero row has no {zero:?}");
    }
    pop
}

#[test]
fn constructed_pairs_reach_every_edge() {
    let t = act_table();
    score_all(vec![
        ties(&t),
        inf_edge(&t),
        non_finite(&t),
        subnormal(&t),
        signed_zero(&t),
    ]);
}

#[test]
fn a_non_bf16_input_is_printed_as_a_datum() {
    let mut r = NamedRng::new("silu-mul-non-bf16");
    let (g, u): (Vec<f32>, Vec<f32>) = (0..4096).map(|_| (r.unit() * 4.0, r.unit() * 4.0)).unzip();
    let off_grid = g.iter().chain(&u).filter(|v| rbf16(**v) != **v).count();
    let raw = run_as(Out::Fresh, &g, &u);
    let round = |v: &[f32]| v.iter().map(|&x| rbf16(x)).collect::<Vec<f32>>();
    let rounded = run_as(Out::Fresh, &round(&g), &round(&u));
    println!(
        "non-bf16 datum: {} of {} outputs differ between (g, u) and their rbf16 ({off_grid} \
         operands off the bf16 grid)",
        bits_differ(&raw, &rounded),
        raw.len()
    );
    let unrounded = raw.iter().filter(|h| h.to_bits() & 0xffff != 0).count();
    assert_eq!(unrounded, 0, "outputs not bf16-valued on non-bf16 input");
}

#[test]
fn malformed_launches_are_refused() {
    const REFUSALS: [(u32, &str, usize); 2] = [(1001, "n = 0", 0), (1001, "n = 2^31", 1 << 31)];
    let mut b = dev(&padded(&[0.0]));
    let s = stream();
    let p = b.ptr_mut().cast::<f32>();
    // SAFETY: every case is refused before a launch, so nothing reads or writes `b`.
    let go = |n| unsafe { launch_silu_mul_bf16(p.cast_const(), p.cast_const(), n, p, s.raw()) };
    assert_guards(REFUSALS.map(|(code, what, n)| (code, what, go(n))));
}
