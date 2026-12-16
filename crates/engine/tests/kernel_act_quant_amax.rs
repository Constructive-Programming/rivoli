//! **`act_quant_f8_amax_prefix` against its spec, bit for bit** — candidate A's quantiser of the
//! first-party W8A8 route (`docs/investigations/qwen4-35b-a3b-port.md` §14 E2, E4 item 6).
//!
//! The spec is `rivoli_oracles::tileq::AS_WRITTEN`, the transliteration of hub
//! `utils.py:440-441` whose codes and scales the device W8A8 golden selects bitwise (T0,
//! `crates/oracles/tests/w8a8_anchor/rules.rs`), dequantised by its tile's UNGUARDED scale
//! (`Qdq::dequantised`), which is the value the kernel writes. Every step on both sides is one
//! correctly rounded fp32 operation on the same operands — the scale division, the element
//! division, the RNE cast, one multiply of an exact decoded code — so there is no tolerance:
//! one differing word is a defect. NaN is compared as a class (owner decision 2026-11-18): the
//! kernel decodes both e4m3 NaN codes to the canonical NaN, and a finite code times an infinite
//! scale is the host's default NaN (sign set on x86) against the device's (sign clear), so the
//! code-level NaN-sign rule `tileq` models is not observable in this kernel's f32 output. The
//! NaN words are counted and held to the rows built to make them, and every other word is
//! compared bit for bit, `-0.0` against `0.0` included.
//!
//! Populations, each for a defect (`docs/measurement/gate-red-proofs.md` §36): tiled draws over
//! 29 binades at the shapes the member and its sibling run (P1, P2, P6); one row of constructed
//! tiles reaching every branch of the rule (P3, P4, P5, P1b, A, C); a signalling-NaN element in
//! a row of its own; a single-spike row; a non-bf16 row scored against the spec on the raw input
//! (DE6 is open, so the kernel quantises what it is given); a strided in-place launch; a launch
//! whose grid has exactly two idle threads (the tail mask); and the guard codes (B). Every
//! scored population counts the words it examined and refuses zero (VACUOUS), and every
//! population but the strided one (a single in-place launch) is run twice — in place
//! (`src == dst`, production's form) and as a copy — with the aliased run held BIT-IDENTICAL to
//! the copy.
#![cfg(feature = "rocm")]
#![allow(clippy::expect_used)] // tests: a failed launch or readback is the failure being reported

use rivoli_backend::hip::{device_sync, launch_act_quant_f8_amax_prefix};
use rivoli_oracles::tileq::{self, AS_WRITTEN, Quantiser};
use rivoli_oracles::v4oracle::numerics::act_quant_inplace;
use rivoli_oracles::v4oracle::weights::NamedRng;
use std::ffi::c_void;

mod common;
use common::{
    Got, NanClassDiff, Sentinel, Want, assert_guard, assert_guards, back, dev, f32b, f32v,
    guard_words_written, nan_class_diff, rbf16, stream, zeros,
};

/// The quantiser tile, `AS_WRITTEN`'s 128: the production `FP8_BLOCK` of every expert input.
const BLOCK: usize = AS_WRITTEN.tile.0;

/// Rows past every launch, which no thread may write.
const SENTINEL_ROWS: usize = 2;

/// A quiet NaN whose payload no kernel produces: "untouched" reads differently from "written".
const SENTINEL: Sentinel = Sentinel(f32::from_bits(0x7fc0_5a5a));

/// `(rows, n)`: the plan's row counts {1, 3, 37} at the widths {512, 2048, 2560} (E4 item 6),
/// plus single-tile rows, the shape on which one scale per ROW and one per TILE agree (P6).
const SHAPES: &[(usize, usize)] = &[
    (1, 512),
    (3, 512),
    (37, 512),
    (1, 2048),
    (3, 2048),
    (37, 2048),
    (1, 2560),
    (3, 2560),
    (37, 2560),
    (3, 128),
];

/// One launch's geometry: `rows` rows of `stride` f32, the first `n` of each quantised in
/// `block`-wide groups.
#[derive(Clone, Copy)]
struct Shape {
    rows: usize,
    n: usize,
    stride: usize,
    block: usize,
}

impl Shape {
    /// `rows` contiguous rows of `n`, at [`BLOCK`].
    fn rows(rows: usize, n: usize) -> Self {
        Self {
            rows,
            n,
            stride: n,
            block: BLOCK,
        }
    }
}

/// The launcher under test, with `shape` spelled out.
///
/// # Safety
/// `src` and `dst` hold `rows · stride` live f32 (the same buffer, or disjoint ones) until the
/// stream joins; `stream` is live.
unsafe fn launch(
    src: *const f32,
    dst: *mut f32,
    s: Shape,
    stream: *mut c_void,
) -> anyhow::Result<()> {
    unsafe { launch_act_quant_f8_amax_prefix(src, dst, s.rows, s.stride, s.n, s.block, stream) }
}

/// The spec: `tileq`'s as-written quantiser over whole tiles, each code times its tile's
/// unguarded scale.
fn spec(x: &[f32]) -> Vec<f32> {
    tileq::qdq_rows(x, AS_WRITTEN).dequantised(BLOCK)
}

/// `words` f32 of the sentinel pattern.
fn sentinels(words: usize) -> Vec<f32> {
    vec![SENTINEL.0; words]
}

/// Every word of `tail` still holds the sentinel.
fn assert_sentinels(tail: &[f32], label: &str) {
    let written = guard_words_written(Got(tail), SENTINEL);
    assert_eq!(
        written, 0,
        "{label}: {written} words a launch must not touch were written"
    );
}

/// The device's output for `x`, `rows` contiguous rows: `(copy, in place)`, each buffer
/// carrying [`SENTINEL_ROWS`] rows past the launch, which must survive.
fn device_qdq(x: &[f32], rows: usize) -> (Vec<f32>, Vec<f32>) {
    let n = x.len() / rows;
    let padded: Vec<f32> = x
        .iter()
        .copied()
        .chain(sentinels(SENTINEL_ROWS * n))
        .collect();
    let (mut inplace, src) = (dev(&f32b(&padded)), dev(&f32b(&padded)));
    let mut copy = dev(&f32b(&sentinels(padded.len())));
    let s = stream();
    let shape = Shape::rows(rows, n);
    // SAFETY: each buffer holds `rows + SENTINEL_ROWS` rows of `n` f32 and the launch covers
    // `rows` of them; `inplace` is both operands of the first launch, `src` and `copy` are
    // disjoint; `back` joins the device before any buffer drops.
    unsafe {
        launch(
            inplace.ptr().cast(),
            inplace.ptr_mut().cast(),
            shape,
            s.raw(),
        )
        .expect("in place");
        launch(src.ptr().cast(), copy.ptr_mut().cast(), shape, s.raw()).expect("copy");
    }
    let (mut got, mut aliased) = (f32v(&back(&copy)), f32v(&back(&inplace)));
    assert_sentinels(&got[x.len()..], "the rows past the copy");
    assert_sentinels(&aliased[x.len()..], "the rows past the in-place launch");
    got.truncate(x.len());
    aliased.truncate(x.len());
    (got, aliased)
}

/// One population's result: the copy's census against the spec, and the words where the
/// in-place run differs from the copy in any bit.
///
/// The aliasing argument is the kernel's (`crates/kernels/src/mla.rs::act_quant_prefix`): each
/// thread reads its whole group, then each element again, before writing that element, and no
/// other thread touches the group — so aliasing can change nothing, and the in-place run is held
/// to the copy BIT-IDENTICAL, NaN payloads included, not to a tolerance.
#[derive(Clone, Copy)]
struct Measured {
    diff: NanClassDiff,
    aliasing: usize,
}

/// `x` against the spec, its census printed and returned with the device's words. A plant's
/// record needs every population's count, the holding ones included, so this does not assert;
/// [`score`] and the multi-population tests do, after printing.
fn measure(label: &str, x: &[f32], rows: usize) -> (Measured, Vec<f32>) {
    let want = spec(x);
    assert!(
        want.iter().zip(x).any(|(w, v)| w.to_bits() != v.to_bits()),
        "{label}: the spec leaves the input unchanged — a kernel that wrote nothing would pass"
    );
    let (got, aliased) = device_qdq(x, rows);
    let d = nan_class_diff(Want(&want), Got(&got));
    let aliasing = got
        .iter()
        .zip(&aliased)
        .filter(|(c, a)| c.to_bits() != a.to_bits())
        .count();
    println!(
        "{label}: {} words, {} differ, {} NaN in both, first differing (index, want, got) {:?}; \
         in place against copy: {aliasing} words differ",
        d.words, d.differing, d.nan, d.first
    );
    (Measured { diff: d, aliasing }, got)
}

/// Every population in `ms` without a word off the spec, and with its in-place run
/// bit-identical to its copy.
fn assert_none_differ(ms: &[(String, Measured)]) {
    let labels_where = |count: fn(&Measured) -> usize| -> Vec<&str> {
        ms.iter()
            .filter(|(_, m)| count(m) > 0)
            .map(|(label, _)| label.as_str())
            .collect()
    };
    let (off_spec, aliased) = (
        labels_where(|m| m.diff.differing),
        labels_where(|m| m.aliasing),
    );
    assert!(
        off_spec.is_empty(),
        "populations with words off the spec: {off_spec:?}"
    );
    assert!(
        aliased.is_empty(),
        "populations whose in-place run differs from the copy: {aliased:?}"
    );
}

/// [`measure`] of one population, asserted.
fn score(label: &str, x: &[f32], rows: usize) -> NanClassDiff {
    let (m, _) = measure(label, x, rows);
    assert_none_differ(&[(label.to_owned(), m)]);
    m.diff
}

/// Refuse a population that compared no finite word: NaN against NaN is not evidence.
fn examined(label: &str, finite_words: usize) {
    assert!(finite_words > 0, "VACUOUS: {label} examined no finite word");
    println!("{label}: {finite_words} finite words examined bitwise");
}

/// `len` draws in `[-1, 1)`, each [`BLOCK`]-wide tile scaled by its own 2^e for e in [-20, 8],
/// so tile amaxes, and the scales the two rules derive from them, spread over 29 binades.
/// `round` is `rbf16` for the bf16 tensors the member quantises, identity for the non-bf16 row.
fn tiled_draws(salt: &str, len: usize, round: fn(f32) -> f32) -> Vec<f32> {
    let mut r = NamedRng::new(salt);
    let mut x = Vec::with_capacity(len);
    for _ in 0..len / BLOCK {
        let magnitude = 2f32.powi(r.below(29) as i32 - 20);
        x.extend((0..BLOCK).map(|_| round(r.unit() * magnitude)));
    }
    x
}

/// Tiles on which the scale rules `amax / 448` and `amax · fl(1/448)` differ, and tiles on
/// which the power-of-two rule (`act_quant_f8_prefix`'s oracle) and this spec differ: a
/// population with zero of either cannot tell the kernel from that rule.
fn rule_separations(x: &[f32]) -> [usize; 2] {
    let scale = x
        .chunks_exact(BLOCK)
        .filter(|t| tileq::amax_scale(t).to_bits() != tileq::amax_scale_recip(t).to_bits())
        .count();
    let mut pow2 = x.to_vec();
    act_quant_inplace(&mut pow2, BLOCK, true);
    let want = spec(x);
    let old = pow2
        .chunks_exact(BLOCK)
        .zip(want.chunks_exact(BLOCK))
        .filter(|(a, b)| a.iter().zip(*b).any(|(p, q)| p.to_bits() != q.to_bits()))
        .count();
    [scale, old]
}

#[test]
fn tiled_draws_are_bitwise_the_spec() {
    let (mut ds, mut seps) = (Vec::new(), [0usize; 2]);
    for salt in ["amax-1", "amax-2"] {
        for &(rows, n) in SHAPES {
            let x = tiled_draws(&format!("{salt}/{rows}x{n}"), rows * n, rbf16);
            let label = format!("{salt} {rows}x{n}");
            ds.push((label.clone(), measure(&label, &x, rows).0));
            seps.iter_mut()
                .zip(rule_separations(&x))
                .for_each(|(s, c)| *s += c);
        }
    }
    examined(
        "tiled draws",
        ds.iter().map(|(_, m)| m.diff.words - m.diff.nan).sum(),
    );
    println!(
        "tiles where amax/448 and amax*fl(1/448) differ: {}; tiles the power-of-two rule \
         quantises differently: {}",
        seps[0], seps[1]
    );
    assert!(
        seps.iter().all(|&c| c > 0),
        "the draws cannot tell the spec from a neighbouring rule: {seps:?}"
    );
    assert_none_differ(&ds);
}

/// One named constructed tile.
struct Tile {
    name: &'static str,
    x: Vec<f32>,
}

/// `BLOCK - head.len()` draws of `r` at `magnitude`, bf16-rounded, after `head`.
fn tile_of(name: &'static str, head: &[f32], magnitude: f32, r: &mut NamedRng) -> Tile {
    let fill = (head.len()..BLOCK).map(|_| rbf16(r.unit() * magnitude));
    Tile {
        name,
        x: head.iter().copied().chain(fill).collect(),
    }
}

/// e4m3's rounding ties at scale `2^-8` (amax 1.75, and 1.75 / 448 = 2^-8 exactly): every
/// subnormal midpoint `(k + 0.5)·2^-9` and every normal one `(1 + (m + 0.5)/8)·2^e`, both signs,
/// and `-0.0`, all times the scale.
fn ties() -> Vec<f32> {
    const S: f32 = 1.0 / 256.0;
    let subnormal = (0..8).map(|k| (k as f32 + 0.5) / 512.0);
    let normal =
        (0..8).flat_map(|m| (-4..2).map(move |e| (1.0 + (m as f32 + 0.5) / 8.0) * 2f32.powi(e)));
    let mags: Vec<f32> = subnormal.chain(normal).map(|v| v * S).collect();
    let signed = mags.iter().flat_map(|&v| [v, -v]);
    std::iter::once(1.75).chain(signed).chain([-0.0]).collect()
}

/// One tile per branch of the rule, in a row.
fn constructed_tiles() -> Vec<Tile> {
    let mut r = NamedRng::new("amax-constructed");
    let zero = (0..BLOCK)
        .map(|i| if i % 2 == 0 { 0.0 } else { -0.0 })
        .collect();
    vec![
        Tile {
            name: "zero",
            x: zero,
        },
        tile_of("amax below 1e-4", &[], 3e-5, &mut r),
        tile_of(
            "scale below 1e-12",
            &[2f32.powi(-40)],
            2f32.powi(-40),
            &mut r,
        ),
        tile_of("e4m3 ties at scale 2^-8", &ties(), 2f32.powi(-4), &mut r),
        // amax 3136 = 448·7, so the divisor is 7 exactly, and 12.6875 / 7 = 1.8125 is an e4m3
        // tie that `x · fl(1/7)` lands above (`tileq.rs`'s worked case): 0x3e against 0x3f.
        tile_of(
            "division against reciprocal",
            &[3136.0, 12.6875],
            100.0,
            &mut r,
        ),
        tile_of(
            "one NaN element",
            &[0.5, -0.25, 0.125, f32::NAN],
            1.0,
            &mut r,
        ),
        tile_of("an infinite element", &[f32::INFINITY], 1.0, &mut r),
        // Scales under 1e-15 with codes still non-zero (`x / 1e-12` reaches e4m3's subnormals):
        // the amax sits below 1e-13, so a seeded or floored scale changes every written word.
        tile_of(
            "amax 2^-44, scale below 1e-15",
            &[2f32.powi(-44)],
            2f32.powi(-44),
            &mut r,
        ),
        tile_of(
            "amax 2^-47, scale below 1e-15",
            &[2f32.powi(-47)],
            2f32.powi(-47),
            &mut r,
        ),
    ]
}

/// What each constructed tile must be, checked on the SPEC before the device is believed: a
/// tile that misses its branch would hold under the plant it exists for.
fn assert_tiles_reach_their_branches(x: &[f32]) {
    let q = tileq::qdq_rows(x, AS_WRITTEN);
    let s = &q.scales;
    assert_eq!(s[0].to_bits(), 0, "zero tile: scale +0");
    assert!(
        s[1] > 0.0 && s[1] * 448.0 < 1e-4,
        "amax below 1e-4: scale {:e}",
        s[1]
    );
    assert!(
        s[2] > 0.0 && s[2] < 1e-12,
        "scale below 1e-12: scale {:e}",
        s[2]
    );
    assert_eq!(s[3].to_bits(), 2f32.powi(-8).to_bits(), "ties: scale 2^-8");
    for k in [7, 8] {
        let coded = q.codes[k * BLOCK..(k + 1) * BLOCK]
            .iter()
            .filter(|&&c| c & 0x7f != 0)
            .count();
        assert!(s[k] > 0.0 && s[k] < 1e-15, "tile {k}: scale {:e}", s[k]);
        assert!(
            s[k] * 448.0 < 1e-13 && coded > 0,
            "tile {k}: amax {:e}, {coded} non-zero codes",
            s[k] * 448.0
        );
    }
    let recip = Quantiser::with_rules(tileq::amax_scale, tileq::div_recip);
    let tile4 = 4 * BLOCK..5 * BLOCK;
    let split = tileq::qdq_rows(&x[tile4.clone()], recip).codes;
    let differ = split
        .iter()
        .zip(&q.codes[tile4])
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        differ > 0,
        "the division tile does not separate x/d from x*fl(1/d)"
    );
}

#[test]
fn constructed_tiles_reach_every_branch_of_the_rule() {
    let tiles = constructed_tiles();
    let x: Vec<f32> = tiles.iter().flat_map(|t| t.x.iter().copied()).collect();
    assert_tiles_reach_their_branches(&x);
    let (m, got) = measure("constructed row", &x, 1);
    let want = spec(&x);
    for (t, (w, g)) in tiles
        .iter()
        .zip(want.chunks_exact(BLOCK).zip(got.chunks_exact(BLOCK)))
    {
        let td = nan_class_diff(Want(w), Got(g));
        println!(
            "  tile {:?}: {} differ, {} NaN in both",
            t.name, td.differing, td.nan
        );
    }
    assert_none_differ(&[("constructed row".to_owned(), m)]);
    let d = m.diff;
    // One NaN from the NaN element; every word of the infinite tile is NaN (inf / inf, and
    // finite codes times an infinite scale).
    assert_eq!(d.nan, 1 + BLOCK, "NaN words in the constructed row");
    examined("constructed row", d.words - d.nan);
}

/// A signalling NaN element (`0x7f80_0001`), in a row of its own because the two sides may
/// legitimately disagree on it. The spec's amax folds with Rust's `f32::max`, which treats every
/// NaN alike and returns the other operand, so `tileq` writes ONE NaN word (the element's). The
/// kernel's folds with `llvm.maxnum`, whose LangRef lets a signalling operand yield a quiet NaN
/// — that amax would make all `BLOCK` words NaN. The row holds the kernel to the spec and prints
/// both NaN counts, so a red here is that divergence, read off the counts, not hidden in the
/// NaN class.
#[test]
fn a_signalling_nan_element_is_scored_on_its_own() {
    let mut r = NamedRng::new("amax-snan");
    let t = tile_of(
        "a signalling NaN",
        &[0.5, f32::from_bits(0x7f80_0001)],
        1.0,
        &mut r,
    );
    let nans = |v: &[f32]| v.iter().filter(|w| w.is_nan()).count();
    let want = spec(&t.x);
    assert_eq!(
        nans(&want[..]),
        1,
        "the spec's amax ignores the sNaN: one NaN word"
    );
    let (m, got) = measure(t.name, &t.x, 1);
    println!(
        "{}: spec {} NaN words, device {} NaN words",
        t.name,
        nans(&want[..]),
        nans(&got[..])
    );
    assert_none_differ(&[(t.name.to_owned(), m)]);
    examined(t.name, m.diff.words - m.diff.nan);
}

/// One row of 2048 small draws with a single spike 2^16 times their scale in its seventh tile:
/// the spike's tile alone takes the large scale, and every other tile keeps its own.
#[test]
fn a_single_spike_row_scales_only_its_own_tile() {
    let mut r = NamedRng::new("amax-spike");
    let mut x: Vec<f32> = (0..2048).map(|_| rbf16(r.unit() * 2f32.powi(-6))).collect();
    x[6 * BLOCK + 17] = 1024.0;
    let d = score("single-spike row", &x, 1);
    examined("single-spike row", d.words - d.nan);
}

#[test]
fn a_non_bf16_input_is_quantised_as_given() {
    let x = tiled_draws("amax-raw", 3 * 2048, |v| v);
    let rounded: Vec<f32> = x.iter().map(|&v| rbf16(v)).collect();
    let off_grid = x
        .iter()
        .zip(&rounded)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(
        off_grid > 0,
        "the raw draws are all bf16-valued: the row tests nothing"
    );
    let d = score("non-bf16 row", &x, 3);
    examined("non-bf16 row", d.words - d.nan);
    let (raw, bf) = (spec(&x), spec(&rounded));
    let de6 = raw
        .iter()
        .zip(&bf)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "DE6: {de6} of {} outputs differ between quantising x and rbf16(x) ({off_grid} inputs off \
         the bf16 grid)",
        raw.len()
    );
}

#[test]
fn a_strided_in_place_launch_leaves_the_row_tails_alone() {
    let (rows, n, stride) = (3, 2 * BLOCK, 3 * BLOCK);
    let rows_x = tiled_draws("amax-strided", rows * n, rbf16);
    let buf: Vec<f32> = rows_x
        .chunks_exact(n)
        .flat_map(|row| row.iter().copied().chain(sentinels(stride - n)))
        .collect();
    let mut b = dev(&f32b(&buf));
    let s = stream();
    let shape = Shape {
        rows,
        n,
        stride,
        block: BLOCK,
    };
    // SAFETY: `b` holds `rows · stride` f32, both operands; `back` joins before `b` drops.
    unsafe { launch(b.ptr().cast(), b.ptr_mut().cast(), shape, s.raw()) }.expect("strided");
    let out = f32v(&back(&b));
    let (heads, tails): (Vec<&[f32]>, Vec<&[f32]>) =
        out.chunks_exact(stride).map(|r| r.split_at(n)).unzip();
    assert_sentinels(&tails.concat(), "the row tails past n");
    let d = nan_class_diff(Want(&spec(&rows_x)), Got(&heads.concat()));
    assert_eq!(
        d.differing, 0,
        "strided rows: first differing word {:?}",
        d.first
    );
    examined("strided rows", d.words - d.nan);
}

/// 254 one-group rows are 254 threads of one 256-thread block (`ELEMENTWISE_BLOCK`,
/// `rivoli_abi::geom`), so the grid's two idle threads would quantise exactly the two sentinel
/// rows if the tail mask were gone — inside the allocation, which is why the tail-mask plant
/// runs this test alone: every other shape here would send its idle threads past the buffer.
#[test]
fn the_grids_idle_threads_write_nothing() {
    let x = tiled_draws("amax-tail", 254 * BLOCK, rbf16);
    let d = score("254 one-group rows", &x, 254);
    examined("254 one-group rows", d.words - d.nan);
}

/// Two rows of one group, contiguous: the shape each refusal below departs from.
const BASE: Shape = Shape {
    rows: 2,
    n: BLOCK,
    stride: BLOCK,
    block: BLOCK,
};

/// Two groups per row over a one-group stride: `row_stride` at `n / 2`.
const WIDE: Shape = Shape {
    n: 2 * BLOCK,
    ..BASE
};

/// [`WIDE`] at a stride strictly inside `(n / 2, n)`: 192 against 256.
const INSIDE: Shape = Shape {
    stride: 3 * BLOCK / 2,
    ..WIDE
};

/// A contiguous copy's stride under a one-group `n`: strided, so a copy is refused.
const STRIDED: Shape = Shape {
    stride: 2 * BLOCK,
    ..BASE
};

/// Half a group past whole groups, over a stride wide enough for it.
const RAGGED: Shape = Shape {
    n: BLOCK + 64,
    stride: 2 * BLOCK,
    ..BASE
};

/// [`RAGGED`] contiguous, so only the group check can refuse it in place.
const RAGGED_DENSE: Shape = Shape {
    stride: BLOCK + 64,
    ..RAGGED
};

/// The guard's refusals: `(code, case, copy, shape)`, a copy launching into a second buffer and
/// the rest in place. In this order, and the last two pin the twin's check order: extents, then
/// the copy, then whole groups.
const REFUSALS: [(u32, &str, bool, Shape); 9] = [
    (1001, "zero rows", false, Shape { rows: 0, ..BASE }),
    (1001, "zero n", false, Shape { n: 0, ..BASE }),
    (1001, "zero block", false, Shape { block: 0, ..BASE }),
    (1001, "row_stride below n", false, WIDE),
    (1001, "row_stride inside (n/2, n)", false, INSIDE),
    (1002, "a strided copy", true, STRIDED),
    (1004, "n not whole groups", false, RAGGED_DENSE),
    (
        1001,
        "extents before the copy and group checks",
        true,
        Shape { rows: 0, ..RAGGED },
    ),
    (1002, "the copy check before the group check", true, RAGGED),
];

#[test]
fn malformed_launches_are_refused_with_the_twins_codes() {
    let words = 2 * 2 * BLOCK;
    let (mut a, mut b) = (zeros(4 * words), zeros(4 * words));
    let s = stream();
    let (src, dst, other) = (a.ptr().cast(), a.ptr_mut().cast(), b.ptr_mut().cast());
    // SAFETY: the accepted case covers `words` f32 of `a` in place; every refused case returns
    // before the kernel is launched.
    let go =
        |copy: bool, sh: Shape| unsafe { launch(src, if copy { other } else { dst }, sh, s.raw()) };
    let accepted = go(false, Shape::rows(2, 2 * BLOCK));
    assert_guard(accepted, None, "two whole rows in place");
    device_sync().expect("device sync"); // the accepted case launched: join before `a` drops
    assert_guards(REFUSALS.map(|(code, case, copy, sh)| (code, case, go(copy, sh))));
}
