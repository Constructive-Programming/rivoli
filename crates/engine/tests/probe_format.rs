//! The divergence probe's two PURE surfaces, tested without a device.
//!
//! **Here rather than in `src/probe.rs`, and that placement is the finding.** These tests were
//! written inside the module they test, where nothing ran them: `mod probe` is gated on
//! `corruption-probe`, the prescribed `cargo test --workspace` does not set it,
//! `tests/feature-matrix.sh` only `cargo check`s the feature cells, and CI has no rocm arm. So a
//! red proof recorded in `docs/measurement/gate-red-proofs.md` was, in practice, a one-shot manual
//! run. The same file records `NQ`'s check becoming a `const` assertion for exactly this reason —
//! the trap was documented forty lines from where it was walked into again.
//!
//! `tests/feature-matrix.sh` runs this target, so it executes in every cell that arms the feature.
#![cfg(all(feature = "rocm", feature = "corruption-probe"))]
#![allow(clippy::expect_used)] // a panic in a test is loud and correct; the workspace opts back in

use rivoli_engine::fetch::asyncfetch::FoldProbe;
use rivoli_engine::probe::{Cols, Folds, NQ, RowCoord, format_row};

// A panic in a test is loud and correct, which is the workspace's stated reason for opting back
// in per file; a panic on the decode path would be a crash in a server, which is why it is
// deny-level everywhere else.

// `--divergence-folds` parsing, with the refusals that matter (three tests, one concern
// each — arming, refusing, and the stride).
//
// A silently-misparsed fold set is the worst outcome this flag has: every Phase 1 cell is
// "enable exactly one fold and see whether the pair still diverges", so a typo that quietly
// enabled NOTHING would make the cell green and be read as "this fold is the mask" — the
// precise inversion of the truth. Hence unknown names are refused rather than ignored, and the
// three `sc` forms refuse each other rather than the last one winning.

/// Each entry arms exactly its own position, and the two positions are independent.
#[test]
fn folds_parse_arms_each_position_and_nothing_else() {
    // The default is the LIGHT probe — the configuration that produced the coordinate.
    assert_eq!(Folds::default().label(), "light");

    let f = Folds::parse("bh").expect("bh");
    assert!(
        f.bh == FoldProbe::Full && !f.se && f.sc == FoldProbe::Off,
        "bh must not arm sc"
    );
    assert_eq!(f.label(), "bh");
    assert_eq!(
        Folds::parse("bh-nop").expect("bh-nop").bh,
        FoldProbe::Nop,
        "bh-nop is the launch-only arm at the SUPPRESSING position — the cell that decides \
         whether the fix needs a read at all"
    );

    let f = Folds::parse("sc-decoy").expect("sc-decoy");
    assert_eq!(f.sc, FoldProbe::Decoy);
    assert!(
        f.bh == FoldProbe::Off && !f.se,
        "an sc variant must not arm the others"
    );
    assert_eq!(f.label(), "sc-decoy");

    // The two positions are independent: one may be armed without the other.
    let both = Folds::parse("bh-nop,sc-line").expect("one arm at each position");
    assert_eq!((both.bh, both.sc), (FoldProbe::Nop, FoldProbe::Line));

    // Order-independent, and the label is canonical so two logs of the same config compare
    // equal however the operator typed it.
    assert_eq!(
        Folds::parse("se, bh ,sc-line").expect("spaced").label(),
        Folds::parse("bh,sc-line,se").expect("plain").label()
    );
    let ex = Folds::parse("ex,xa").expect("ex");
    assert!(ex.ex && !ex.se, "ex is its own fold, not se");
    assert_eq!(ex.label(), Folds::parse("xa,ex").expect("ex").label());
    assert!(Folds::parse("ex,ex").is_err(), "ex asked twice");
}

/// The refusals: unknown names, one position asked for twice, and the empty list.
#[test]
fn folds_parse_refuses_what_it_cannot_honour() {
    assert!(
        Folds::parse("bh,nope").is_err(),
        "unknown names are refused"
    );
    // The pre-copy position is a ladder too, and its variants refuse each other.
    assert!(
        Folds::parse("bh,bh-line").is_err() && Folds::parse("bh-nop,bh-decoy").is_err(),
        "the bh variants occupy one position and are alternatives"
    );
    assert!(
        Folds::parse("sc,sc-line").is_err(),
        "two sc variants occupy one pipeline position and must refuse"
    );
    assert!(Folds::parse("sc-nop,sc").is_err(), "in either order");
    assert!(
        Folds::parse("bh,bh").is_err(),
        "a repeat is a spec the operator did not mean"
    );
    assert!(
        Folds::parse("").is_err() && Folds::parse("  ").is_err(),
        "an explicitly EMPTY list must refuse — omit the flag to ask for the light probe"
    );
}

/// THE STRIDE SWEEP, which is the next experiment: `-line:N` reads one f32 every N elements.
///
/// The default is one 128 B line, and it is a DEFAULT rather than a constant because the
/// granularity of the effect is unknown — `bh-line` at 32 touched every 128 B line and still
/// diverged while `bh` at stride 1 is clean, so "every line" is not the sufficient condition and
/// a sweep is what names it. The label carries the stride, because two strides are two
/// experiments and the comparator must refuse to mix them.
#[test]
fn folds_parse_line_stride_is_part_of_the_config() {
    assert_eq!(
        Folds::default().line_stride,
        32,
        "the default sampling stride is one 128 B line (measured in-tree), NOT the 0 a derived \
         Default would give — a 0 stride reads nothing and its clean result would be a false green"
    );
    let sweep = Folds::parse("bh-line:16").expect("bh-line:16");
    assert_eq!((sweep.bh, sweep.line_stride), (FoldProbe::Line, 16));
    assert_eq!(
        sweep.label(),
        "bh-line:16",
        "the stride is part of the config"
    );
    assert_eq!(
        Folds::parse("bh-line").expect("default stride").label(),
        "bh-line:32"
    );
    assert!(
        Folds::parse("bh-line:0").is_err(),
        "stride 0 reads nothing and must refuse, not silently no-op"
    );
    assert!(
        Folds::parse("bh-line:x").is_err(),
        "a non-numeric stride refuses"
    );
    assert!(
        Folds::parse("bh-nop:16").is_err(),
        "a stride on a non-sampling arm is a spec that cannot do what it says"
    );
}

// **A DISABLED OR ABSENT FOLD PRINTS `-`, NEVER `0`.** The red proof
// `docs/measurement/gate-red-proofs.md` §5g recorded as OWED, now paid.
//
// This is the instrument's one unacceptable failure mode and it has already happened once:
// `xn` was folded on MoE layers only, so GLM's three dense layers carried `0` in both runs of
// a pair, and a diff reads two equal zeros as "attention agreed" when nothing was measured.
// A false EXCLUSION is worse than a missing column, because it is indistinguishable from
// evidence. Every combination that can produce an unmeasured column is enumerated by the
// dash-rule tests below, over the shared fixtures here.

// Columns: 0 pos 1 nrow 2 layer | 3 xa 4 xn 5 h 6 ac 7 x | 8..12 host | 13 bh 14 sc 15 se.
const XA: usize = 3;
const XN: usize = 4;
const H: usize = 5;
const AC: usize = 6;
const X: usize = 7;
const BH: usize = 13;
const SC: usize = 14;
const SE: usize = 15;

/// One row at the coordinate the dash-rule tests share — only `layer` varies. The fold
/// words are deliberately all-nonzero, so a `-` in the output can only come from the rule
/// and never from the data happening to be zero.
fn row(layer: usize, cols: Option<Cols>, folds: Folds) -> String {
    let w: Vec<u64> = (1..=NQ as u64).collect();
    format_row(
        RowCoord {
            pos: 7,
            nrow: 1,
            layer,
        },
        &w,
        cols,
        folds,
    )
}

/// A MoE layer's host columns with `miss` cold reads.
fn cols(miss: u64) -> Option<Cols> {
    Some(Cols {
        gl: 0xA,
        pk: 0xB,
        sl: 0xC,
        miss,
        reloc: 0,
        h_taken: true,
        se_taken: true,
    })
}

/// Every fold the flag can enable, enabled.
fn all_folds() -> Folds {
    Folds {
        xa: true,
        ac: true,
        bh: FoldProbe::Full,
        sc: FoldProbe::Full,
        se: true,
        ..Default::default()
    }
}

fn field(row: &str, i: usize) -> String {
    row.split_whitespace().nth(i).expect("field").to_string()
}

/// One helper for "every fetch-path column is unmeasured", because the two sites that assert
/// it differ only in WHY — and rustfmt made them identical text, which the duplication gate
/// then reported.
fn fetch_all_dash(row: &str, why: &str) {
    for c in [BH, SC, SE] {
        assert_eq!(field(row, c), "-", "{why}");
    }
}

/// A DENSE layer: no router, no pool, no moe_hidden. `xn`/`x` are still measured.
#[test]
fn a_dense_layer_measures_the_residual_stream_and_nothing_moe() {
    let r = row(3, None, all_folds());
    assert_eq!(field(&r, H), "-", "a dense layer has no h");
    fetch_all_dash(&r, "a dense layer folds nothing on the fetch path");
    assert_ne!(
        field(&r, XN),
        "-",
        "xn is folded on EVERY layer — that was the bug"
    );
    assert_ne!(field(&r, X), "-", "and so is x");
    assert_ne!(field(&r, XA), "-", "xa too: a residual, not a MoE quantity");
    assert_eq!(field(&r, AC), "-", "a dense layer has no MoE accumulator");
}

/// A MoE layer with NO MISS: nothing was copied, so bh/sc cannot exist; se still can.
#[test]
fn a_missless_layer_has_no_copy_to_bracket() {
    let r = row(4, cols(0), all_folds());
    assert_eq!(field(&r, BH), "-");
    assert_eq!(field(&r, SC), "-");
    assert_ne!(
        field(&r, SE),
        "-",
        "se is folded on every MoE layer, misses or not"
    );
}

/// A fold the layer SKIPPED although the run enabled it (`se` on a multi-launch layer, `h` on a
/// launch a second device took whole) is unmeasured: the slab's zero must not print as a hash.
#[test]
fn a_skipped_fold_is_unmeasured_even_when_enabled() {
    let skipped = cols(0).map(|c| Cols {
        h_taken: false,
        se_taken: false,
        ..c
    });
    let r = row(4, skipped, all_folds());
    assert_eq!(field(&r, SE), "-", "se skipped at this launch");
    assert_eq!(field(&r, H), "-", "h skipped at this launch");
}

/// Folds DISABLED by the flag, with a miss present: still `-`, for a different reason.
#[test]
fn a_disabled_fold_is_unmeasured_even_when_a_miss_gave_it_work() {
    let r = row(4, cols(1), Folds::default());
    fetch_all_dash(&r, "a fold the run did not enable is not measured");
}

/// The NO-TOUCH arms hash a DECOY buffer, so their column must not look like a payload
/// hash; `sc-line` IS a payload hash, but a partial one, and must be marked as one.
#[test]
fn decoy_hashes_never_render_as_payload_hashes_and_partial_folds_say_so() {
    for arm in [FoldProbe::Nop, FoldProbe::Decoy] {
        let f = Folds {
            sc: arm,
            ..Default::default()
        };
        assert_eq!(
            field(&row(4, cols(1), f), SC),
            "-",
            "{arm:?} hashes a decoy — rendering that as a payload hash is a false exclusion"
        );
    }
    // `sc-line` covers ~1/32 of the bytes, so it is marked partial: an agreement there
    // exonerates far less than an agreement under `sc`.
    let line = Folds {
        sc: FoldProbe::Line,
        ..Default::default()
    };
    let lr = field(&row(4, cols(1), line), SC);
    assert!(
        lr.starts_with('~') && lr.len() > 1,
        "a partial fold must be marked as one, got {lr:?}"
    );
}

/// ...and when everything IS measured, every column is a hash. Without this the dash
/// assertions above are satisfied by a formatter that prints `-` unconditionally.
#[test]
fn every_measured_column_prints_its_hash() {
    let r = row(4, cols(1), all_folds());
    for c in [H, AC, BH, SC, SE] {
        assert_ne!(
            field(&r, c),
            "-",
            "an enabled, applicable fold must print its hash"
        );
    }
}
