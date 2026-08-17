//! `main`'s own gates: the invocation contract as clap actually enforces it, the
//! flag-pairing rules clap cannot express, and the two lists (`PRESENCE`, the arch/legality
//! agreement) whose strings would otherwise be unchecked.
//!
//! A file rather than an inline `mod tests`, on `core/legality/tests.rs`'s precedent and
//! for the same reason: M12's pairing tests pushed `main.rs` past the 800-line soft cap,
//! and the tests are the half that reads standalone.

#![allow(clippy::expect_used)] // tests: panic-on-failure is the idiom (core/legality/tests.rs)

use super::*;
use clap::{CommandFactory, FromArgMatches};

/// The invocation contract, PARSED rather than trusted to an attribute.
///
/// This exists because the first spelling was `requires = "port"` / `requires =
/// "bench"`, and it is INERT in clap 4.6.6: `rivoli DIR --bench 4 --think` parsed clean
/// and went on to load a model. Nothing but a parse test tells two attribute spellings
/// apart, and an exclusivity nobody can see fail is decoration. The accepted rows are
/// here so this cannot pass by refusing everything.
#[test]
fn exactly_one_of_bench_and_port_and_the_bench_only_flags_say_so() {
    let refused: [&[&str]; 5] = [
        &["rivoli", "DIR"],                                       // neither
        &["rivoli", "DIR", "--bench", "4", "--port", "8080"],     // both
        &["rivoli", "DIR", "--bench", "4", "--think"],            // --think is server-only
        &["rivoli", "DIR", "--port", "8080", "--prompt", "x"],    // requests bring prompts
        &["rivoli", "DIR", "--port", "8080", "--dump-ids", "/x"], // one run, many replies
    ];
    for argv in refused {
        assert!(
            Args::command().try_get_matches_from(argv).is_err(),
            "clap accepted {argv:?}, which is not a legal invocation"
        );
    }
    let accepted: [&[&str]; 3] = [
        &["rivoli", "DIR", "--bench", "4"],
        &["rivoli", "DIR", "--port", "8080"],
        &["rivoli", "DIR", "--port", "8080", "--think"],
    ];
    for argv in accepted {
        assert!(
            Args::command().try_get_matches_from(argv).is_ok(),
            "clap refused {argv:?}, which is a legal invocation"
        );
    }
}

/// Parse a command line the way `main` does, then run the hand-written pairing checks.
///
/// The `Explicit` set is what makes those checks answerable at all — "was this typed" is
/// not "does it hold a non-default value" — so a test that built one by hand would be
/// checking its own idea of the invocation rather than clap's. Split on spaces so a row
/// below is one readable line: as `&[&str]` arrays rustfmt explodes each to eight lines
/// and the two loops become the same shape twice, which is a duplication finding waiting
/// to happen in a file already over the soft line cap.
fn pairs_of(line: &str) -> Result<()> {
    let m = Args::command().try_get_matches_from(line.split(' '))?;
    check_flag_pairs(&Args::from_arg_matches(&m)?, &explicit_of(&m))
}

/// The two `--mtp` pairings, which clap CANNOT express here.
///
/// `requires = "mtp"` is the natural spelling and it is inert in clap 4.6.6 — the same
/// finding [`exactly_one_of_bench_and_port_and_the_bench_only_flags_say_so`] records for
/// `--think` — so the rule lives in `check_flag_pairs` and this is what proves it fires.
/// The ACCEPTED rows are here so the test cannot pass by refusing everything, which is
/// the failure mode a refusal test has.
#[test]
fn mtp_min_conf_needs_mtp_and_mtp_refuses_a_trace() {
    let refused = [
        // The knob nothing spends: `--mtp-min-conf` alone reads as "speculating at 0.5".
        "rivoli DIR --bench 4 --mtp-min-conf 0.5",
        // A trace captured under speculation records the draft head's picks as a real
        // layer's, and a rejected draft's picks for a token that was never decoded.
        "rivoli DIR --bench 4 --mtp --trace /t",
        "rivoli DIR --bench 4 --mtp-min-conf 0.9 --trace /t",
    ];
    for line in refused {
        assert!(
            pairs_of(line).is_err(),
            "`{line}` was accepted, but it spends a flag nothing reads"
        );
    }
    let accepted = [
        "rivoli DIR --bench 4",
        "rivoli DIR --bench 4 --mtp",
        "rivoli DIR --bench 4 --mtp --mtp-min-conf 0.0",
        // A trace WITHOUT --mtp is the ordinary capture and must stay legal.
        "rivoli DIR --bench 4 --trace /t",
    ];
    for line in accepted {
        assert!(
            pairs_of(line).is_ok(),
            "`{line}` was refused, but it is a legal invocation"
        );
    }
}

/// The gate threshold is a PROBABILITY, and clap is the one authority on its range —
/// checked at parse so a typo costs milliseconds instead of a full pin.
///
/// Its own test rather than three more rows above: those rows prove `check_flag_pairs`
/// fires, and a value-parser rejection would redden them for a different reason entirely.
/// A gate that reddens on the wrong assertion is this repo's recorded trap.
#[test]
fn the_confidence_gate_refuses_a_value_that_is_not_a_probability() {
    for bad in ["1.5", "-0.1", "2", "banana"] {
        assert!(
            parse_conf(bad).is_err(),
            "--mtp-min-conf {bad} parsed, but it is not a probability"
        );
    }
    for good in ["0", "0.5", "0.8", "1"] {
        assert!(
            parse_conf(good).is_ok(),
            "--mtp-min-conf {good} was refused"
        );
    }
}

/// `--mtp-min-conf`'s default is the reference engine's measured operating point, and it is
/// pinned HERE because a default that drifted would silently re-measure every recorded tok/s:
/// ungated the reference measured 0.93–0.95x (a LOSS) and at 0.8 it measured 1.108x, so this
/// one number is the difference between the feature paying and not.
///
/// The second assertion is the one that will matter later: `--mtp` ships OPT-IN until the
/// economics gate passes in THIS tree, and owner decision Q4 flips it behind that gate. Flipping
/// it is therefore an edit somebody makes here, next to the reason.
#[test]
fn the_confidence_gate_defaults_to_the_measured_operating_point() {
    let a = Args::from_arg_matches(
        &Args::command()
            .try_get_matches_from(["rivoli", "DIR", "--bench", "4"])
            .expect("a bare bench invocation must parse"),
    )
    .expect("Args must build from its own matches");
    assert_eq!(a.mtp_min_conf, 0.8);
    assert!(
        !a.mtp,
        "speculation must stay opt-in until its economics gate passes in this tree"
    );
}

/// Every id in [`PRESENCE`] must name a real argument. Without this the strings are
/// unchecked: renaming a field would leave its flag permanently unrequested, and the
/// legality table would go quietly blind to it while every test above stayed green.
#[test]
fn presence_flag_ids_name_real_arguments() {
    let real: HashSet<String> = Args::command()
        .get_arguments()
        .map(|arg| arg.get_id().as_str().to_string())
        .collect();
    for (id, flag) in PRESENCE {
        assert!(
            real.contains(id),
            "{} is checked under an unknown clap id {id:?}",
            flag.spelling()
        );
    }
}

/// The value-carrying half of the same claim: `--mode` and `--attn` are judged on
/// their resolved value, so they must not ALSO be in [`PRESENCE`] — a flag checked
/// twice would report a refusal twice and, worse, invite the two checks to diverge.
#[test]
fn value_carrying_flags_are_not_also_presence_flags() {
    for (id, _) in PRESENCE {
        assert!(
            id != "mode" && id != "attn",
            "{id} is judged by value, not presence"
        );
    }
}

/// **The arms `main` dispatches to and the table's refusals must name the same set.**
///
/// `main` sniffs, runs `check_legality`, and only then dispatches on the architecture.
/// Since M9 the match is exhaustive with a real arm per variant, so the "no decode
/// path" bail is gone — but the contract survives it: an architecture with NO arm must
/// have `--mode` or `--attn` refused (that is what kept the bail unreachable while one
/// existed), and an architecture WITH an arm must refuse neither, which is
/// `rivoli_core::legality`'s
/// `every_architecture_with_an_arm_decodes_with_no_flags_typed`. [`ARMS`] below is what
/// ties the two lists together, and a fifth architecture lands red here until both
/// sides answer for it.
///
/// The defaults come from PARSING a bare invocation through the same two functions
/// `main` uses, not from restating clap's `default_value` attributes — a restatement is
/// free to drift from what the binary actually asks for, which is the whole failure this
/// file's other parse tests exist for.
#[test]
fn the_arms_and_the_legality_table_agree_about_who_can_start() {
    // Hand-written, on the same argument as `legality::ARCH_COUNT`: no test can observe
    // a `match`'s arms, so the list is stated and the assertion is what binds it. Adding
    // an arm to `main` without a row here leaves that architecture unchecked.
    const ARMS: [Arch; 4] = [
        Arch::GlmMoeDsa,
        Arch::MuseGlimmer,
        Arch::DeepseekV4,
        Arch::KimiK3,
    ];
    let Ok(a) = <Args as clap::Parser>::try_parse_from(["rivoli", "DIR", "--bench", "1"]) else {
        panic!("`rivoli DIR --bench 1` must parse — the invocation contract has moved");
    };
    let defaults = requested_flags(&a, &Explicit::new());
    assert_eq!(
        defaults.len(),
        2,
        "a no-flag run asks for --mode and --attn and nothing else; got {defaults:?}"
    );
    for arch in Arch::ALL {
        let refused = defaults
            .iter()
            .any(|&f| matches!(decide(arch, f), Outcome::Refuse(_)));
        let has_arm = ARMS.contains(&arch);
        assert_eq!(
            !refused,
            has_arm,
            "{}: main {} a decode arm, but the table {} the flags a bare invocation \
             asks for — one of the two is wrong, and the visible symptom is either a \
             model that cannot be started or `main`'s \"should have refused at the \
             door\" bail becoming reachable",
            arch.name(),
            if has_arm { "has" } else { "has no" },
            if refused { "refuses" } else { "accepts" },
        );
    }
}

/// Only `hybrid` lacks a stored format; the other two must map, or a legal mode would
/// die at the `context` line instead of decoding.
#[test]
fn every_supported_mode_has_a_stored_format() {
    for (name, mode) in MODES {
        let mapped = routed_fmt(mode).is_some();
        let legal = decide(Arch::GlmMoeDsa, Flag::Mode(mode)) == Outcome::Support;
        assert_eq!(
            mapped, legal,
            "{name}: legality and the format mapping disagree"
        );
    }
}
