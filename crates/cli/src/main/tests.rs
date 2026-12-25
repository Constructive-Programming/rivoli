//! The binary's own tests: the invocation contract, its agreement with the legality table, and
//! the dispatch from a sniffed architecture to its config.

// Only `expect_used`, and only here: a firing panic IS a test's report, and the workspace
// denies it at bin level. `unwrap_used` stays denied — every panic below names what it
// expected, which is the half of the rule worth keeping in a test.
#![allow(clippy::expect_used)]

use super::*;
// Test-only, so they sit here rather than at the crate root: an import the binary does
// not use is a deny-level warning, and `Explicit`/`PRESENCE`/`MODES` are read by the
// assertions below and by nothing in the pipeline above.
use crate::args::{Explicit, PRESENCE};
use clap::CommandFactory;
use rivoli_core::legality::MODES;
use std::collections::HashSet;

/// The rows clap must refuse, each with why beside it. The table is data and the test
/// below is the loop, so a new illegal combination is one row here, not a new test.
const REFUSED: [&[&str]; 16] = [
    &["rivoli", "DIR"],                                          // no invocation
    &["rivoli", "DIR", "--bench", "4", "--port", "8080"],        // two invocations
    &["rivoli", "DIR", "--bench", "4", "--think"],               // --think is server-only
    &["rivoli", "DIR", "--port", "8080", "--prompt", "x"],       // requests bring prompts
    &["rivoli", "DIR", "--port", "8080", "--prompt-file", "/x"], // requests bring prompts
    &[
        "rivoli",
        "DIR",
        "--bench",
        "4",
        "--prompt",
        "x",
        "--prompt-file",
        "/x",
    ], // two prompt sources
    &[
        "rivoli",
        "DIR",
        "--ppl",
        "c.txt",
        "--ppl-out",
        "/x.nll",
        "--prompt-file",
        "/p",
    ], // --ppl has its own corpus
    &["rivoli", "DIR", "--port", "8080", "--dump-ids", "/x"],    // one run, many replies
    // --ppl is its own invocation: exclusive with the other two, inseparable
    // from --ppl-out (the .nll file IS the deliverable), and --ppl-out without
    // --ppl has nothing to write.
    &["rivoli", "DIR", "--ppl", "c.txt"],
    &["rivoli", "DIR", "--ppl-out", "/x.nll"],
    &["rivoli", "DIR", "--ppl-top2-out", "/x.top2"],
    &[
        "rivoli",
        "DIR",
        "--bench",
        "4",
        "--ppl",
        "c.txt",
        "--ppl-out",
        "/x.nll",
    ],
    &[
        "rivoli",
        "DIR",
        "--port",
        "8080",
        "--ppl",
        "c.txt",
        "--ppl-out",
        "/x.nll",
    ],
    // A scoring run never decodes free-running text, so a trace of "the decode's
    // expert selections" would be a file about a run that did not happen.
    &[
        "rivoli",
        "DIR",
        "--ppl",
        "c",
        "--ppl-out",
        "/x",
        "--trace",
        "/t",
    ],
    &["rivoli", "DIR", "--port", "8080", "--progress"],
    &[
        "rivoli",
        "DIR",
        "--ppl",
        "c",
        "--ppl-out",
        "/x",
        "--progress",
    ],
];

/// The rows that must PARSE, so the refusal table cannot pass by refusing everything.
const ACCEPTED: [&[&str]; 8] = [
    &["rivoli", "DIR", "--bench", "4"],
    &["rivoli", "DIR", "--bench", "4", "--progress"],
    &["rivoli", "DIR", "--bench", "4", "--prompt-file", "/p.txt"],
    &["rivoli", "DIR", "--port", "8080"],
    &["rivoli", "DIR", "--port", "8080", "--think"],
    &["rivoli", "DIR", "--ppl", "c.txt", "--ppl-out", "/x.nll"],
    &[
        "rivoli",
        "DIR",
        "--ppl",
        "c.txt",
        "--ppl-top2-out",
        "/x.top2",
        "--ppl-out",
        "/x.nll",
    ],
    // The sweep knobs stay legal under --ppl — mode/policy/budget ARE the cells
    // a paired comparison distinguishes.
    &[
        "rivoli",
        "DIR",
        "--ppl",
        "c",
        "--ppl-out",
        "/x",
        "--mode",
        "int4",
        "--max-mem",
        "70",
    ],
];

/// The invocation contract, PARSED rather than trusted to an attribute.
///
/// This exists because the first spelling was `requires = "port"` / `requires =
/// "bench"`, and it is INERT in clap 4.6.6: `rivoli DIR --bench 4 --think` parsed clean
/// and went on to load a model. Nothing but a parse test tells two attribute spellings
/// apart, and an exclusivity nobody can see fail is decoration. [`ACCEPTED`] is judged
/// here too, so this cannot pass by refusing everything.
#[test]
fn exactly_one_of_bench_and_port_and_the_bench_only_flags_say_so() {
    for argv in REFUSED {
        assert!(
            Args::command().try_get_matches_from(argv).is_err(),
            "clap accepted {argv:?}, which is not a legal invocation"
        );
    }
    for argv in ACCEPTED {
        assert!(
            Args::command().try_get_matches_from(argv).is_ok(),
            "clap refused {argv:?}, which is a legal invocation"
        );
    }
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

/// The D6 knobs' two refusals that are clap's rather than the table's: the two expert
/// sources exclude each other, and a ring that is not a power of two is refused at parse
/// time. `tests/smoke-v41.sh` quotes the same two fragments from the binary's stderr.
#[test]
fn expert_read_flags_refuse_at_parse_time() {
    let err = |argv: &[&str]| {
        <Args as clap::Parser>::try_parse_from(argv)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default()
    };
    let both = [
        "rivoli",
        "DIR",
        "--bench",
        "1",
        "--scales-in-ram",
        "--expert-copy",
        "C",
    ];
    assert!(err(&both).contains("cannot be used with"), "{}", err(&both));
    let ring = ["rivoli", "DIR", "--bench", "1", "--fetch-ring", "48"];
    assert!(
        err(&ring).contains("is not a power of two"),
        "{}",
        err(&ring)
    );
    let ok = ["rivoli", "DIR", "--bench", "1", "--fetch-ring", "64"];
    assert!(err(&ok).is_empty(), "{}", err(&ok));
}

/// The converse: every presence-judged flag in the table's vocabulary is ASKED about. A row
/// missing here would leave that flag accepted and ignored on every architecture the table
/// refuses it on — the legality table is the only refusal `--fetch-ring` or `--scales-in-ram`
/// gets off V4.1.
#[test]
fn every_presence_judged_flag_is_checked() {
    for flag in Flag::ALL {
        let by_value = matches!(flag, Flag::Mode(_) | Flag::Attn(_));
        assert!(
            by_value || PRESENCE.iter().any(|(_, f)| *f == flag),
            "{} is never put to the legality table",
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

/// **Which refusal a `--mtp` invocation actually PRINTS.**
///
/// `rivoli_core::legality`'s rows answer `--mtp` in their own way, and a reader — including whoever writes `tests/smoke-qwen.sh`'s `--mtp`
/// cell — could assume the first flag typed is the first flag judged. It is not:
/// [`requested_flags`] puts `Flag::Mode` first, so the `--mode` cell decides whether a
/// `--mtp` run ever reaches its own cell. Since S6 every architecture with an arm answers
/// `--mode` with a LOUD FALLBACK rather than a refusal, so the `--mtp` cell IS reached: the
/// Inkling rows refuse it with their draft-stack text, the Qwen row supports it; while an architecture was armless its
/// `--mode` refusal was what a `--mtp` run printed instead.
///
/// **The name is the S1 claim, kept for the two cross-references in
/// `docs/investigations/qwen-flash-next-port.md`.** What the test asserts today is the
/// structural half of it — `--mode` really is the first cell judged — plus the ordering
/// consequence on the three armed rows.
///
/// **Both shapes of the answer.** On Inkling `--mtp` is the first refusal `check_legality`
/// meets; on the Qwen row it is supported, so `--trace` typed beside it is the first. That is
/// what `tests/smoke-inkling.sh`'s `mtp` cell and the Qwen smokes' `trace` cell assert.
///
/// Asserted on the ORDER and on the outcome of the first flag, not on a formatted string:
/// the wording belongs to the table, and re-asserting it here would be the second
/// authority `check_legality`'s own doc refuses to become.
#[test]
fn a_qwen_mtp_invocation_is_refused_by_the_mode_cell_first() {
    let argv = ["rivoli", "DIR", "--bench", "1", "--mtp", "--trace", "t.bin"];
    let Ok(a) = <Args as clap::Parser>::try_parse_from(argv) else {
        panic!("`{argv:?}` must parse — the invocation contract has moved");
    };
    let typed = Explicit::from(["mtp".to_string(), "trace".to_string()]);
    let flags = requested_flags(&a, &typed);
    assert!(
        matches!(flags.first(), Some(Flag::Mode(_))),
        "--mode must be the first flag judged, or the refusal a --mtp run prints is not \
         the one this test and the smoke script reason about; got {flags:?}"
    );
    assert!(
        flags.contains(&Flag::Mtp),
        "--mtp was typed and must be among the requested flags: {flags:?}"
    );
    let first = *flags.first().expect("at least --mode");
    // These `--mode` cells fall back loudly, so a later cell is the first refusal
    // `check_legality` meets; a row flipping back to `Refuse` must redden here.
    let first_refusal = |arch| {
        assert!(
            matches!(decide(arch, first), Outcome::FallbackLoudly(_)),
            "{}'s --mode cell must fall back loudly: a refusal here would make the \
             smoke scripts quote the wrong text",
            arch.name()
        );
        flags
            .iter()
            .copied()
            .find(|&f| matches!(decide(arch, f), Outcome::Refuse(_)))
    };
    for arch in [Arch::QwenFlashNext, Arch::Qwen4Moe] {
        assert_eq!(decide(arch, Flag::Mtp), Outcome::Support);
        assert_eq!(first_refusal(arch), Some(Flag::Trace), "{}", arch.name());
    }
    for arch in [Arch::Inkling2Loop, Arch::Inkling2] {
        assert!(
            matches!(decide(arch, Flag::Mtp), Outcome::Refuse(_)),
            "{}'s --mtp cell must refuse",
            arch.name()
        );
    }
    // Without `--trace`, `--mtp` is what an Inkling run is refused for.
    let mtp_only = requested_flags(&a, &Explicit::from(["mtp".to_string()]));
    for arch in [Arch::Inkling2Loop, Arch::Inkling2] {
        let refused = mtp_only
            .iter()
            .find(|&&f| matches!(decide(arch, f), Outcome::Refuse(_)));
        assert_eq!(refused, Some(&Flag::Mtp), "{}", arch.name());
    }
}

/// **Every architecture `main` can dispatch to must accept a bare invocation.**
///
/// `main` sniffs, runs `check_legality`, and only then dispatches on the architecture; its
/// `match` is exhaustive over `Arch`, so the set of arms is `Arch::ALL` by the compiler's
/// own check rather than by a hand-written list. The table half is the other side: a
/// `Refuse` on either default flag is a model that cannot be started without knowing which
/// flag to work around, which is `rivoli_core::legality`'s
/// `every_architecture_with_an_arm_decodes_with_no_flags_typed` from the other direction.
///
/// > **CORRECTED 2026-12-01 (qwen S6).** This compared the table against a hand-written
/// > `ARMS` list until the fifth arm landed. Every architecture now has a live arm, so the
/// > list became `&Arch::ALL` and the `has_arm` half of the assertion became a constant
/// > `true` — the biconditional had lost its second list. The list is deleted rather than
/// > re-hand-written (it was a 35-token jscpd clone of `Arch::ALL`); what binds `main`'s
/// > dispatch is the compiler's exhaustive `match`, which a new variant breaks.
///
/// The defaults come from PARSING a bare invocation through the same two functions
/// `main` uses, not from restating clap's `default_value` attributes — a restatement is
/// free to drift from what the binary actually asks for, which is the whole failure this
/// file's other parse tests exist for.
#[test]
fn the_arms_and_the_legality_table_agree_about_who_can_start() {
    // No arm list: `main`'s `match` is exhaustive over `Arch`, so `Arch::ALL` IS the set of
    // arms the compiler sees. What is left to assert is the table half.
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
        assert!(
            !refused,
            "{}: the table refuses a flag a bare invocation asks for — the model cannot \
             be started without knowing which flag to work around",
            arch.name()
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

/// **The secondary-GPU opt-out is a default, not an `Option` a run must fill.**
///
/// `open_and_run` passes `secondary_gpu: !a.no_secondary_gpu`, so a stock invocation
/// must DISCOVER a secondary device and only a typed flag may suppress it. Both
/// directions are parsed through the same clap door the binary uses: a test that only
/// checked the flag would not notice the default inverting, which is the failure a user
/// meets as a silent offload they never asked for.
#[test]
fn secondary_gpu_is_on_unless_the_opt_out_is_typed() {
    let parse = |extra: &[&str]| {
        let mut argv = vec!["rivoli", "DIR", "--bench", "1"];
        argv.extend_from_slice(extra);
        <Args as clap::Parser>::try_parse_from(argv).expect("invocation must parse")
    };
    assert!(
        !parse(&[]).no_secondary_gpu,
        "default keeps secondary GPU on"
    );
    assert!(
        parse(&["--no-secondary-gpu"]).no_secondary_gpu,
        "--no-secondary-gpu must set the opt-out"
    );
}

/// The Qwen members share a legality row and the GLMs a vendor, so `dispatch` is where a
/// checkpoint could be opened as its sibling. Each vendored reference directory must reach the engine under its own name.
#[test]
fn dispatch_opens_each_vendored_checkpoint_as_itself() {
    for (arch, name) in [
        (Arch::QwenFlashNext, "qwen-reference"),
        (Arch::Qwen4Moe, "qwen4-35b-a3b-reference"),
        (Arch::Glm5Next, "glm53-flash-reference"),
    ] {
        let opened = dispatched(arch, name, ["--bench", "1"]);
        assert_eq!(opened.expect("the vendored config loads"), arch, "{name}");
    }
}

/// The architecture `dispatch` hands to the engine for a vendored reference directory.
fn dispatched(arch: Arch, reference: &str, invocation: [&str; 2]) -> Result<Arch> {
    let docs = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/measurement");
    let dir = format!("{docs}/{reference}");
    let [flag, value] = invocation;
    let a = <Args as clap::Parser>::try_parse_from(["rivoli", &dir, flag, value])
        .expect("the invocation must parse");
    let mut opened = None;
    dispatch(arch, &a, |cfg| {
        opened = Some(cfg.arch());
        Ok(())
    })?;
    opened.context("dispatch returned without opening an arm")
}

/// `--port` is refused before the engine opens while GLM-5.3-Flash has no chat encoder.
#[test]
fn glm5_next_cannot_serve_without_a_chat_encoder() {
    let refused = dispatched(Arch::Glm5Next, "glm53-flash-reference", ["--port", "8080"]);
    let refused = refused.expect_err("--port must be refused").to_string();
    assert_eq!(refused, serve::GLM5_NEXT_HAS_NO_CHAT_ENCODER);
}
