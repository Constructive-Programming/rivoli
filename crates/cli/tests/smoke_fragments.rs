//! The coupling between `tests/smoke-glm.sh`'s refusal cells and the message consts in
//! `rivoli_core::legality`, gated.
//!
//! **Why this exists.** A `refuse` cell greps a FRAGMENT of a refusal message. That is the right
//! design — a fragment match keeps a cell from passing on some unrelated error — but it is a
//! coupling between a string in a shell script and the text of a Rust const, and nothing watched
//! it. On 2026-08-17 the M13 cell for `--attn misa` grepped `"next increment"`, which appears in
//! the const's NAME (`MISA_IS_THE_NEXT_INCREMENT`) and in a `//` comment beside it, and nowhere
//! in the text it emits. The cell therefore reddened on a perfectly correct tree — and it sits
//! before every GPU cell, so it would have failed a queued sole-tenant suite in seconds. Caught
//! by review; this is the gate that makes it impossible to reintroduce.
//!
//! **What it does NOT cover, deliberately.** Only the cells whose args carry `--attn` or
//! `--mode`, i.e. the ones answered by the legality TABLE. The others quote clap's own wording
//! or `main`'s hand-written pairing refusals, which this crate cannot reach without running the
//! binary; those are pinned by `crates/cli/src/tests.rs` instead. The census below is what stops
//! that scoping from silently becoming "covers nothing".

#![allow(clippy::expect_used)] // tests: panic-on-failure is the idiom (core/legality/tests.rs)

use rivoli_core::legality::{ATTNS, Arch, Flag, MODES, Outcome, decide, parse_in};

/// One parsed `refuse <name> "<fragment>" <args...>` line.
struct Cell {
    name: String,
    fragment: String,
    flag: Flag,
}

/// Parse the `refuse` lines of the smoke script, keeping the ones the legality table answers.
///
/// Deliberately a small hand parser over the real file rather than a duplicated table: a table
/// in Rust listing what the shell script *should* say would be a third place for the same string
/// and would drift from the script exactly as the script drifted from the const.
fn table_cells() -> Vec<Cell> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/smoke-glm.sh");
    let src = std::fs::read_to_string(path).expect("tests/smoke-glm.sh must be readable");
    let mut out = Vec::new();
    for line in src.lines() {
        let Some(rest) = line.strip_prefix("refuse ") else {
            continue;
        };
        // `refuse <name> "<fragment>" <args...>` — the fragment is the one quoted field.
        let (name, rest) = rest
            .split_once(" \"")
            .expect("a refuse line quotes its fragment");
        let (fragment, args) = rest.split_once('"').expect("the fragment closes its quote");
        let words: Vec<&str> = args.split_whitespace().collect();
        // `.windows(2)` and not `position`: the value belongs to the flag before it, and a bare
        // search for "dsa" would also match a path or a later argument's value.
        let flag = words.windows(2).find_map(|w| match w[0] {
            "--attn" => parse_in(&ATTNS, "--attn", w[1]).ok().map(Flag::Attn),
            "--mode" => parse_in(&MODES, "--mode", w[1]).ok().map(Flag::Mode),
            _ => None,
        });
        if let Some(flag) = flag {
            out.push(Cell {
                name: name.to_string(),
                fragment: fragment.to_string(),
                flag,
            });
        }
    }
    out
}

/// Every table-answered refusal cell greps text the table actually EMITS.
#[test]
fn every_smoke_refusal_fragment_appears_in_the_message_it_claims() {
    let cells = table_cells();
    // ANTI-VACUITY FIRST. An empty parse — a reworded `refuse` helper, a moved script, a changed
    // quoting style — would make every assertion below pass over nothing. The count is asserted
    // as a floor rather than an equality so adding a cell does not fail this test, but removing
    // all of them does.
    assert!(
        cells.len() >= 3,
        "parsed only {} table-answered refuse cells from smoke-glm.sh — expected at least the \
         three the M12/M13 rounds left (hybrid, streaming, misa). Did the `refuse` line format \
         change?",
        cells.len()
    );
    for c in &cells {
        let out = decide(Arch::GlmMoeDsa, c.flag);
        let Outcome::Refuse(msg) = out else {
            panic!(
                "smoke cell '{}' expects a REFUSAL for {}, but the table answers {out:?}. If that \
                 cell flipped to Support on purpose, the cell must become a run cell.",
                c.name,
                c.flag.spelling(),
            )
        };
        assert!(
            msg.contains(&c.fragment),
            "smoke cell '{}' greps {:?}, which does NOT occur in the message {} produces. A \
             fragment that matches nothing reddens a correct tree — and this cell runs before \
             every GPU cell. The message is:\n{msg}",
            c.name,
            c.fragment,
            c.flag.spelling(),
        );
    }
}

/// The two GLM sparse refusals must not share a fragment either.
///
/// `legality/tests.rs` asserts the two CONSTS differ. That is not the same claim: two different
/// consts can still both contain the fragment a cell greps, and then either cell passes against
/// either message — which is precisely the collapse the M13 split undid, reintroduced through the
/// smoke instead of through the table.
#[test]
fn the_two_glm_sparse_cells_do_not_grep_a_shared_fragment() {
    let cells = table_cells();
    for c in &cells {
        for other in &cells {
            if c.name == other.name {
                continue;
            }
            let Outcome::Refuse(msg) = decide(Arch::GlmMoeDsa, other.flag) else {
                continue;
            };
            assert!(
                !msg.contains(&c.fragment),
                "smoke cell '{}' greps {:?}, which ALSO occurs in {}'s message — so cell '{}' \
                 would pass against the wrong refusal",
                c.name,
                c.fragment,
                other.flag.spelling(),
                c.name,
            );
        }
    }
}
