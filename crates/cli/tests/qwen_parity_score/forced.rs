//! The cases of the member whose greedy reference is forced on the engine's reply, and the `load32`
//! cut of such a cell.
//!
//! The fixtures are made here from the sibling member's: its rows, cut to this member's window lengths,
//! under this member's header. So the cases do not wait for a capture, and a new one cannot move them.
//! That the capture writes what this member's row demands is the gate's own census to find.

use super::{
    GLM, MOE, STOP_ID, Sandbox, Want, common, drop_last_line, edit, keep_rows, prompt_line, read,
    replace, rows, scorer, set_row, unedited, unlines, write,
};
use Want::{Green, Red};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const PROMPT: &str = "p4-plan";
/// This member's one accepted split, in [`PROMPT`], restated: position, reference id, engine id, margin.
const ACCEPTED: (usize, &str, &str, f64) = (211, "3868", "315", 2.7644729614257812);
/// This member's `max_margin` in the scorer, restated: a moved bound must redden here, not follow.
const BOUND: f64 = 2.6539535522460938;
/// The first of this checkpoint's own `eos_token_id`s; `STOP_ID` is the sibling's and ends nothing here.
const OWN_STOP_ID: &str = "154820";
/// An id the engine's reply does not hold where a case plants it.
const OTHER_ID: &str = "7";

fn table_value(member: &str, field: &str) -> String {
    let out = scorer(&["show", member, field])
        .output()
        .expect("run python3");
    common::expect_success(&out, field);
    String::from_utf8_lossy(&out.stdout).trim_end().to_string()
}

pub fn sandbox(tag: usize) -> Sandbox {
    let mut sb = Sandbox::new(tag, MOE);
    let siblings = sb.refs("");
    sb.member = GLM;
    std::fs::rename(siblings, sb.refs("")).expect("rename the reference folder");
    let swaps = ["revision", "provenance", "execution", "arithmetic"]
        .map(|field| (table_value(MOE, field), table_value(GLM, field)));
    let entries = std::fs::read_dir(sb.refs("")).expect("list the references");
    for path in entries.map(|e| e.expect("a reference").path()) {
        for (from, to) in &swaps {
            replace(&path, from, to);
        }
    }
    let lengths: Vec<usize> =
        serde_json::from_str(&table_value(GLM, "lengths")).expect("a list of lengths");
    let (windows, prompts): (Vec<_>, Vec<_>) = sb.cells.iter().partition(|c| c.starts_with('w'));
    assert_eq!(windows.len(), lengths.len(), "a length for each window");
    for (cell, length) in windows.into_iter().zip(lengths) {
        keep_rows(&sb.refs(&format!("{cell}.ids")), length);
        keep_rows(&sb.refs(&format!("{cell}.nll")), length - 1);
        sb.replay(cell);
    }
    let (at, reference, engine, margin) = ACCEPTED;
    sb.engine_says(PROMPT, |ids| ids[at] = engine.to_string());
    prompts.into_iter().for_each(|cell| bind(&sb, cell));
    prefer(&sb, (at, reference), margin, engine);
    sb
}

/// Name the engine's reply as the one this reference was scored on.
fn bind(sb: &Sandbox, cell: &str) {
    let reply = sb.run(&format!("{cell}.ids"));
    let sha = format!("{:x}", Sha256::digest(read(&reply)));
    let tokens = prompt_line(&reply).split(' ').count() - 2 + rows(&reply).len();
    let stamps = [
        format!("# corpus=engine/{cell}.ids sha256={sha} tokens={tokens}"),
        format!("# engine_ids_sha256={sha}"),
    ];
    for suffix in ["ids", "top2"] {
        edit(&sb.refs(&format!("{cell}.{suffix}")), |body| {
            let stale =
                |l: &&str| l.starts_with("# corpus=") || l.starts_with("# engine_ids_sha256=");
            let (first, rest) = body.split_once('\n').expect("a header");
            let kept = rest.lines().filter(|l| !stale(l));
            let stamps = stamps.iter().map(String::as_str);
            unlines([first].into_iter().chain(stamps).chain(kept))
        });
    }
}

/// The reference chooses another id than the engine at `at`, `margin` above `runner_up`.
fn prefer_other(sb: &Sandbox, at: usize, margin: f64, runner_up: &str) {
    prefer(sb, (at, OTHER_ID), margin, runner_up);
}

/// The reference chooses `id` at `at`, `margin` above `runner_up`.
fn prefer(sb: &Sandbox, (at, id): (usize, &str), margin: f64, runner_up: &str) {
    set_row(&sb.refs(&format!("{PROMPT}.ids")), at, id);
    let row = [
        &at.to_string(),
        id,
        &(margin + 1.0).to_string(),
        runner_up,
        "1",
        &margin.to_string(),
    ];
    sb.set_top2(PROMPT, at, &row.map(str::to_string));
}

fn split(sb: &Sandbox, at: usize, margin: f64) {
    let engine = &rows(&sb.run(&format!("{PROMPT}.ids")))[at];
    prefer_other(sb, at, margin, engine);
}

/// The engine ends its reply after `at` ids, and the reference is scored on that reply.
fn reply_ends(sb: &Sandbox, at: usize) {
    sb.engine_says(PROMPT, |ids| ids.truncate(at));
    bind(sb, PROMPT);
}

/// There the reference goes on, a near-tie with `runner_up`.
fn reply_ends_early(sb: &Sandbox, runner_up: &str) {
    reply_ends(sb, 50);
    keep_rows(&sb.refs(&format!("{PROMPT}.ids")), 51);
    keep_rows(&sb.refs(&format!("{PROMPT}.top2")), 51);
    prefer_other(sb, 50, 0.5, runner_up);
}

pub const CASES: &[super::Case] = &[
    unedited(GLM, "40 windows and 8 greedy prompts held"),
    (
        "forced: a reference row missing",
        GLM,
        |s| drop_last_line(&s.refs("w09-law.nll")),
        Red("w09-law.nll has not 252 rows"),
    ),
    (
        "forced: a reference row too many",
        GLM,
        |s| edit(&s.refs("w09-law.ids"), |b| format!("{b}7\n")),
        Red("w09-law.ids has not 253 ids"),
    ),
    (
        "forced: an engine row missing",
        GLM,
        |s| drop_last_line(&s.run("w10-data.nll")),
        Red("w10-data: rows ref=213 engine=212 ids=213, want 213"),
    ),
    (
        "forced: two splits on the margin bound",
        GLM,
        |s| [40, 90].into_iter().for_each(|at| split(s, at, BOUND)),
        Green("split at position 90"),
    ),
    (
        "forced: split above the margin bound",
        GLM,
        |s| split(s, 40, BOUND + 1e-6),
        Red("split at position 40 where the reference margin is 2.653955"),
    ),
    (
        "forced: second split above the margin bound",
        GLM,
        |s| {
            split(s, 40, 0.5);
            split(s, 90, BOUND + 1e-6);
        },
        Red("split at position 90 where the reference margin is 2.653955"),
    ),
    (
        "forced: the accepted split",
        GLM,
        |_| (),
        Green("position 211 is an accepted exception to the bound 2.6539535522460938"),
    ),
    (
        "forced: the accepted split at a larger margin",
        GLM,
        |s| replace(&s.refs("p4-plan.top2"), ".7644729614", ".7644739614"),
        Red("split at position 211 where the reference margin is 2.764474"),
    ),
    (
        "forced: another engine id where a split is accepted",
        GLM,
        |s| {
            s.engine_says(PROMPT, |ids| ids[ACCEPTED.0] = OTHER_ID.to_string());
            bind(s, PROMPT);
        },
        Red("split at position 211 where the reference margin is 2.764473"),
    ),
    (
        "forced: the accepted split is gone",
        GLM,
        |s| prefer(s, (ACCEPTED.0, ACCEPTED.2), 0.5, OTHER_ID),
        Red("the accepted split at position 211 is gone"),
    ),
    (
        "forced: early stop, runner-up a stop id of another member",
        GLM,
        |s| reply_ends_early(s, STOP_ID),
        Red("runner-up 248046 is no stop id"),
    ),
    (
        "forced: early stop, runner-up a stop id",
        GLM,
        |s| reply_ends_early(s, OWN_STOP_ID),
        Green("position 50: reference 7, engine end"),
    ),
    (
        "forced: both end the reply",
        GLM,
        |s| {
            reply_ends(s, 50);
            s.reference_ends(PROMPT, 50, 2.0);
        },
        Green("p4-plan: no split in 50 ids"),
    ),
    (
        "forced: the reply hides its missing reference row",
        GLM,
        |s| {
            reply_ends_early(s, OWN_STOP_ID);
            drop_last_line(&s.refs("p4-plan.ids"));
            drop_last_line(&s.refs("p4-plan.top2"));
        },
        Red("covers 50 positions of 50 ids"),
    ),
    (
        "forced: the engine's reply changed",
        GLM,
        |s| s.engine_says(PROMPT, |ids| ids[100] = OTHER_ID.to_string()),
        Red("recapture the greedy cells"),
    ),
];

/// A scored `load32` cell in the capture's layout: 32 ids of the engine, 33 choices of the reference.
fn load32_cell(sb: &Sandbox) -> PathBuf {
    let cell = sb.root.join("load32");
    std::fs::create_dir(&cell).expect("create the cell");
    sb.engine_says(PROMPT, |ids| ids.truncate(32));
    bind(sb, PROMPT);
    super::copy(&sb.run("p4-plan.ids"), &cell.join("load32.txt"));
    super::copy(&sb.refs("p4-plan.ids"), &cell.join("load32.ids"));
    keep_rows(&cell.join("load32.ids"), 33);
    cell
}

fn cut_load32(cell: &Path, to: &Path) -> std::process::Output {
    let mut cmd = scorer(&["load32", GLM]);
    cmd.arg(cell).arg(to).output().expect("run python3")
}

#[test]
fn load32_is_cut_from_an_agreeing_cell_alone() {
    let sb = sandbox(1000);
    let cell = load32_cell(&sb);
    let (scored, reply, out) = (
        cell.join("load32.ids"),
        cell.join("load32.txt"),
        sb.run("out.ids"),
    );
    common::expect_success(&cut_load32(&cell, &out), "load32");
    assert_eq!(rows(&out), rows(&reply));
    assert_eq!(rows(&out).len(), 32);
    assert_eq!(prompt_line(&out), prompt_line(&reply));
    std::fs::remove_file(&out).expect("remove the cut");

    let clean = read(&scored);
    let refused = |fragment: &str| {
        let verdict = cut_load32(&cell, &out);
        let said = String::from_utf8_lossy(&verdict.stderr);
        assert!(
            !verdict.status.success() && said.contains(fragment),
            "want {fragment:?}, got {said}"
        );
        assert!(!out.exists(), "a refused cell still wrote {fragment:?}");
    };
    set_row(&scored, 31, OTHER_ID);
    refused("the reference disagrees at position 31");
    write(&scored, &clean);
    edit(&reply, |b| format!("{b}7\n"));
    refused("was not scored on");
}
