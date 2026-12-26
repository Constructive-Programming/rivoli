//! The predicates of `tests/qwen-parity-score.py`, held deviceless on every `cargo test`.
//!
//! Each case copies the committed fixtures, builds a run directory that replays the reference in
//! the engine's formats, plants one difference and asks the scorer for its verdict. The two plain
//! green cases give the red ones meaning: without the difference the same directories pass.
//!
//! Split positions are picked from the copied `.top2` rows, so a re-captured reference moves them
//! instead of silently turning a split case into another case.

#![allow(clippy::expect_used)] // meta-gate: a broken harness must panic loudly, not degrade

mod common;
#[path = "qwen_parity_score/forced.rs"]
mod forced;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use Want::{Green, Red};

const MOE: &str = "qwen4-moe";
const SIB: &str = "qwen-flash-next";
/// The member whose greedy reference is forced on the engine's reply; `forced.rs` builds its fixtures.
const GLM: &str = "glm53-flash";
/// The sibling's `max_margin` in the scorer, restated: a moved bound must redden here, not follow.
const BOUND: f64 = 1.125;
/// The first of the checkpoint's `eos_token_id`s.
const STOP_ID: &str = "248046";

/// The verdict and a fragment that names why: of stdout when green, of stderr when red.
#[derive(Clone, Copy)]
enum Want {
    Green(&'static str),
    Red(&'static str),
}

type Change = fn(&mut Sandbox);
type Case = (&'static str, &'static str, Change, Want);

/// One case's own fixtures and run directory. Real copies: an edit through a link would rewrite
/// the committed fixtures.
struct Sandbox {
    member: &'static str,
    root: PathBuf,
    cells: Vec<String>,
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        common::clean(&self.root);
    }
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn write(path: &Path, body: &str) {
    std::fs::write(path, body).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

/// An edit that changes nothing would leave its case examining the unedited replay.
fn edit(path: &Path, change: impl FnOnce(&str) -> String) {
    let old = read(path);
    let new = change(&old);
    assert_ne!(old, new, "the edit of {} changed nothing", path.display());
    write(path, &new);
}

fn replace(path: &Path, from: &str, to: &str) {
    edit(path, |body| body.replace(from, to));
}

fn unlines<S: AsRef<str>>(lines: impl IntoIterator<Item = S>) -> String {
    lines
        .into_iter()
        .map(|l| format!("{}\n", l.as_ref()))
        .collect()
}

fn drop_last_line(path: &Path) {
    edit(path, |body| {
        unlines(body.lines().take(body.lines().count() - 1))
    });
}

fn drop_lines(path: &Path, containing: &str) {
    edit(path, |body| {
        unlines(body.lines().filter(|l| !l.contains(containing)))
    });
}

/// Noise of this size whose sign flips every row.
fn alternating(size: f64) -> impl Fn(usize) -> f64 {
    move |i| if i % 2 == 0 { size } else { -size }
}

/// The lines that are not header.
fn rows(path: &Path) -> Vec<String> {
    let body = read(path);
    let data = body.lines().filter(|l| !l.starts_with('#'));
    data.map(str::to_string).collect()
}

fn header_len(body: &str) -> usize {
    body.lines().take_while(|l| l.starts_with('#')).count()
}

/// Keep the header and the first `n` rows.
fn keep_rows(path: &Path, n: usize) {
    let body = read(path);
    let want = header_len(&body) + n;
    let kept: Vec<&str> = body.lines().take(want).collect();
    assert_eq!(kept.len(), want, "{} has fewer rows", path.display());
    write(path, &unlines(kept));
}

fn set_row(path: &Path, at: usize, row: &str) {
    edit(path, |body| {
        let mut lines: Vec<&str> = body.lines().collect();
        lines[header_len(body) + at] = row;
        unlines(lines)
    });
}

fn remove(path: &Path) {
    std::fs::remove_file(path).unwrap_or_else(|e| panic!("remove {}: {e}", path.display()));
}

fn copy(from: &Path, to: &Path) {
    std::fs::copy(from, to).unwrap_or_else(|e| panic!("copy {}: {e}", from.display()));
}

/// The files of one directory, not its subdirectories.
fn copy_files(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("create a fixture copy");
    let entries = std::fs::read_dir(from).expect("list the committed fixtures");
    for path in entries.map(|e| e.expect("a fixture entry").path()) {
        if path.is_file() {
            copy(&path, &to.join(path.file_name().expect("a file name")));
        }
    }
}

/// The engine's `--dump-ids` form.
fn engine_ids(prompt: &str, ids: &[String]) -> String {
    let head = format!(
        "# rivoli-ids v1 backend=rocm mode=cruise tokens={}",
        ids.len()
    );
    format!("{head}\n{prompt}\n{}", unlines(ids))
}

fn prompt_line(path: &Path) -> String {
    let body = read(path);
    let line = body.lines().find(|l| l.starts_with("# prompt-ids "));
    line.expect("a prompt-ids line").to_string()
}

fn scorer(args: &[&str]) -> Command {
    let mut cmd = Command::new("python3");
    cmd.arg("-I")
        .arg(common::repo_root().join("tests/qwen-parity-score.py"))
        .args(args);
    cmd
}

impl Sandbox {
    fn new(tag: usize, member: &'static str) -> Self {
        let root = common::scratch(&format!("qwen-score-{tag}"));
        let mut sb = Self {
            member,
            root,
            cells: Vec::new(),
        };
        let committed = common::repo_root().join("tests/qwen-parity");
        copy_files(&committed, &sb.root.join("fx"));
        copy_files(&committed.join(member), &sb.refs(""));
        std::fs::create_dir_all(sb.run("")).expect("create the run directory");
        let out = sb.ask("census").output().expect("run python3");
        let log = common::expect_success(&out, "census");
        let cells = String::from_utf8_lossy(&out.stdout);
        sb.cells = cells.lines().map(str::to_string).collect();
        assert!(!sb.cells.is_empty(), "census named no cell: {log}");
        sb.cells.iter().for_each(|cell| sb.replay(cell));
        sb
    }

    fn fixture(&self, name: &str) -> PathBuf {
        self.root.join("fx").join(name)
    }

    fn refs(&self, name: &str) -> PathBuf {
        self.fixture(self.member).join(name)
    }

    fn run(&self, name: &str) -> PathBuf {
        self.root.join("run").join(name)
    }

    fn ask(&self, command: &str) -> Command {
        let mut cmd = scorer(&[command, self.member]);
        cmd.arg(self.fixture(""));
        cmd
    }

    fn score(&self) -> Output {
        let mut cmd = self.ask("score");
        cmd.arg(self.run("")).args(&self.cells);
        cmd.output().expect("run python3")
    }

    /// What an engine that agrees with the reference would have written for this cell.
    fn replay(&self, cell: &str) {
        let (ids_file, nll_file) = (format!("{cell}.ids"), format!("{cell}.nll"));
        let reference = self.refs(&ids_file);
        let mut ids = rows(&reference);
        if cell.starts_with('w') {
            // a window has one id per NLL row, one fewer than the reference
            ids.pop();
            write(&self.run(&ids_file), &unlines(&ids));
            write(&self.run(&nll_file), &unlines(rows(&self.refs(&nll_file))));
        } else {
            let body = engine_ids(&prompt_line(&reference), &ids);
            write(&self.run(&ids_file), &body);
        }
    }

    /// Add `delta(row)` to every NLL the engine wrote.
    fn shift_nll(&self, delta: impl Fn(usize) -> f64) {
        for cell in self.cells.iter().filter(|c| c.starts_with('w')) {
            let path = self.run(&format!("{cell}.nll"));
            let values = rows(&path).into_iter().enumerate().map(|(i, v)| {
                let v: f64 = v.parse().expect("an NLL row");
                (v + delta(i)).to_string()
            });
            write(&path, &unlines(values));
        }
    }

    /// Change the engine's ids of one prompt; the header keeps counting them.
    fn engine_says(&self, cell: &str, change: impl FnOnce(&mut Vec<String>)) {
        let path = self.run(&format!("{cell}.ids"));
        let mut ids = rows(&path);
        change(&mut ids);
        write(&path, &engine_ids(&prompt_line(&path), &ids));
    }

    /// The first `.top2` row past position 0 that `wanted` accepts, as (position, columns).
    fn find_row(&self, cell: &str, wanted: impl Fn(&[String]) -> bool) -> (usize, Vec<String>) {
        let table = rows(&self.refs(&format!("{cell}.top2")));
        let split = table
            .iter()
            .map(|r| r.split(' ').map(str::to_string).collect::<Vec<_>>());
        let found = split.enumerate().skip(1).find(|(_, c)| wanted(c));
        found.unwrap_or_else(|| panic!("{cell}: no .top2 row of the wanted kind"))
    }

    fn set_top2(&self, cell: &str, at: usize, columns: &[String]) {
        set_row(&self.refs(&format!("{cell}.top2")), at, &columns.join(" "));
    }

    /// The engine takes the reference's runner-up at `at`.
    fn take_runner_up(&self, cell: &str, at: usize, columns: &[String]) {
        self.engine_says(cell, |ids| ids[at].clone_from(&columns[3]));
    }

    /// Cut the reference reply to the ids before `at`, ending by choice with this top-two margin.
    fn reference_ends(&self, cell: &str, at: usize, margin: f64) {
        keep_rows(&self.refs(&format!("{cell}.top2")), at);
        let ids = self.refs(&format!("{cell}.ids"));
        let stop =
            format!(r#"# stop={{"position": {at}, "top2": [{STOP_ID}, {margin}, 11, 0.0]}}"#);
        edit(&ids, |body| {
            let head = body.lines().filter(|l| l.starts_with('#'));
            let kept = body.lines().filter(|l| !l.starts_with('#')).take(at);
            unlines(head.chain([stop.as_str()]).chain(kept))
        });
    }
}

fn margin(columns: &[String]) -> f64 {
    columns[5].parse().expect("a margin column")
}

fn near(columns: &[String]) -> bool {
    margin(columns) <= BOUND
}

fn split_where(sb: &mut Sandbox, wanted: fn(&[String]) -> bool) {
    let (at, columns) = sb.find_row("p4-plan", wanted);
    sb.take_runner_up("p4-plan", at, &columns);
}

fn split_on_the_bound(sb: &mut Sandbox) {
    let (at, mut columns) = sb.find_row("p4-plan", near);
    for (i, value) in [(2, BOUND + 1.0), (4, 1.0), (5, BOUND)] {
        columns[i] = value.to_string();
    }
    sb.set_top2("p4-plan", at, &columns);
    sb.take_runner_up("p4-plan", at, &columns);
}

fn stop_early(sb: &mut Sandbox, wanted: fn(&[String]) -> bool) {
    let (at, _) = sb.find_row("p4-plan", wanted);
    sb.engine_says("p4-plan", |ids| ids.truncate(at));
}

fn stop_early_on_a_stop_runner_up(sb: &mut Sandbox) {
    let (at, mut columns) = sb.find_row("p4-plan", near);
    columns[3] = STOP_ID.to_string();
    sb.set_top2("p4-plan", at, &columns);
    sb.engine_says("p4-plan", |ids| ids.truncate(at));
}

fn stop_late(sb: &mut Sandbox) {
    let (at, _) = sb.find_row("p8-translation", near);
    sb.reference_ends("p8-translation", at, 2.0);
}

fn keep_cells(sb: &mut Sandbox, keep: impl Fn(usize, &str) -> bool) {
    let mut index = 0..;
    sb.cells
        .retain(|c| keep(index.next().expect("an index"), c));
}

const fn unedited(member: &'static str, held: &'static str) -> Case {
    ("unedited replay", member, |_| {}, Green(held))
}

/// What holds for every member, whatever its texts and its kind of reference.
const EVERY_MEMBER: &[(&str, Change, Want)] = &[
    (
        "offset above",
        |s| s.shift_nll(|_| 0.02),
        Red("outside +/-"),
    ),
    (
        "offset below",
        |s| s.shift_nll(|_| -0.02),
        Red("outside +/-"),
    ),
    // alternating signs: a mean near zero under a spread the sample cannot resolve
    (
        "underpowered",
        |s| s.shift_nll(alternating(1.0)),
        Red("underpowered dNLL"),
    ),
    (
        "short nll",
        |s| drop_last_line(&s.refs("w09-law.nll")),
        Red("short fixture"),
    ),
    (
        "engine row missing",
        |s| drop_last_line(&s.run("w10-data.nll")),
        Red("w10-data: rows ref="),
    ),
    (
        "text edited after scoring",
        |s| edit(&s.fixture("w03-math.txt"), |b| format!("{b}edited\n")),
        Red("another text"),
    ),
    (
        "wrong execution header",
        |s| {
            replace(&s.refs("w02-code.nll"), "execution=", "execution=chunked ");
        },
        Red("wrong header"),
    ),
    (
        "one window dropped",
        |s| keep_cells(s, |i, _| i != 23),
        Red("debug subset: "),
    ),
];

const CASES: &[Case] = &[
    unedited(MOE, "40 windows and 8 greedy prompts held"),
    unedited(SIB, "24 windows and 0 greedy prompts held"),
    (
        "missing window text",
        MOE,
        |s| remove(&s.fixture("w07-science.txt")),
        Red("missing ['w07']"),
    ),
    (
        "missing window reference",
        MOE,
        |s| remove(&s.refs("w40-data.nll")),
        Red("missing ['w40-data']"),
    ),
    (
        "missing prompt reference",
        MOE,
        |s| remove(&s.refs("p3-story.top2")),
        Red("missing ['p3-story']"),
    ),
    (
        "extra window text",
        MOE,
        |s| write(&s.fixture("w41-genre.txt"), "x\n"),
        Red("duplicate ['w41']"),
    ),
    (
        "extra window reference",
        SIB,
        |s| copy(&s.refs("w24-history.nll"), &s.refs("w25-dialogue.nll")),
        Red("duplicate ['w25-dialogue']"),
    ),
    (
        "duplicate window number",
        MOE,
        |s| write(&s.fixture("w05-other.txt"), "x\n"),
        Red("duplicate ['w05']"),
    ),
    (
        "duplicate window text",
        MOE,
        |s| {
            copy(&s.fixture("w05-dialogue.txt"), &s.fixture("w06-howto.txt"));
        },
        Red("duplicate fixture"),
    ),
    (
        "short greedy ids",
        MOE,
        |s| drop_last_line(&s.refs("p2-explanation.ids")),
        Red("malformed fixture"),
    ),
    (
        "short greedy ids and margins",
        MOE,
        |s| {
            drop_last_line(&s.refs("p2-explanation.ids"));
            drop_last_line(&s.refs("p2-explanation.top2"));
        },
        Red("short fixture"),
    ),
    (
        "wrong revision",
        MOE,
        |s| replace(&s.refs("w01-narrative.ids"), "96ea0a85", "96ea0a86"),
        Red("names revision"),
    ),
    (
        "wrong arithmetic header",
        SIB,
        |s| {
            replace(
                &s.refs("w01-narrative.nll"),
                "expert_arithmetic=",
                "expert_arithmetic=bf16 ",
            );
        },
        Red("wrong header"),
    ),
    (
        "wrong pipeline",
        MOE,
        |s| replace(&s.refs("p1-coding.top2"), "pipeline=fp32", "pipeline=bf16"),
        Red("wrong header"),
    ),
    (
        "no pipeline line",
        MOE,
        |s| drop_lines(&s.refs("w02-code.nll"), "pipeline="),
        Red("wrong header"),
    ),
    (
        "a control run as reference",
        MOE,
        |s| {
            replace(
                &s.refs("w04-history.ids"),
                "# PROVENANCE=",
                "# PROVENANCE=noise-floor CONTROL, ",
            );
        },
        Red("wrong header"),
    ),
    (
        "a second column",
        MOE,
        |s| {
            edit(&s.refs("w05-dialogue.nll"), |b| {
                let widen = |l: &str| match l.starts_with('#') {
                    true => l.to_string(),
                    false => format!("7 {l}"),
                };
                unlines(b.lines().map(widen))
            });
        },
        Red("malformed row"),
    ),
    (
        "reference names no text hash",
        SIB,
        |s| drop_lines(&s.refs("w03-math.nll"), "corpus="),
        Red("another text"),
    ),
    (
        "split above the margin bound",
        MOE,
        |s| split_where(s, |c| !near(c)),
        Red("where the reference margin is"),
    ),
    (
        "split below the margin bound",
        MOE,
        |s| split_where(s, |c| margin(c) < BOUND),
        Green("split at position"),
    ),
    (
        "split on the margin bound",
        MOE,
        split_on_the_bound,
        Green("reference margin 1.125000"),
    ),
    (
        "early stop, clear margin",
        MOE,
        |s| stop_early(s, |c| !near(c)),
        Red("where the reference margin is"),
    ),
    (
        "early stop, runner-up no stop id",
        MOE,
        |s| stop_early(s, |c| near(c) && c[3] != STOP_ID && c[3] != "248044"),
        Red("is no stop id"),
    ),
    (
        "early stop, runner-up a stop id",
        MOE,
        stop_early_on_a_stop_runner_up,
        Green("engine end, reference margin"),
    ),
    (
        "engine stops late",
        MOE,
        stop_late,
        Red("where the reference margin is 2.000000"),
    ),
    (
        "prompt ids differ",
        MOE,
        |s| {
            replace(
                &s.run("p5-comparison.ids"),
                "# prompt-ids ",
                "# prompt-ids 7 ",
            )
        },
        Red("prompt ids differ"),
    ),
    (
        "no prompt scored",
        MOE,
        |s| keep_cells(s, |_, c| c.starts_with('w')),
        Red("debug subset: 40 of 48"),
    ),
    (
        "one window scored",
        MOE,
        |s| keep_cells(s, |i, c| i == 0 || c.starts_with('p')),
        Red("debug subset: 9 of 48"),
    ),
];

/// Why the case did not come out as the table says, if it did not.
fn judge(tag: usize, &(name, member, change, want): &Case) -> Option<String> {
    let mut sb = match member {
        GLM => forced::sandbox(tag),
        _ => Sandbox::new(tag, member),
    };
    change(&mut sb);
    let out = sb.score();
    let (code, fragment, said) = match want {
        Green(fragment) => (0, fragment, &out.stdout),
        Red(fragment) => (1, fragment, &out.stderr),
    };
    let held = out.status.code() == Some(code) && String::from_utf8_lossy(said).contains(fragment);
    (!held).then(|| {
        let err = String::from_utf8_lossy(&out.stderr);
        format!(
            "{name} ({member}): want exit {code} with {fragment:?}, got {}:\n{err}",
            out.status
        )
    })
}

#[test]
fn the_scorer_holds_its_predicates() {
    let shared = EVERY_MEMBER.iter().flat_map(|&(name, change, want)| {
        [MOE, SIB, GLM].map(|member| (name, member, change, want))
    });
    let own = CASES.iter().chain(forced::CASES).copied();
    let cases: Vec<Case> = shared.chain(own).collect();
    let verdicts: Vec<Option<String>> = std::thread::scope(|scope| {
        let running: Vec<_> = cases
            .iter()
            .enumerate()
            .map(|(tag, case)| scope.spawn(move || judge(tag, case)))
            .collect();
        running
            .into_iter()
            .map(|t| t.join().expect("a case panicked"))
            .collect()
    });
    let examined = verdicts.len();
    assert!(
        examined > 0 && examined == cases.len(),
        "examined {examined} cases"
    );
    let wrong: Vec<String> = verdicts.into_iter().flatten().collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
