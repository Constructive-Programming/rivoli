//! The arming switches of the live cells — the halves of a gate that need a checkpoint or an
//! artifact this repository does not vendor. One owner for the two rules every such cell
//! carries: an absent source is a VISIBLE skip that a REQUIRED switch turns into a failure, and
//! a source that was named but does not hold what the cell reads is a failure, never a skip.
//! Callers: `qwen_template.rs` (the id pin), `qwen4_moe_pins.rs` (the source half), `vectors.rs`
//! (the gold-vector checkpoints) and the engine's `qwen_prefill.rs` (the converted artifact).

use std::io::Write;
use std::path::Path;

/// The skip path of `what`: `source_var` is unset, so `not_examined` was not looked at. Fails
/// when `required_var` says the cell had to run; otherwise says how big the hole is.
///
/// **The REQUIRED switch is read by VALUE, not by existence.** `crates/cli/tests/codescene.rs`
/// became `is_some_and(|v| !v.is_empty())` in commit `051a291` for exactly this: a GitHub Actions
/// `env:` expression that evaluates to `''` still SETS the variable, and run 33383324860 armed a
/// REQUIRED mode nobody had configured.
///
/// **The notice is written to the `Stderr` HANDLE, not through `eprintln!`.** libtest's output
/// capture is consulted by the print macros and not by a direct handle write, so this line is
/// visible in a plain `cargo test` run where the macro's is not. Measured 2026-09-01 on rustc
/// 1.96.0, one passing test emitting both forms: without `--nocapture` the macro line appears 0
/// times and the handle line once; with it, both. A printed skip still depends on somebody
/// reading the run, which is why the REQUIRED form exists.
pub fn skip_unless_required(what: &str, source_var: &str, required_var: &str, not_examined: &str) {
    let required = std::env::var_os(required_var).is_some_and(|v| !v.is_empty());
    assert!(
        !required,
        "{what} REQUIRED but did not run: {source_var} is unset, so \
         {not_examined} were NOT examined"
    );
    let _ = writeln!(
        std::io::stderr(),
        "SKIP {what}: {source_var} unset — {not_examined} NOT examined (set {required_var}=1 to \
         make this a failure)"
    );
}

/// `var` named `dir`, so `dir` must hold `probe` — the file the caller actually reads.
///
/// **An explicitly-set variable that does not resolve is a failure, not a skip**: someone who
/// pointed a suite at a directory and got all-pass would have no way to tell that nothing was
/// compared. The probe is the caller's, so a directory holding half a source fails on the half
/// that is missing rather than later and elsewhere.
pub fn require_probe(var: &str, dir: &Path, probe: &str) {
    assert!(
        dir.join(probe).exists(),
        "{var}={} has no {probe} — refusing to pass by skipping",
        dir.display()
    );
}
