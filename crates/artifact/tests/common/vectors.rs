//! The gold-vector plumbing shared by `v4_encoding_gold.rs` and `v41_encoding_gold.rs`: locate a
//! checkpoint's `encoding/tests/` folder and read its `(input, output)` pairs.
//!
//! Moved here from `v4_encoding_gold.rs` (2026-12-09) when the V4.1 gold suite became its
//! second caller — that file's port note had named exactly this trigger ("move it out when …
//! arrive; a shared helper with one caller is the shape that rots"), and jscpd would have
//! refused the copy anyway.

use rivoli_artifact::v4_encoding::{ParsedMessage, ParsedToolCall, ThinkingMode};
use serde_json::Value;

/// Where one checkpoint lives: the env var that points a suite at it, and the path it defaults
/// to when the variable is unset.
pub struct Checkpoint {
    pub var: &'static str,
    pub default: &'static str,
    /// The `encoding/` script the module under test ports — the probe [`Vectors::open`] uses,
    /// so a checkpoint missing it fails on the half that is missing rather than later.
    pub script: &'static str,
}

impl Checkpoint {
    /// The checkpoint directory, or `None` when this machine has none.
    ///
    /// **An explicitly-set variable that does not resolve is a failure, not a skip.** libtest
    /// captures stderr on passing tests, so an `eprintln!` skip is invisible in a green run:
    /// someone who pointed this at a checkpoint and got all-pass would have no way to tell the
    /// ground-truth cases never ran. The default path still skips, because a machine without
    /// the checkpoint is the ordinary case.
    ///
    /// `probe` is a file that must exist inside it — the caller names what it actually needs —
    /// so a directory holding half a checkpoint fails on the half that is missing rather than
    /// later and elsewhere.
    pub fn dir(&self, probe: &str) -> Option<String> {
        let named = std::env::var(self.var).ok();
        let dir = named.clone().unwrap_or_else(|| self.default.into());
        if std::fs::metadata(format!("{dir}/{probe}")).is_ok() {
            return Some(dir);
        }
        assert!(
            named.is_none(),
            "{}={dir} has no {probe} — refusing to pass by skipping",
            self.var
        );
        eprintln!("SKIP: no checkpoint at {dir} (set {})", self.var);
        None
    }
}

/// A checkpoint's `encoding/tests/` folder — the `(input, output)` pairs, located once.
///
/// A type rather than functions that each take a `dir: &str`: the directory is one fact,
/// threading it through every helper made three quarters of a module's arguments strings, and
/// the code-health gate scores exactly that ratio.
pub struct Vectors {
    dir: String,
}

impl Vectors {
    /// The checkpoint's `encoding/` folder, or `None` when this machine has no checkpoint.
    pub fn open(at: &Checkpoint) -> Option<Self> {
        at.dir(&format!("encoding/{}", at.script)).map(|dir| Self {
            dir: format!("{dir}/encoding"),
        })
    }

    /// `test_input_{n}.json` (`output == false`) or `test_output_{n}.txt`.
    fn read(&self, n: u8, output: bool) -> String {
        let name = if output {
            format!("test_output_{n}.txt")
        } else {
            format!("test_input_{n}.json")
        };
        let path = format!("{}/tests/{name}", self.dir);
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    pub fn input(&self, n: u8) -> Value {
        serde_json::from_str(&self.read(n, false)).unwrap()
    }

    /// Encode vector `n`'s input with `encode` and diff it against its gold, handing the prompt
    /// back.
    pub fn check(&self, n: u8, encode: impl FnOnce(Value) -> String) -> String {
        let got = encode(self.input(n));
        assert_eq!(got, self.read(n, true), "test_output_{n}.txt mismatch");
        got
    }
}

/// The reference's own round trip on vector 1 (both checkpoints ship the same weather case):
/// slice the two thinking-mode assistant turns back out of the prompt just built and parse them
/// with `parse`. This is what proves encode and parse are inverse — a parser tested only on
/// hand-written strings can agree with a wrong encoder. Returns the first turn's reasoning,
/// the one sentence the two checkpoints' vectors word differently, for the caller to pin.
pub fn case_1_round_trip(
    prompt: &str,
    parse: fn(&str, ThinkingMode) -> anyhow::Result<ParsedMessage>,
) -> String {
    let turns = assistant_turns(prompt);
    assert_eq!(turns.len(), 2, "{prompt:?}");
    let tc = parse(turns[0], ThinkingMode::Thinking).unwrap();
    assert_eq!(tc.content, "");
    assert_eq!(
        tc.tool_calls,
        vec![ParsedToolCall {
            name: "get_weather".into(),
            arguments: r#"{"location": "Beijing", "unit": "celsius"}"#.into(),
        }]
    );
    let fin = parse(turns[1], ThinkingMode::Thinking).unwrap();
    assert_eq!(
        fin.reasoning_content,
        "Got the weather data. Let me format a nice response."
    );
    assert!(fin.content.contains("22°C"), "{:?}", fin.content);
    assert!(fin.tool_calls.is_empty());
    tc.reasoning_content
}

/// Every completion-shaped span of `prompt`: after a thinking-mode assistant prefix, up to
/// the next user turn or the end.
pub fn assistant_turns(prompt: &str) -> Vec<&str> {
    const MARKER: &str = "<｜Assistant｜><think>";
    prompt
        .split(MARKER)
        .skip(1)
        .map(|turn| turn.split("<｜User｜>").next().unwrap_or(turn))
        .collect()
}
