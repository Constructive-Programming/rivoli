//! `v4_encoding`'s V4.1 dialect against the five gold vectors the DeepSeek-V4.1-Flash-1214
//! checkpoint ships in `encoding/tests/`, byte-for-byte, and against the token ids its own
//! `tokenize_prompt` produces (`v41-tokenize-cases.json`, vendored with its driver).
//!
//! The V4 suite's argument (`v4_encoding_gold.rs`) carries over verbatim: a wrongly-framed
//! prompt still produces fluent text, so nothing downstream can catch one, and the checkpoint's
//! own `encoding/test_encoding.py` is the executable specification this file runs against the
//! Rust port. The five text vectors are read from the checkpoint, never vendored, so a failing
//! port cannot be made to pass by editing them. The token ids ARE vendored (the reference needs
//! Python to produce them); the gate checks the live `tokenizer.json`, `encoding.py` and the five
//! vendored inputs against the fixture's recorded hashes, so they cannot drift unnoticed.
//!
//! **Why a second suite rather than a second checkpoint in the first.** V4.1's `encoding.py`
//! is "fully self-contained … no dependency on encoding_dsv4" — a different script with a
//! different probe file (`encoding/encoding.py`), five vectors where V4 shipped four, and a
//! different default thinking mode in its own harness (`encode_case(case, thinking_mode="chat")`
//! — a case without `thinking_mode` is CHAT there, where V4's harness passed the mode per test).
//!
//! **Red proof (P7), observed 2026-12-09** before the dialect existed: this suite, with
//! `encode` below calling the V4 rendering (`messages_from_openai` + `EncodeOpts::new`), ran
//! 0 passed / 6 failed — all five vectors as rendering mismatches against their gold (no
//! `<｜System｜>` token, unspaced DSML tags, V4's effort line, and V4's image placeholder in
//! vector 5), and the EOS assertion read `[]` before the `tokenizer_config.json` fallback.
//! 6/6 green after the dialect landed.
//!
//! Host-only: the checkpoint's JSON vectors, the vendored id fixture and a 19 MB vocab, no
//! device.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::{
    tokenizer::Tokenizer,
    v4_encoding::{
        Dialect, EffortBudget, EncodeOpts, Prompt, ThinkingMode, encode_messages,
        messages_from_openai_v41, parse_v41_completion_text,
    },
};
use serde_json::Value;

mod common;
use common::vectors::{Checkpoint, Vectors, case_1_round_trip};

/// The checkpoint. Its default is the cold-storage copy of 1214, which this machine always
/// keeps (1017's text vectors are byte-identical, but only 1214 ships `tokenize_prompt`);
/// `RIVOLI_V41_SRC` points elsewhere, and an explicit value that does not resolve FAILS.
const V41: Checkpoint = Checkpoint {
    var: "RIVOLI_V41_SRC",
    default: "/swarm/storage/ai/rivoli/deepseek-v4.1-flash-1214",
    script: "encoding.py",
};

fn vectors() -> Option<Vectors> {
    Vectors::open(&V41)
}

/// `load_cases` + `encode_case`, the reference harness: a bare array is the messages; an object
/// may carry `tools` (attached to `messages[0]`, the harness's own setup), `thinking_mode`
/// (default `"chat"`) and `reasoning_effort` (default `"high"`, an alias or an int).
fn encode(case: Value) -> Prompt {
    let (mut messages, mode, effort) = match &case {
        Value::Array(m) => (m.clone(), None, None),
        obj => (
            obj["messages"].as_array().unwrap().clone(),
            obj.get("thinking_mode").and_then(Value::as_str),
            obj.get("reasoning_effort"),
        ),
    };
    if let Some(tools) = case.get("tools") {
        messages[0]["tools"] = tools.clone();
    }
    let thinking = match mode {
        Some("thinking") => ThinkingMode::Thinking,
        None | Some("chat") => ThinkingMode::Chat,
        Some(other) => panic!("thinking_mode {other:?}"),
    };
    let budget = match effort {
        None => EffortBudget::default(),
        Some(Value::String(s)) => EffortBudget::from_alias(s).unwrap(),
        Some(n) => EffortBudget::new(u8::try_from(n.as_u64().unwrap()).unwrap()).unwrap(),
    };
    let opts = EncodeOpts {
        dialect: Dialect::V41(budget),
        ..EncodeOpts::new(thinking)
    };
    encode_messages(messages_from_openai_v41(messages).unwrap(), &opts).unwrap()
}

fn check(v: &Vectors, n: u8) -> String {
    v.check(n, |case| encode(case).into_string())
}

/// Case 1 — thinking with tools, so `drop_thinking` is off and both assistant turns keep their
/// reasoning; spaced DSML on the call; the effort line behind `<｜System｜>`. Plus the
/// reference's own round trip: the two assistant spans parse back with the V4.1 parser.
#[test]
fn case_1_thinking_with_tools_round_trips() {
    let Some(v) = vectors() else { return };
    assert_eq!(
        case_1_round_trip(&check(&v, 1), parse_v41_completion_text),
        "The user wants the weather in Beijing. I should call get_weather."
    );
}

/// Case 2 — a bare array, so CHAT mode: every assistant turn opens on `</think>`.
#[test]
fn case_2_chat_multi_turn() {
    let Some(v) = vectors() else { return };
    check(&v, 2);
}

/// Case 3 — a leading system, a `latest_reminder`, then a SECOND system carrying the tools:
/// the mid-conversation `<｜System｜>` V4 did not have.
#[test]
fn case_3_mid_conversation_system_with_tools() {
    let Some(v) = vectors() else { return };
    check(&v, 3);
}

/// Case 4 — chat mode with the `action` quick-instruction task.
#[test]
fn case_4_quick_instruction_task() {
    let Some(v) = vectors() else { return };
    check(&v, 4);
}

/// Case 5 — thinking at `"max"` (budget 100) with two `image_url` blocks interleaved in a user
/// turn's text: each becomes `<｜deepseek_image｜>`, joined by blank lines.
#[test]
fn case_5_images_and_max_effort() {
    let Some(v) = vectors() else { return };
    check(&v, 5);
}

/// The V4.1 framing tokens are single ids in the checkpoint's own vocabulary, and the spaced
/// DSML tag names are NOT — ` calls` is ordinary text after the bare `｜DSML｜` token, which is
/// why the space is a byte the model must emit and the parser must see.
///
/// Also the EOS fallback: this checkpoint ships NO `generation_config.json`, so the stop id
/// must come from `tokenizer_config.json`'s `eos_token` — without it decode never stops (the
/// live serve request that ran to its budget past `<｜end▁of▁sentence｜>`, 2026-12-09).
#[test]
fn v41_tokens_survive_the_tokenizer_and_eos_resolves() {
    let Some(dir) = V41.dir("tokenizer.json") else {
        return;
    };
    let tok = Tokenizer::load(&dir).unwrap();
    // Ids from the checkpoint's `tokenizer.json` `added_tokens`, read 2026-12-09.
    for (text, id) in [
        ("<｜System｜>", 128799_u32),
        ("｜DSML｜", 128825),
        ("<｜deepseek_image｜>", 129264),
        ("<｜end▁of▁sentence｜>", 1),
    ] {
        assert_eq!(tok.encode(text).unwrap(), vec![id], "{text} alone");
    }
    let calls = tok.encode("<｜DSML｜ calls>").unwrap();
    assert!(calls.contains(&128825), "{calls:?}");
    assert!(
        calls.len() > 2,
        "` calls>` must be ordinary text: {calls:?}"
    );
    assert_eq!(
        tok.eos,
        vec![1],
        "EOS must resolve from tokenizer_config.json"
    );
}

/// 1214's `tokenize_prompt` ids, vendored by `v41_tokenize_driver.py` beside this file: the
/// checkpoint's own `encode_messages` + `tokenize_prompt`, run over the five shipped vectors and
/// cases that put control-token text in every field the template renders.
const TOKENIZE_CASES: &str = include_str!("v41-tokenize-cases.json");

#[derive(serde::Deserialize)]
struct Fixture {
    provenance: Provenance,
    cases: Vec<Case>,
}

#[derive(serde::Deserialize)]
struct Provenance {
    revision: String,
    fnv1a64: std::collections::BTreeMap<String, u64>,
}

#[derive(serde::Deserialize)]
struct Case {
    name: String,
    input: Value,
    text: String,
    ids: Vec<u32>,
    /// The whole-string `encode(text)`: what a renderer that loses the special spans yields.
    plain_ids: Vec<u32>,
}

/// How many cases have `ids != plain_ids` (`DIFFER`), and how many agree (`AGREE`) — the driver
/// declares which is which and refuses to write a fixture that disagrees. Pinned exactly, so a
/// regenerated fixture whose marker cases collapsed to agreement cannot stay green on one.
const DIFFER: usize = 10;
const AGREE: usize = 6;

/// The snapshot files the ids depend on, all of which the fixture must hash: a fixture that
/// dropped one would otherwise skip its drift check silently.
const HASHED: [&str; 7] = [
    "encoding/encoding.py",
    "encoding/tests/test_input_1.json",
    "encoding/tests/test_input_2.json",
    "encoding/tests/test_input_3.json",
    "encoding/tests/test_input_4.json",
    "encoding/tests/test_input_5.json",
    "tokenizer.json",
];

/// Every case's ids through the production path — the span-carrying render and
/// `Tokenizer::encode_prompt` — equal the reference's `tokenize_prompt` ids, on a population
/// where ten cases' ids differ from a whole-string encode (so a renderer that loses the spans
/// fails here) and six agree. Red-proofed in `docs/measurement/gate-red-proofs.md` §34: in its
/// first form this test asserted the whole-string ids on every case.
#[test]
fn prompt_ids_match_the_reference_tokenize_prompt() {
    let Some(dir) = V41.dir("tokenizer.json") else {
        return;
    };
    let fx: Fixture = serde_json::from_str(TOKENIZE_CASES).unwrap();
    let revision = std::fs::read_to_string(format!("{dir}/REVISION")).unwrap();
    assert_eq!(
        revision.trim(),
        fx.provenance.revision,
        "fixture is for another snapshot"
    );
    assert!(fx.provenance.fnv1a64.keys().eq(HASHED), "hashed files");
    for (rel, want) in &fx.provenance.fnv1a64 {
        let bytes = std::fs::read(format!("{dir}/{rel}")).unwrap();
        assert_eq!(
            rivoli_core::hash::fnv1a(&bytes),
            *want,
            "{dir}/{rel} is not the file the ids came from"
        );
    }
    let tok = Tokenizer::load(&dir).unwrap();
    for c in &fx.cases {
        let prompt = encode(c.input.clone());
        assert_eq!(prompt.as_str(), c.text, "{}: rendered text", c.name);
        assert_eq!(
            tok.encode_prompt(&prompt).unwrap(),
            c.ids,
            "{}: ids",
            c.name
        );
    }
    let differ = fx.cases.iter().filter(|c| c.ids != c.plain_ids).count();
    println!("tokenize_prompt cases: {differ} differ from the whole-string encode");
    assert_eq!(
        differ, DIFFER,
        "cases whose ids differ from the whole-string encode"
    );
    assert_eq!(fx.cases.len() - differ, AGREE, "cases whose ids agree");
}
