//! `v4_encoding`'s V4.1 dialect against the five gold vectors the DeepSeek-V4.1-Flash
//! checkpoint ships in `encoding/tests/`, byte-for-byte.
//!
//! The V4 suite's argument (`v4_encoding_gold.rs`) carries over verbatim: a wrongly-framed
//! prompt still produces fluent text, so nothing downstream can catch one, and the checkpoint's
//! own `encoding/test_encoding.py` is the executable specification this file runs against the
//! Rust port. Read from the checkpoint, never vendored, so a failing port cannot be made to
//! pass by editing the gold.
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
//! Host-only: two JSON files and a 19 MB vocab, no device.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::{
    tokenizer::Tokenizer,
    v4_encoding::{
        Dialect, EffortBudget, EncodeOpts, ThinkingMode, encode_messages, messages_from_openai_v41,
        parse_v41_completion_text,
    },
};
use serde_json::Value;

mod common;
use common::vectors::{Checkpoint, Vectors, case_1_round_trip};

/// The checkpoint. Its default is the cold-storage copy, which is where this machine keeps it;
/// `RIVOLI_V41_SRC` points elsewhere, and an explicit value that does not resolve FAILS.
const V41: Checkpoint = Checkpoint {
    var: "RIVOLI_V41_SRC",
    default: "/swarm/storage/ai/rivoli/deepseek-v4.1-flash-1017",
    script: "encoding.py",
};

fn vectors() -> Option<Vectors> {
    Vectors::open(&V41)
}

/// `load_cases` + `encode_case`, the reference harness: a bare array is the messages; an object
/// may carry `tools` (attached to `messages[0]`, the harness's own setup), `thinking_mode`
/// (default `"chat"`) and `reasoning_effort` (default `"high"`, an alias or an int).
fn encode(case: Value) -> String {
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
    v.check(n, encode)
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
