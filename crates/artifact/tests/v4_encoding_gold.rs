//! `v4_encoding` against the four gold vectors the DeepSeek-V4-Flash checkpoint ships in
//! `encoding/tests/`, byte-for-byte.
//!
//! **This is the only test in the tree that can catch a wrongly-framed V4 prompt.** Nothing
//! downstream can: a prompt with the wrong turn markers still produces fluent text, and this
//! repo already lost months to exactly that on GLM's side (`encode_chat_turns` drifted onto
//! GLM-4's `<|role|>\n` framing and every benchmark before 2026-08-01 was measured off
//! template). The checkpoint's own `test_encoding_dsv4.py` is the executable specification;
//! this file is that specification, run against the Rust port.
//!
//! The gold is read from the checkpoint rather than copied into `tests/`, deliberately: a
//! vendored copy can be edited to make a failing port pass, and the whole value here is that
//! it cannot be. The unit tests inside `crates/artifact/src/v4_encoding/tests/` cover the paths
//! these four vectors miss and are hermetic, so a machine without the checkpoint is not left
//! with nothing.
//!
//! > **PORT NOTE 2026-08-16.** The reference splits this file's `RIVOLI_V4_SRC` lookup into
//! > `tests/common/f4_artifact_dir.rs`, shared with four `.f4` loading suites that do not exist
//! > in this tree yet. It is inlined here as [`checkpoint`] rather than added to
//! > `crates/artifact/tests/` with one caller, and the RULE it carries travelled with it: an
//! > explicitly-set env var that does not resolve is a FAILURE, not a skip. Move it out when
//! > the loading suites arrive; a shared helper with one caller is the shape that rots.
//! >
//! > **MOVED 2026-12-09.** The second caller arrived as `v41_encoding_gold.rs` rather than as
//! > a loading suite; the lookup and the vector reader now live in `tests/common/vectors.rs`
//! > ([`Checkpoint::dir`] carries the rule), and `checkpoint` above names the old inline form.
//!
//! Host-only: two JSON files and a 19 MB vocab, no device.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use common::vectors::{Checkpoint, Vectors, assistant_turns, case_1_round_trip};
use rivoli_artifact::tokenizer::Tokenizer;
use rivoli_artifact::v4_encoding::{
    EncodeOpts, ThinkingMode, encode_messages, messages_from_openai,
    parse_message_from_completion_text,
};

/// The env var that points this suite at a checkpoint, and the path it defaults to. The
/// explicit-but-unresolved-is-a-FAILURE rule lives with [`Checkpoint::dir`].
const V4: Checkpoint = Checkpoint {
    var: "RIVOLI_V4_SRC",
    default: "/var/db/rivoli/deepseek-v4-flash-0731",
    script: "encoding_dsv4.py",
};

fn vectors() -> Option<Vectors> {
    Vectors::open(&V4)
}

/// Encode `test_input_{n}.json` and diff against `test_output_{n}.txt`. A case that is an
/// object carries `tools`, and `messages[0]["tools"] = tools` is the reference test's own
/// setup, not ours.
fn check(v: &Vectors, n: u8, thinking: ThinkingMode) -> String {
    v.check(n, |case| {
        let mut messages = case
            .get("messages")
            .unwrap_or(&case)
            .as_array()
            .unwrap()
            .clone();
        if let Some(tools) = case.get("tools") {
            messages[0]["tools"] = tools.clone();
        }
        let msgs = messages_from_openai(&messages).unwrap();
        encode_messages(msgs, &EncodeOpts::new(thinking))
            .unwrap()
            .into_string()
    })
}

/// Case 1 — thinking mode with tools: tool schemas in the system turn, a DSML tool call, a
/// tool result merged into a following user turn.
#[test]
fn case_1_thinking_with_tools() {
    let Some(v) = vectors() else { return };
    let prompt = check(&v, 1, ThinkingMode::Thinking);
    assert_eq!(
        case_1_round_trip(&prompt, parse_message_from_completion_text),
        "The user wants to know the weather in Beijing. I should use the get_weather tool."
    );
}

/// Case 2 — thinking without tools: `drop_thinking` strips the earlier turn's reasoning.
#[test]
fn case_2_thinking_without_tools() {
    let Some(v) = vectors() else { return };
    let prompt = check(&v, 2, ThinkingMode::Thinking);

    let turns = assistant_turns(&prompt);
    let parsed =
        parse_message_from_completion_text(turns[turns.len() - 1], ThinkingMode::Thinking).unwrap();
    assert_eq!(
        parsed.reasoning_content,
        "The user asks about the capital of France. It is Paris."
    );
    assert_eq!(parsed.content, "The capital of France is Paris.");
    assert!(parsed.tool_calls.is_empty());
    // The load-bearing half of `drop_thinking`: the FIRST turn's reasoning is gone.
    assert!(!prompt.contains("The user said hello"));
}

/// Case 3 — interleaved thinking + search: a `developer` turn carrying tools, a
/// `latest_reminder`, and CJK content that must survive `ensure_ascii=False` unescaped.
#[test]
fn case_3_developer_tools_and_reminder() {
    let Some(v) = vectors() else { return };
    check(&v, 3, ThinkingMode::Thinking);
}

/// Case 4 — chat mode with a quick-instruction `action` task and a `latest_reminder`.
#[test]
fn case_4_quick_instruction_task() {
    let Some(v) = vectors() else { return };
    check(&v, 4, ThinkingMode::Chat);
}

/// Every framing token must tokenize to ONE id.
///
/// `v4_encoding` produces a STRING, unlike GLM's `encode_chat_turns` which assembles ids — so
/// the whole port rests on the `tokenizers` crate splitting on `added_tokens` inside ordinary
/// text. If it did not, `<｜User｜>` would encode as a handful of byte-BPE pieces the model has
/// never seen in that position, the prompt would be off template, and the output would still be
/// fluent. That is precisely the silent failure this module exists to prevent, so it gets its
/// own gate rather than an assumption in a comment.
///
/// Host-only: `Tokenizer::load` reads two JSON files and touches no device.
#[test]
fn special_tokens_survive_the_tokenizer() {
    // The CHECKPOINT's own tokenizer, not a converted artifact's. `convert_v4` copies
    // `tokenizer.json` and `generation_config.json` verbatim, so the two are the same bytes —
    // and reading the source means this gate does not need a 10 GB artifact to have been built.
    let Some(dir) = V4.dir("tokenizer.json") else {
        return;
    };
    let tok = Tokenizer::load(&dir).unwrap();

    // Ids from the checkpoint's own `tokenizer.json` `added_tokens`, read 2026-08-05.
    for (text, id) in [
        ("<｜begin▁of▁sentence｜>", 0_u32),
        ("<｜end▁of▁sentence｜>", 1),
        ("<｜User｜>", 128803),
        ("<｜Assistant｜>", 128804),
        ("<think>", 128821),
        ("</think>", 128822),
        ("｜DSML｜", 128825),
        ("<｜latest_reminder｜>", 128828),
        ("<｜action｜>", 128829),
        ("<｜title｜>", 128836),
    ] {
        assert_eq!(tok.encode(text).unwrap(), vec![id], "{text} alone");
    }

    // …and in context, which is the case that actually matters: a token glued to prose on
    // both sides must still come out whole. Filtering rather than `contains` so ORDER and
    // multiplicity are pinned too — a tokenizer that emitted `<｜User｜>` twice, or after
    // `<｜Assistant｜>`, would satisfy a containment check and still be off template.
    let ids = tok
        .encode("<｜begin▁of▁sentence｜>S<｜User｜>hi<｜Assistant｜><think>")
        .unwrap();
    let framing = [0_u32, 128803, 128804, 128821];
    let got: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|i| framing.contains(i))
        .collect();
    assert_eq!(got, framing, "{ids:?}");
    // `<tool_result>` is deliberately NOT an added token — the reference emits it from a
    // plain string template, so it must tokenize as several ordinary pieces.
    assert!(tok.encode("<tool_result>").unwrap().len() > 1);
}
