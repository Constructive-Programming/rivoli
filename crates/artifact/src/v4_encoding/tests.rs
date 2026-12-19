//! Every byte expectation under this module was produced by RUNNING the checkpoint's
//! `encoding/encoding.py` (DeepSeek-V4.1-Flash-1214, sha256 `bd194ea0…c5487f`) on the same
//! OpenAI-shaped input the test feeds rivoli, never by reading its README. Rivoli's side goes
//! through [`messages_from_openai_v41`], the boundary `serve` calls, so the image pre-pass the
//! reference runs inside `encode_messages` is on both sides. To regenerate one, from a scratch
//! directory (not the checkpoint's, so `-I` holds):
//!
//! ```text
//! python3 -I -c 'import sys
//! sys.path.insert(0, "/var/db/rivoli/deepseek-v4.1-flash-1214/encoding")
//! from encoding import encode_messages as e; print(repr(e([...], thinking_mode="thinking")))'
//! ```
//!
//! **INSIDE `src/`, not in `crates/artifact/tests/`.** These tests need items the crate does not
//! export: `DSML` is a private const of [`super`] (the header explains why it is the *bare*
//! token), and `python_json` is `pub(crate)` in [`crate::tokenizer`].
//! `crates/artifact/tests/v41_encoding_gold.rs` holds what needs only the public surface — the
//! five gold vectors and the tokenizer gate — and needs the checkpoint on disk, where these are
//! hermetic.
//!
//! Split by what they interrogate: the ENCODER's framing, the BOUNDARY's accept/reject edge, the
//! PARSER, and the V4.1 differences [`super::v41`] numbers.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod boundary;
mod encode;
mod parse;
mod v41;

use super::*;
use anyhow::Result;
use serde_json::{Value, json};

/// `messages` through the production boundary, then `encode_messages(messages, thinking_mode=…)`.
fn prompt(messages: &Value, opts: &EncodeOpts) -> Result<Prompt> {
    encode_messages(
        messages_from_openai_v41(messages.as_array().unwrap().clone())?,
        opts,
    )
}

fn enc(messages: &Value, opts: &EncodeOpts) -> Result<String> {
    prompt(messages, opts).map(Prompt::into_string)
}

fn ok(messages: &Value, opts: &EncodeOpts) -> String {
    enc(messages, opts).unwrap()
}

fn thinking_opts() -> EncodeOpts {
    EncodeOpts::new(ThinkingMode::Thinking)
}

fn chat_opts() -> EncodeOpts {
    EncodeOpts::new(ThinkingMode::Chat)
}

/// One message through the production boundary, alone.
fn boundary(msg: &Value) -> Result<Vec<Message>> {
    messages_from_openai_v41(vec![msg.clone()])
}

/// Shared by the refusal assertions below. `{:#}`: the boundary's refusals arrive under a
/// `message {i}` context.
#[track_caller]
fn assert_refused(e: &anyhow::Error, needle: &str) {
    let e = format!("{e:#}");
    assert!(
        e.contains(needle),
        "expected {needle:?} in the refusal, got {e:?}"
    );
}

/// Assert the BOUNDARY refuses `msg`, and say what it actually said when it does not.
/// `#[track_caller]` so the failure points at the case, not at this line.
#[track_caller]
fn refuses(msg: &Value, needle: &str) {
    assert_refused(&boundary(msg).unwrap_err(), needle);
}

/// The effort line `encoding.py` writes at index 0 of every thinking-mode prompt, at its default
/// budget.
const EFFORT_75: &str = "Reasoning Effort: 75 (range 1-100, the higher the value, the more \
                         thorough the reasoning)\n\n";

/// A thinking-mode prompt at the default budget: BOS, `<｜System｜>`, the effort line, then
/// `rest`.
fn thinking(rest: &str) -> String {
    format!("{BOS}{SYSTEM}{EFFORT_75}{rest}")
}

/// A chat-mode prompt: BOS, then `rest`.
fn chat(rest: &str) -> String {
    format!("{BOS}{rest}")
}

/// One OpenAI `tool_calls` entry; `id: None` omits the key.
fn tool_call(id: Option<&str>, name: &str, arguments: impl Into<Value>) -> Value {
    let mut call =
        json!({"type": "function", "function": {"name": name, "arguments": arguments.into()}});
    if let Some(id) = id {
        call["id"] = json!(id);
    }
    call
}

/// A DSML parameter's value, as written: `Str` is `string="true"` and the text verbatim, `Json`
/// is `string="false"` and the value's JSON text.
#[derive(Clone, Copy)]
enum DsmlValue<'a> {
    Str(&'a str),
    Json(&'a str),
}

use DsmlValue::{Json, Str};

/// One DSML parameter as the encoder writes it and the model emits it.
fn dsml_param(name: &str, value: DsmlValue<'_>) -> String {
    let (is_str, text) = match value {
        Str(t) => (true, t),
        Json(t) => (false, t),
    };
    format!("<{DSML} parameter name=\"{name}\" string=\"{is_str}\">{text}</{DSML} parameter>")
}

/// A DSML calls block, from its leading blank line to `</｜DSML｜ calls>`: one invoke per
/// `(name, params)`, its parameters `\n`-joined.
fn dsml_calls(calls: &[(&str, Vec<String>)]) -> String {
    let invokes: String = calls
        .iter()
        .map(|(name, params)| {
            format!(
                "<{DSML} invoke name=\"{name}\">\n{}\n</{DSML} invoke>\n",
                params.join("\n")
            )
        })
        .collect();
    format!("\n\n<{DSML} calls>\n{invokes}</{DSML} calls>")
}

/// `system "S"`, `user "go"`, then an assistant turn with reasoning `reasoning` making `calls`
/// (OpenAI `tool_calls` entries) — the head the tool-result cases build on. The ids in `calls`
/// are what a later tool result sorts against.
fn calls_conversation(reasoning: &str, calls: Vec<Value>) -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "S"}),
        json!({"role": "user", "content": "go"}),
        json!({"role": "assistant", "content": "", "reasoning_content": reasoning,
               "tool_calls": calls}),
    ]
}

/// A user turn holding `user`, then the assistant turn answering it: opened by `think`, then the
/// DSML block of `calls` (see [`dsml_calls`]), EOS included.
fn calls_prompt(user: &str, think: &str, calls: &[(&str, Vec<String>)]) -> String {
    format!(
        "<｜User｜>{user}<｜Assistant｜>{think}{}{EOS}",
        dsml_calls(calls)
    )
}
