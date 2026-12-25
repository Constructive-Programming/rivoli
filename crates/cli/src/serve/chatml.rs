//! The segment-framed ChatML prompt for one request ([`chatml_prompt`]), and its reply.
//!
//! The finished reply, with a `<think>` prefill, is read back whole by
//! `rivoli_artifact::chatml_reply::parse_reply` into the protocol's reasoning, prose and calls,
//! and the same reply's channels split for the stream.
//!
//! **Text level, by ruling.** Decision D8 of `docs/investigations/qwen4-35b-a3b-port.md` §5
//! (2026-12-14): serve reads every reply from its decoded text, and the checkpoint's own detector
//! is text-level. The parser replaces the sibling's `split_think` + `parse_qwen_tool_calls` pair
//! for this framing rather than sitting beside it: they read the recorded first-party replies
//! differently (a `string`-typed argument, a malformed block, a literal `<|im_end|>`), and a
//! reader that agreed with the record on some rows and the sibling on others would be neither.
//!
//! **The body, not the generation.** The parser reads what `parse_assistant_response_ids` reads,
//! the reply's body ids "including think prefill" (`encoding_qwen4.py:743-748`). The engine
//! generates only what follows the prompt, so the prefill the prompt ended with is written back
//! in front here. Which prefill that was is read from the prompt's own ids by
//! [`leaves_think_open`], never from the request's thinking flag: the first-party mapping closes
//! the block at effort `off` (`encoding_qwen4.py:309-316`) whatever `enable_thinking` said.
//!
//! **Departure: the whole generation is decoded strictly.** The first-party reader decodes only
//! the spans it reads (`encoding_qwen4.py:765-766`) and never the text after the last
//! `</tool_call>`; this decodes everything before parsing. A reply whose calls are complete and
//! whose token budget then cut a character in half after them is therefore refused here, and its
//! calls dropped, where the first-party reader returns them.

use super::Ask;
use super::oai::{TemplateArgs, messages};
use super::reply::{Generation, ReadBack};
use super::tool_calls::{Opener, ParsedCall};
use anyhow::{Result, bail};
use rivoli_artifact::chatml_reply::{Reply, parse_reply};
use rivoli_artifact::chatml_segments::{self, ChatArgs, ChatRequest};
use rivoli_artifact::qwen_encoding::{IM_END, THINK_CLOSE, THINK_OPEN};
use rivoli_artifact::tokenizer::{Tokenizer, segment::Segment};
use serde_json::{Value, json};

/// The raw `messages` array through the checkpoint's own encoder, generation prompt on, as
/// segments rather than a string: a control spelling typed by the user must stay text.
///
/// `args.effort` is not read: [`thinking_options`] takes the thinking fields from the body.
pub fn chatml_prompt(body: &Value, args: TemplateArgs<'_>) -> Result<Vec<Segment>> {
    chatml_segments::encode(&ChatRequest {
        messages: messages(body)?,
        tools: args.tools,
        args: ChatArgs::from_options(&thinking_options(body, args.think))?,
    })
}

/// The encoder's options as the request states them, unparsed, so a value of the wrong type is
/// refused by the encoder rather than read as absent.
///
/// Two rows are the server's. A request that states neither field takes `default`. OpenAI's
/// `"none"`, which the encoder does not know, is thinking off; beside `enable_thinking: true` it
/// is a contradiction, and passes through to be refused.
fn thinking_options(body: &Value, default: bool) -> Value {
    let (enable, effort) = match (&body["enable_thinking"], &body["reasoning_effort"]) {
        (Value::Null, Value::Null) => (json!(default), Value::Null),
        (Value::Null | Value::Bool(false), Value::String(effort)) if effort == "none" => {
            (json!(false), Value::Null)
        }
        (enable, effort) => (enable.clone(), effort.clone()),
    };
    json!({
        "add_generation_prompt": true,
        "enable_thinking": enable,
        "reasoning_effort": effort,
        "preserve_thinking": body["preserve_thinking"],
    })
}

/// Whether the prompt left `<think>` open, from its tail's control ids: `<think>` alone is open,
/// `<think></think>` is closed. A generation prompt ends in one of the two
/// (`encoding_qwen4.py:309-316`), so a prompt that ends in neither is refused as misframed.
pub(super) fn leaves_think_open(tok: &Tokenizer, prompt: &[u32]) -> Result<bool> {
    let (open, close) = (control(tok, THINK_OPEN)?, control(tok, THINK_CLOSE)?);
    match prompt {
        [.., o, c] if (*o, *c) == (open, close) => Ok(false),
        [.., o] if *o == open => Ok(true),
        _ => bail!("the prompt does not end in a think prefill (`<think>` or `<think></think>`)"),
    }
}

/// The one control id a protocol spelling encodes to.
fn control(tok: &Tokenizer, spelling: &str) -> Result<u32> {
    match tok.encode(spelling)?.as_slice() {
        [id] => Ok(*id),
        other => bail!("{spelling} encodes to {other:?}, not one control id"),
    }
}

/// The reply's channels as [`parse_reply`] splits them, for the stream's prefixes and for a
/// refused reply's text: the text up to the first `<|im_end|>`, and, when the prompt left
/// `<think>` open, the reasoning up to the first `</think>`. The content keeps its leading
/// whitespace, as both first-party readers do (`encoding_qwen4.py:786-789`,
/// `qwen4_detector.py:155`). A prefix holds back a partial `<|im_end|>`, and inside the
/// reasoning a partial `</think>`, either of which the next token may complete: each is one
/// control id, but the parser reads text (D8), so a plain-token spelling ends the span too.
pub(super) fn split(text: &str, think: bool, complete: bool) -> (String, String) {
    let text = match complete {
        true => text.find(IM_END).map_or(text, |end| &text[..end]),
        false => Opener(IM_END).streamable(text),
    };
    let (reasoning, content) = match (think, text.split_once(THINK_CLOSE)) {
        (false, _) => ("", text),
        (true, Some(channels)) => channels,
        (true, None) if !complete => (Opener(THINK_CLOSE).streamable(text), ""),
        (true, None) => (text, ""),
    };
    (reasoning.to_string(), content.to_string())
}

/// The finished generation as the client is told it: the parser's reading, or, when it refuses,
/// the text with no calls and the refusal kept for the log.
///
/// A refusal is ANSWERED, not turned into an error. The first-party reader raises on it, so no
/// call is reported; its text stays visible, as every other framing surfaces a block it cannot
/// parse (`tool_calls::Scan::extract` keeps it in prose; `v41`'s `a_truncated_block_is_prose`),
/// where the checkpoint's own detector drops the block from both its text and its calls
/// (`qwen4_detector.py:124-130`, `:151-164`). An HTTP error is not available: the streaming arm
/// has already sent the reasoning and prose, and a reply the token budget cut inside `<think>`
/// or inside a call refuses too, which the client asked to be cut (`finish_reason: "length"`).
///
/// The refused text is split as the stream split it ([`split`]), so the reasoning agrees with
/// what was streamed; the prose does not end where the stream's did, since the stream withholds
/// everything from the first `<tool_call>` and this prose carries the raw markup.
///
/// The prefill is spelled from [`Ask`]'s `think`, which for this framing is not the request's
/// flag but [`leaves_think_open`]'s reading of the prompt (`Framing::reply_think`), so the body,
/// the stream's split and the refused text's split all read the one value the prompt fixed.
pub(super) fn read_back(generation: &Generation, ask: &Ask) -> ReadBack {
    let prefill = match ask.think {
        true => THINK_OPEN.to_string(),
        false => format!("{THINK_OPEN}{THINK_CLOSE}"),
    };
    let body = generation.strict().map(|text| prefill + text);
    read(body, ask).unwrap_or_else(|refusal| {
        let (reasoning, prose) = split(&generation.text, ask.think, true);
        ReadBack {
            reasoning,
            prose,
            calls: Vec::new(),
            refusal: Some(format!("{refusal:#}")),
        }
    })
}

/// The parse of a reply body against the request's tool schemas, in the protocol's shape.
fn read(body: Result<String>, ask: &Ask) -> Result<ReadBack> {
    let reply = parse_reply(&body?, ask.tools.as_ref())?;
    Ok(told(reply, &ask.who.id))
}

/// A parsed reply as the protocol carries it: an absent reasoning or content is the empty string
/// (the JSON body omits an empty reasoning and nulls an empty content beside calls), and each
/// call takes the OpenAI envelope every framing's calls take ([`ParsedCall::into_json`]).
pub(super) fn told(reply: Reply, id: &str) -> ReadBack {
    let calls = reply
        .tool_calls
        .into_iter()
        .enumerate()
        .map(|(index, call)| {
            let arguments = Value::Object(call.arguments).to_string();
            ParsedCall {
                name: call.name,
                arguments,
            }
            .into_json(id, index)
        });
    ReadBack {
        reasoning: reply.reasoning_content.unwrap_or_default(),
        prose: reply.content.unwrap_or_default(),
        calls: calls.collect(),
        refusal: None,
    }
}

#[cfg(test)]
pub(super) mod tests;
