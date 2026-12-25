//! Reading a GLM-5.3-Flash reply back at TEXT level. The generation prompt ends `<think>`, so
//! the generated text is `reasoning</think>content` with
//! `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>…</tool_call>` blocks.
//!
//! **Source.** SGLang (commit `38fe63b1`): `Glm45Detector` in `parser/reasoning_parser.py` for
//! the reasoning (a leading `<think>` is dropped; a `<tool_call>` ends the reasoning even
//! without `</think>`; no close means all reasoning) and `Glm47MoeDetector` in
//! `function_call/glm47_moe_detector.py` for the calls (only closed blocks are calls; an
//! unclosed one stays in the content; the name and keys are stripped; the text around the
//! blocks is the content, stripped).
//!
//! **Argument types** follow `chatml_reply`'s rule: a `string` parameter keeps the raw text,
//! which is how the template writes a string; anything else is parsed as JSON when it is of the
//! schema's kind, and stays text otherwise.
//!
//! # Departures from SGLang
//!
//! - A `string` value written inside quotes keeps the quotes (SGLang removes them), and nothing
//!   is read as a Python literal.
//! - Where a schema allows several types, the first non-null one decides.
//! - A call to a tool the request did not declare is still reported.
//! - The text is cut at the first end-of-turn spelling, which is how the engine's decode shows
//!   an EOS id.
//!
//! **Gate.** `crates/artifact/tests/glm53_reply.rs`.

use crate::chatml_reply::{Reply, ToolCall, decode_value};
use crate::qwen_encoding::{THINK_CLOSE, THINK_OPEN};
use crate::tool_call_markup::{ARG_KEY, ARG_VALUE, TOOL_CALL, TOOL_CALL_OPEN};
use serde_json::{Map, Value};

/// The spellings of the checkpoint's three EOS ids.
const TURN_ENDS: [&str; 3] = ["<|user|>", "<|observation|>", "<|endoftext|>"];

/// A finished reply. `tools` is the request's OpenAI `tools` array, read for the schemas that
/// type argument values. Never refuses: what is not a call is text.
pub fn parse_reply(text: &str, tools: Option<&Value>) -> Reply {
    let end = TURN_ENDS.iter().filter_map(|m| text.find(m)).min();
    let (reasoning, mut rest, _) = Text(&text[..end.unwrap_or(text.len())]).channels();
    let (mut content, mut tool_calls) = (String::new(), Vec::new());
    while let Some((before, block, after)) = TOOL_CALL.take(rest.0) {
        content.push_str(before);
        tool_calls.extend(Text(block).call(tools));
        rest = Text(after);
    }
    content.push_str(rest.0);
    let some = |s: &str| (!s.is_empty()).then(|| s.to_string());
    Reply {
        reasoning_content: some(reasoning.0),
        content: some(content.trim()),
        tool_calls,
    }
}

/// The reasoning and content that are safe to send for a reply still being generated. Both only
/// ever grow as `text` grows: a partial tag at the end is held back, and the content stops at
/// the first `<tool_call>` (calls go out whole, from [`parse_reply`]).
pub fn stream_channels(text: &str) -> (&str, &str) {
    let text = Text(text).before(&TURN_ENDS);
    if THINK_OPEN.starts_with(text.0) {
        return ("", "");
    }
    let (reasoning, rest, closed) = text.channels();
    let reasoning = match closed {
        true => reasoning,
        false => reasoning.before(&[THINK_CLOSE, TOOL_CALL_OPEN]),
    };
    (reasoning.0, rest.before(&[TOOL_CALL_OPEN]).0.trim())
}

/// A stretch of the reply, or of one call block.
#[derive(Clone, Copy)]
struct Text<'t>(&'t str);

impl<'t> Text<'t> {
    /// `(reasoning, rest, whether the reasoning has ended)`.
    fn channels(self) -> (Self, Self, bool) {
        let mut text = self.0;
        while let Some(rest) = text.strip_prefix(THINK_OPEN) {
            text = rest;
        }
        let close = text.find(THINK_CLOSE);
        match text.find(TOOL_CALL_OPEN) {
            Some(tool) if close.is_none_or(|c| tool < c) => {
                (Self(&text[..tool]), Self(&text[tool..]), true)
            }
            _ => match close {
                Some(c) => (Self(&text[..c]), Self(&text[c + THINK_CLOSE.len()..]), true),
                None => (Self(text), Self(""), false),
            },
        }
    }

    /// Up to the first marker, or, with none, less a tail that may still become one.
    fn before(self, markers: &[&str]) -> Self {
        let text = self.0;
        if let Some(at) = markers.iter().filter_map(|m| text.find(m)).min() {
            return Self(&text[..at]);
        }
        // The markers are ASCII, so every byte offset of one is a char boundary.
        let held = markers
            .iter()
            .flat_map(|m| (1..m.len()).filter(|&k| text.ends_with(&m[..k])))
            .max();
        Self(&text[..text.len() - held.unwrap_or(0)])
    }

    /// One call block's call; `None` for a block with no name.
    fn call(self, tools: Option<&Value>) -> Option<ToolCall> {
        let at = self.0.find(ARG_KEY.open).unwrap_or(self.0.len());
        let name = self.0[..at].trim();
        if name.is_empty() {
            return None;
        }
        let schemas = Self(name).properties(tools);
        let mut arguments = Map::new();
        let mut rest = Self(&self.0[at..]);
        while let Some((key, value, after)) = rest.argument() {
            let key = key.trim();
            let schema = schemas.and_then(|p| p.get(key));
            arguments.insert(key.to_string(), decode_value(value, schema));
            rest = after;
        }
        Some(ToolCall {
            name: name.to_string(),
            arguments,
        })
    }

    /// The next `<arg_key>…</arg_key><arg_value>…</arg_value>` pair and what follows it. Blank
    /// space, or a spelled `\n`, may stand between the two halves.
    fn argument(self) -> Option<(&'t str, &'t str, Self)> {
        let (_, key, after_key) = ARG_KEY.take(self.0)?;
        let mut rest = after_key.trim_start();
        while let Some(next) = rest.strip_prefix("\\n") {
            rest = next.trim_start();
        }
        let (before, value, after) = ARG_VALUE.take(rest)?;
        before.is_empty().then_some((key, value, Self(after)))
    }

    /// The parameter schemas of the declared function this text names.
    fn properties(self, tools: Option<&Value>) -> Option<&Map<String, Value>> {
        let function = tools?
            .as_array()?
            .iter()
            .map(|t| t.get("function").unwrap_or(t))
            .find(|f| f.get("name").and_then(Value::as_str) == Some(self.0))?;
        function.get("parameters")?.get("properties")?.as_object()
    }
}
