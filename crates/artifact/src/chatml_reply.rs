//! Reading a ChatML assistant reply back at TEXT level: a leading `<think>…</think>` block, the
//! content before the first `<tool_call>`, and each `<tool_call>` + `<function=…>`/`<parameter=…>`
//! block decoded into a call, its argument values typed by the request's tool schema.
//!
//! **Source.** `Qwen/Qwen4-35B-A3B-FP8` at revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`,
//! two first-party readers vendored byte-exact under `docs/measurement/qwen4-35b-a3b-reference/`
//! and pinned by `crates/artifact/tests/qwen4_moe_pins.rs` (licence Apache-2.0, `LICENSE.upstream`):
//! `encoding_qwen4.py` (`parse_assistant_response_ids`, `:720-814`), which reads ids, and the
//! SGLang detector `qwen4_detector.py` (`_CALL_RE`, `_decode_call`, `_decode_value`,
//! `_schema_type`, `_properties`, `:20-121`), which reads text. Which architecture's replies come
//! here is data at the serve door; the module is named for the behaviour.
//!
//! **Why text.** Decision D8 of `docs/investigations/qwen4-35b-a3b-port.md` §5, ruled
//! 2026-12-14: serve reads a reply back from its decoded text on every arm, and the checkpoint's
//! own detector is text-level. Each rule below comes from one of the two readers, never invented:
//!
//! - **Turn structure follows `parse_assistant_response_ids`**, with each control id replaced by
//!   its spelling: the text is cut at the first `<|im_end|>`; a reply that STARTS with `<think>`
//!   needs a `</think>` and the text between is the reasoning; the content is the text up to the
//!   first `<tool_call>`, absent when empty; text between and after blocks is dropped.
//! - **A block ends where the detector's `_CALL_RE` ends it**: the call grammar is matched at the
//!   block's `<tool_call>` and runs to the first `</function>\r?\n</tool_call>`, so a literal
//!   `</tool_call>` inside a value stays in the value, as both first-party readers keep it. A
//!   block the grammar cannot match refuses with the id-level reader's outcome: missing
//!   `</tool_call>` when none follows, invalid markup otherwise (the D3b reply cases), where the
//!   detector would silently return no call.
//! - **A call's body is decoded as the detector's `_decode_call` does**: `\r\n` normalised to
//!   `\n`, the name `str.strip()`ped and the call dropped when that leaves it empty, and each
//!   value typed by `_decode_value` against the named tool's parameter schema. With no schema
//!   for a parameter that is `json.loads` with a fallback to the raw text, which is the id-level
//!   reader's rule too; where the two readers disagree (a padded or empty name, a `\r\n` inside a
//!   value, a schema-typed value) this module is the detector.
//!
//! # Departures, each forced or declared
//!
//! - **KNOWN DEVIATION (D8): a control spelling written as PLAIN tokens decodes to the same text
//!   as the control id.** Here it is read as the control: a literal `<tool_call>` parses as a
//!   call (`reply_d8_literal_tool_call_as_text`), a literal `<|im_end|>` cuts the reply, a
//!   literal `</think>` inside the reasoning ends it, a literal `<think>` at position 0 opens
//!   it, a literal `</function>\n</tool_call>` inside a parameter value closes the block (the
//!   call reads with the parameters before it, as the detector reads it), and a prose
//!   `<tool_call>` with no close (`Use the <tool_call> tag.`) refuses the reply as an unclosed
//!   block, where the detector returns the content before it; the id-level reader keeps each as
//!   text.
//! - **Input is `&str`.** Upstream refuses a span that is not strict UTF-8; text that reached
//!   this function is UTF-8 by type, so that refusal belongs to the decode
//!   ([`crate::tiktoken::Vocab::decode_strict`]).
//! - **Numbers and strings `serde_json` reads differently from `json.loads`**, each kept as
//!   something other than Python's value: an integer literal past `u64` comes back as a rounded
//!   float and `-0` as `-0.0`, where Python keeps the int; `NaN`/`Infinity`, an out-of-range
//!   float literal such as `1e400`, a lone surrogate escape such as `"\ud800"`, and a value
//!   nested deeper than `serde_json`'s 128 levels (Python's limit is its recursion limit, about
//!   1000) are not JSON to `serde_json`, so they stay the raw text; and under an `integer`
//!   schema an integral float from 2^64 up stays the raw text where Python's `int()` is
//!   unbounded.
//!
//! **Gate.** `crates/artifact/tests/qwen4_moe_reply.rs`: every D3b reply case and every
//! data-only detector case, scored against its recorded first-party outcome.

use crate::py_str::strip;
use crate::qwen_encoding::{IM_END, THINK_CLOSE, THINK_OPEN};
use crate::tool_call_markup::{TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use anyhow::{Context, Result, anyhow, bail};
use fancy_regex::{Captures, Regex};
use serde::Serialize;
use serde_json::{Map, Value};
use std::sync::LazyLock;

/// `_CALL_RE` (`qwen4_detector.py:20-24`, `_TOOLCALL_RE` in the encoder letter for letter),
/// anchored at the block's `<tool_call>` as `re.match` anchors it.
const CALL_PATTERN: &str =
    r"(?s)\A<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>";

/// `_ARG_RE` (`qwen4_detector.py:25-29`, `_PARAMETER_RE` in the encoder), searched with
/// `finditer`.
const PARAMETER_PATTERN: &str =
    r"(?s)(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>";

/// The id-level reader's refusal for a block `_TOOLCALL_RE` does not fully match.
const INVALID_MARKUP: &str = "invalid tool-call function/parameter markup";

/// 2^64, where an integral `f64` stops fitting `u64`.
const U64_END: f64 = 18_446_744_073_709_551_616.0;

/// What `str(item).lower()` gives for a non-string item of a `type` list: never a JSON-Schema
/// type name, and non-empty (truthy), which is all `_decode_value` and a union ask of it.
const NOT_A_TYPE_NAME: &str = "(not a type name)";

/// Whether a JSON value is of one schema kind.
type KindTest = fn(&Value) -> bool;

/// An `enum` whose non-null values all pass the test has that kind (`_schema_type`'s last four
/// branches, in its order: a bool is not an integer, an integer is a number).
const ENUM_KINDS: [(&str, KindTest); 4] = [
    ("string", Value::is_string),
    ("boolean", Value::is_boolean),
    ("integer", is_integer_literal),
    ("number", Value::is_number),
];

/// The two patterns, compiled once per process. A compile error is kept as text so the static
/// is `Sync`; the patterns are constants, so it cannot occur on one run and not the next.
static GRAMMAR: LazyLock<Result<Grammar, String>> =
    LazyLock::new(|| Grammar::new().map_err(|e| e.to_string()));

/// A parsed reply, its fields named as upstream's result dict names them so it serializes to
/// the first-party shape.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Reply {
    /// The text inside a leading `<think>…</think>`; `Some("")` for an empty block, `None` when
    /// the reply does not open with one.
    pub reasoning_content: Option<String>,
    /// The text before the first `<tool_call>`, `None` when empty.
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// One decoded call: the stripped name and its arguments in the order the reply wrote them.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// Parse a decoded reply. `tools` is the request's OpenAI `tools` array, read only for the
/// parameter schemas that type argument values.
///
/// `text` is the reply BODY including any think prefill the prompt ended with: a generation
/// prompt ends `<think>` (and `</think>` too at effort `off`, `encoding_qwen4.py:309-316`), so
/// the caller prepends that spelling to the generated text, as the id-level reader's docstring
/// asks of its ids, and decodes the ids strictly. Refuses an unclosed `<think>` or `<tool_call>`
/// and a block whose markup does not match the call grammar.
///
/// Its production caller arrives with the serve wiring (`read_back`,
/// `crates/cli/src/serve/mod.rs`), and for this member it REPLACES the cli's
/// `parse_qwen_tool_calls` path rather than sitting beside it.
pub fn parse_reply(text: &str, tools: Option<&Value>) -> Result<Reply> {
    let body = text.find(IM_END).map_or(text, |end| &text[..end]);
    let (reasoning_content, rest) = split_reasoning(body)?;
    let first = rest.find(TOOL_CALL_OPEN).unwrap_or(rest.len());
    let content = Some(&rest[..first]).filter(|c| !c.is_empty());
    let grammar = GRAMMAR
        .as_ref()
        .map_err(|e| anyhow!("the reply grammar: {e}"))?;
    Ok(Reply {
        reasoning_content,
        content: content.map(str::to_string),
        tool_calls: grammar.calls(&rest[first..], tools)?,
    })
}

/// The reasoning of a reply that opens with `<think>`, and the text after its `</think>`.
fn split_reasoning(body: &str) -> Result<(Option<String>, &str)> {
    let Some(after) = body.strip_prefix(THINK_OPEN) else {
        return Ok((None, body));
    };
    let close = after
        .find(THINK_CLOSE)
        .context("incomplete assistant block: missing </think>")?;
    let rest = &after[close + THINK_CLOSE.len()..];
    Ok((Some(after[..close].to_string()), rest))
}

struct Grammar {
    call: Regex,
    parameter: Regex,
}

impl Grammar {
    fn new() -> Result<Self> {
        Ok(Self {
            call: Regex::new(CALL_PATTERN)?,
            parameter: Regex::new(PARAMETER_PATTERN)?,
        })
    }

    /// Every block of `rest`, in order, each matched at its `<tool_call>`; text outside blocks
    /// is skipped, as the id-level loop jumps from one close to the next open.
    fn calls(&self, mut rest: &str, tools: Option<&Value>) -> Result<Vec<ToolCall>> {
        let mut calls = Vec::new();
        while let Some(open) = rest.find(TOOL_CALL_OPEN) {
            let block = &rest[open..];
            let caps = self.call.captures(block)?.ok_or_else(|| unmatched(block))?;
            if self.crosses_a_close(block, &caps)? {
                bail!(INVALID_MARKUP);
            }
            calls.extend(self.decode_call(group(&caps, "name"), group(&caps, "body"), tools)?);
            rest = &block[caps.get(0).map_or(block.len(), |m| m.end())..];
        }
        Ok(calls)
    }

    /// Whether the match ran across a `</tool_call>` outside every parameter value: in the
    /// header (`<function=bad\n</tool_call>\n…`) or between values
    /// (`X</tool_call>prose<tool_call>…`). That close ended a block the grammar could not
    /// match, which the id-level reader refuses, and reading on would hand a later call's
    /// arguments to the malformed block's name. A close inside a value is value text.
    fn crosses_a_close(&self, block: &str, caps: &Captures<'_>) -> Result<bool> {
        let Some(body) = caps.name("body") else {
            return Ok(false);
        };
        if block[TOOL_CALL_OPEN.len()..body.start()].contains(TOOL_CALL_CLOSE) {
            return Ok(true);
        }
        let text = body.as_str();
        let mut at = 0;
        for parameter in self.parameter.captures_iter(text) {
            let Some(value) = parameter?.name("value") else {
                continue;
            };
            if text[at..value.start()].contains(TOOL_CALL_CLOSE) {
                return Ok(true);
            }
            at = value.end();
        }
        Ok(text[at..].contains(TOOL_CALL_CLOSE))
    }

    /// `_decode_call`: `None` for a name that strips to nothing.
    fn decode_call(
        &self,
        name: &str,
        body: &str,
        tools: Option<&Value>,
    ) -> Result<Option<ToolCall>> {
        let body = body.replace("\r\n", "\n");
        let name = strip(name);
        if name.is_empty() {
            return Ok(None);
        }
        let schemas = properties(name, tools);
        let mut arguments = Map::new();
        for caps in self.parameter.captures_iter(&body) {
            let caps = caps?;
            let key = group(&caps, "key");
            let schema = schemas.and_then(|p| p.get(key));
            arguments.insert(key.to_string(), decode_value(group(&caps, "value"), schema));
        }
        Ok(Some(ToolCall {
            name: name.to_string(),
            arguments,
        }))
    }
}

/// The refusal for a block the grammar cannot match: the id-level reader's two outcomes.
fn unmatched(block: &str) -> anyhow::Error {
    if block[TOOL_CALL_OPEN.len()..].contains(TOOL_CALL_CLOSE) {
        anyhow!(INVALID_MARKUP)
    } else {
        anyhow!("incomplete assistant block: missing </tool_call>")
    }
}

/// A named group's text; every group in both patterns takes part in every match.
fn group<'t>(caps: &Captures<'t>, name: &str) -> &'t str {
    caps.name(name).map_or("", |m| m.as_str())
}

/// `_properties`: the parameter schemas of the first tool typed `"function"` whose function is
/// named `name`, or `None` (Python's `{}`) when it has none or no tool matches.
fn properties<'v>(name: &str, tools: Option<&'v Value>) -> Option<&'v Map<String, Value>> {
    let function = tools?
        .as_array()?
        .iter()
        .filter(|t| t.get("type").and_then(Value::as_str) == Some("function"))
        .filter_map(|t| t.get("function"))
        .find(|f| f.get("name").and_then(Value::as_str) == Some(name))?;
    function.get("parameters")?.get("properties")?.as_object()
}

/// `_decode_value`: a `string` kind keeps the raw text; otherwise `json.loads`, kept when it is
/// of the schema's kind (or there is no kind), and the raw text when it does not parse or is not.
fn decode_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema.and_then(schema_type);
    let raw_text = || Value::String(raw.to_string());
    if kind.as_deref() == Some("string") {
        return raw_text();
    }
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return raw_text();
    };
    of_kind(kind.as_deref(), value).unwrap_or_else(raw_text)
}

/// The value `_decode_value` returns for a parsed `value` under `kind`, `None` for its raw-text
/// fallback. A kind outside the seven is no kind.
fn of_kind(kind: Option<&str>, value: Value) -> Option<Value> {
    let keep = match kind {
        Some("integer") => return integer(value),
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("object") => value.is_object(),
        Some("array") => value.is_array(),
        Some("null") => value.is_null(),
        _ => true,
    };
    keep.then_some(value)
}

/// An integer literal as itself, and an integral float as `int(value)`.
fn integer(value: Value) -> Option<Value> {
    if is_integer_literal(&value) {
        return Some(value);
    }
    let x = value.as_f64()?;
    if x.fract() != 0.0 {
        return None;
    }
    // ponytail: Python's `int()` is unbounded; this holds the i64 and u64 range, and an
    // integral float from 2^64 up (`1e20`) falls back to the raw text. Upgrade path: serde_json's
    // `arbitrary_precision` (crate-wide, argued in `v4_encoding`'s header) carries any digits.
    if x >= 0.0 {
        (x < U64_END).then(|| Value::from(x as u64))
    } else {
        (x >= i64::MIN as f64).then(|| Value::from(x as i64))
    }
}

/// Held as an integer: Python's `isinstance(v, int) and not isinstance(v, bool)`.
fn is_integer_literal(v: &Value) -> bool {
    v.is_i64() || v.is_u64()
}

/// `_schema_type`: the lowercased kind a JSON Schema names, by the first rule that applies.
fn schema_type(schema: &Value) -> Option<String> {
    let schema = schema.as_object()?;
    match schema.get("type") {
        Some(Value::String(t)) => return Some(t.to_lowercase()),
        Some(Value::Array(items)) => return Some(first_listed_type(items)),
        _ => {}
    }
    if let Some(choices) = union_choices(schema) {
        let mut kinds = choices.iter().filter_map(schema_type);
        return kinds.find(|k| !k.is_empty() && k != "null");
    }
    structural_type(schema)
}

/// A `type` list's first entry that is not the string `"null"`, else `"null"`.
fn first_listed_type(items: &[Value]) -> String {
    let named = items.iter().find(|i| i.as_str() != Some("null"));
    named.map_or_else(
        || "null".to_string(),
        |i| {
            i.as_str()
                .map_or(NOT_A_TYPE_NAME.to_string(), str::to_lowercase)
        },
    )
}

/// The first of `anyOf`, `oneOf` that is a list.
fn union_choices(schema: &Map<String, Value>) -> Option<&Vec<Value>> {
    ["anyOf", "oneOf"]
        .iter()
        .find_map(|k| schema.get(*k)?.as_array())
}

/// `properties` means object, `items` array, else the kind an `enum` list implies.
fn structural_type(schema: &Map<String, Value>) -> Option<String> {
    if schema.contains_key("properties") {
        return Some("object".to_string());
    }
    if schema.contains_key("items") {
        return Some("array".to_string());
    }
    let listed = schema.get("enum")?.as_array()?;
    let values: Vec<&Value> = listed.iter().filter(|v| !v.is_null()).collect();
    if values.is_empty() {
        return Some("null".to_string());
    }
    let (kind, _) = ENUM_KINDS
        .iter()
        .find(|(_, is)| values.iter().all(|v| is(v)))?;
    Some((*kind).to_string())
}
