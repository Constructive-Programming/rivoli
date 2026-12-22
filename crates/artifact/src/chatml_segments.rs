//! Segment-tagged ChatML chat encoding with a reasoning-effort system turn: the encoder half of
//! the first-party `encoding_qwen4.py` (`Qwen4ChatEncoder.encode`), ported to Rust.
//!
//! **Source.** `Qwen/Qwen4-35B-A3B-FP8` at revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`,
//! file `encoding_qwen4.py` (32,745 B, sha256
//! `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7`, Hub git blob
//! `ab094b2bfaa3c499007664ae8722eeaac3740ed6`), vendored byte-exact as
//! `docs/measurement/qwen4-35b-a3b-reference/encoding_qwen4.py.upstream` and pinned by
//! `crates/artifact/tests/qwen4_moe_pins.rs`. Licence Apache-2.0 (`LICENSE.upstream` beside it).
//! Which architecture frames its prompts with this is data at the door; the module is named for
//! the behaviour.
//!
//! **Why segments and not a string.** Upstream's own docstring: only protocol delimiters are
//! encoded with specials allowed, and every piece of data with them off, so a `<|im_end|>` typed
//! into a system prompt, a tool result or a tool schema stays ordinary text and cannot inject
//! the stop id. [`encode`] returns that segment list and [`segments_to_ids`] feeds it through
//! [`Tokenizer::encode_segments`]; a flat string-then-tokenize encoder cannot reproduce either.
//!
//! **Gate.** `crates/artifact/tests/qwen4_moe_chat.rs` scores every encode case the D3b driver
//! produced by executing the pinned file (`tests/data/qwen4-moe-d3b-cases.json`): ids and
//! segments equal, refusals by the recorded fragment.
//!
//! # Departures from upstream, each deliberate
//!
//! - **Media parts refuse by name** (decision D5 of `docs/investigations/qwen4-35b-a3b-port.md`
//!   §5, v1 is text-only): upstream renders
//!   `<|vision_start|><|image_pad|><|vision_end|>` and its video and audio twins into what is
//!   here a text-only engine. Consequently no control segment can sit inside message content,
//!   which the assistant trim below relies on.
//! - **`add_generation_prompt` has no default**: the wrapper defaults it to true and the encoder
//!   to false, so [`ChatArgs`] has no `Default` and [`ChatArgs::from_options`] refuses a request
//!   that does not state it as a bool.
//! - **Unknown option keys refuse**, where Python raises `TypeError` on an unknown keyword.
//! - **Numbers whose rendering would differ refuse by name.** `tokenizer::python_json` does not
//!   reproduce Python's float repr everywhere (measured in `v4_encoding`'s header), and
//!   `serde_json` without `arbitrary_precision` turns an integer literal past `u64` into a float
//!   and `-0` into `-0.0`. Every caller value this module `json.dumps`es (tool schemas, argument
//!   values, non-string content and reasoning) is walked first and refused unless its numbers
//!   sit where the two renderings agree; the rule, its reason, the `float_roundtrip` parse it
//!   leans on and what stays unproven are in `numbers`. Likewise `json.loads` accepts
//!   `NaN`/`Infinity` and `serde_json` does not, so such tool arguments refuse as not valid JSON.
//! - **Malformed shapes Python would crash on** (a message, part or call that is not an object,
//!   a non-string name or text) refuse with a message instead of an `AttributeError`/`TypeError`.
//! - **A tool-call id must be a string or an integer** (null counts as absent, as upstream's
//!   `is None` checks do). Upstream matches ids by `str()`, which equates `"True"` with `true`
//!   and `"1.0"` with `1.0`; an integer's decimal text IS its `str()`, and any other id type
//!   refuses by name rather than be keyed by a rendering that is not Python's.
//! - **Training-only parts** (`trainable`, `tag`, labels) are not ported, and neither is the
//!   reply parser (`parse_assistant_response_ids`): decision D8 of the port plan's §5 settled
//!   reply parsing at text level, in another module.
//!
//! # What the D3b cases anchor, and what they do not
//!
//! Rounds 1-3 give a first-party case to: the effort table, every role, multi-part, history
//! reasoning and turn reordering, the tool block, calls and results; and (rounds 2-3)
//! non-string content and reasoning, typed parts without text, the argument shapes and the
//! `unsupported arguments type` refusal text, duplicate and repeated call ids, the call index
//! across other turns, present-null keys, `preserve_thinking: false` edges, extra keys on tool
//! specs, the assistant trim across parts, and accepted floats in arguments, schemas and
//! content. Where upstream renders and this module refuses on purpose (the call-id and number
//! departures above), the test names the case and its reason.
//!
//! Not anchored: refusal texts that quote a value use Rust's rendering where upstream uses
//! Python's `repr` (`list argument element must be dict, got …`, `tool arguments not valid
//! JSON: …`, `unsupported content part type: …`), so those cases are matched by fragment only;
//! and string arguments holding a bare float or exponent literal, which only this crate's own
//! rows score.

use crate::py_str::str_or_dumps;
use crate::tiktoken::SpecialMode;
use crate::tokenizer::{Tokenizer, segment::Segment};
use anyhow::{Context, Result, bail};
use serde_json::Value;

mod numbers;
mod render;
mod thinking;
mod tool_calls;
mod turns;

pub use thinking::{ChatArgs, Effort, THINKING_MAPPING};

/// One contiguous piece of the rendered conversation — `EncodeSegment(text, allow_special)`,
/// owned, because tool bodies and schemas are built rather than borrowed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatSegment {
    pub text: String,
    pub specials: SpecialMode,
}

impl ChatSegment {
    /// The tokenizer door's borrowed view.
    fn as_segment(&self) -> Segment<'_> {
        Segment {
            text: &self.text,
            specials: self.specials,
        }
    }
}

/// An OpenAI-shaped request: `messages` and `tools` stay JSON because upstream accepts several
/// shapes per field (content as string, parts or anything `json.dumps` can write; arguments as a
/// JSON string, an object or a list of objects) and the port answers each shape as it does.
pub struct ChatRequest<'a> {
    pub messages: &'a [Value],
    pub tools: Option<&'a Value>,
    pub args: ChatArgs,
}

/// `Qwen4ChatEncoder.encode`: the segment list for a whole conversation. Refusals arrive in
/// upstream's order — roles (`normalize_messages`), then tool specs (`_normalize_tools`), then
/// whatever rendering meets first; the option refusals already happened in [`ChatArgs`]. Each is
/// prefixed with the request field it is about, since a door quotes it to the client.
pub fn encode(request: &ChatRequest<'_>) -> Result<Vec<ChatSegment>> {
    let turns =
        turns::normalize(request.messages, request.args.preserve_thinking).context("`messages`")?;
    let tools = tool_calls::normalize_tools(request.tools).context("`tools`")?;
    render::conversation(&turns, &tools, &request.args).context("`messages`")
}

/// [`encode`], then [`segments_to_ids`].
pub fn encode_ids(tok: &Tokenizer, request: &ChatRequest<'_>) -> Result<Vec<u32>> {
    segments_to_ids(tok, &encode(request)?)
}

/// Each segment through the tokenizer under its own mode (`to_tokens`).
pub fn segments_to_ids(tok: &Tokenizer, segments: &[ChatSegment]) -> Result<Vec<u32>> {
    let view: Vec<Segment<'_>> = segments.iter().map(ChatSegment::as_segment).collect();
    tok.encode_segments(&view)
}

/// The segment list under construction. `_sp` and `_dt` both drop an empty text, which is why
/// "did this content render anything" is `segs.is_empty()` here.
#[derive(Default)]
struct Writer {
    segs: Vec<ChatSegment>,
}

impl Writer {
    /// `_sp`: scaffolding, specials recognised.
    fn sp(&mut self, text: impl Into<String>) {
        self.push(text.into(), SpecialMode::Allowed);
    }

    /// `_dt`: data, specials NOT recognised (upstream's anti-injection rule).
    fn dt(&mut self, text: impl Into<String>) {
        self.push(text.into(), SpecialMode::Ordinary);
    }

    fn push(&mut self, text: String, specials: SpecialMode) {
        if !text.is_empty() {
            self.segs.push(ChatSegment { text, specials });
        }
    }
}

/// `_as_text`, for a caller value: [`str_or_dumps`] once its numbers are known to render as
/// Python renders them.
fn checked_text(v: &Value) -> Result<String> {
    numbers::require_python_repr(v)?;
    Ok(str_or_dumps(v))
}

/// A field Python reads as `.get(key, "")` and then concatenates: absent is empty, a string is
/// itself, and anything else is the `TypeError` the concatenation would raise, as a refusal.
fn string_or_absent<'v>(v: Option<&'v Value>, what: &str) -> Result<&'v str> {
    match v {
        None => Ok(""),
        Some(Value::String(s)) => Ok(s),
        Some(other) => bail!("{what} is not a string: {other}"),
    }
}
