//! DeepSeek-V4.1's half of [`super`]: the numeric effort budget and the image pre-pass, plus
//! the catalogue of where `encoding.py` differs from `encoding_dsv4.py` — each difference is
//! implemented where the V4 code it bends already lives.
//!
//! The reference is `encoding/encoding.py` inside the checkpoint
//! (`/swarm/storage/ai/rivoli/deepseek-v4.1-flash-1214/encoding/`), gated byte-for-byte by
//! `crates/artifact/tests/v41_encoding_gold.rs` on its five vectors and by
//! `super::tests::v41` on the paths they miss, expectations produced by RUNNING the script.
//!
//! ## The differences, read from the code (its header lists only the first three)
//!
//! 1. **Spaced DSML tag names** — `<｜DSML｜ calls>`, `<｜DSML｜ invoke`, `<｜DSML｜ parameter`, in
//!    the tools block, the rendered calls and the parser alike ([`super::DsmlTags::V41`]).
//! 2. **Numeric reasoning effort** — `Reasoning Effort: {n} (range 1-100, …)\n\n`, default 75,
//!    in thinking mode at index 0 only, and ALWAYS present there (V4's default rendered
//!    nothing). It sits behind a leading `<｜System｜>` even when the first message is a user
//!    turn ([`EffortBudget`]).
//! 3. **`<｜System｜>`** leads a first-position system message (or the effort line), and every
//!    system message after index 0 carries its own. Such a mid-conversation system turn counts
//!    as a user turn: it gets the generation prompt and it moves the last-user index.
//! 4. **The last-user scan skips user turns made only of tool results**, so a turn's reasoning
//!    survives `drop_thinking` across its own tool calls. V4 counted them.
//! 5. **Tool-call `arguments`**: an object renders per key (V4: as ONE `arguments` parameter);
//!    a JSON string that decodes to a string is decoded once more; anything that does not end
//!    as an object becomes one `arguments` parameter holding the original (V4 raised when a
//!    string decoded to a non-object).
//! 6. **Images**: an `image`/`image_url` block becomes `<｜deepseek_image｜>`, and the token
//!    written into text is refused ([`messages_from_openai_v41`]).
//! 7. **No `developer` role** — `render_message` raises on it; refused here too. In thinking
//!    mode `_drop_thinking_messages` runs first and drops one before the last user turn, so
//!    only one at or after it reaches the raise.
//! 8. **Array `content` on a non-user, non-tool role** keeps only its text (and image) blocks,
//!    `\n\n`-joined; other block types vanish. V4's port renders every block.
//! 9. **Control tokens are tokenized by span, not by text** (1214's `tokenize_prompt`): a token
//!    the template placed keeps its id; the same characters in user, tool, system or reminder
//!    content are ordinary text, and assistant content, reasoning and tool-call arguments keep
//!    only the eight grounding markers (and, outside arguments, the image placeholder)
//!    special. The renderer records the spans in a [`super::Prompt`];
//!    `Tokenizer::encode_prompt` honours them.
//!
//! ## Not ported, each with its reason
//!
//! - **Tool namespaces** (`namespace` beside or inside `function`, `ns::name` splitting). No
//!   OpenAI client sends the key, and without it a name renders verbatim — which is what the
//!   reference does for every name with at most one `::`. A namespaced tool would render
//!   WITHOUT its namespace here, and a parsed `ns::name` comes back as that whole name rather
//!   than split into `namespace` + `name`.
//! - **The media records** (`return_multi_modal_data`): rivoli's engines are text-only, so the
//!   placeholder is rendered for the gold vectors' sake and `serve` refuses any prompt holding
//!   one. `_extract_image`'s refusal of a sourceless block IS ported; its record is not.
//! - **`context`, `parse_tagged_text`** — as V4's `context` (see [`super`]'s header): nothing
//!   here prefix-caches prompts or reads the TXT notation.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use super::message::{Message, messages_from_openai};
use crate::tokenizer::json_truthy;

/// The image placeholder, id 129264 — a plain added token (`special: false`), so it survives
/// decode and prompt alike.
pub const IMAGE: &str = "<｜deepseek_image｜>";

/// V4.1's reasoning budget: an integer in `1..=100`, the only thing `render_reasoning_effort`
/// accepts besides its three aliases (which it maps onto this range).
///
/// A newtype with a private field, so an out-of-range budget is unrepresentable rather than
/// asserted at render time as the reference does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffortBudget(u8);

impl EffortBudget {
    /// `DEFAULT_REASONING_EFFORT = "high"` → 75.
    pub(crate) const HIGH: Self = Self(75);

    /// `type(effort) is int and 1 <= effort <= 100`.
    #[must_use]
    pub fn new(budget: u8) -> Option<Self> {
        (1..=100).contains(&budget).then_some(Self(budget))
    }

    /// `REASONING_EFFORT_MAPPINGS` — exactly three names. OpenAI's other effort words are a
    /// request-adapter question, answered in `serve`, not here.
    #[must_use]
    pub fn from_alias(name: &str) -> Option<Self> {
        match name {
            "low" => Some(Self(50)),
            "high" => Some(Self::HIGH),
            "max" => Some(Self(100)),
            _ => None,
        }
    }

    /// `REASONING_EFFORT_TEMPLATE`, trailing blank line included — it separates the line from
    /// whatever system content follows, so it belongs to the prefix.
    pub(super) fn prompt(self) -> String {
        format!(
            "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the \
             reasoning)\n\n",
            self.0
        )
    }
}

impl Default for EffortBudget {
    fn default() -> Self {
        Self::HIGH
    }
}

/// Parse an OpenAI `messages` array the way V4.1's `encode_messages` preprocesses it, then
/// through the shared boundary ([`messages_from_openai`]).
///
/// The pre-pass is `_validate_no_image_sp_tokens` + `process_image_messages`, done on the JSON
/// — which is where the reference does it too, so the shared boundary needs no dialect. Takes
/// the array BY VALUE because the pass rewrites it in place; a caller that already owns its
/// messages (serve builds them, the gold suite reads them) pays no copy.
pub fn messages_from_openai_v41(mut messages: Vec<Value>) -> Result<Vec<Message>> {
    for (i, m) in messages.iter_mut().enumerate() {
        preprocess(m).with_context(|| format!("message {i}"))?;
    }
    messages_from_openai(&messages)
}

/// One message: refuse the placeholder in its text fields, turn its image blocks into the
/// placeholder, and flatten an array `content` on a role that renders `content` as a string.
fn preprocess(msg: &mut Value) -> Result<()> {
    for key in ["content", "reasoning_content"] {
        ensure!(
            !msg.get(key)
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains(IMAGE)),
            "`{key}` contains the image token {IMAGE}; images are content blocks"
        );
    }
    // `user` renders its blocks and `tool` nests them in a `<tool_result>`; every other role
    // renders `content`, which `process_image_messages` overwrites with the joined text.
    let renders_blocks = matches!(
        msg.get("role").and_then(Value::as_str),
        Some("user" | "tool")
    );
    let Some(Value::Array(blocks)) = msg.get_mut("content") else {
        return Ok(());
    };
    replace_images(blocks)?;
    if !renders_blocks {
        let joined = joined_text(blocks)?;
        msg["content"] = Value::String(joined);
    }
    Ok(())
}

/// `_process_image_blocks`: each image block becomes a text block holding [`IMAGE`], recursing
/// into a `tool_result`'s own block list; a text block that already holds the token is refused.
fn replace_images(blocks: &mut [Value]) -> Result<()> {
    for b in blocks {
        match b.get("type").and_then(Value::as_str) {
            Some("image" | "image_url") => {
                ensure!(has_image_source(b), "image block has no valid source: {b}");
                *b = serde_json::json!({"type": "text", "text": IMAGE});
            }
            // In a user turn, string content renders CONTENT-marked, where a placeholder would
            // become the image token; the reference leaves it text. Refused wherever it appears,
            // as the text-block check below is, though other roles drop the payload.
            Some("tool_result") => match b.get_mut("content") {
                Some(Value::Array(inner)) => replace_images(inner)?,
                Some(Value::String(s)) => ensure!(
                    !s.contains(IMAGE),
                    "a tool_result block's content contains the image token {IMAGE}"
                ),
                _ => {}
            },
            Some("text") => ensure!(
                !b.get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.contains(IMAGE)),
                "a text block contains the image token {IMAGE}; images are separate blocks"
            ),
            // A block of any other type renders as `[Unsupported {type}]`, where the renderer
            // would mark a placeholder in the type name special; the reference leaves it text.
            // Refused rather than carried as a third kind of content text.
            Some(ty) => ensure!(
                !ty.contains(IMAGE),
                "a content block's `type` contains the image token {IMAGE}"
            ),
            // A non-object, or a block with no string `type`, passes through untouched — the
            // reference's `else: new_blocks.append(block)`.
            None => {}
        }
    }
    Ok(())
}

/// `_extract_image`'s refusal: `image_url` needs a truthy url (a bare string or `{"url": …}`),
/// `image` a truthy `source`, `url` or `data`.
fn has_image_source(b: &Value) -> bool {
    match (b.get("type").and_then(Value::as_str), b.get("image_url")) {
        (Some("image_url"), Some(Value::String(url))) => !url.is_empty(),
        (Some("image_url"), Some(Value::Object(o))) => o.get("url").is_some_and(json_truthy),
        (Some("image_url"), _) => false,
        _ => ["source", "url", "data"]
            .iter()
            .any(|k| b.get(*k).is_some_and(json_truthy)),
    }
}

/// `"\n\n".join(block.get("text", "") for text blocks)` — a null or non-string `text` is a
/// `TypeError` in that `join`, so it is refused here.
fn joined_text(blocks: &[Value]) -> Result<String> {
    let texts = blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
        .map(|b| match b.get("text") {
            None => Ok(""),
            Some(Value::String(s)) => Ok(s.as_str()),
            Some(other) => bail!("a text block's `text` must be a string, got {other}"),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(texts.join("\n\n"))
}
