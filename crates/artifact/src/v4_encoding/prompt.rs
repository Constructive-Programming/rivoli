//! The rendered prompt WITH its control-token boundaries — `encoding.py`'s `_Prompt` (1214).
//!
//! 1214's `tokenize_prompt` gives a span its added-token id only when the TEMPLATE put it there;
//! the same characters typed by a user, returned by a tool or written in a system prompt are
//! ordinary text. A bare `String` cannot say which is which, and `Tokenizer::encode` over one
//! turns every marker-shaped run of text into a control token — an injection path, and a
//! different id sequence from the reference whenever such text appears. So the renderer pushes
//! into this, saying at each push which bytes are template tokens, and
//! `Tokenizer::encode_prompt` reads the [`Segment`]s back.
//!
//! The text is the reference's text byte for byte; only the span list is new. V4 (0731) renders
//! through the same type and is tokenized from [`Prompt::as_str`], as before.

use std::ops::Range;

use anyhow::{Context, Result, anyhow};
use serde_json::Value;

use super::IMAGE;

/// Which marker texts a [`Prompt::marked`] push treats as control tokens.
#[derive(Debug, Clone, Copy)]
pub(super) struct Markers(&'static [&'static str]);

/// The image placeholder, then the eight markers 1214's `_assistant_content` keeps special
/// (`_GROUNDING_TOKENS`). No marker is a prefix of another at the same position, so the leftmost
/// match is the reference's regex match.
const ALL: &[&str] = &[
    IMAGE,
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

impl Markers {
    /// Assistant content and reasoning: the grounding markers and the image placeholder.
    pub(super) const ASSISTANT: Self = Self(ALL);
    /// Tool-call argument keys and values: the grounding markers only — the placeholder there
    /// is text, since the reference's image validation never looks at arguments.
    pub(super) const GROUNDING: Self = Self(ALL.split_at(1).1);
    /// Every other content field (user, tool result, system, reminder): the placeholder only,
    /// which the reference marks special where it replaces an image block. Scanning for it is
    /// sound because the boundary ([`super::messages_from_openai_v41`]) refuses the placeholder's
    /// TEXT in every such field, so each occurrence left there came from a block.
    pub(super) const CONTENT: Self = Self(ALL.split_at(1).0);
    /// The tools block's template text, which holds no caller bytes.
    pub(super) const TEMPLATE: Self = Self(&[super::DSML, super::THINK_OPEN, super::THINK_CLOSE]);
}

/// One piece of a [`Prompt`], in order: a control token the template placed, or the text between
/// two of them (never empty).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segment<'a> {
    Special(&'a str),
    Text(&'a str),
}

/// A rendered prompt: its text, and the byte ranges of it that are template control tokens,
/// in order and non-overlapping. Built only by the renderer.
#[derive(Debug, Default)]
#[must_use = "a rendered prompt does nothing until it is tokenized"]
pub struct Prompt {
    text: String,
    special: Vec<Range<usize>>,
}

impl Prompt {
    pub fn as_str(&self) -> &str {
        &self.text
    }

    #[must_use]
    pub fn into_string(self) -> String {
        self.text
    }

    /// The prompt as the reference's `tokenize_prompt` walks it: special spans, and the text
    /// between them as ONE segment however many pushes built it.
    pub fn segments(&self) -> impl Iterator<Item = Segment<'_>> {
        let mut cursor = 0;
        let mut spans = self.special.iter();
        std::iter::from_fn(move || {
            let next = spans.as_slice().first();
            match next {
                Some(r) if r.start > cursor => {
                    let t = self.text.get(cursor..r.start)?;
                    cursor = r.start;
                    Some(Segment::Text(t))
                }
                Some(r) => {
                    spans.next();
                    cursor = r.end;
                    self.text.get(r.clone()).map(Segment::Special)
                }
                None if cursor < self.text.len() => {
                    let t = self.text.get(cursor..)?;
                    cursor = self.text.len();
                    Some(Segment::Text(t))
                }
                None => None,
            }
        })
    }

    /// The ids 1214's `tokenize_prompt` gives this prompt: each control-token span is its id in
    /// `full`, and the text between spans is encoded with `literal` — the same vocabulary with
    /// no added tokens, so marker text a user typed stays text.
    /// `crates/artifact/tests/v41_encoding_gold.rs` gates the ids against the reference's own.
    pub(crate) fn tokenize(
        &self,
        full: &tokenizers::Tokenizer,
        literal: &LiteralVocabulary,
    ) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        for segment in self.segments() {
            match segment {
                Segment::Special(token) => ids.push(full.token_to_id(token).ok_or_else(|| {
                    anyhow!("the tokenizer does not define control token {token:?}")
                })?),
                Segment::Text(text) => ids.extend_from_slice(
                    literal
                        .0
                        .encode(text, false)
                        .map_err(|e| anyhow!("encode: {e}"))?
                        .get_ids(),
                ),
            }
        }
        Ok(ids)
    }

    /// A control token the template placed (`_special`). Empty is nothing, as there.
    pub(super) fn special(&mut self, token: &str) {
        if token.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(token);
        self.special.push(start..self.text.len());
    }

    /// Text that is never a control token, whatever it contains.
    pub(super) fn text(&mut self, s: &str) {
        self.text.push_str(s);
    }

    /// `before`, the bare DSML token, `after` — every DSML tag is this shape.
    pub(super) fn dsml(&mut self, before: &str, after: &str) {
        self.text(before);
        self.special(super::DSML);
        self.text(after);
    }

    /// Text in which each occurrence of one of `markers` is a control token. Each marker's next
    /// position is searched for again only once the cursor has passed it, so the text is scanned
    /// once per marker rather than once per marker per match.
    pub(super) fn marked(&mut self, s: &str, markers: Markers) {
        let find = |m: &str, from: usize| Some(from + s.get(from..)?.find(m)?);
        let mut next: Vec<_> = markers.0.iter().map(|&m| (find(m, 0), m)).collect();
        let mut cursor = 0;
        while let Some((at, m)) = next
            .iter()
            .filter_map(|&(at, m)| Some((at?, m)))
            .min_by_key(|&(at, _)| at)
        {
            self.text(s.get(cursor..at).unwrap_or_default());
            self.special(m);
            cursor = at + m.len();
            for (at, m) in &mut next {
                if at.is_some_and(|a| a < cursor) {
                    *at = find(m, cursor);
                }
            }
        }
        self.text(s.get(cursor..).unwrap_or_default());
    }
}

/// `_literal_tokenizer`: the full vocabulary with its `added_tokens` emptied and padding and
/// truncation off, so a slice of text is encoded as text alone. A distinct type so that
/// [`Prompt::tokenize`]'s two vocabularies cannot be swapped.
pub(crate) struct LiteralVocabulary(tokenizers::Tokenizer);

impl LiteralVocabulary {
    pub(crate) fn of(full: &tokenizers::Tokenizer) -> Result<Self> {
        let mut json = serde_json::to_value(full).context("serialize tokenizer")?;
        json["added_tokens"] = Value::Array(Vec::new());
        json["padding"] = Value::Null;
        json["truncation"] = Value::Null;
        serde_json::from_value(json)
            .map(Self)
            .context("rebuild tokenizer without added tokens")
    }
}
