//! The segment door: a conversation's text in tagged pieces, each encoded under its own
//! [`SpecialMode`], the ids concatenated.
//!
//! The shape is the first-party encoder's (`encoding_qwen4.py`, `EncodeSegment` and
//! `Qwen4ChatEncoder.to_tokens`): protocol delimiters are encoded with specials allowed and every
//! piece of data with them off, so a control spelling inside user or tool text stays text. A flat
//! string encoded once cannot do this — the README's own example (`README-tokenizer.md`) has a
//! user message ending in a literal `<think>` that must stay three ordinary ids while the
//! generation prompt's `<think>` is one control id.

use super::{Tokenizer, Vocabulary};
use crate::tiktoken::SpecialMode;
use anyhow::Result;

/// One contiguous piece of a rendered conversation and the mode its special spellings take —
/// `EncodeSegment(text, allow_special)` without the training-only `trainable` and `tag`,
/// owned, because tool bodies and schemas are built rather than borrowed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub specials: SpecialMode,
}

impl Tokenizer {
    /// Encode each segment under its own mode and concatenate, as `to_tokens` does.
    ///
    /// Segment by segment and never the joined string: a pre-tokenizer piece or a byte-pair merge
    /// cannot span a boundary, which is part of the first-party ids, not an approximation of them.
    ///
    /// **Refused on the HuggingFace arm**: this crate has no specials-off encode for it, and
    /// answering every segment with specials allowed would be the flat encode this door exists
    /// to prevent.
    pub fn encode_segments(&self, segments: &[Segment]) -> Result<Vec<u32>> {
        let Vocabulary::Tiktoken(v) = &self.vocab else {
            anyhow::bail!("segment door: no specials-off encode is wired for HuggingFace");
        };
        let mut out = Vec::new();
        for s in segments {
            out.extend(v.encode_as(&s.text, s.specials)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    // The fixture is an EMPTY `WordLevel` model: the refusal fires on the arm before any
    // vocabulary is read, so a real `tokenizer.json` would add a file and prove nothing more.
    // Crate-wide `unwrap`/`expect` are `deny`; a firing one IS the report.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// The HuggingFace arm refuses by name, even for an empty conversation: the refusal is about
    /// the arm, not about whether a segment happened to need the missing mode.
    #[test]
    fn the_huggingface_arm_refuses_the_segment_door() {
        let model = tokenizers::models::wordlevel::WordLevel::default();
        let hf = Tokenizer {
            vocab: Vocabulary::Hf(Box::new(tokenizers::Tokenizer::new(model))),
            eos: Vec::new(),
            literal: std::sync::OnceLock::new(),
        };
        let err = hf
            .encode_segments(&[])
            .expect_err("the HuggingFace arm must refuse");
        assert!(
            format!("{err:#}").contains("segment door: no specials-off encode"),
            "{err:#}"
        );
    }
}
