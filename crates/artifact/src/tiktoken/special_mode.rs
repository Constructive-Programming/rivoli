//! Whether an encode turns special spellings into their ids, and the one encode loop both modes
//! share.
//!
//! The first-party single-digit wrapper has exactly two encodes (`_encode_text_piece` in the
//! pinned `docs/measurement/qwen4-35b-a3b-reference/tokenization_qwen4.py.upstream`):
//! `allow_special` true calls tiktoken's
//! `encode(text, allowed_special="all")`, false calls `encode(text, disallowed_special=())`. In the
//! second, `allowed_special` keeps its default, the empty set, so a control spelling is
//! pre-tokenized and byte-paired like any other text; `disallowed_special=()` only stops tiktoken
//! from RAISING on it. That is what makes the false arm safe for data: a user who types
//! `<|im_end|>` gets bytes, not the stop token.

use super::{EncodeCaps, Vocab, char_chunks, split_same_class_runs};
use anyhow::{Result, ensure};

/// Which of the two first-party encodes a call is.
///
/// An enum rather than the reference's `bool`, so a call site names the mode it means; the
/// segment door (`crate::tokenizer::segment`) tags every segment with one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialMode {
    /// Special spellings become their ids — `allowed_special="all"`, for protocol scaffolding.
    Allowed,
    /// Special spellings are ordinary text — `allowed_special=set()` with
    /// `disallowed_special=()`, for data that must not inject a control token.
    Ordinary,
}

impl Vocab {
    /// Encode under the declared shape's caps, with special spellings handled per `mode`.
    pub fn encode_as(&self, text: &str, mode: SpecialMode) -> Result<Vec<u32>> {
        self.encode_capped(text, self.caps, mode)
    }

    /// [`Self::encode_as`] with both caps as parameters.
    ///
    /// Parameters rather than constants read from inside, for the reason
    /// `format::layer::write_expert_layer`'s `window` is one: it lets a gate reach either
    /// BOUNDARY without a 400,000-character fixture. Nothing but a test should pass anything
    /// other than the shape's own caps, which is what [`Self::encode_as`] passes.
    ///
    /// The caps chunk the text BEFORE the mode is consulted, so they bind both modes alike. What
    /// scores the capped specials-off arm: the D3a gate's K3 control, against the D3a driver's
    /// own port of K3's chunking over first-party `disallowed_special=()` encodes. No K3 or
    /// Inkling first-party specials-off row exists.
    pub fn encode_capped(
        &self,
        text: &str,
        caps: EncodeCaps,
        mode: SpecialMode,
    ) -> Result<Vec<u32>> {
        let EncodeCaps { chars, run } = caps;
        ensure!(chars > 0 && run > 0, "both caps must be positive");
        let mut out = Vec::new();
        // BOTH caps, nested as `_encode_text_piece` nests them: the outer one slices characters
        // and the inner run counter RESTARTS inside each slice. That restart is the entire
        // observable difference — see [`super::MAX_ENCODE_CHARS`].
        for outer in char_chunks(text, chars) {
            for chunk in split_same_class_runs(outer, run) {
                match mode {
                    SpecialMode::Allowed => self.encode_chunk(chunk, &mut out)?,
                    // No special scan at all: the pattern sees the whole chunk, so a control
                    // spelling is split together with its neighbours (a leading space joins
                    // its `<`), as tiktoken's ordinary encode splits it.
                    SpecialMode::Ordinary => self.encode_text(chunk, &mut out)?,
                }
            }
        }
        Ok(out)
    }
}
