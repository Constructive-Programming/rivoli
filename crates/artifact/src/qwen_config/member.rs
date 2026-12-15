//! The members of the Qwen arm, as data: each is an uninhabited marker type whose only content
//! is its [`QwenMember`] constants, which [`super::QwenWrapper`] reads to check a document.
//!
//! **Why marker types and not a match on [`Arch`].** [`crate::schema::ArchConfig::ARCH`] is an
//! associated constant, so each member needs its own TYPE; a marker that carries its spellings as
//! constants makes the lookup total, where Inkling's `match arch` needs a `bail!` arm for every
//! architecture that has no wrapper. Membership stays data: adding a member is one marker and
//! one impl of four constants, and no check is written twice.

use crate::arch::Arch;

/// A member of the Qwen arm: what tells one from another at the config boundary.
pub trait QwenMember {
    /// The architecture [`crate::schema::parse_config`] must resolve the document to.
    const ARCH: Arch;
    /// The ROOT `model_type`.
    const ROOT_MODEL_TYPE: &'static str;
    /// The ROOT `architectures` list's one entry.
    const ROOT_ARCHITECTURE: &'static str;
    /// `text_config.model_type` — the text half's spelling, which the root-only sniff refuses
    /// and the wrapper requires.
    const TEXT_MODEL_TYPE: &'static str;
}

/// Qwen3.8-Flash-Next. Its `vision_config.model_type` is the ROOT string verbatim, which is why
/// the text-half check is load-bearing here: it is all that separates a descent into the text
/// model from a descent into the vision tower.
#[derive(Debug, Clone)]
pub enum FlashNext {}

/// Qwen4-35B-A3B. Its `vision_config.model_type` is `qwen4_moe_vision`, so a descent into the
/// tower is caught here too, by a different spelling.
#[derive(Debug, Clone)]
pub enum Qwen4Moe {}

// Spellings from the vendored files: `docs/measurement/qwen-reference/config.json` and
// `docs/measurement/qwen4-35b-a3b-reference/config.json` (both pinned by FNV-1a, the second by
// `crates/artifact/tests/qwen4_moe_pins.rs`).
impl QwenMember for FlashNext {
    const ARCH: Arch = Arch::QwenFlashNext;
    const ROOT_MODEL_TYPE: &'static str = "qwen4_exp";
    const ROOT_ARCHITECTURE: &'static str = "Qwen4ExpForConditionalGeneration";
    const TEXT_MODEL_TYPE: &'static str = "qwen4_exp_text";
}

impl QwenMember for Qwen4Moe {
    const ARCH: Arch = Arch::Qwen4Moe;
    const ROOT_MODEL_TYPE: &'static str = "qwen4_moe";
    const ROOT_ARCHITECTURE: &'static str = "Qwen4MoeForConditionalGeneration";
    const TEXT_MODEL_TYPE: &'static str = "qwen4_moe_text";
}
