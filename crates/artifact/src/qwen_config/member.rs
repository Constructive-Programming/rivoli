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

/// How a member's routed experts quantise activations and combine gate/up. The two spellings
/// are not interchangeable: running one member's arithmetic on the other's weights yields
/// fluent wrong text, not a crash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertArith {
    /// Power-of-two-ceiled scale of max(amax, 1e-4)·fl(1/448); unrounded f32 SwiGLU.
    Pow2Prescaled,
    /// fl(amax/448) by true division on a bf16 input; SwiGLU rbf16(rbf16(silu(g))·u).
    AmaxDivBf16,
}

/// Routed-expert arithmetic per member, keyed by the text half's `model_type`. Membership is
/// data in this one table: a member admitted without a row is refused at load by
/// [`super::QwenTextConfig::expert_arith`] instead of silently inheriting a sibling's rule.
pub const EXPERT_ARITH: [(&str, ExpertArith); 2] = [
    (FlashNext::TEXT_MODEL_TYPE, ExpertArith::Pow2Prescaled),
    (Qwen4Moe::TEXT_MODEL_TYPE, ExpertArith::AmaxDivBf16),
];

/// How far a member runs, relative to its config's native `max_position_embeddings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextLimit {
    /// The member's name as a refusal prints it.
    pub member: &'static str,
    /// The static YaRN factor the publisher documents past the native length; `None` where the
    /// native length is the end.
    pub yarn_factor: Option<usize>,
}

impl ContextLimit {
    /// The longest context the member runs, given its native length.
    pub const fn ceiling(self, native: usize) -> usize {
        match self.yarn_factor {
            Some(factor) => native.saturating_mul(factor),
            None => native,
        }
    }
}

/// Context limit per member, keyed as [`EXPERT_ARITH`] is. A table and not a config read: both
/// shipped configs say `rope_type: "default"`, and the sibling's factor is stated only in its
/// model card (`docs/reference/qwen-architecture.md` §7).
pub const CONTEXT_LIMITS: [(&str, ContextLimit); 2] = [
    (
        FlashNext::TEXT_MODEL_TYPE,
        ContextLimit {
            member: "Qwen3.8-Flash-Next",
            yarn_factor: Some(4),
        },
    ),
    (
        Qwen4Moe::TEXT_MODEL_TYPE,
        ContextLimit {
            member: "Qwen4-35B-A3B",
            yarn_factor: None,
        },
    ),
];

impl super::QwenTextConfig {
    /// The routed-expert arithmetic of the member this text half belongs to, found in
    /// [`EXPERT_ARITH`] by `model_type`.
    pub fn expert_arith(&self) -> anyhow::Result<ExpertArith> {
        self.member_row(&EXPERT_ARITH, "routed-expert arithmetic", "EXPERT_ARITH")
    }

    /// The context limit of the member this text half belongs to, found in [`CONTEXT_LIMITS`]
    /// by `model_type`.
    pub fn context_limit(&self) -> anyhow::Result<ContextLimit> {
        self.member_row(&CONTEXT_LIMITS, "context limit", "CONTEXT_LIMITS")
    }

    /// This member's row of `table`; `what` and `name` say what is missing and where to add it.
    fn member_row<T: Copy>(
        &self,
        table: &[(&str, T)],
        what: &str,
        name: &str,
    ) -> anyhow::Result<T> {
        table
            .iter()
            .find_map(|&(ty, row)| (ty == self.model_type).then_some(row))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no {what} is declared for text model_type {:?}; add a row to {name} when \
                     admitting a member",
                    self.model_type
                )
            })
    }
}
