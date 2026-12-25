//! Recognising which model architecture an artifact holds — the manifest half of the
//! identity. The enum itself is [`rivoli_core::legality::Arch`], re-exported here.
//!
//! **Why the enum moved down to core and the recogniser did not.** The (arch × flag)
//! legality table is the one place allowed to judge a configuration, and it lives in
//! `rivoli-core`, which by the workspace's DAG cannot depend on this crate. So the
//! architecture *identity* is core's and the knowledge of which manifest spellings name it
//! stays here, with the manifest reader. That is the split `ModelConfig::scoring` already
//! uses: core owns the vocabulary, this crate maps its raw input into it.
//!
//! There is deliberately **no `--model`/`--arch` flag**, an unrecognised value refuses at
//! startup, and the old tree's presentation policy (`attn_modes`, `hidden_flags`) is not
//! ported — `rivoli_core::legality` owns all three arguments; this header does not repeat
//! them (a second copy is the next drifted doc).

pub use rivoli_core::legality::Arch;

/// Recognise an architecture from a manifest `architectures[0]` or `model_type` string.
/// Both spellings are accepted because the two checkpoints disagree about which field
/// carries the answer: GLM's manifest ships `architectures: ["GlmMoeDsaForCausalLM"]`,
/// DeepSeek-V4.1 ships both `architectures: ["DeepseekV41ForCausalLM"]` and
/// `model_type: "deepseek_v41"`.
///
/// **Kimi-K3 is recognised on the TOP level only, and that is the whole subtlety.** Its
/// `config.json` is a `KimiK3ForConditionalGeneration` multimodal wrapper whose nested
/// `text_config` declares a *different* pair — `KimiLinearForCausalLM` / `kimi_linear`,
/// the linear-attention family K3's text model belongs to. `K3Config` descends into that
/// dict, so a recogniser that descended first would look for `kimi_k3` where the file says
/// `kimi_linear` and refuse the real checkpoint. The nested pair is not accepted here
/// either: `KimiLinear` names a family, not this checkpoint, and admitting it would let a
/// foreign member of that family resolve as K3. `K3Config::validate` asserts the nested
/// spelling as a secondary check, where it can quote the key it descended through.
///
/// **Muse Glimmer has the same wrapper shape and is recognised the same way** — top level
/// only. Its `text_config` declares `muse_glimmer_text`, which is deliberately NOT accepted
/// here: it names the text half of this checkpoint, so admitting it would let a bare text
/// dict resolve as the whole model. `GlimmerTextConfig::validate` asserts it instead.
///
/// **Qwen3.8-Flash-Next is the third wrapper shape, and its near-miss is a NEW one: the
/// nested `vision_config.model_type` is the ROOT string verbatim.** The checkpoint's
/// `config.json` (revision `236dfdf2…`, vendored under `docs/measurement/qwen-reference/`) is
/// a `Qwen4ExpForConditionalGeneration` / `qwen4_exp` wrapper whose `text_config.model_type`
/// is `qwen4_exp_text` and whose `vision_config.model_type` is `qwen4_exp` — the same string
/// the root carries. So the mistake K3 documents (descend, then look for the wrapper's
/// spelling) is joined here by a second one: a recogniser that SEARCHED the document rather
/// than reading its root would match the vision block, and a vision-only or hand-trimmed
/// config would resolve as the whole model. [`crate::schema::arch_of_named`] reads the root
/// only. The nested `qwen4_exp_text` spelling is refused here for K3's and Glimmer's reason —
/// it names the text half, not this checkpoint — and is asserted by the config type's own
/// `validate` when that lands, where it can quote the key it descended through.
///
/// > The port plan's identity note read "a nested `text_config` spelling is asserted by config
/// > validate, never accepted by the sniff" as if the nesting were hypothetical. It is not:
/// > the nesting is mandatory and present, and every architecture dimension lives under
/// > `text_config` (S0, 2026-08-31). The rule it states is unchanged and now load-bearing.
///
/// **Inkling 2 is the fourth wrapper shape, and BOTH members are recognised at the root only.**
/// Mini's root pair is `Inkling2LoopForConditionalGeneration` / `inkling2_loop`; its
/// `text_config.model_type` is `inkling2_loop_text` and its `vision_config.model_type` is
/// `inkling2_vision`. Small's root pair is `Inkling2ForConditionalGeneration` / `inkling2`, and
/// its shipped `text_config` declares NO `model_type` at all. No nested spelling is accepted
/// here — `inkling2_loop_text` and `inkling2_text` name the text half, `inkling2_vision` the
/// tower — and [`crate::inkling_config`]'s `validate` asserts the nested shape where it can
/// quote the key it descended through.
///
/// **Qwen4-35B-A3B is Qwen3.8-Flash-Next's second member and the same wrapper shape, recognised
/// at the root only.** Its root pair is `Qwen4MoeForConditionalGeneration` / `qwen4_moe`
/// (vendored `docs/measurement/qwen4-35b-a3b-reference/config.json`); `text_config.model_type`
/// is `qwen4_moe_text` and `vision_config.model_type` is `qwen4_moe_vision` — unlike the
/// sibling, the vision block does not repeat the root string, so only the descending mistake
/// applies here, not the searching one. Neither nested spelling is accepted, for the text-half
/// reason above.
///
/// **GLM-5.3-Flash is the same wrapper shape, recognised at the root only**:
/// `Glm5NextForConditionalGeneration` / `glm5_next`. Its `text_config.model_type`
/// `glm5_next_text` and `vision_config.model_type` `glm5_next_vision` are not accepted.
///
/// A free function rather than an inherent `Arch::from_manifest_str`, because the type is
/// core's now and an inherent impl has to live with its type. Nothing else changed: this
/// is the same match, in the same crate as the manifests it knows about.
pub fn from_manifest_str(s: &str) -> Option<Arch> {
    match s {
        "GlmMoeDsaForCausalLM" | "glm_moe_dsa" => Some(Arch::GlmMoeDsa),
        // V4.1 is a NEW architecture, not a V4 revision, and only the ROOT pair names the
        // whole model: `text_config` declares `deepseek_v41_text` and `vision_config`
        // declares `deepseek_v41_vision`, neither of which is accepted here — admitting a
        // text half would let a trimmed config choose a decode path, the trap
        // [`crate::schema::arch_of_named`] closes and the qwen test below pins.
        "DeepseekV41ForCausalLM" | "deepseek_v41" => Some(Arch::V41),
        "KimiK3ForConditionalGeneration" | "kimi_k3" => Some(Arch::KimiK3),
        "MuseGlimmerForConditionalGeneration" | "muse_glimmer" => Some(Arch::MuseGlimmer),
        "Qwen4ExpForConditionalGeneration" | "qwen4_exp" => Some(Arch::QwenFlashNext),
        "Qwen4MoeForConditionalGeneration" | "qwen4_moe" => Some(Arch::Qwen4Moe),
        "Inkling2LoopForConditionalGeneration" | "inkling2_loop" => Some(Arch::Inkling2Loop),
        "Inkling2ForConditionalGeneration" | "inkling2" => Some(Arch::Inkling2),
        "Glm5NextForConditionalGeneration" | "glm5_next" => Some(Arch::Glm5Next),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fifth architecture's two accepted spellings, and the two near-misses that must not
    /// resolve.
    ///
    /// Its own test — the first in this file — because "recognised" and "recognised at the
    /// right LEVEL" are different claims here, and only the second is true: `qwen4_exp` is
    /// both the root `model_type` and `vision_config`'s, so the doc's root-only rule is the
    /// whole content of the recognition. `qwen4_exp_text` is what a descending recogniser
    /// would look for; `qwen3_next` is a real, foreign member of the same family, which is
    /// the shape that must not be admitted by a prefix or a "close enough" match.
    ///
    /// > **RENAMED 2026-08-31 (S1 review).** This was called
    /// > `qwen_resolves_from_the_root_spellings_only`, which overstated it: this function
    /// > takes a bare `&str` and never sees a document, so it cannot observe what LEVEL a
    /// > spelling came from. The name now says what it checks — four strings, two admitted
    /// > and two refused. The root-only claim belongs to whoever reads the document, and is
    /// > gated there, against the vendored `config.json`:
    /// > `schema::tests::the_shipped_qwen_wrapper_resolves_from_its_root_and_a_promoted_block_does_not`.
    #[test]
    fn qwen_accepts_its_two_root_spellings_and_refuses_the_two_near_misses() {
        admits_only_the_roots(
            Arch::QwenFlashNext,
            ["Qwen4ExpForConditionalGeneration", "qwen4_exp"],
            &["qwen4_exp_text", "qwen3_next"],
        );
    }

    /// The claim every root-only test here makes, written once: the two `roots` resolve to
    /// `arch`, and each `refused` spelling resolves to nothing.
    fn admits_only_the_roots(arch: Arch, roots: [&str; 2], refused: &[&str]) {
        for s in roots {
            assert_eq!(from_manifest_str(s), Some(arch), "{s:?}");
        }
        for s in refused {
            assert_eq!(
                from_manifest_str(s),
                None,
                "{s:?} must not resolve: it names the text half, the vision tower or another \
                 family member, and admitting it would let a trimmed or foreign config choose a \
                 decode path"
            );
        }
    }

    /// V4.1's two accepted ROOT spellings and the two nested ones that must NOT resolve —
    /// the same claim as the qwen test above, and the sharper case: `deepseek_v41_text` is a
    /// real `model_type` in the shipped document's `text_config`, so a descending recogniser
    /// would resolve a promoted text block as the whole model.
    #[test]
    fn v41_accepts_its_two_root_spellings_and_refuses_the_nested_ones() {
        admits_only_the_roots(
            Arch::V41,
            ["DeepseekV41ForCausalLM", "deepseek_v41"],
            // The dropped V4-0731 pair is a near-miss too: its checkpoint has no arm any more.
            &[
                "deepseek_v41_text",
                "deepseek_v41_vision",
                "deepseek_v4",
                "DeepseekV4ForCausalLM",
            ],
        );
    }

    /// Qwen4-35B-A3B's two ROOT spellings, and the near-misses refused BY NAME: the shipped
    /// document's nested `qwen4_moe_text` and `qwen4_moe_vision` (a config trimmed to its text
    /// block must not choose a decode path), `Qwen4MoeForCausalLM` (the causal-LM spelling a
    /// text-only export would declare), and the sibling's root `qwen4_exp`
    /// resolving to the SIBLING rather than to this member.
    #[test]
    fn qwen4_moe_accepts_its_two_root_spellings_and_refuses_the_nested_ones() {
        admits_only_the_roots(
            Arch::Qwen4Moe,
            ["Qwen4MoeForConditionalGeneration", "qwen4_moe"],
            &["qwen4_moe_text", "qwen4_moe_vision", "Qwen4MoeForCausalLM"],
        );
        assert_eq!(from_manifest_str("qwen4_exp"), Some(Arch::QwenFlashNext));
    }

    /// GLM-5.3-Flash's two ROOT spellings; its nested halves and a text-only export's spelling
    /// resolve to nothing, and GLM-5.2's root stays GLM-5.2's.
    #[test]
    fn glm5_next_accepts_its_two_root_spellings_and_refuses_the_nested_ones() {
        admits_only_the_roots(
            Arch::Glm5Next,
            ["Glm5NextForConditionalGeneration", "glm5_next"],
            &["glm5_next_text", "glm5_next_vision", "Glm5NextForCausalLM"],
        );
        assert_eq!(from_manifest_str("glm_moe_dsa"), Some(Arch::GlmMoeDsa));
    }

    /// Inkling 2's four accepted spellings (two per member) and the three nested spellings that
    /// must not resolve — the same claim as the qwen test above, for both members of one port.
    /// `inkling2_text` is the reference class's spelling for Small's text half even though the
    /// shipped Small `text_config` omits `model_type` entirely; a document declaring it is a
    /// promoted sub-config, which is the shape this refusal exists for.
    #[test]
    fn inkling_accepts_its_root_spellings_and_refuses_the_nested_ones() {
        for (s, want) in [
            ("Inkling2LoopForConditionalGeneration", Arch::Inkling2Loop),
            ("inkling2_loop", Arch::Inkling2Loop),
            ("Inkling2ForConditionalGeneration", Arch::Inkling2),
            ("inkling2", Arch::Inkling2),
        ] {
            assert_eq!(from_manifest_str(s), Some(want), "{s:?}");
        }
        for nested in ["inkling2_loop_text", "inkling2_text", "inkling2_vision"] {
            assert!(
                from_manifest_str(nested).is_none(),
                "{nested:?} must not resolve"
            );
        }
    }
}
