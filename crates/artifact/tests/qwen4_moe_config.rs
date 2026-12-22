//! The Qwen4-35B-A3B load boundary (stage Q4, "Config", of
//! `docs/investigations/qwen4-35b-a3b-port.md`): the vendored `config.json` parses through the
//! member's wrapper and states this model's facts, each member's document is refused by the
//! other member's wrapper, and the two checks this member brought are refusals by name — the
//! text half's spelling as member data, and `ple_embed_dim == hidden_size` (plan §1).
//!
//! Every refusal mutates the REAL vendored file through `common`'s generic helpers, the
//! precedent `qwen_config.rs` follows for the sibling; the member-neutral text checks are that
//! file's, run on the same schema, and are not restated here. No GPU, no network, no checkpoint.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

// This member's document, pinned by FNV-1a in `qwen4_moe_pins.rs`.
use common::qwen_census::QWEN4_MOE_CONFIG as MEMBER;
use rivoli_artifact::arch::Arch;
use rivoli_artifact::qwen_config::member::{CONTEXT_LIMITS, EXPERT_ARITH, ExpertArith};
use rivoli_artifact::qwen_config::{Qwen4MoeConfig, QwenConfig};
use rivoli_artifact::schema::{ArchConfig, parse_config};
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// Qwen3.8-Flash-Next's document, pinned in `qwen_names.rs`.
const SIBLING: &str = include_str!("../../../docs/measurement/qwen-reference/config.json");

/// The refusal `T` gives `document`, or an empty string when it parsed.
fn refusal_by<T: ArchConfig>(document: &str) -> String {
    common::qwen_census::refused(parse_config::<T>(document))
}

/// The vendored config parses through `parse_config` — the door every converter and loader uses,
/// which runs the root-only sniff before serde and `validate` after — and every value asserted is
/// read from the vendored file and stated in the plan: 40 layers and 256 experts (§3's routed row,
/// "40 layers x 256 experts x 3"), vocab 248,320 (§2's tokenizer row), the two head ratios
/// (§1's table: GDN value:key 2, GQA group 8). The pattern 10 x (3 GatedDeltaNet + 1 QSA) and
/// top-8 are the file's `layer_types` and `num_experts_per_tok`.
#[test]
fn the_vendored_config_parses_as_this_member_and_states_its_facts() {
    let cfg: Qwen4MoeConfig = parse_config(MEMBER).expect("Qwen4-35B-A3B's own config must load");
    assert_eq!(Qwen4MoeConfig::ARCH, Arch::Qwen4Moe);
    assert_eq!(cfg.model_type, "qwen4_moe");
    assert_eq!(cfg.architectures, ["Qwen4MoeForConditionalGeneration"]);
    let t = &cfg.text;
    assert_eq!(t.model_type, "qwen4_moe_text", "the TEXT half's spelling");
    assert_eq!((t.n_layers, t.hidden, t.vocab), (40, 2048, 248_320));
    // 10 groups of three GatedDeltaNet layers closed by one QSA layer, per layer, through the
    // accessor that reads the ARRAY — the pattern written as the plan states it.
    let sparse: Vec<bool> = (0..t.n_layers)
        .map(|l| t.layer_is_sparse_attention(l).unwrap())
        .collect();
    assert_eq!(sparse, [[false, false, false, true]; 10].concat());
    assert_eq!((t.num_experts, t.top_k), (256, 8));
    // The head ratios every sibling fixture carries at 3 and 12 (plan §1).
    assert_eq!((t.n_heads, t.num_key_value_heads), (16, 2));
    assert_eq!(t.n_heads / t.num_key_value_heads, 8, "GQA group");
    assert_eq!((t.linear_num_value_heads, t.linear_num_key_heads), (32, 16));
    assert_eq!(
        t.linear_num_value_heads / t.linear_num_key_heads,
        2,
        "GDN value:key"
    );
    // The width equality this member's admission added, and the one-indexed PLE host (§3).
    assert_eq!(t.ple_embed_dim, t.hidden);
    assert_eq!(t.ple_host_layer().unwrap(), 1);
}

/// Each member's vendored document is refused by the OTHER member's wrapper, by architecture and
/// before any dimension is read: the refusal names the document's spelling and the schema's
/// member, so a reader is not sent after whichever key the wrong schema checks first.
#[test]
fn each_members_document_is_refused_by_the_other_members_wrapper() {
    for (err, spelling, schema) in [
        (
            refusal_by::<Qwen4MoeConfig>(SIBLING),
            "\"qwen4_exp\"",
            "Qwen4Moe",
        ),
        (
            refusal_by::<QwenConfig>(MEMBER),
            "\"qwen4_moe\"",
            "QwenFlashNext",
        ),
    ] {
        let want = format!("but this is the {schema} schema");
        assert!(
            err.contains(spelling) && err.contains(&want),
            "wanted a refusal naming {spelling} and {want:?}; got: {err:?}"
        );
    }
}

/// `ple_embed_dim != hidden_size` is refused naming both keys, on BOTH members: the engine's
/// Qwen arm is one arm, so the check sits in the shared text schema. 1024 and 1280 divide into
/// the 16 n-gram heads, so the divisibility refusal cannot be the one that fires.
#[test]
fn a_ple_width_unequal_to_the_trunk_is_refused_by_name() {
    let pointer = "/text_config/ple_embed_dim";
    common::each_refusal::<Qwen4MoeConfig>(
        MEMBER,
        &[(
            pointer,
            json!(1024),
            "ple_embed_dim 1024 != hidden_size 2048",
        )],
    );
    common::each_refusal::<QwenConfig>(
        SIBLING,
        &[(
            pointer,
            json!(1280),
            "ple_embed_dim 1280 != hidden_size 2560",
        )],
    );
}

/// The text half's spelling is member DATA: the sibling's `qwen4_exp_text` is refused here as
/// firmly as this member's vision tower or its root string promoted into `text_config`. And the
/// root check is one more call to the shared `ensure_root_pair`: a padded `architectures` list
/// resolves through the sniff and only that call refuses it.
#[test]
fn a_wrong_text_half_or_a_padded_root_is_refused() {
    let want = "the text half's spelling is \"qwen4_moe_text\"";
    let rows: Vec<(&str, Value, &str)> = ["qwen4_exp_text", "qwen4_moe_vision", "qwen4_moe"]
        .into_iter()
        .map(|wrong| ("/text_config/model_type", json!(wrong), want))
        .collect();
    common::each_refusal::<Qwen4MoeConfig>(MEMBER, &rows);
    common::padded_architectures_refusal::<Qwen4MoeConfig>(common::Object::root(MEMBER));
}

#[test]
fn vendored_configs_map_to_their_arithmetic() {
    let flash: QwenConfig = parse_config(SIBLING).expect("sibling config parses");
    let qwen4: Qwen4MoeConfig = parse_config(MEMBER).expect("qwen4 config parses");
    assert_eq!(
        flash.text.expert_arith().expect("row"),
        ExpertArith::Pow2Prescaled
    );
    assert_eq!(
        qwen4.text.expert_arith().expect("row"),
        ExpertArith::AmaxDivBf16
    );
}

#[test]
fn unknown_text_model_type_is_refused() {
    let mut cfg: Qwen4MoeConfig = parse_config(MEMBER).expect("qwen4 config parses");
    cfg.text.model_type = "not_a_member_text".to_owned();
    let err = cfg.text.expert_arith().expect_err("no row");
    let msg = err.to_string();
    assert!(
        msg.contains("no routed-expert arithmetic is declared for text model_type"),
        "{msg}"
    );
    assert!(msg.contains("not_a_member_text"), "{msg}");
}

#[test]
fn tables_name_the_same_distinct_members() {
    // No member list is exposed to derive a row count from, so distinctness is what is
    // checkable: a duplicate key would make the later row unreachable.
    let keys: BTreeSet<_> = EXPERT_ARITH.iter().map(|&(k, _)| k).collect();
    assert_eq!(keys.len(), EXPERT_ARITH.len());
    let limits: BTreeSet<_> = CONTEXT_LIMITS.iter().map(|&(k, _)| k).collect();
    assert_eq!(limits.len(), CONTEXT_LIMITS.len());
    assert_eq!(limits, keys);
}
