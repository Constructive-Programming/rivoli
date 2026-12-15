//! **`convert_qwen` on Qwen4-35B-A3B, against a synthesized source** — stage Q4's converter gate
//! (`docs/investigations/qwen4-35b-a3b-port.md`). The same binary as `qwen_convert.rs`'s, which
//! must pick this member from the source's root pair alone and then run on the member's own
//! census table, config wrapper and aux list.
//!
//! Every expected count is read off the member's vendored `tensor-families.tsv` header (the
//! census line arm by arm, the v1 consumed count) or computed from its config, never typed. The run
//! stops on the synthesized index's one absent shard, the step after every pre-weight check, so
//! the positive arm is evidence that every check passed and each refusal names its own fragment.
//! The converter-internal cells (the F32 grid path, the transposed-grid refusal, tensor
//! conservation) are the binary's own unit tests, `src/bin/convert_qwen/tests.rs`.
//!
//! No GPU, no device, no network.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use common::qwen_fixtures::{
    BIN, SHARD, a_layer_range_past_the_member_is_refused, a_vanished_routed_weight_is_refused,
    an_unknown_family_is_refused, assert_census_arms, census_arms_from_header,
    every_aux_file_is_refused_by_name, run_to_the_shard, source,
};
use rivoli_artifact::qwen_config::member::{FlashNext, Qwen4Moe, QwenMember};

mod common;

/// **The positive arm: the member is resolved from the root pair, every pre-weight check passes on
/// the member's own table, and the census line is the header's, arm by arm.** A converter that ran
/// Qwen3.8-Flash-Next's census or wrapper here would refuse long before the shard (another
/// population, another root pair), and `expect_refusal` fails on any refusal but [`SHARD`]'s.
///
/// RED OBSERVED (planted): `Arch::Qwen4Moe => convert::<Qwen4Moe>(&args)` changed to
/// `convert::<FlashNext>(&args)` makes the aux preflight, which runs before the config is loaded,
/// refuse with Flash-Next's list (`tokenizer.json is missing from …/src`) instead of reaching the
/// shard, and `expect_refusal` reddens naming that refusal.
#[test]
fn the_member_is_resolved_and_its_census_line_is_its_header() {
    let log = run_to_the_shard::<Qwen4Moe>("qwen4-convert-ok");
    let member = format!(
        "member {} ({}), chain fp8->fp8 (copy; f32 scale grids copied)",
        Qwen4Moe::ROOT_ARCHITECTURE,
        Qwen4Moe::ROOT_MODEL_TYPE
    );
    assert!(
        log.contains(&member),
        "the log must name the member from its data: {log}"
    );
    assert_census_arms(&log, &census_arms_from_header::<Qwen4Moe>());
}

/// **A name outside the member's table is refused, and the refusal names the member's table**,
/// the one `Census::of::<Qwen4Moe>()` loaded.
#[test]
fn a_tensor_family_the_member_table_does_not_know_is_refused() {
    an_unknown_family_is_refused::<Qwen4Moe>("qwen4-convert-newfam");
}

/// **One routed weight removed is refused by its family's count**, the count from the member's
/// config.
#[test]
fn a_family_that_partly_vanished_is_refused_by_the_member_count() {
    a_vanished_routed_weight_is_refused::<Qwen4Moe>("qwen4-convert-vanish", 17, 201);
}

/// **The member's aux list, each file refused BY NAME before any shard is opened** — and it is
/// the tiktoken list: no `tokenizer.json` and no `chat_template.jinja` is asked of this source
/// (the positive arm runs on a source holding neither).
///
/// The literal list below is the oracle the member table's `aux_files` is held to.
///
/// RED PROOF (planted): `"tiktoken.model",` dropped from `Qwen4Moe`'s `aux_files` in
/// `census/qwen/tables.rs` reddens the oracle comparison, left the two-name table list, right this
/// three-name literal.
#[test]
fn every_missing_member_aux_file_is_refused_by_name() {
    every_aux_file_is_refused_by_name::<Qwen4Moe>(
        "qwen4-convert-aux",
        &[
            "tiktoken.model",
            "tokenizer_config.json",
            "generation_config.json",
        ],
    );
}

/// **A `tokenizer.json` beside a tiktoken member's artifact is refused**, because
/// `Tokenizer::load` prefers it; and the same file beside Qwen3.8-Flash-Next's artifact is not,
/// because that member's vocabulary IS a `tokenizer.json` and the copy overwrites it — the Flash
/// arm reaching the shard is what shows the refusal is the member's data, not a blanket rule.
///
/// RED PROOF (planted): `!shadow.exists()` changed to `true` in `refuse_shadowed_vocabulary`
/// reddens the first arm, `expected a refusal naming "would shadow this artifact's
/// tiktoken.model"`, the run reaching the shard instead.
#[test]
fn a_tokenizer_json_beside_a_tiktoken_artifact_is_refused() {
    for ((root, src, out), want) in [
        (
            source::<Qwen4Moe>("qwen4-convert-shadow", |_| {}),
            "would shadow this artifact's tiktoken.model",
        ),
        (
            source::<FlashNext>("qwen4-convert-shadow-flash", |_| {}),
            SHARD,
        ),
    ] {
        std::fs::write(out.join("tokenizer.json"), r#"{"model":{"type":"BPE"}}"#)
            .expect("plant a stale tokenizer.json");
        BIN.at(&src, &out).refuses(&[], want);
        common::clean(&root);
    }
}

/// **A root pair that names no Qwen member is refused before any member is assumed** — the
/// sniff resolves it, and the converter has no arm for it.
#[test]
fn a_root_pair_naming_no_qwen_member_is_refused() {
    let (root, src, out) = source::<Qwen4Moe>("qwen4-convert-foreign", |_| {});
    let foreign = r#"{"model_type":"kimi_k3","architectures":["KimiK3ForConditionalGeneration"]}"#;
    std::fs::write(src.join("config.json"), foreign).expect("write a foreign root pair");
    BIN.at(&src, &out)
        .refuses(&[], "which is not a member of the Qwen arm");
    common::clean(&root);
}

/// The layer range is bounded by the MEMBER's layer count, read from its config: `--to 40` reaches
/// the shard, `--to 41` is refused.
///
/// RED PROOFS (planted, `crates/artifact/src/format/set.rs` `requested_layers`): `to <= allowed.end`
/// changed to `to < allowed.end` refuses `--to 40`, and `expect_refusal` reddens expecting the
/// shard; changed to `to <= allowed.end + 1` lets `--to 41` through to the shard, and it reddens
/// expecting `layer range [0, 41) is not inside this model's [0, 40)`.
#[test]
fn a_layer_range_outside_the_member_is_refused() {
    a_layer_range_past_the_member_is_refused::<Qwen4Moe>("qwen4-convert-range");
}
