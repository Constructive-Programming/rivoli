//! **The census against the SPEC, because the checkpoint is not on this machine.**
//!
//! > **CORRECTED 2026-08-17: the checkpoint IS on this machine now**, at
//! > `/swarm/storage/ai/rivoli/muse-glimmer-30b-assistant` — the directory search recorded
//! > below was right on 2026-08-16 and wrong the next day. The end-to-end gate this note
//! > says "cannot exist yet" exists: `crates/cli/tests/drafter_convert.rs`, which gates the
//! > REAL checkpoint's census against the checkpoint's own vendored safetensors header, and
//! > `convert_glimmer_drafter` has run against the real file (174 s, exit 0). The tests
//! > below keep their value unchanged and are not superseded: they pin the SCHEMA's
//! > defaults, while that gate pins the vendored config — two independent literals about one
//! > shipped model, and the pair is the cross-check. **The 58-vs-59 question these tests
//! > were written unable to settle is settled: 58, and there is no `fc` bias.**
//!
//! `meta-models/Muse-Glimmer-30B-assistant` is absent from `/swarm/storage/ai/` (checked
//! 2026-08-16: `glimmer-30b-bf16`, `glimmer-30b-fp8` and `muse-glimmer-30b` are all the
//! TARGET). So the converter's end-to-end gate — read a real file, write an artifact, read
//! it back — cannot exist yet, and these tests gate the half that can: that the shapes this
//! schema derives are the shapes `old:docs/reference/glimmer-architecture.md` §11 states, and that the four
//! refusals fire on the documents that reach them.
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: a firing panic IS the report
use super::*;

/// The nine integer widths as one value. Said once because two tests read the same nine in
/// the same order, and `build.rs`'s jscpd gate correctly reported the second spelling of
/// that list as a 54-token clone of the first. An ARRAY, not a tuple: rustfmt explodes a
/// nine-`usize` tuple type one element per line, and jscpd then reports THAT against the
/// nine field reads below — the gate was right both times.
fn widths(c: &DrafterConfig) -> [usize; 9] {
    [
        c.hidden_size,
        c.intermediate_size,
        c.num_hidden_layers,
        c.num_attention_heads,
        c.num_key_value_heads,
        c.head_dim,
        c.sliding_window,
        c.block_size,
        c.mask_token_id,
    ]
}

/// The shipped config, minus every defaulted field — so the defaults ARE what is tested.
fn shipped() -> DrafterConfig {
    DrafterConfig::parse(r#"{"model_type": "muse_glimmer_assistant"}"#).unwrap()
}

/// **§11's shapes, derived here and compared to the spec's own numbers.**
///
/// `encoder.fc [6656, 33280]` is the load-bearing one: 33280 = 5 × 6656 is what proves the
/// encoder concatenates one column block per `target_layer_ids` entry, and it is derived
/// from `target_layer_ids().len()` rather than written, so a schema that lost an entry
/// fails here instead of building the projection four-fifths as wide.
///
/// A TABLE rather than a column of `assert_eq!`s: the shape under each name is the claim,
/// and CodeScene reads fifteen consecutive assertion blocks as one large method.
#[test]
fn the_census_derives_the_shapes_the_spec_states() {
    let census = shipped().census();
    for (name, shape) in [
        ("encoder.fc.weight", vec![6656, 33280]),
        ("encoder.output_norm_enc.weight", vec![6656]),
        ("norm.weight", vec![6656]),
        // 32 Q heads x 128 = 4096, and 8 KV heads x 128 = 1024 — the 4:1 ratio that is NOT
        // the target's 16:1, expressed as the two projection widths a port would get wrong
        // together.
        ("layers.0.self_attn.q_proj.weight", vec![4096, 6656]),
        ("layers.0.self_attn.k_proj.weight", vec![1024, 6656]),
        ("layers.0.self_attn.v_proj.weight", vec![1024, 6656]),
        ("layers.0.self_attn.o_proj.weight", vec![6656, 4096]),
        // WEIGHTED per-head QK-norms: tensors the target does not ship at all.
        ("layers.4.self_attn.q_norm.weight", vec![128]),
        ("layers.4.self_attn.k_norm.weight", vec![128]),
        ("layers.4.mlp.gate_proj.weight", vec![19968, 6656]),
        ("layers.4.mlp.up_proj.weight", vec![19968, 6656]),
        ("layers.0.input_layernorm.weight", vec![6656]),
        ("layers.4.mlp.down_proj.weight", vec![6656, 19968]),
        // TWO norms per layer, not the target's four: no post-FFN norm, no sandwich pair.
        ("layers.4.post_attention_layernorm.weight", vec![6656]),
    ] {
        assert_eq!(shape_of(&census, name), shape, "{name}");
    }
}

/// **58 names, each exactly once, and no vocabulary tensor.**
///
/// The spec's prose says 59 while its own enumeration derives 58. Stated as a number here
/// so the difference is a gate the converter's set-equality walk NAMES on first contact
/// with a real checkpoint, rather than a tensor silently copied or silently dropped.
/// Whichever way it resolves, this assert is the thing that has to move.
///
/// The count alone does NOT stop the census SHRINKING: duplicating one entry of
/// `DRAFTER_LAYER_TENSORS` over another of the same shape keeps the length and the byte
/// total, and only loses a name. Found by review 2026-08-16.
#[test]
fn the_census_is_fifty_eight_distinct_names() {
    let census = shipped().census();
    // All eleven per-layer names are pinned by the test above, so the `_ => vec![h]` arm in
    // `layer_weight_shape` can only be reached by a TWELFTH name — and that moves this
    // count.
    assert_eq!(census.len(), 58);
    let mut unique = std::collections::BTreeSet::new();
    for (name, _) in &census {
        assert!(
            unique.insert(name.as_str()),
            "duplicated census entry {name}"
        );
    }
    // No embedding and no lm_head: the drafter borrows the target's, and their ABSENCE is
    // asserted rather than assumed (the converter treats their presence as an error).
    assert!(
        !census
            .iter()
            .any(|(n, _)| n.contains("embed_tokens") || n.contains("lm_head")),
        "the drafter census must not contain a vocabulary tensor"
    );
}

/// **The census reconciles the PUBLISHED file size, which settles §11's own tensor count.**
///
/// The spec states 5,111,976,608 B and 2.556 B params for `Muse-Glimmer-30B-assistant`, and
/// says "59 tensors" while its own per-layer enumeration derives 58. Summing this census bf16
/// gives 2,555,985,152 params = 5,111,970,304 B, leaving **6,304 B** — which is exactly a
/// safetensors 8-byte length prefix plus a 6,296-byte JSON header, 108.6 B per entry over 58
/// names like `layers.0.self_attn.q_proj.weight`. There is no room for a 59th tensor of any
/// meaningful size, so **58 is the count and the spec's prose is a miscount** — derived here,
/// 2026-08-16, not inherited. The converter still compares by exact SET equality, so if a real
/// checkpoint ever disagrees it is NAMED rather than silently copied or dropped, and this
/// assert is what has to move.
///
/// The same arithmetic corrects the pin figure the M17 plan carries: 5,111,976,608 B is
/// **5.112 GB = 4.761 GiB**, not "5.1 GiB".
#[test]
fn the_census_accounts_for_the_published_checkpoint_size() {
    let params = census_params(&shipped().census());
    assert_eq!(params, 2_555_985_152, "census params (spec: 2.556 B)");
    let published = 5_111_976_608usize;
    assert_eq!(
        published - params * 2,
        6_304,
        "unaccounted bytes = safetensors prefix + JSON header"
    );
}

/// **Every field is read from JSON under the spelling written here.** With a default on all
/// twelve and no `deny_unknown_fields`, a mis-spelled serde key is INDISTINGUISHABLE from an
/// omitted one — the struct silently takes the default, and for the shipped drafter every
/// default coincides with the real value, so the whole schema would be right by luck and
/// wrong for any other checkpoint. `head_dim` is the sharpest case: 6656/32 = 208, not 128,
/// so a misread there cannot be recovered from the other widths. This supplies all twelve at
/// NON-default values and requires each to arrive. Found by review 2026-08-16.
///
/// The `#[serde(flatten)]` backbone is exactly the change this test exists to judge: a
/// flattened field that stopped reading its key would leave the default in place.
#[test]
fn every_field_is_actually_read_from_its_json_key() {
    let c = DrafterConfig::parse(
        r#"{"model_type": "muse_glimmer_assistant", "hidden_size": 64,
            "intermediate_size": 96, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8, "rms_norm_eps": 2e-5,
            "sliding_window": 32, "block_size": 6, "mask_token_id": 41,
            "rope_theta": 10000.0, "target_layer_ids": [0, 1],
            "layer_types": ["sliding_attention", "sliding_attention"]}"#,
    )
    .unwrap();
    assert_eq!(widths(&c), [64, 96, 2, 4, 2, 8, 32, 6, 41]);
    assert!((c.rms_norm_eps - 2e-5).abs() < 1e-12);
    assert!((c.rope_theta - 10000.0).abs() < f64::EPSILON);
    assert_eq!(c.target_layer_ids(), vec![0, 1]);
    assert_eq!(c.layer_types.as_deref().map(<[String]>::len), Some(2));
    // The shapes follow the fields, so a key read into the wrong field shows up here.
    assert_eq!(
        c.census()
            .iter()
            .find(|(n, _)| n == "layers.1.self_attn.q_proj.weight")
            .unwrap()
            .1,
        vec![32, 64]
    );
    assert_eq!(c.census().len(), 2 * 11 + 3);
}

/// The defaults are the reference's, so a config that omits a field parses as the reference
/// would BUILD it — the §11 block that a port otherwise transcribes by hand.
#[test]
fn the_defaults_are_the_shipped_drafters() {
    let c = shipped();
    assert_eq!(widths(&c), [6656, 19968, 5, 32, 8, 128, 2048, 16, 201_818]);
    assert!((c.rms_norm_eps - 1e-5).abs() < f64::EPSILON);
    assert_eq!(c.target_layer_ids(), vec![1, 13, 25, 37, 49]);
    assert!((c.rope_theta - 500_000.0).abs() < f64::EPSILON);
}

/// Every refusal, each on the document that reaches it and on nothing else. A refusal test
/// that only asserts non-zero exit passes when the guard is deleted and something else
/// fails, so each names a fragment of its own message.
#[test]
fn each_refusal_fires_on_its_own_document() {
    let with = |extra: &str| {
        DrafterConfig::parse(&format!(
            r#"{{"model_type": "muse_glimmer_assistant"{extra}}}"#
        ))
    };
    assert!(with("").is_ok(), "the shipped config must parse");
    for (extra, want) in [
        (
            r#", "num_key_value_heads": 7"#,
            "does not group onto num_key_value_heads",
        ),
        // `ensure_gqa`'s own zero guard, on the one shape it alone catches: `0.is_multiple_of(0)`
        // is true, so without it this refuses one check later as "num_attention_heads is 0".
        (
            r#", "num_attention_heads": 0, "num_key_value_heads": 0"#,
            "num_attention_heads 0 does not group onto num_key_value_heads 0",
        ),
        (r#", "hidden_size": 0"#, "hidden_size is 0 —"),
        (r#", "block_size": 1"#, "leaves no candidate"),
        (r#", "target_layer_ids": [13, 1]"#, "strictly increasing"),
        (r#", "target_layer_ids": []"#, "strictly increasing"),
        (
            r#", "layer_types": ["full_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"]"#,
            "every shipped drafter layer is sliding_attention",
        ),
        (r#", "layer_types": ["sliding_attention"]"#, "for 5 layers"),
    ] {
        assert_refused(with, extra, want);
    }
    // The wrong DOCUMENT, reported as itself rather than as a missing width — the whole
    // reason the model_type check runs before serde does.
    let e = DrafterConfig::parse(r#"{"model_type": "muse_glimmer_text"}"#).unwrap_err();
    assert!(format!("{e:#}").contains("not a DFlash drafter checkpoint"));
}
