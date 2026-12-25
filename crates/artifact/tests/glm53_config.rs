//! The GLM-5.3-Flash load boundary: the vendored `config.json` parses and states this model's
//! facts, and every bound value refuses by name when changed. No GPU, network or checkpoint.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use common::glm53::CONFIG as SHIPPED;
use rivoli_artifact::glm53_config::{Glm53Config, LINEAR_ATTENTION, SPARSE_ATTENTION};
use rivoli_artifact::schema::parse_config;
use serde_json::{Value, json};

#[test]
fn the_vendored_config_parses_and_states_its_facts() {
    let cfg: Glm53Config = parse_config(SHIPPED).expect("the shipped config must load");
    let t = &cfg.text;
    assert_eq!((t.num_hidden_layers, t.stored_layers()), (45, 46));
    let sparse: Vec<usize> = (0..45).filter(|&l| t.is_sparse_attention(l)).collect();
    assert_eq!(sparse, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]);
    assert!(t.is_sparse_attention(45), "the MTP layer runs DSA");
    assert_eq!((t.is_moe(2), t.is_moe(3)), (false, true));
    assert_eq!((t.n_routed_experts, t.num_experts_per_tok), (288, 8));
    assert_eq!(cfg.quantization_config.scheme.weight_block_size, [128, 128]);
}

/// A value of the same JSON type as `value` and unequal to it.
fn changed(value: &Value) -> Value {
    match value {
        Value::Bool(b) => json!(!b),
        Value::Number(n) if n.is_u64() => json!(n.as_u64().unwrap() + 1),
        Value::Number(n) => json!(n.as_f64().unwrap() * 2.0 + 1.0),
        Value::String(s) => json!(format!("{s}x")),
        Value::Array(a) => json!(a[..a.len() - 1]),
        other => panic!("no change defined for {other}"),
    }
}

/// Keys the module header declares unbound.
const UNBOUND: [&str; 4] = [
    "initializer_range",
    "router_aux_loss_coef",
    "output_router_logits",
    "use_cache",
];

/// Walks the DOCUMENT's keys, so a field nobody pinned is found rather than forgotten: every
/// key of `object` outside `UNBOUND` is changed and must be refused by its own name. Returns
/// how many were examined.
fn every_key_is_pinned(object: &str, prefix: &str) -> usize {
    let doc: Value = serde_json::from_str(SHIPPED).unwrap();
    let keys = doc.pointer(object).unwrap().as_object().unwrap();
    let mut examined = 0;
    for (key, value) in keys {
        if UNBOUND.contains(&key.as_str()) || value.is_object() {
            continue;
        }
        let pointer = format!("{object}/{key}");
        let want = format!("{prefix}{key}");
        common::each_refusal::<Glm53Config>(SHIPPED, &[(&pointer, changed(value), &want)]);
        examined += 1;
    }
    examined
}

#[test]
fn every_bound_key_refuses_a_change_by_name() {
    assert_eq!(every_key_is_pinned("/text_config", ""), 53);
    let kda = "/text_config/linear_attn_config";
    assert_eq!(every_key_is_pinned(kda, "linear_attn_config."), 6);
    let quant = "quantization_config.";
    for key in [
        "quant_method",
        "fmt",
        "activation_scheme",
        "weight_block_size",
    ] {
        let pointer = format!("/quantization_config/{key}");
        let doc: Value = serde_json::from_str(SHIPPED).unwrap();
        let value = changed(doc.pointer(&pointer).unwrap());
        let want = format!("{quant}{key}");
        common::each_refusal::<Glm53Config>(SHIPPED, &[(&pointer, value, &want)]);
    }
}

#[test]
fn the_identity_and_the_layer_map_are_refused_by_name() {
    let mut swapped = vec![LINEAR_ATTENTION; 45];
    for l in (2..45).step_by(4) {
        swapped[l] = SPARSE_ATTENTION;
    }
    let foreign = "unsupported architecture";
    let rows: &[(&str, Value, &str)] = &[
        ("/model_type", json!("glm5_next_text"), foreign),
        ("/architectures", json!(["Glm5NextForCausalLM"]), foreign),
        (
            "/tie_word_embeddings",
            json!(true),
            "tie_word_embeddings is true",
        ),
        (
            "/text_config/model_type",
            json!("glm5_next"),
            "model_type is \"glm5_next\"",
        ),
        (
            "/text_config/layer_types",
            json!(swapped),
            "layer_types[2] is not",
        ),
        (
            "/text_config/norm_topk_prob",
            json!(false),
            "norm_topk_prob is false, not true",
        ),
        (
            "/text_config/scoring_func",
            json!("softmax"),
            "scoring_func is \"softmax\"",
        ),
        (
            "/text_config/qk_rope_head_dim",
            json!(8),
            "qk_rope_head_dim is 8, not 0",
        ),
        ("/text_config/n_group", json!(8), "n_group is 8, not 1"),
        (
            "/quantization_config/weight_block_size",
            json!([32, 32]),
            "weight_block_size is [32, 32]",
        ),
    ];
    common::each_refusal::<Glm53Config>(SHIPPED, rows);
    common::padded_architectures_refusal::<Glm53Config>(common::Object::root(SHIPPED));
}
