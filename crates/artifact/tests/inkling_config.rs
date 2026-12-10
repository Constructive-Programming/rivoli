//! The Inkling load boundary: both shipped members parse, and every setting either file pins is
//! refused for its own reason — one mutation of the vendored shipped document per row. The root,
//! dtype, GQA and flag rows go through the shared `common` generators; the member-specific rows
//! use `refuses`, which writes a key under a PARENT object because two of Small's rows add a key
//! its file does not carry.

// Meta-gate: a mutation that is wrongly ACCEPTED must panic loudly and name itself.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rivoli_artifact::inkling_config::{Inkling2Config, Inkling2LoopConfig};
use rivoli_artifact::schema::{ArchConfig, parse_config};
use serde_json::{Value, json};

mod common;

const MINI: &str = include_str!("../../../docs/measurement/inkling2-reference/mini/config.json");
const SMALL: &str =
    include_str!("../../../docs/measurement/inkling2-reference/small-mxfp8/config.json");

/// One negative row: the pointer to the OBJECT the key lives in, the key, the value written
/// there, and the fragment the refusal must name.
///
/// A TABLE rather than one call per row: `refuses::<T>(BASE, |d| …, "…")` is a five-line call
/// whose normalized tokens are the same for every row, which is a jscpd clone the moment
/// there are two of them. The pointer addresses the PARENT because two rows write a key the
/// shipped file does not carry, and `Value::pointer_mut` cannot create a missing key.
type Row<'a> = (&'a str, &'a str, Value, &'a str);

/// Apply every row to a fresh copy of the shipped `base` document, parse it as `T`, and
/// require the refusal to name that row's fragment.
///
/// Each row starts from the vendored FILE, so there is no transcribed base for the
/// checkpoint's values to drift away from; a row that stopped refusing would score the
/// unmutated document, which the positive cell below proves parses.
fn refuses<T: ArchConfig>(base: &str, rows: &[Row<'_>]) {
    for (parent, key, value, want) in rows {
        let mut document: Value = serde_json::from_str(base).expect("the vendored config is JSON");
        let object = document
            .pointer_mut(parent)
            .expect("the row's parent pointer must name an object");
        object[*key] = value.clone();
        let err = parse_config::<T>(&document.to_string())
            .err()
            .unwrap_or_else(|| panic!("{parent}/{key} was mutated and still parsed"));
        let text = format!("{err:#}");
        assert!(
            text.contains(*want),
            "{parent}/{key} refused, but not for the reason under test: {text}"
        );
    }
}

/// The base every mutation starts from: both shipped members parse.
#[test]
fn both_shipped_members_parse() {
    parse_config::<Inkling2LoopConfig>(MINI).expect("Mini's own config must load");
    parse_config::<Inkling2Config>(SMALL).expect("Small's own config must load");
}

/// Mini's member-specific settings: the loop recurrence, the member split, the widths, and
/// the DERIVED sliding-layer list (the root, dtype, GQA and flag rows are
/// below). Each row names the branch it holds, so a guard that stopped
/// refusing reddens on its own row rather than on a bare `is_err()`.
#[test]
fn mini_refuses_its_member_specific_settings() {
    refuses::<Inkling2LoopConfig>(
        MINI,
        &[
            (
                "/text_config/loop_config",
                "is_varloop",
                json!(true),
                "is_varloop",
            ),
            // 6 is the block size; 7 sits mid-block, off the residual grid.
            (
                "/text_config/loop_config",
                "core_start",
                json!(7),
                "loop_config",
            ),
            (
                "/quantization_config",
                "quant_method",
                json!("fp8"),
                "quantization_config",
            ),
            (
                "/text_config",
                "pre_norm_pre_affine",
                json!(false),
                "pre_norm_pre_affine",
            ),
            (
                "/text_config",
                "sconv_kernel_size",
                json!(3),
                "sconv_kernel_size",
            ),
            (
                "/text_config",
                "n_shared_experts",
                json!(1),
                "n_shared_experts",
            ),
            (
                "/text_config",
                "hidden_size",
                json!(0),
                "hidden_size is 0 —",
            ),
            (
                "/text_config",
                "local_layer_ids",
                json!([0, 1]),
                "local_layer_ids",
            ),
        ],
    );
}

/// Small is the NON-looped member with no nested text spelling, and its `[1, 32]` scale block
/// is the truth `hf_quant_config.json`'s `[32, 32]` refutes (trap T1) — a document claiming
/// the square block is refused rather than admitted.
#[test]
fn small_refuses_mini_only_keys_and_the_square_scale_block() {
    refuses::<Inkling2Config>(
        SMALL,
        &[
            (
                "/text_config",
                "loop_config",
                json!({
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false,
                }),
                "carries loop_config",
            ),
            (
                "/text_config",
                "model_type",
                json!("inkling2_text"),
                "declares model_type",
            ),
            (
                "/quantization_config",
                "weight_block_size",
                json!([32, 32]),
                "weight_block_size",
            ),
        ],
    );
}

#[test]
fn both_members_refuse_the_root_pins() {
    common::padded_architectures_refusal::<Inkling2LoopConfig>(common::Object::root(MINI));
    common::padded_architectures_refusal::<Inkling2Config>(common::Object::root(SMALL));
    common::root_fp16_refusal::<Inkling2LoopConfig>(common::Object::root(MINI));
}

/// The text stack's own dtype, and 24 query heads onto 7 KV heads on each geometry in turn.
#[test]
fn mini_refuses_a_wrong_text_dtype_and_a_ragged_grouping() {
    common::each_refusal::<Inkling2LoopConfig>(
        MINI,
        &[
            (
                "/text_config/torch_dtype",
                json!("float16"),
                "text_config.torch_dtype is \"float16\", not \"bfloat16\"",
            ),
            (
                "/text_config/num_key_value_heads",
                json!(7),
                "num_attention_heads 24 does not group onto num_key_value_heads 7",
            ),
            (
                "/text_config/swa_num_key_value_heads",
                json!(7),
                "swa_num_attention_heads 24 does not group onto swa_num_key_value_heads 7",
            ),
        ],
    );
}

#[test]
fn mini_refuses_each_pinned_flag() {
    common::each_pinned_flag::<Inkling2LoopConfig>(
        common::Object::text(MINI),
        &[
            ("q_bias", false),
            ("o_bias", false),
            ("use_value_norm_no_gamma", true),
            ("attn_res_normalize_values", true),
            ("use_gate_bias", true),
        ],
    );
}
