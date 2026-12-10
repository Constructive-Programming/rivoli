//! The V4.1 root and named-setting refusals, one mutation of the vendored shipped document per
//! check, through the shared `common` generators so the mutate-parse-match loop exists once.

use rivoli_artifact::v41_config::V41Config;

mod common;

const SHIPPED: &str = include_str!("../../../docs/measurement/v41-reference/config.json");

#[test]
fn the_root_identity_and_dtype_are_refused() {
    common::padded_architectures_refusal::<V41Config>(common::Object::root(SHIPPED));
    common::root_fp16_refusal::<V41Config>(common::Object::root(SHIPPED));
}

#[test]
fn the_pinned_flags_are_refused() {
    common::each_pinned_flag::<V41Config>(
        common::Object::text(SHIPPED),
        &[
            ("attention_bias", false),
            ("use_cache", true),
            ("tie_word_embeddings", false),
            ("norm_topk_prob", true),
        ],
    );
}
