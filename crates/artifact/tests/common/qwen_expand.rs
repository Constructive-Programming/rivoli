//! Every tensor name a Qwen member's census and config imply: the synthesized index both crates'
//! Qwen gates confront a census with (`crates/artifact/tests/qwen4_moe_names.rs`, through
//! `common::qwen_census`, and `crates/cli/tests/qwen_convert.rs`, through `common::qwen_fixtures`,
//! which reaches this file by `#[path]`).
//!
//! **Independent of the census's own layer check, on purpose.** Each `{L}` domain below is read
//! from the config's `layer_types` and `ple_layer_ids` directly, never through
//! `census::qwen`'s `layer_legal`, so a defect in that check refuses this index instead of
//! agreeing with it. A self-contained file because it is compiled into two test crates: it
//! names nothing but `rivoli_artifact`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::census::qwen::{Census, Family, Role};
use rivoli_artifact::qwen_config::member::FlashNext;
use rivoli_artifact::qwen_config::{QwenConfig, QwenTextConfig};
use rivoli_artifact::schema::parse_config;

/// Qwen3.8-Flash-Next's vendored `config.json`, the bytes `schema.rs` and `qwen_names.rs` pin by
/// hash.
pub const FLASH_NEXT_CONFIG: &str =
    include_str!("../../../../docs/measurement/qwen-reference/config.json");

/// A Qwen3.8-Flash-Next `config.json` through the real resolution path — the call the converter
/// makes, for the vendored bytes and for a live checkpoint's alike.
pub fn flash_next_config(text: &str) -> anyhow::Result<QwenConfig> {
    parse_config(text)
}

/// Qwen3.8-Flash-Next's vendored census.
pub fn flash_next_census() -> anyhow::Result<Census> {
    Census::of::<FlashNext>()
}

/// Qwen3.8-Flash-Next's vendored config and census as one value.
pub fn flash_next() -> (QwenConfig, Census) {
    (
        flash_next_config(FLASH_NEXT_CONFIG).expect("the shipped config must load and validate"),
        flash_next_census().expect("the vendored qwen census must parse"),
    )
}

/// The start of a table header's line for one role. The headers were derived before the draft layer
/// was converted, and still call it excluded.
pub fn role_anchor(role: Role) -> String {
    let label = match role {
        Role::Mtp => "excluded-mtp",
        role => role.label(),
    };
    format!("ROLE {label} ")
}

/// The legal `{L}` values for one pattern, from the CONFIG.
fn layer_domain(t: &QwenTextConfig, pattern: &str) -> Vec<usize> {
    if pattern.starts_with("mtp.") {
        return (0..t.mtp_num_hidden_layers).collect();
    }
    if pattern.contains(".linear_attn.") {
        return (0..t.n_layers)
            .filter(|&l| !t.layer_is_sparse_attention(l).unwrap())
            .collect();
    }
    if pattern.contains(".self_attn.") {
        return (0..t.n_layers)
            .filter(|&l| t.layer_is_sparse_attention(l).unwrap())
            .collect();
    }
    if pattern.contains(".ple.") {
        return vec![t.ple_host_layer().unwrap()];
    }
    (0..t.n_layers).collect()
}

/// One family's real tensor names, expanded from its pattern. **The expansion self-checks against
/// the census's own count**, which is what makes it a fixture rather than a guess: `{L}` x `{E}`
/// must come out at exactly the row's count for the member's layers and experts, and a wrong layer
/// domain (a `self_attn` family expanded over every layer) fails immediately.
fn expand(t: &QwenTextConfig, f: &Family) -> Vec<String> {
    let mut names = vec![f.pattern.clone()];
    for (ph, domain) in [
        ("{L}", layer_domain(t, &f.pattern)),
        ("{E}", (0..t.num_experts).collect()),
        ("{S}", (0..t.split_ngram_parts).collect()),
        // Vision block depth: `vision_config` is deliberately unbound by this port's schema, so
        // the count comes from the census row that is excluded anyway.
        ("{B}", (0..usize::try_from(f.count).unwrap()).collect()),
    ] {
        if !f.pattern.contains(ph) {
            continue;
        }
        names = names
            .iter()
            .flat_map(|n| {
                domain
                    .iter()
                    .map(move |i| n.replacen(ph, &i.to_string(), 1))
            })
            .collect();
    }
    assert_eq!(
        names.len() as u64,
        f.count,
        "{}: the expansion must reproduce the census's own count",
        f.pattern
    );
    names
}

/// Every name the member's pinned revision declares, in census order.
pub fn all_names(t: &QwenTextConfig, c: &Census) -> Vec<String> {
    c.families().iter().flat_map(|f| expand(t, f)).collect()
}
