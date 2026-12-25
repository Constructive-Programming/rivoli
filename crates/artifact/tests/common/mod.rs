//! Shared helpers for the per-architecture load-boundary gates (`glimmer_config.rs`,
//! `v41_config.rs`, `k3_config.rs`, `qwen_config.rs`, `inkling_config.rs`).
//!
//! **It exists because jscpd said so, which is this tree's rule for when a helper is shared.**
//! `v4_config.rs` arrived at M8 as the second gate built on "mutate the shipped config at a JSON
//! pointer and require the refusal to name its reason", and `crates/cli/build.rs` reported four
//! clones against `glimmer_config.rs` on the first compile. The response the repo prescribes is
//! to factor, never to exempt — see `crates/cli/tests/common/mod.rs`, whose own header records
//! the same growth rule and the same trigger.
//!
//! Generic over [`ArchConfig`] rather than per-model: the property under test is the *schema*
//! contract, which is one contract with many implementors, and a per-model copy is exactly the
//! thing that lets one gate acquire a fix the others silently do not.

// Compiled into EACH including binary; neither uses every helper. The engine tests' common and
// the cli's carry the same argument.
#![allow(dead_code)]
// Meta-gate: a mutation that is wrongly ACCEPTED must panic loudly and name itself.
#![allow(clippy::unwrap_used, clippy::expect_used)]

/// GLM-5.3-Flash's vendored config and shard digest.
pub mod glm53;
/// The arming switches of the live cells: what an absent source and a mis-pointed one each do.
pub mod live;
/// The pin gates' recompute and the header-only safetensors read.
pub mod pins;
/// Qwen4-35B-A3B's vendored reference directory and its tokenizer.
pub mod qwen4_moe;
/// The Qwen census gate's vendored bytes, parsed census and header readers.
pub mod qwen_census;
/// The encoding gold-vector plumbing (`v41_encoding_gold.rs`).
pub mod vectors;

use rivoli_artifact::schema::{ArchConfig, parse_config};
use serde_json::Value;

/// The refusal message for `shipped` with the value at `pointer` replaced, or a panic naming
/// the mutation that was wrongly ACCEPTED.
///
/// **The panic is the point**: a refusal test whose subject silently parses is the false green
/// these gates exist to prevent. A missing `pointer` panics too, so a test row that stops
/// naming a real key in the document reddens rather than quietly testing nothing.
///
/// Goes through [`parse_config`] — the same entry every converter uses. A test that constructed
/// the config struct directly would skip both the architecture check and `validate`, which are
/// the two things under test.
pub fn refusal<T: ArchConfig>(shipped: &str, pointer: &str, value: Value) -> String {
    refusal_by(parses::<T>, shipped, pointer, value)
}

/// [`parse_config`] as the plain accept/refuse door [`refusal_by`] takes.
fn parses<T: ArchConfig>(document: &str) -> anyhow::Result<()> {
    parse_config::<T>(document).map(drop)
}

/// [`refusal`] over any load door, for a schema whose `Arch` variant does not exist yet.
pub fn refusal_by(
    parse: impl Fn(&str) -> anyhow::Result<()>,
    shipped: &str,
    pointer: &str,
    value: Value,
) -> String {
    let mut doc: Value = serde_json::from_str(shipped).unwrap();
    let slot = doc
        .pointer_mut(pointer)
        .unwrap_or_else(|| panic!("{pointer} is not a path in the shipped config"));
    *slot = value;
    match parse(&doc.to_string()) {
        Ok(()) => panic!("{pointer} was mutated to a wrong value and the config still parsed"),
        Err(e) => format!("{e:#}"),
    }
}

/// Every `(pointer, value, want)` row: mutate `shipped` there, and require the refusal's
/// MESSAGE to contain `want`.
///
/// **The message check is the row's whole content.** A refusal that happens to fire for an
/// unrelated reason would satisfy a bare `is_err()`, which is how a guard gets deleted without a
/// red test — and the old tree records a case where two rows shared a `want` substring and
/// transposing an argument left both green. One function rather than a loop per test because
/// jscpd reported the two loop tails as a clone the moment the second table existed, and the
/// argument the tail carries is not one to have twice.
pub fn each_refusal<T: ArchConfig>(shipped: &str, rows: &[(&str, Value, &str)]) {
    each_refusal_by(parses::<T>, shipped, rows);
}

/// [`each_refusal`] over any load door.
pub fn each_refusal_by(
    parse: impl Fn(&str) -> anyhow::Result<()>,
    shipped: &str,
    rows: &[(&str, Value, &str)],
) {
    for (pointer, value, want) in rows {
        let err = refusal_by(&parse, shipped, pointer, value.clone());
        assert!(
            err.contains(want),
            "{pointer} = {value} refused, but not for the reason under test\n  \
             wanted the message to contain: {want}\n  got: {err}"
        );
    }
}

/// `schema::ensure_root_pair`'s refusal for the wrappers that call it (V4.1, both Inkling
/// members, Qwen): `architectures` padded with a second copy of the shipped entry ALSO resolves,
/// so it passes `arch_of_named`, and only the exact one-entry check refuses it.
pub fn padded_architectures_refusal<T: ArchConfig>(root: Object) {
    let doc: Value = serde_json::from_str(root.shipped).unwrap();
    let entry = doc["architectures"][0].clone();
    let padded = Value::Array(vec![entry.clone(), entry]);
    each_refusal::<T>(
        root.shipped,
        &[("/architectures", padded, "the document ROOT declares")],
    );
}

/// `schema::ensure_root_bf16`'s refusal for the wrappers whose ROOT carries `dtype` (V4.1,
/// Inkling-Mini): an fp16 export is refused by name.
pub fn root_fp16_refusal<T: ArchConfig>(root: Object) {
    let want = "dtype is \"float16\", not \"bfloat16\"";
    each_refusal::<T>(root.shipped, &[("/dtype", Value::from("float16"), want)]);
}

/// One JSON object of a shipped config: the document text and the pointer (such as
/// `/text_config`) naming the object whose keys a table mutates.
#[derive(Clone, Copy)]
pub struct Object<'a> {
    pub shipped: &'a str,
    pub path: &'a str,
}

impl<'a> Object<'a> {
    /// The document ROOT of `shipped`.
    pub fn root(shipped: &'a str) -> Self {
        Self { shipped, path: "" }
    }

    /// The `text_config` object of `shipped`, where every config keeps its text stack.
    pub fn text(shipped: &'a str) -> Self {
        Self {
            shipped,
            path: "/text_config",
        }
    }
}

/// One [`each_refusal`] row per width key under `object`: set it to 0 and require `"<key> is 0 —"`, the one message shape
/// `schema::ensure_nonzero` gives every config — with the em dash, so `pinned!`'s
/// `"<key> is 0, not …"` cannot satisfy it.
pub fn each_zero_width<T: ArchConfig>(object: Object, keys: &[&str]) {
    let rows = keys
        .iter()
        .map(|&key| (key, Value::from(0), "is 0 —".to_string()));
    each_named::<T>(object, rows);
}

/// One row per `(key, pinned)` boolean switch under `object`: flip it and require
/// `"<key> is <flipped>, not <pinned>"` — the message `schema::ensure_pins` and `pinned!` give
/// every config's flags, so deleting a row from a config's table reddens exactly the row that
/// names it.
pub fn each_pinned_flag<T: ArchConfig>(object: Object, flags: &[(&str, bool)]) {
    let rows = flags.iter().map(|&(key, pinned)| {
        let flipped = !pinned;
        (
            key,
            Value::from(flipped),
            format!("is {flipped}, not {pinned}"),
        )
    });
    each_named::<T>(object, rows);
}

/// One [`each_refusal`] row per `(key, value, suffix)` under `object`, wanting
/// `"<dotted key> <suffix>"`. Refuses an empty table: a generator fed no keys checks nothing and
/// would otherwise pass.
fn each_named<'k, T: ArchConfig>(
    object: Object,
    rows: impl Iterator<Item = (&'k str, Value, String)>,
) {
    let owned: Vec<(String, Value, String)> = rows
        .map(|(key, value, suffix)| {
            // A nested object's key is named by its dotted path below `text_config`
            // (`linear_attn_config.head_dim`), as the refusal names it.
            let prefix = object
                .path
                .strip_prefix("/text_config")
                .unwrap_or(object.path)
                .trim_start_matches('/')
                .replace('/', ".");
            let dotted = if prefix.is_empty() {
                key.to_string()
            } else {
                format!("{prefix}.{key}")
            };
            (
                format!("{}/{key}", object.path),
                value,
                format!("{dotted} {suffix}"),
            )
        })
        .collect();
    assert!(!owned.is_empty(), "an empty table checks nothing");
    let rows: Vec<(&str, Value, &str)> = owned
        .iter()
        .map(|(pointer, value, want)| (pointer.as_str(), value.clone(), want.as_str()))
        .collect();
    each_refusal::<T>(object.shipped, &rows);
}
