//! Qwen4-35B-A3B's tensor census (stage Q4, "Census", of
//! `docs/investigations/qwen4-35b-a3b-port.md`): the member's census is its own vendored table,
//! closes against that table's header role by role, refuses Qwen3.8-Flash-Next's table where the
//! two differ, and confronts the index of every name this member's config implies: one name too
//! many, one too few, or one moved off its layer domain, each refused by name. The n-gram hash
//! cells are Qwen3.8-Flash-Next's, run on this member's config and header.
//!
//! Every expected number is read off the vendored TSV's header or walked from its rows. The file
//! itself is pinned whole by `qwen4_moe_pins.rs`, which this gate does not repeat. The index is
//! expanded by `common::qwen_census::qwen_expand`, which reads layer domains from the config and
//! never through the census's own layer check. No GPU, no network, no checkpoint.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use common::qwen_census::qwen_expand::{all_names, role_anchor};
use common::qwen_census::{
    QWEN4_MOE_CONFIG, declared, declared_for, families, header_u64, ngram_hash_cell_at_index_zero,
    refused, roles_partition_the_table, second_ple_index_moves,
};
use rivoli_artifact::census::Tsv;
use rivoli_artifact::census::qwen::{Census, CensusMember, Role, Table};
use rivoli_artifact::qwen_config::member::{FlashNext, Qwen4Moe};
use rivoli_artifact::qwen_config::{Qwen4MoeConfig, QwenTextConfig};
use rivoli_artifact::schema::parse_config;

/// The member's text config and its census, through the doors a converter uses.
fn member() -> (QwenTextConfig, Census) {
    let cfg: Qwen4MoeConfig =
        parse_config(QWEN4_MOE_CONFIG).expect("Qwen4-35B-A3B's own config must load");
    let census = Census::of::<Qwen4Moe>().expect("the member's census must parse");
    (cfg.text, census)
}

/// The member's table, the right-hand side of every count below.
fn tsv() -> &'static Tsv {
    families::<Qwen4Moe>()
}

/// **The member's census is its own table's header, role by role.** The shared partition cell
/// first (every role populated, the roles partitioning the table, the excluded arms the header's
/// own), then each role's families, tensors and bytes against this header's `ROLE <label>` line,
/// which Qwen3.8-Flash-Next's header does not carry. That table holds a different routed
/// population (48 layers x 512 experts, its config), so a census that read it fails here.
#[test]
fn the_member_census_is_its_own_headers_split_role_by_role() {
    let (_, c) = member();
    roles_partition_the_table(&c);
    for role in Role::ALL {
        let anchor = role_anchor(role);
        let rows = c.families().iter().filter(|f| f.role == role).count() as u64;
        let (tensors, bytes) = c.role_totals(role);
        let field = |keyword| header_u64(tsv(), &anchor, keyword);
        assert_eq!(
            (rows, tensors, bytes),
            (field("families"), field("tensors"), field("bytes")),
            "`# {anchor}`: (families, tensors, bytes) walked from the rows, against the header"
        );
    }
}

/// `facts`' member facts over `bytes_of`'s compiled-in text under `path_of`'s path. `Box::leak`
/// because a census holds its table for the life of the process.
fn table(path_of: &Table, bytes_of: &Table, facts: &Table) -> &'static Table {
    let families = Tsv::new(path_of.families().path(), bytes_of.families().text());
    Box::leak(Box::new(facts.with_families(families)))
}

/// **Each member's table is refused under the other member's facts, and a table is refused when
/// its bytes are not the file its path names.** The two tables share every pattern (plan §1), so
/// the reader tells them apart by the routed scale grids' dtype: BF16 in Qwen3.8-Flash-Next's, F32
/// here (the header's `ROLE routed-scale … dtype F32`, plan §3). The third row is a file's own
/// mislabelling: this member's path over Qwen3.8-Flash-Next's bytes, under that member's own
/// facts, where only the self-description can refuse.
#[test]
fn crossed_tables_are_refused() {
    let (flash, moe) = (
        <FlashNext as CensusMember>::TABLE,
        <Qwen4Moe as CensusMember>::TABLE,
    );
    for (t, fragment) in [
        (table(flash, flash, moe), "role routed-scale wants F32"),
        (
            table(moe, moe, flash),
            "dtype F32 is not one this member's checkpoint declares",
        ),
        (
            table(moe, flash, flash),
            "These bytes are not the file this member's census names",
        ),
    ] {
        let got = refused(Census::from_table(t));
        assert!(
            got.contains(fragment),
            "{}: wanted a refusal containing {fragment:?}, got {got:?}",
            t.families().path()
        );
    }
}

/// The member's census, its config, and the index both imply.
fn index() -> (QwenTextConfig, Census, Vec<String>) {
    let (t, c) = member();
    let names = all_names(&t, &c);
    (t, c, names)
}

/// **Every name this member's config implies closes against the member's table**, and the
/// confrontation's tally is the header's: the source total and the v1 (consumed) split.
#[test]
fn the_index_the_config_implies_closes_against_the_table() {
    let (t, c, names) = index();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let total = (
        declared(tsv(), "tensors in model.safetensors.index.json"),
        declared(tsv(), "index metadata.total_size"),
    );
    assert_eq!(refs.len() as u64, total.0, "names synthesized");
    let summary = c
        .confront_index(&t, &refs)
        .expect("every name the config implies must close against the member's table");
    assert_eq!(summary.total(), total, "the tally's source total");
    let v1 = |keyword| declared_for(tsv(), "v1", keyword);
    assert_eq!(
        summary.v1(),
        (v1("tensors"), v1("bytes")),
        "{}",
        summary.line()
    );
}

/// The refusal `confront_index` gives the member's index with `drop` removed and `add` appended.
fn edited_refusal(drop: Option<&str>, add: Option<&str>) -> String {
    let (t, c, names) = index();
    let mut refs: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|n| Some(*n) != drop)
        .collect();
    if let Some(gone) = drop {
        assert_eq!(refs.len() + 1, names.len(), "{gone} is a declared name");
    }
    refs.extend(add);
    refused(c.confront_index(&t, &refs))
}

/// **One extra tensor name is refused, by name.** A duplicate of a real name (`lm_head.weight`'s
/// row records 1), an expert past the config's 256 and a layer past its 40 (plan §3, "40 layers x
/// 256 experts x 3"), and a family the table has never seen, the upstream addition the header
/// says it cannot see on its own.
#[test]
fn one_extra_tensor_name_is_refused_by_name() {
    for (extra, fragment) in [
        ("lm_head.weight", "lm_head.weight appears 2 times"),
        (
            "model.language_model.layers.0.mlp.experts.256.down_proj.weight",
            "expert index 256 is not below 256",
        ),
        (
            "model.language_model.layers.40.mlp.gate.weight",
            "layer index 40 is not below 40",
        ),
        (
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale",
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale collapses to",
        ),
    ] {
        let got = edited_refusal(None, Some(extra));
        assert!(
            got.contains(fragment),
            "{extra} added: wanted a refusal containing {fragment:?}, got {got:?}"
        );
    }
}

/// **A skipped tensor is refused, by its family, whether the decoder's, the draft layer's or
/// excluded.** Exclusion is by name, so an excluded tensor that is absent is a short count too, never
/// an exclusion that happened to cover it: there is no third bucket between "converted" and "named".
#[test]
fn a_skipped_tensor_is_refused_by_its_family() {
    let (_, c) = member();
    for skipped in [
        "model.language_model.layers.39.mlp.experts.255.down_proj.weight_scale_inv",
        "mtp.fc_hidden.weight",
        "model.visual.merger.norm.weight",
    ] {
        let f = c.family_of(skipped).expect("a family");
        let fragment = format!("{} appears {} times", f.pattern, f.count - 1);
        let got = edited_refusal(Some(skipped), None);
        assert!(
            got.contains(&fragment),
            "{skipped} dropped: wanted a refusal containing {fragment:?}, got {got:?}"
        );
    }
}

/// **A tensor moved off its family's layer domain is refused, though every count still
/// balances.** The `q_proj` example sits on layer 3, a `full_attention`-spelled layer, and moves
/// to layer 0, a GatedDeltaNet layer; the PLE `key_proj` example sits on the host, layer 1, and
/// moves to layer 2 (both names are the TSV's own examples). Only the census's layer-domain check
/// can see either: the pattern is a real family, the index is below its bound, and the count is
/// unchanged.
#[test]
fn a_tensor_moved_off_its_layer_domain_is_refused() {
    for (from, to, fragment) in [
        (
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "at layer 0, which is not a full_attention-spelled (indexer-running) layer",
        ),
        (
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.2.ple.key_proj.weight",
            "at layer 2, which is not the ONE-INDEXED ple_layer_ids host",
        ),
    ] {
        let got = edited_refusal(Some(from), Some(to));
        assert!(
            got.contains(fragment),
            "{from} moved to {to}: wanted a refusal containing {fragment:?}, got {got:?}"
        );
    }
}

/// **The n-gram hash parameters at this member's pin.** The seed (the class default, 1234) and
/// the head order are not in `config.json` (plan §3); the derivation's multipliers and head
/// vocabularies, in order, against this member's header, are what pin them.
#[test]
fn the_ngram_hash_parameters_are_re_derivable_at_index_zero() {
    let (t, c) = member();
    ngram_hash_cell_at_index_zero(&t, &c);
}

/// Index 1 must differ, or the index-0 match is not evidence of this checkpoint's PLE ordinal.
#[test]
fn the_second_ple_layer_index_moves_both_halves() {
    second_ple_index_moves(&member().0);
}
