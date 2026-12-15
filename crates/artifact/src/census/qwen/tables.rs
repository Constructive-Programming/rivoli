//! Each Qwen member's census table: the vendored TSV, the facts a row cannot carry, and the files
//! the checkpoint ships beside its weights.
//!
//! The two members ship the same 109 name patterns (plan `qwen4-35b-a3b-port.md` §1), so what
//! differs between their tables is counts, shapes and one dtype: the routed scale grids, BF16 in
//! Qwen3.8-Flash-Next's checkpoint and F32 in Qwen4-35B-A3B's. That dtype and the member's whole
//! dtype set are data here, beside the file they qualify, rather than branches in the reader.

use crate::census::Tsv;
use crate::format::Dtype;
use crate::qwen_config::member::{FlashNext, Qwen4Moe, QwenMember};

/// A vendored table from one repo-relative path: the path a refusal names and the bytes
/// `include_str!` compiles in are the same literal, so the two cannot name different files.
macro_rules! vendored {
    ($path:literal) => {
        Tsv::new($path, include_str!(concat!("../../../../../", $path)))
    };
}

/// One member's census as data: the vendored table, and what its rows cannot say. Built only
/// here, so the pairing of a table with its member's facts is this file's alone.
pub struct Table {
    pub(super) families: Tsv,
    /// The dtype of the routed experts' `weight_scale_inv` grids, which
    /// [`super::Role::RoutedScale`] rows must carry.
    pub(super) routed_scale: Dtype,
    /// Every dtype this member's checkpoint declares; a row declaring another is refused.
    pub(super) dtypes: &'static [Dtype],
    /// The non-weight files the checkpoint ships that its artifact must carry (tokenizer, its
    /// config, the stop ids, any template file): ONE list, which a converter checks against the
    /// source before a weight is read and copies when it ends, so the check and the copy cannot
    /// drift — an aux name the checkpoint did not ship once refused a 1.42 TiB run at its LAST
    /// step (`format::meta::require_aux`).
    pub(super) aux_files: &'static [&'static str],
}

impl Table {
    /// The vendored TSV, for a caller that reads its header.
    pub fn families(&self) -> &Tsv {
        &self.families
    }

    /// The routed grids' dtype, for the converter that picks its scale path from it: the same
    /// fact [`super::Census::from_table`] holds every `RoutedScale` row to, so the path and the
    /// census cannot disagree about it.
    pub fn routed_scale(&self) -> Dtype {
        self.routed_scale
    }

    /// The files the artifact carries beside the weights; see the field.
    pub fn aux_files(&self) -> &'static [&'static str] {
        self.aux_files
    }

    /// This table's member facts over other bytes. Exists for the gate that puts each member's
    /// table in front of the other member's facts (`crates/artifact/tests/qwen4_moe_names.rs`);
    /// a converter has no use for it, which is why it is hidden.
    #[doc(hidden)]
    pub fn with_families(&self, families: Tsv) -> Table {
        Table {
            families,
            routed_scale: self.routed_scale,
            dtypes: self.dtypes,
            aux_files: self.aux_files,
        }
    }
}

/// A Qwen member with a census. The selection is a trait impl rather than a `match` on
/// [`crate::arch::Arch`], so there is no arm a new member could fall through.
pub trait CensusMember: QwenMember {
    const TABLE: &'static Table;
}

/// Qwen3.8-Flash-Next. Its TSV header records no `ROLE` split; the BF16 grids are the
/// `[5,20]`/`[20,5]` rows. Its vocabulary is `tokenizer.json` (`"model": {"type": "BPE"}`,
/// `tokenizer_class: Qwen2Tokenizer`), and its chat template ships in two homes,
/// `chat_template.jinja` and `tokenizer_config.json`'s `chat_template` key, which the converter
/// pins equal. `generation_config.json` carries the stop ids `[248046, 248044]`.
impl CensusMember for FlashNext {
    const TABLE: &'static Table = &Table {
        families: vendored!("docs/measurement/qwen-reference/tensor-families.tsv"),
        routed_scale: Dtype::Bf16,
        dtypes: &[Dtype::F8E4M3, Dtype::Bf16, Dtype::I64],
        aux_files: &[
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "chat_template.jinja",
        ],
    };
}

/// Qwen4-35B-A3B, pinned whole by `qwen4_moe_pins.rs`. F32 grids, `[4,16]` and `[16,4]`: the
/// header's `ROLE routed-scale … dtype F32` line and plan §3's second row. F32 also appears on the
/// three MTP grid rows, which are excluded by name. Its vocabulary is `tiktoken.model`
/// (`tokenizer_class: Qwen4Tokenizer`, 248,044 ranks + 276 specials; plan
/// `qwen4-35b-a3b-port.md` §2); the checkpoint's `tokenizer-compat/tokenizer.json` is
/// compatibility-only and non-reproducing for ids, so it is not listed. Its
/// `tokenizer_config.json` carries no `chat_template`, so there is no template file to carry.
impl CensusMember for Qwen4Moe {
    const TABLE: &'static Table = &Table {
        families: vendored!("docs/measurement/qwen4-35b-a3b-reference/tensor-families.tsv"),
        routed_scale: Dtype::F32,
        dtypes: &[Dtype::F8E4M3, Dtype::Bf16, Dtype::F32, Dtype::I64],
        aux_files: &[
            "tiktoken.model",
            "tokenizer_config.json",
            "generation_config.json",
        ],
    };
}
