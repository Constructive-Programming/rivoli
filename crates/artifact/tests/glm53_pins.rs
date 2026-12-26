//! GLM-5.3-Flash's vendored evidence, recomputed: the pin gate over
//! `docs/measurement/glm53-flash-reference/`, and over the pins that directory carries for what
//! it does not vendor (the tokenizer, the index, the 62 shards).
//!
//! An FNV against a self-written table says the bytes have not drifted; where they came from is
//! recorded in `shard-headers.tsv`'s header (Hub git blob oids and LFS sha256).
//!
//! The deviceless half runs everywhere. The live half confronts a source checkout of
//! `zai-org/GLM-5.3-Flash`, armed by `RIVOLI_GLM53_CKPT`; of the shards it reads headers and
//! file sizes only. No GPU, no network.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use common::glm53::{SHARD_COLS, SHARDS};
use common::pins::Pin;

const DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/measurement/glm53-flash-reference"
);

/// Every file of the directory, in name order.
const PINS: &[Pin] = &[
    ("LICENSE.upstream", 1070, "87c48a07685a74f1"),
    ("chat_template.jinja", 10830, "0fba5b17f83d68c1"),
    ("config.json", 69416, "e90277617fb6d215"),
    ("generation_config.json", 194, "3268189df4c2f829"),
    ("shard-headers.tsv", 15042, "2cf5cc2f41b66704"),
    ("tensor-families.tsv", 20547, "06269803127d8c5b"),
    ("tokenizer_config.json", 761, "8fe86fdc94f032b3"),
];

/// Pinned in `shard-headers.tsv`'s header, not vendored.
const UNVENDORED: [&str; 2] = ["tokenizer.json", "model.safetensors.index.json"];

/// The stored names of the upstream files.
fn upstream() -> impl Iterator<Item = &'static str> {
    PINS.iter()
        .map(|&(stored, ..)| stored)
        .filter(|stored| !stored.ends_with(".tsv"))
}

#[test]
fn the_directory_holds_exactly_the_pinned_files_and_they_hash_as_pinned() {
    // `anchor.md` is prose the docs registry gate owns; a byte pin would fight its corrections.
    // Our own capture scripts are held to the references' hashes by `w8a8_capture_scripts.rs`.
    common::pins::assert_directory(DIR, PINS, &["anchor.md", "w8a8-capture"]);
}

/// The shard table against its own header's totals, so a dropped or edited row reddens
/// without a checkpoint.
#[test]
fn the_shard_table_closes_against_its_header() {
    let rows = SHARDS.rows(SHARD_COLS).unwrap();
    let sum = |col, what| -> u64 { rows.iter().map(|r| r.u64_at(col, what).unwrap()).sum() };
    let declared = |label| SHARDS.declared(label).unwrap();
    assert_eq!(rows.len() as u64, declared("shards"));
    assert_eq!(
        sum(1, "header-bytes"),
        declared("header JSON bytes, summed")
    );
    assert_eq!(sum(4, "tensors"), declared("tensors, summed"));
    assert_eq!(sum(5, "file-bytes"), declared("shard file bytes, summed"));
    // 8 length bytes, the header and the data are the whole file, summed over the shards.
    assert_eq!(
        sum(5, "file-bytes"),
        8 * rows.len() as u64 + sum(1, "header-bytes") + declared("tensor data bytes, summed")
    );
    assert_eq!(
        declared("tensor data bytes, summed"),
        declared("index metadata.total_size")
    );
}

#[test]
fn the_vendored_set_equals_the_live_source() {
    let hole = "the upstream files, the tokenizer, the index and 62 shard headers";
    let Some(src) = common::live::glm53_source("glm53 live source half", hole) else {
        return;
    };
    let files = common::pins::upstream_files_equal(&src, DIR, upstream());
    for name in UNVENDORED {
        let bytes = std::fs::read(src.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        common::pins::assert_header_pin(&SHARDS, name, &bytes);
    }
    let shards = common::pins::shard_headers_equal(&src, &SHARDS, SHARD_COLS);
    for r in SHARDS.rows(SHARD_COLS).unwrap() {
        let name = r.str_at(0).unwrap();
        let size = std::fs::metadata(src.join(name)).unwrap().len();
        assert_eq!(size, r.u64_at(5, "file-bytes").unwrap(), "{name}: size");
    }
    assert!(
        files > 0 && shards > 0,
        "the live half examined nothing: {files} upstream files, {shards} shard headers"
    );
    println!("  live: {files} upstream files and {shards} shard headers identical");
}
