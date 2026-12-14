//! Qwen4-35B-A3B's vendored evidence, recomputed — the pin gate (stage Q0b of
//! `docs/investigations/qwen4-35b-a3b-port.md`).
//!
//! **Why this file exists.** Every later door of the port parses bytes out of
//! `docs/measurement/qwen4-35b-a3b-reference/`: the config, the vocabulary, the upstream
//! tokenizer sources, the census. This gate holds that directory to one table, both ends, and
//! RECOMPUTES FNV-1a 64 from the live bytes rather than trusting a hash somebody typed —
//! `qwen_names.rs` records the scar (a hand-off retyped a config's fnv1a wrong while claiming
//! the values were not being retyped). A new file rather than rows in `qwen_names.rs`: that
//! sibling is over the 800-line soft cap, and the next edit to it should shrink it.
//!
//! **What an FNV against a self-written table cannot show** is where the bytes came from. That
//! is the Q0b receipt, not this file: for the eight plain upstream files
//! `git hash-object --no-filters` equals the Hub git blob oid, and for `tiktoken.model` (LFS)
//! the sha256 equals its LFS oid and the rebuilt 132-byte pointer hashes to the pointer blob —
//! examined 9 of 9, bad 0, 2026-12-14, against the Hub tree listing saved at fetch time. The
//! identities are recorded in `tensor-families.tsv`'s header. This gate says the bytes have not
//! drifted SINCE.
//!
//! **Two halves.** The deviceless half runs everywhere, CI included. The live half confronts the
//! vendored set with a source checkout of `Qwen/Qwen4-35B-A3B-FP8` and is armed by
//! `RIVOLI_QWEN4_MOE_CKPT`; it reads whole files only for the nine small ones (4,723,406 B
//! together) and, of the 33 shards (60 GB), ONLY the headers (9,215,016 B together). No GPU, no
//! network.
//!
//! **What this gate does not hold** is `tensor-families.tsv`'s content: it is pinned whole, so it
//! cannot drift, but its rows are not recomputed here. That closure is the census walk and the
//! live header-only cell that close Q4 (plan §2); Q0b holds drift only.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use rivoli_artifact::census::Tsv;
use std::path::{Path, PathBuf};

/// The vendored directory, walked at RUN time: a file added or removed after the test binary
/// was built is exactly what the walk exists to see, and `include_bytes!` cannot see either.
const DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/measurement/qwen4-35b-a3b-reference"
);

/// The vocabulary, compiled in as well as walked: the tokenizer door will `include_bytes!` this
/// file, so the bytes a BUILD captured are pinned as well as the bytes a run finds on disk.
/// 4,579,414 B, base64 rank lines.
const VOCAB: &[u8] =
    include_bytes!("../../../docs/measurement/qwen4-35b-a3b-reference/tiktoken.model");

/// The header digest — which safetensors headers `tensor-families.tsv` was derived from, one
/// line per shard. Read through the shared census reader rather than a fourth parser. Columns:
/// shard-file header-bytes header-sha256 header-fnv1a64 tensors lfs-sha256.
///
/// **The sha256 columns are provenance, not checked here.** `core/src/hash.rs` declined a `sha2`
/// dependency for pinning fixtures; the FNV-1a 64 of the same header bytes sits beside it and is
/// the column the live half recomputes. The LFS oid is what Q8's cold-copy hashes are compared
/// with.
const SHARDS: Tsv = Tsv::new(
    "docs/measurement/qwen4-35b-a3b-reference/shard-headers.tsv",
    include_str!("../../../docs/measurement/qwen4-35b-a3b-reference/shard-headers.tsv"),
);

/// (stored name, bytes, FNV-1a 64 as 16 hex digits) for every file of the directory — THE pin
/// table; there is no second copy in a TSV header to drift from. Rows are in name order, which
/// is the order the walk compares them in. Computed 2026-12-14 by an independent
/// implementation (Python, over the files as vendored) and recomputed below by
/// `rivoli_core::hash::fnv1a`, so a row is two implementations agreeing, not one echoing itself.
///
/// Upstream files are stored byte-exact, CRLF preserved. The five that are prose, code or a
/// licence upstream carry the suffix `.upstream`, so nothing under `docs/` is a `.md` without
/// front matter, a file a tool would execute or scan as source, or a licence read as this
/// repository's own.
const PINS: &[(&str, usize, &str)] = &[
    ("LICENSE.upstream", 11544, "6102cc7e222a7be4"),
    ("README-tokenizer.md.upstream", 7431, "f04260cffa8403bf"),
    ("config.json", 62190, "f101166e69a683b2"),
    ("encoding_qwen4.py.upstream", 32745, "d21c5eeb8a4ee29d"),
    ("generation_config.json", 201, "7241adf549f8f9bd"),
    ("qwen4_detector.py.upstream", 7781, "f89c6efe898df2f6"),
    ("shard-headers.tsv", 7795, "af4294f83361e0b6"),
    ("tensor-families.tsv", 23843, "acea1283e40e9136"),
    ("tiktoken.model", 4579414, "60c157cd2e9759b6"),
    ("tokenization_qwen4.py.upstream", 14766, "65ec240bf9e292cc"),
    ("tokenizer_config.json", 7334, "95848f18de71a1ab"),
];

/// The two pinned files that are not upstream bytes: generated at Q0b from the source's shard
/// headers. They are pinned like the rest, and the live half has no source file to compare them
/// with — `shard-headers.tsv` is confronted line by line instead.
const GENERATED: [&str; 2] = ["shard-headers.tsv", "tensor-families.tsv"];

/// The stored names of the upstream files — every pinned name the source checkout also holds.
fn upstream() -> impl Iterator<Item = &'static str> {
    PINS.iter()
        .map(|&(stored, ..)| stored)
        .filter(|stored| !GENERATED.contains(stored))
}

/// The one name the walk does not hold to the table. It will be the Q2 anchor document: prose
/// that is corrected in place with dated notes, owned by the docs registry gate
/// (`crates/cli/tests/docs.rs`: front matter and an INDEX row), which a byte pin here would
/// fight on every correction. It does not exist yet, and its absence is not a failure either.
const EXEMPT: &str = "anchor.md";

/// The arming switches of the live half, D6's spellings. `RIVOLI_*` is one flat namespace across
/// every test binary, so both were grepped for first (2026-12-14: neither existed under
/// `crates/`, `tests/` or `.github/`).
const SOURCE: &str = "RIVOLI_QWEN4_MOE_CKPT";
const REQUIRED: &str = "RIVOLI_QWEN4_MOE_CKPT_REQUIRED";

fn vendored(name: &str) -> Vec<u8> {
    let path = Path::new(DIR).join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Both ends: the directory's names against the table's, then every pinned file's bytes.
#[test]
fn the_directory_holds_exactly_the_pinned_files_and_they_hash_as_pinned() {
    let mut on_disk: Vec<String> = std::fs::read_dir(DIR)
        .unwrap_or_else(|e| panic!("{DIR}: {e}"))
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name != EXEMPT)
        .collect();
    on_disk.sort();
    // The walk's count, not the table's: with the equality below it is what makes an emptied
    // table a failure rather than a loop that runs zero times.
    assert!(!on_disk.is_empty(), "the walk found no file");
    let pinned: Vec<&str> = PINS.iter().map(|&(name, ..)| name).collect();
    // Sorted name lists, compared whole: an unpinned file, a pin with no file and a row written
    // twice all land here, and both lists are printed so the odd name is in the message.
    assert_eq!(
        on_disk, pinned,
        "the vendored directory's names (left) against PINS (right), one row per file, in name \
         order — pin what is unpinned, or it does not belong there"
    );
    for &(name, len, fnv) in PINS {
        common::pins::assert_pin(name, &vendored(name), len, fnv);
    }
    println!(
        "  pins: {} files on disk, {} rows, each hashes as pinned",
        on_disk.len(),
        PINS.len()
    );
}

/// The same pin over the COMPILED-IN vocabulary. A missing row panics: a table that stops naming
/// the vocabulary must redden, not compare against nothing.
#[test]
fn the_compiled_in_vocabulary_is_the_pinned_one() {
    let &(name, len, fnv) = PINS
        .iter()
        .find(|(name, ..)| *name == "tiktoken.model")
        .expect("tiktoken.model has a row in PINS");
    common::pins::assert_pin(name, VOCAB, len, fnv);
}

/// The source checkout the live half confronts, or `None` after a visible SKIP. An empty value
/// is unset, as it is for the REQUIRED switch; a value that names a directory without the source
/// in it fails. Both rules are argued on the shared helpers.
fn source() -> Option<PathBuf> {
    let Some(dir) = std::env::var_os(SOURCE).filter(|v| !v.is_empty()) else {
        let hole = format!(
            "{} upstream files and {} shard headers",
            upstream().count(),
            SHARDS.rows(6).expect("the header digest parses").len()
        );
        common::live::skip_unless_required("qwen4_moe live source half", SOURCE, REQUIRED, &hole);
        return None;
    };
    let dir = PathBuf::from(dir);
    common::live::require_probe(SOURCE, &dir, "config.json");
    Some(dir)
}

/// Every vendored upstream file byte-for-byte against the source file of its upstream name.
/// Returns how many were compared.
fn upstream_files_equal(src: &Path) -> usize {
    upstream()
        .map(|stored| {
            let path = src.join(stored.strip_suffix(".upstream").unwrap_or(stored));
            let live = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            // `assert!`, not `assert_eq!`: a mismatch must not print 4.6 MB of vocabulary.
            assert!(
                live == vendored(stored),
                "{stored}: the vendored bytes differ from the source's {} ({} B there)",
                path.display(),
                live.len()
            );
        })
        .count()
}

/// Every digest line against that shard's header in the source — its length and FNV-1a 64
/// through the shared pin assertion, then its tensor count — after the two POPULATIONS are held
/// equal by name: a count would let a line written twice stand in for a shard no line names
/// (two shards here share header length 1976 and 12 tensors, so the sums would not move).
/// Returns how many headers were compared.
fn shard_headers_equal(src: &Path) -> usize {
    let rows = SHARDS.rows(6).expect("the header digest parses");
    let mut in_source: Vec<String> = std::fs::read_dir(src)
        .unwrap_or_else(|e| panic!("{}: {e}", src.display()))
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".safetensors"))
        .collect();
    in_source.sort();
    let in_digest: Vec<&str> = rows.iter().map(|r| r.str_at(0).unwrap()).collect();
    assert_eq!(
        in_source, in_digest,
        "the source's .safetensors names (left) against the digest's lines (right), in name order"
    );
    for r in &rows {
        let name = r.str_at(0).unwrap();
        let header = common::pins::safetensors_header(&src.join(name));
        let want_len = r.u64_at(1, "header-bytes").unwrap() as usize;
        common::pins::assert_pin(name, &header, want_len, r.str_at(3).unwrap());
        let json: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&header).expect("header is a JSON object");
        let tensors = json.keys().filter(|k| *k != "__metadata__").count() as u64;
        assert_eq!(
            tensors,
            r.u64_at(4, "tensors").unwrap(),
            "{name}: tensor count"
        );
    }
    rows.len()
}

/// The live half: the vendored upstream files and the header digest against the source checkout.
#[test]
fn the_vendored_set_equals_the_live_source() {
    let Some(src) = source() else {
        return;
    };
    let files = upstream_files_equal(&src);
    let shards = shard_headers_equal(&src);
    // An emptied table and an emptied digest against a source without shards compare equal
    // above; this is where they stop.
    assert!(
        files > 0 && shards > 0,
        "the live half examined nothing: {files} upstream files, {shards} shard headers"
    );
    println!(
        "  live: {files} upstream files and {shards} shard headers identical to {}",
        src.display()
    );
}
