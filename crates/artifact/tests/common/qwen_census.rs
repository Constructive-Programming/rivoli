//! The census-gate fixtures: the vendored config bytes, the parsed census, and the readers of the
//! census header.

use rivoli_artifact::census::qwen::{Census, FAMILIES, Role, ngram_hash};
use rivoli_artifact::qwen_config::QwenConfig;
use rivoli_artifact::schema::parse_config;

const DIR: &str = "docs/measurement/qwen-reference";

/// The vendored `config.json` bytes, shared by the pin cell and [`shipped`].
pub const CONFIG: &[u8] = include_bytes!("../../../../docs/measurement/qwen-reference/config.json");

// Bytes, not `&str`, for all three: the pins in `qwen_names.rs` are over the FILE, and a `&str`
// would normalise nothing today but makes "these are the bytes that hash" a claim about UTF-8
// rather than about the file. `config.json` is also parsed as JSON below, from this same
// constant, so the parse and the pin cannot be reading different content.
pub const GENERATION: &[u8] =
    include_bytes!("../../../../docs/measurement/qwen-reference/generation_config.json");
pub const NORM_L0: &[u8] =
    include_bytes!("../../../../docs/measurement/qwen-reference/linear_attn_norm_l0.bin");
pub const CHAT_TEMPLATE: &[u8] =
    include_bytes!("../../../../docs/measurement/qwen-reference/chat_template.jinja");

pub fn census() -> Census {
    Census::load().expect("the vendored qwen census must parse")
}

/// The shipped config, through the real resolution path — the same call the converter makes.
pub fn shipped() -> QwenConfig {
    parse_config(std::str::from_utf8(CONFIG).expect("the vendored config is UTF-8"))
        .expect("the shipped Qwen3.8-Flash-Next config must load and validate")
}

/// A count the header declares as `# <label>   <number>`.
pub fn declared(label: &str) -> u64 {
    FAMILIES.declared(label).unwrap_or_else(|e| panic!("{e:#}"))
}

/// A `params`/`bytes` total the header declares for one `v1-status`.
pub fn declared_for(status: &str, keyword: &str) -> u64 {
    FAMILIES
        .header_token(&format!("STATUS {status} "), &format!("{keyword} "))
        .unwrap_or_else(|e| panic!("{e:#}"))
        .parse()
        .unwrap_or_else(|e| panic!("STATUS {status}'s {keyword} is not a number: {e}"))
}

/// The header line that starts `#   <anchor>`.
///
/// Factored out of the two accessors below because they shared it token for token and jscpd
/// reported the pair — which is also the honest shape: finding the line and reading numbers off it
/// are two steps, and only the second differs between the two layouts.
fn header_line(anchor: &str) -> &'static str {
    let text = FAMILIES.text();
    let at = text
        .find(&format!("\n#   {anchor}"))
        .unwrap_or_else(|| panic!("{DIR}/tensor-families.tsv has no `#   {anchor}` line"));
    text[at + 1..].lines().next().expect("a line follows")
}

/// The `want` integers on the lines FOLLOWING `#   <anchor>` — how the header lays out the two
/// 16-element I64 buffers, which do not fit on one line.
///
/// Two accessors rather than one loose scan, because the header states the two shapes differently
/// and a loose scan is how a number gets read off the wrong line: the `ngram_heads_vocab_sizes`
/// anchor LINE carries the literal `16` twice ("16 distinct PRIMES", "all 16 verified prime"), so
/// including it would collect two spurious values.
fn header_list(anchor: &str, want: usize) -> Vec<u64> {
    let anchored = header_line(anchor);
    let after = FAMILIES.text().find(anchored).expect("its own line") + anchored.len();
    let mut out: Vec<u64> = Vec::new();
    for line in FAMILIES.text()[after..].lines() {
        out.extend(
            line.trim_start_matches('#')
                .split_whitespace()
                .filter_map(|t| t.parse::<u64>().ok()),
        );
        if out.len() >= want {
            break;
        }
    }
    assert_eq!(out.len(), want, "`{anchor}` should list {want} integers");
    out
}

/// The integers ON the `#   <anchor>` line, after its `=` — how the header states the three
/// multipliers.
fn header_inline(anchor: &str, want: usize) -> Vec<u64> {
    let (_, rhs) = header_line(anchor)
        .split_once('=')
        .expect("the anchor line carries an `=`");
    let out: Vec<u64> = rhs
        .split_whitespace()
        .filter_map(|t| t.parse::<u64>().ok())
        .collect();
    assert_eq!(out.len(), want, "`{anchor}` should state {want} integers");
    out
}

/// The n-gram hash cell: the derivation against the header's declared buffers at index 0, and
/// the shard geometry.
pub fn ngram_hash_cell_at_index_zero() {
    let cfg = shipped();
    let t = &cfg.text;
    // The host layer, one-indexed in the file and zero-based here -- the trap T12 conversion.
    assert_eq!(
        t.ple_host_layer().expect("a PLE host"),
        1,
        "ple_layer_ids [2] is ONE-INDEXED, so the host is layer_idx 1"
    );
    let h0 = ngram_hash(t, 0).expect("the derivation must run at index 0");
    assert_eq!(
        h0.vocab_sizes,
        header_list("ngram_heads_vocab_sizes", t.ngram_heads()),
        "the 16 head vocabularies must be the checkpoint's own I64 buffer"
    );
    assert_eq!(
        h0.offsets,
        header_list("ngram_heads_offsets", t.ngram_heads()),
        "the offsets are the exclusive prefix sums, and the checkpoint ships them"
    );
    assert_eq!(
        h0.multipliers,
        header_inline("layer_multipliers", t.ngram_size),
        "the three multipliers, IN ORDER -- the wrong SplitMix64 form yields a sequence \
         containing two of these three in the wrong slots, so a set comparison or a single-value \
         check would pass on it"
    );
    // Geometry: the padded table divides into the shards, and the shard shape the census records
    // is what the derivation implies. This is the other end of the same claim.
    let shard = census()
        .families()
        .iter()
        .find(|f| f.role == Role::NgramShard)
        .map(|f| f.shape.clone())
        .expect("an n-gram shard family");
    assert_eq!(
        shard,
        vec![
            h0.rows_per_shard,
            t.ngram_head_dim().expect("a head dim") as u64
        ],
        "the census's shard shape must be the derived rows-per-shard by the gathered row width"
    );
    // Note: `h0.padded_rows == h0.rows_per_shard * split_ngram_parts` is true by construction in
    // `ngram_hash` and does not verify shard row order. Shard-index == row-order gather
    // verification against the first-party PLE embedding lives in `crates/cli/tests/qwen_convert.rs`.
}
