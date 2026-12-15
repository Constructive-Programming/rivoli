//! The census-gate fixtures: Qwen3.8-Flash-Next's vendored bytes and parsed census, Qwen4-35B-A3B's
//! vendored config, the readers of a census header, and the cells both members' gates run
//! (`qwen_names.rs`, `qwen4_moe_names.rs`), each over its own member's config and census.

use rivoli_artifact::census::Tsv;
use rivoli_artifact::census::qwen::{Census, CensusMember, Role, collapse, ngram_hash};
use rivoli_artifact::qwen_config::{QwenConfig, QwenTextConfig};

/// Every name a member's census and config imply, from the config rather than from the census's
/// own layer check — shared with `crates/cli/tests/common/qwen_fixtures.rs`.
#[path = "qwen_expand.rs"]
pub mod qwen_expand;

/// Qwen4-35B-A3B's `config.json`, pinned by FNV-1a in `qwen4_moe_pins.rs`; read by its config gate
/// and its census gate.
pub const QWEN4_MOE_CONFIG: &str =
    include_str!("../../../../docs/measurement/qwen4-35b-a3b-reference/config.json");

/// Qwen3.8-Flash-Next's vendored `config.json` bytes, shared by the pin cell and [`shipped`].
pub const CONFIG: &[u8] = qwen_expand::FLASH_NEXT_CONFIG.as_bytes();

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

/// Qwen3.8-Flash-Next's census.
pub fn census() -> Census {
    qwen_expand::flash_next().1
}

/// Member `M`'s vendored table, whose header the expected values are read from.
pub fn families<M: CensusMember>() -> &'static Tsv {
    M::TABLE.families()
}

/// A result's refusal, or an empty string when it was accepted, so the caller's `contains` fails
/// on an acceptance and prints what it got.
pub fn refused<T>(result: anyhow::Result<T>) -> String {
    result.err().map(|e| format!("{e:#}")).unwrap_or_default()
}

/// The shipped config, through the real resolution path — the same call the converter makes.
pub fn shipped() -> QwenConfig {
    qwen_expand::flash_next().0
}

/// A count `tsv`'s header declares as `# <label>   <number>`.
pub fn declared(tsv: &Tsv, label: &str) -> u64 {
    tsv.declared(label).unwrap_or_else(|e| panic!("{e:#}"))
}

/// A `families`/`tensors`/`params`/`bytes` total `tsv`'s header declares for one `v1-status`.
pub fn declared_for(tsv: &Tsv, status: &str, keyword: &str) -> u64 {
    header_u64(tsv, &format!("STATUS {status} "), keyword)
}

/// **Every role arm is populated, the roles partition the table, and the excluded arms are the
/// header's own** — the track rule that a census summing to the right grand total while one
/// class silently vanished is the failure mode. Each role must hold a family (a role predicate
/// that stops matching turns every assertion about its arm vacuous, and the converter would then
/// write nothing for it); families, tensors and bytes summed over the roles must be the header's
/// closure lines; and the two excluded roles must reproduce the header's `EXCLUDED-v1-*` byte
/// figures, which is the statement "MTP and vision are excluded BY NAME, and here is how many
/// bytes that names".
pub fn roles_partition_the_table(c: &Census) {
    let tsv = c.table().families();
    let mut sum = (0u64, 0u64, 0u64);
    for role in Role::ALL {
        let rows = c.families().iter().filter(|f| f.role == role).count() as u64;
        assert!(rows > 0, "role {} matched no family", role.label());
        let (tensors, bytes) = c.role_totals(role);
        sum = (sum.0 + rows, sum.1 + tensors, sum.2 + bytes);
    }
    assert_eq!(
        sum,
        (
            declared(tsv, "family rows"),
            declared(tsv, "tensors in model.safetensors.index.json"),
            declared(tsv, "index metadata.total_size")
        ),
        "the eight roles must partition the table: every family in exactly one arm"
    );
    for (role, status) in [
        (Role::ExcludedMtp, "EXCLUDED-v1-MTP"),
        (Role::ExcludedVision, "EXCLUDED-v1-VISION"),
    ] {
        assert_eq!(
            c.role_totals(role).1,
            declared_for(tsv, status, "bytes"),
            "{}: the role tally and the header's status total must be the same bytes",
            role.label()
        );
    }
}

/// The number after `<keyword> ` on the one header line of `tsv` that starts `# <anchor>` — the
/// form of the `STATUS` and `ROLE` split lines.
pub fn header_u64(tsv: &Tsv, anchor: &str, keyword: &str) -> u64 {
    tsv.header_token(anchor, &format!("{keyword} "))
        .unwrap_or_else(|e| panic!("{e:#}"))
        .parse()
        .unwrap_or_else(|e| panic!("`# {anchor}`'s {keyword} is not a number: {e}"))
}

/// The header line that starts `#   <anchor>`. Finding the line and reading numbers off it are
/// two steps, and only the second differs between the two layouts below.
fn header_line(tsv: &Tsv, anchor: &str) -> &'static str {
    let text = tsv.text();
    let at = text
        .find(&format!("\n#   {anchor}"))
        .unwrap_or_else(|| panic!("{} has no `#   {anchor}` line", tsv.path()));
    text[at + 1..].lines().next().expect("a line follows")
}

/// The `want` integers on the lines FOLLOWING `#   <anchor>` — how the header lays out the two
/// 16-element I64 buffers, which do not fit on one line.
///
/// Two accessors rather than one loose scan, because the header states the two shapes differently
/// and a loose scan is how a number gets read off the wrong line: the `ngram_heads_vocab_sizes`
/// anchor LINE carries the literal `16` twice ("16 distinct PRIMES", "all 16 verified prime"), so
/// including it would collect two spurious values.
fn header_list(tsv: &Tsv, anchor: &str, want: usize) -> Vec<u64> {
    let anchored = header_line(tsv, anchor);
    let after = tsv.text().find(anchored).expect("its own line") + anchored.len();
    let mut out: Vec<u64> = Vec::new();
    for line in tsv.text()[after..].lines() {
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
fn header_inline(tsv: &Tsv, anchor: &str, want: usize) -> Vec<u64> {
    let (_, rhs) = header_line(tsv, anchor)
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
/// the shard geometry — `t` a member's text config and `census` that member's own, whose header
/// is the right-hand side. The derivation's seed and head order are the class defaults
/// `ngram_hash` carries, so this cell is where each member pins them against its checkpoint.
pub fn ngram_hash_cell_at_index_zero(t: &QwenTextConfig, census: &Census) {
    let tsv = census.table().families();
    // The host layer, one-indexed in the config and zero-based here -- the trap T12 conversion --
    // against the layer the census's own PLE example name sits on, read from the shard headers.
    let example = census
        .families()
        .iter()
        .find(|f| f.role == Role::HashParam)
        .map(|f| f.example.clone())
        .expect("a hash-parameter family");
    let (_, indices) = collapse(&example);
    assert_eq!(
        Some(t.ple_host_layer().expect("a PLE host")),
        indices.iter().find(|(k, _)| *k == 'L').map(|&(_, l)| l),
        "{example}: ple_layer_ids is ONE-INDEXED, so the config's host layer_idx must be the layer \
         the checkpoint ships the PLE tensors on"
    );
    let h0 = ngram_hash(t, 0).expect("the derivation must run at index 0");
    assert_eq!(
        h0.vocab_sizes,
        header_list(tsv, "ngram_heads_vocab_sizes", t.ngram_heads()),
        "the 16 head vocabularies must be the checkpoint's own I64 buffer"
    );
    assert_eq!(
        h0.offsets,
        header_list(tsv, "ngram_heads_offsets", t.ngram_heads()),
        "the offsets are the exclusive prefix sums, and the checkpoint ships them"
    );
    assert_eq!(
        h0.multipliers,
        header_inline(tsv, "layer_multipliers", t.ngram_size),
        "the three multipliers, IN ORDER -- the wrong SplitMix64 form yields a sequence \
         containing two of these three in the wrong slots, so a set comparison or a single-value \
         check would pass on it"
    );
    // Geometry: the padded table divides into the shards, and the shard shape the census records
    // is what the derivation implies. This is the other end of the same claim.
    let shard = census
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
    // `ngram_hash` and does not verify shard row order. For Qwen3.8-Flash-Next, shard-index ==
    // row-order gather verification lives in `crates/cli/tests/qwen_convert.rs`.
}

/// Index 1 is the discriminant: the byte-exact match at index 0 is evidence that a checkpoint's
/// PLE ordinal is 0 only if a second ordinal moves. BOTH halves of the per-layer indexing must
/// move, or two PLE layers collide onto the same rows with plausible output and no crash
/// (`qwen-architecture.md` §5).
pub fn second_ple_index_moves(t: &QwenTextConfig) {
    let h0 = ngram_hash(t, 0).expect("the derivation must run at index 0");
    let h1 = ngram_hash(t, 1).expect("the derivation must run at index 1 too");
    assert_ne!(
        h1.vocab_sizes, h0.vocab_sizes,
        "the head vocabularies must CONTINUE past the first layer's primes; if they restarted, \
         the byte-exact match at index 0 would not be evidence that this checkpoint's index is 0"
    );
    assert_ne!(
        h1.multipliers, h0.multipliers,
        "the multipliers must reseed per PLE layer (`base_seed = seed + 10007 * index`)"
    );
}
