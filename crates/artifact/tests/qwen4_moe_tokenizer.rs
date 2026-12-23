//! Qwen4-35B-A3B's first-party tokenizer gates (stage Q5 of
//! `docs/investigations/qwen4-35b-a3b-port.md`, identity table in §2), every expected value read
//! from VENDORED bytes so no transliteration of ours is the anchor.
//!
//! * **The README's 36 ids** for one chat conversation, parsed from the vendored README.
//! * **The vocabulary's shape** (Q5's vocabulary half): the loaded vocabulary's pattern equal to
//!   the `pat_str` class attribute parsed out of the vendored `tokenization_qwen4.py`, its id
//!   count against §2 and that file's own constants, and one structural row per alternative the
//!   K3 shape gets wrong — pre-tokenizer SPLITS compared with K3's pattern on the same text, and
//!   encodes compared with K3's caps — which need no reference ids.
//! * **The D3a driver's ids** (first-party `tiktoken` over the vendored vocabulary), vendored
//!   byte-for-byte at `tests/data/qwen4-moe-d3a-ids.json` and read at run time. **A missing file
//!   is a failure, not a skip.** Its stamps are held to §2 and to the vendored bytes, every row's
//!   expansion and id count are checked, and every row is scored in its own mode
//!   (`allowed_special_all` or `disallowed_special_empty`).
//! * **The segment door** on the README conversation, segmented as the driver's self-test does.
//!
//! The README is a pinned upstream file (`qwen4_moe_pins.rs` holds its bytes), read here as
//! data: nothing is retyped except the handful of literals the assertions pin, and each of those
//! is checked against the parse rather than substituted for it.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use common::qwen4_moe::reference_tokenizer;
use rivoli_artifact::tiktoken::{
    EncodeCaps, MAX_ENCODE_CHARS, MAX_SAME_CLASS_RUN, PAT_STR, PAT_STR_SINGLE_DIGIT, SpecialMode,
    Vocab, split_by,
};
use rivoli_artifact::tokenizer::segment::Segment;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Compiled in: the vendored file whose bytes the pin gate (`qwen4_moe_pins.rs`) hashes from
/// disk. 7,431 B, CRLF preserved.
const README: &str =
    include_str!("../../../docs/measurement/qwen4-35b-a3b-reference/README-tokenizer.md.upstream");

/// `tokenizer_config.json`: the control id of `<think>`, and the `tokenizer_class` the loader
/// selects the vocabulary's shape by.
const TOKENIZER_CONFIG: &str =
    include_str!("../../../docs/measurement/qwen4-35b-a3b-reference/tokenizer_config.json");

/// The pinned `tiktoken.model` (§2: LF form, 4,579,414 B, 248,044 ranks).
const RANKS: &str =
    include_str!("../../../docs/measurement/qwen4-35b-a3b-reference/tiktoken.model");

/// The first-party wrapper class, read as DATA (never imported): its `pat_str`, its
/// `num_reserved_special_tokens` and its hard-coded size check are parsed out of these bytes.
const TOKENIZATION: &str = include_str!(
    "../../../docs/measurement/qwen4-35b-a3b-reference/tokenization_qwen4.py.upstream"
);

/// The D3a driver's ids. Read at RUN time, not `include_str!`, so its absence reddens one test
/// instead of failing this binary's compile and taking the README gates down with it.
const D3A_IDS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/qwen4-moe-d3a-ids.json"
);

/// The vendored family table, whose `# tiktoken.model` line carries the vocabulary's sha256 as
/// read from the Hub tree listing (§2) — the pin the D3a stamps are held to, not a retyped hash.
const FAMILIES_TSV: &str =
    include_str!("../../../docs/measurement/qwen4-35b-a3b-reference/tensor-families.tsv");

/// Every class the D3a driver emits, in the driver's spelling and SORTED (the census compares
/// it with a `BTreeMap`'s keys): the scored classes must be exactly these, each with a row. The
/// seven Q5 names, each separating one alternative the K3 shape gets wrong, are marked.
const D3A_CLASSES: [&str; 13] = [
    "contraction", // Q5: `don't`, the contraction its own leading alternative here
    "digit_run",   // Q5: `2024`, `\p{N}` here, `\p{N}{1,3}` under K3
    "edge",
    "inner_cap_run",  // Q5: an unbroken run past K3's MAX_SAME_CLASS_RUN
    "javascript",     // Q5: `JavaScript`, no case split here
    "mixed_script",   // Q5: `hello你好`, no Han alternative here
    "outer_cap_text", // Q5: past K3's MAX_ENCODE_CHARS, mid-run, off the inner grid
    "special_hold",
    "special_named",
    "special_negative",
    "special_slot_256plus", // Q5: a reserved slot at 256 or above
    "user_think",
    "whitespace",
];

/// The README's own sentence that introduces the printed ids; the block is the fenced region
/// right after it, so the anchor is text and survives an edit above it.
const BLOCK_OPENER: &str = "The following content should be printed:";

/// The ids of the README's printed example, in order. Each block line is `{id:>6} {repr}`, so the
/// id is the first whitespace-separated token. A missing opener or fence yields an empty vector,
/// which every caller must treat as a failure (see `the_parse_examined_a_block`).
fn readme_ids(text: &str) -> Vec<u32> {
    text.lines()
        .skip_while(|l| l.trim_end() != BLOCK_OPENER)
        .skip(2) // the opener itself and the ``` that opens the block
        .take_while(|l| !l.starts_with("```"))
        .map(|l| {
            let id = l.split_whitespace().next();
            id.and_then(|t| t.parse().ok())
                .unwrap_or_else(|| panic!("README block line is not `<id> <repr>`: {l:?}"))
        })
        .collect()
}

/// The id `tokenizer_config.json` gives the control token `<think>`.
fn think_control_id() -> u32 {
    let config: serde_json::Value = serde_json::from_str(TOKENIZER_CONFIG).expect("config JSON");
    let decoder = config["added_tokens_decoder"]
        .as_object()
        .expect("decoder map");
    let mut hits = decoder
        .iter()
        .filter(|(_, v)| v["content"] == "<think>")
        .map(|(k, _)| k.parse::<u32>().expect("numeric id key"));
    let id = hits.next().expect("config names a `<think>` control token");
    assert!(
        hits.next().is_none(),
        "`<think>` is ambiguous in the config"
    );
    id
}

/// The vendored vocabulary, loaded once per binary through the public door, so the shape under
/// test is the one `tokenizer_class` selected — never a constant handed in by this file.
fn vocab() -> &'static Vocab {
    static VOCAB: OnceLock<Vocab> = OnceLock::new();
    VOCAB.get_or_init(|| {
        Vocab::load_parts(RANKS, TOKENIZER_CONFIG).expect("the vendored Qwen4 vocabulary loads")
    })
}

/// The `pat_str = (` class attribute of the vendored wrapper: its `r"..."` lines, concatenated
/// as Python concatenates adjacent literals. Raw strings, so the bytes between the quotes ARE the
/// pattern. `lines()` drops the file's CRLF.
fn vendored_pat_str() -> String {
    let body: Vec<&str> = TOKENIZATION
        .lines()
        .map(str::trim)
        .skip_while(|l| *l != "pat_str = (")
        .skip(1)
        .take_while(|l| *l != ")")
        .collect();
    assert!(
        !body.is_empty(),
        "no `pat_str = (` block in the vendored file"
    );
    body.iter()
        .map(|l| {
            l.strip_prefix("r\"")
                .and_then(|l| l.strip_suffix('"'))
                .unwrap_or_else(|| panic!("pat_str line is not one raw string: {l:?}"))
        })
        .collect()
}

/// The integer after `prefix` on the vendored wrapper's one line that starts with it.
fn vendored_int(prefix: &str) -> usize {
    let mut hits = TOKENIZATION
        .lines()
        .filter_map(|l| l.trim().strip_prefix(prefix));
    let rest = hits.next().unwrap_or_else(|| panic!("no `{prefix}` line"));
    assert!(hits.next().is_none(), "`{prefix}` is ambiguous");
    rest.trim_end_matches(':')
        .parse()
        .unwrap_or_else(|e| panic!("`{prefix}{rest}`: {e}"))
}

/// K3's pre-tokenizer split of `text`, the "wrong alternative" each structural row must differ
/// from.
fn k3_split(text: &str) -> Vec<&str> {
    split_by(PAT_STR, text).unwrap()
}

/// K3's inner cap alone, and its outer cap alone, so each cap row names the one it separates.
const K3_INNER_ONLY: EncodeCaps = EncodeCaps::NONE.with_run(MAX_SAME_CLASS_RUN);
const K3_OUTER_ONLY: EncodeCaps = EncodeCaps::NONE.with_chars(MAX_ENCODE_CHARS);

#[test]
fn the_parse_examined_a_block() {
    // A zero-length parse would make every assertion below vacuously about nothing.
    assert!(
        !readme_ids(README).is_empty(),
        "README block not found or empty"
    );
    assert!(
        readme_ids("no printed block here\n").is_empty(),
        "parser invents ids"
    );
}

#[test]
fn readme_ships_36_ids_inside_the_vocabulary() {
    const VOCAB: u32 = 248_320; // plan Q5: 248,044 ranks + 276 specials
    let ids = readme_ids(README);
    assert_eq!(ids.len(), 36, "README id count");
    assert_eq!(ids.first(), Some(&248_045), "first id is <|im_start|>");
    assert_eq!(
        ids.last(),
        Some(&248_068),
        "last id is the generation prompt's <think>"
    );
    assert!(
        ids.iter().all(|&i| i < VOCAB),
        "an id is outside the vocabulary: {ids:?}"
    );
}

#[test]
fn user_typed_think_is_ordinary_text_the_prompt_one_is_control() {
    let ids = readme_ids(README);
    let control = think_control_id();
    assert!(
        ids.windows(3).any(|w| w == [361, 26_003, 29]),
        "user `<think>` is not 361 26003 29"
    );
    // The control id occurs once, as the final generation-prompt token; the user's own
    // `<think>` therefore did not become it.
    let at: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|&(_, &i)| i == control)
        .map(|(p, _)| p)
        .collect();
    assert_eq!(at, [ids.len() - 1], "control id {control} positions");
}

/// The member's pattern, as a constant AND as the loaded vocabulary compiled it, equal to the
/// class attribute in the vendored bytes. The second assertion is the one that catches a shape
/// selected wrongly: a constant can be right while the loader never uses it.
#[test]
fn the_loaded_pattern_is_the_vendored_class_attribute() {
    let want = vendored_pat_str();
    assert_eq!(
        PAT_STR_SINGLE_DIGIT, want,
        "the constant drifted from the file"
    );
    assert_eq!(
        vocab().pattern(),
        want,
        "the loaded vocabulary compiled another pattern: its shape was not the one its \
         tokenizer_class declares"
    );
}

/// §2: 248,044 ranks + 276 positional specials = 248,320 ids, each half confronted with the
/// vendored wrapper's own constants (`num_reserved_special_tokens`, and the size it hard-codes
/// and raises on).
#[test]
fn the_id_count_is_ranks_plus_the_vendored_slot_count() {
    let v = vocab();
    assert_eq!(v.num_base(), 248_044, "§2 ranks");
    assert_eq!(v.n_vocab(), 248_320, "§2 ids");
    assert_eq!(
        v.n_vocab() - v.num_base(),
        vendored_int("num_reserved_special_tokens = "),
        "slots against the wrapper's num_reserved_special_tokens"
    );
    assert_eq!(
        v.n_vocab(),
        vendored_int("if self.n_words != "),
        "ids against the wrapper's hard-coded size"
    );
    assert_eq!(v.special("<|im_start|>"), Some(248_045), "a named slot");
}

/// A reserved slot at 256 and the last one, 275, are single ids; one past the block is not a
/// special at all. A 256-slot block (K3's) loses both.
#[test]
fn reserved_slots_past_256_are_spellable() {
    let v = vocab();
    assert_eq!(v.special("<|reserved_token_248300|>"), Some(248_300));
    assert_eq!(v.encode("<|reserved_token_248319|>").unwrap(), [248_319]);
    assert_eq!(v.special("<|reserved_token_248320|>"), None);
}

/// Q5's pattern rows, as SPLITS: the member's pieces, and K3's on the same text differing. Ids
/// cannot carry these where the vocabulary has no token spanning the split.
#[test]
fn the_member_splits_where_k3s_pattern_does_not() {
    let rows: [(&str, &[&str]); 4] = [
        ("2024", &["2", "0", "2", "4"]),
        ("don't", &["don", "'t"]),
        ("hello你好", &["hello你好"]),
        ("JavaScript", &["JavaScript"]),
    ];
    for (text, want) in rows {
        let member = vocab().pieces(text).unwrap();
        assert_eq!(member, want, "member split of {text:?}");
        assert_ne!(
            member,
            k3_split(text),
            "{text:?} does not separate the member pattern from K3's"
        );
    }
}

/// An unbroken non-whitespace run past K3's inner cap, encoded whole. `"a,"` pieces as `a`,
/// `,a`, `,a`, …, and K3's cut at character 25,000 lands between a `,` and its `a`.
#[test]
fn a_run_past_k3s_inner_cap_is_not_chunked() {
    let v = vocab();
    let text = "a,".repeat(12_501);
    assert!(text.chars().count() > MAX_SAME_CLASS_RUN);
    let ids = v.encode(&text).unwrap();
    assert_eq!(
        ids,
        v.encode_capped(&text, EncodeCaps::NONE, SpecialMode::Allowed)
            .unwrap()
    );
    assert_ne!(
        ids,
        v.encode_capped(&text, K3_INNER_ONLY, SpecialMode::Allowed)
            .unwrap(),
        "K3's inner cap does not change this text, so the row separates nothing"
    );
}

/// A text past K3's outer cap whose character 400,000 falls mid-run (between the `a` and `b` of
/// one ` ab`) and off the inner grid (runs are two characters, so the inner cap never trips).
#[test]
fn a_text_past_k3s_outer_cap_is_not_sliced() {
    let v = vocab();
    let text = "ab ".repeat(133_334);
    let at: Vec<char> = text.chars().skip(MAX_ENCODE_CHARS - 1).take(2).collect();
    assert_eq!(at, ['a', 'b'], "the outer boundary is not mid-run");
    let whole = v
        .encode_capped(&text, EncodeCaps::NONE, SpecialMode::Allowed)
        .unwrap();
    assert_eq!(v.encode(&text).unwrap(), whole);
    assert_eq!(
        v.encode_capped(&text, K3_INNER_ONLY, SpecialMode::Allowed)
            .unwrap(),
        whole,
        "the inner cap trips here, so the row does not isolate the outer one"
    );
    assert_ne!(
        v.encode_capped(&text, K3_OUTER_ONLY, SpecialMode::Allowed)
            .unwrap(),
        whole,
        "K3's outer cap does not change this text, so the row separates nothing"
    );
}

/// Shape selection is total: no `tokenizer_class`, or one outside the census, is refused by
/// name. The ranks are one line because the refusal precedes assembly.
#[test]
fn a_vocabulary_with_no_declared_shape_is_refused() {
    const ONE_RANK: &str = "AA== 0\n";
    let mut config: serde_json::Value = serde_json::from_str(TOKENIZER_CONFIG).unwrap();
    let refusal = |config: &serde_json::Value| {
        let err = Vocab::load_parts(ONE_RANK, &config.to_string())
            .err()
            .expect("an undeclared shape must be refused");
        format!("{err:#}")
    };
    config.as_object_mut().unwrap().remove("tokenizer_class");
    let absent = refusal(&config);
    assert!(
        absent.contains("declares no string `tokenizer_class`"),
        "{absent}"
    );
    config["tokenizer_class"] = "Qwen2Tokenizer".into();
    let unknown = refusal(&config);
    assert!(
        unknown.contains("\"Qwen2Tokenizer\" has no declared tiktoken vocabulary shape"),
        "{unknown}"
    );
}

/// The vocabulary's sha256 on the vendored family table's `# tiktoken.model` line.
fn vendored_vocab_sha256() -> &'static str {
    let line = FAMILIES_TSV
        .lines()
        .find(|l| l.starts_with("# tiktoken.model "))
        .expect("the family table has a tiktoken.model line");
    let mut words = line.split_whitespace().skip_while(|w| *w != "sha256");
    words.nth(1).expect("a sha256 after its label")
}

/// The D3a driver's output. Only what this gate reads is named; the run stamps (`argv`,
/// `python`, `tiktoken`, `construction`, …) are the driver's record and pass through unread.
#[derive(serde::Deserialize)]
struct D3aFile {
    inputs: Inputs,
    pinned: Pinned,
    results: Vec<D3aRow>,
}

#[derive(serde::Deserialize)]
struct Inputs {
    vocab: FileStamp,
    cases: FileStamp,
    driver: FileStamp,
}

/// A file the driver hashed before use.
#[derive(serde::Deserialize)]
struct FileStamp {
    sha256: String,
    bytes: usize,
}

/// The driver's own pins, each confronted with §2 and with the vendored bytes.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Pinned {
    vocab_sha256: String,
    vocab_bytes: usize,
    base: usize,
    reserved: usize,
    total: usize,
}

/// One result row, strict: a field the driver adds is a change this reader must see.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct D3aRow {
    name: String,
    class: String,
    separates: String,
    mode: Mode,
    text_chars: usize,
    /// Required and known, but not recomputed: the per-row text is rebuilt by the generator, and
    /// `text_chars` is the guard on the generator expansion.
    #[serde(rename = "text_utf8_sha256")]
    _text_utf8_sha256: serde::de::IgnoredAny,
    n_ids: usize,
    ids: Vec<u32>,
    text: Option<String>,
    #[serde(rename = "gen")]
    generator: Option<Generator>,
    k3_control: Option<K3Control>,
}

/// `prefix + repeat * count + suffix`, for the cap rows no one vendors spelled out.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Generator {
    #[serde(default)]
    prefix: String,
    repeat: String,
    count: usize,
    #[serde(default)]
    suffix: String,
}

/// What the driver measured K3's caps doing to this row's ids under the first-party engine.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct K3Control {
    inner_cap_changes_ids: bool,
    outer_cap_changes_ids: bool,
}

#[derive(serde::Deserialize, Debug, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    AllowedSpecialAll,
    DisallowedSpecialEmpty,
}

impl Mode {
    /// The driver's two tiktoken calls, as the loader's mode: `allowed_special="all"` and
    /// `disallowed_special=()` (`d3a_ids.py` `MODES`).
    fn specials(self) -> SpecialMode {
        match self {
            Mode::AllowedSpecialAll => SpecialMode::Allowed,
            Mode::DisallowedSpecialEmpty => SpecialMode::Ordinary,
        }
    }
}

impl D3aRow {
    fn text(&self) -> String {
        match (&self.text, &self.generator) {
            (Some(t), None) => t.clone(),
            (None, Some(g)) => format!("{}{}{}", g.prefix, g.repeat.repeat(g.count), g.suffix),
            _ => panic!("row {}: exactly one of `text` and `gen`", self.name),
        }
    }

    /// Agreement with the DRIVER'S OWN port of K3's chunking on two booleans — not a first-party
    /// K3 check: the inner cap alone against no cap, and the outer cap on top of the inner (the
    /// reading under which 400,001 `*`, whose outer boundary lands on the inner grid, is
    /// `false`). Specials off in every row, because the driver measures its control with
    /// `disallowed_special=()` whatever the row's mode (`d3a_ids.py` `k3_control`) — its uncapped
    /// `whole` included, so a control case holding a special spelling cannot false-red here.
    fn check_k3_control(&self, text: &str) {
        let Some(k3) = &self.k3_control else {
            return;
        };
        let v = vocab();
        let off = SpecialMode::Ordinary;
        let whole = v.encode_capped(text, EncodeCaps::NONE, off).unwrap();
        let inner = v.encode_capped(text, K3_INNER_ONLY, off).unwrap();
        let both = v.encode_capped(text, EncodeCaps::CHUNKED, off).unwrap();
        assert_eq!(
            (inner != whole, both != inner),
            (k3.inner_cap_changes_ids, k3.outer_cap_changes_ids),
            "row {}: (inner cap changes ids, outer cap changes ids)",
            self.name
        );
    }

    /// One row, scored in its own mode: its expansion, its id count, its ids, and its K3 control.
    fn score(&self) {
        let text = self.text();
        assert_eq!(
            text.chars().count(),
            self.text_chars,
            "row {}: expansion",
            self.name
        );
        assert_eq!(self.ids.len(), self.n_ids, "row {}: n_ids", self.name);
        let whole = vocab().encode_as(&text, self.mode.specials()).unwrap();
        assert_eq!(
            whole, self.ids,
            "row {} {:?} ({}: {})",
            self.name, self.mode, self.class, self.separates
        );
        self.check_k3_control(&text);
    }
}

/// The D3a ids, scored with a census.
///
/// **Both modes are scored, and the census says which rows prove the specials-off door.** Every
/// case appears once per mode; most cases hold no special spelling, so their two rows carry equal
/// ids and a specials-on encode would pass them in either mode. Only the cases whose two rows
/// DIFFER separate the modes, so that population is derived from the file, printed, and must be
/// non-empty. Scored rows equal parsed rows, and the classes scored are exactly [`D3A_CLASSES`].
#[test]
fn the_d3a_driver_ids_match_and_cover_every_class() {
    let file = d3a_file();
    file.check_pins();
    let mut per_class: BTreeMap<&str, usize> = BTreeMap::new();
    for row in &file.results {
        row.score();
        *per_class.entry(row.class.as_str()).or_default() += 1;
    }
    let scored: usize = per_class.values().sum();
    assert_eq!(
        scored,
        file.results.len(),
        "scored rows against parsed rows"
    );
    let (cases, differ) = cases_differing_between_modes(&file.results);
    eprintln!(
        "D3a: {scored} of {} rows scored ({cases} cases x 2 modes); {} cases differ between the \
         modes: {differ:?}",
        file.results.len(),
        differ.len()
    );
    assert!(
        !differ.is_empty(),
        "no case separates the modes: the specials-off rows would be passed by a specials-on encode"
    );
    let seen: Vec<&str> = per_class.keys().copied().collect();
    assert_eq!(seen, D3A_CLASSES, "classes scored: {per_class:?}");
}

/// The D3a driver's output, read at run time: a missing file is a failure, not a skip.
fn d3a_file() -> D3aFile {
    let raw = std::fs::read_to_string(D3A_IDS).unwrap_or_else(|e| {
        panic!("{D3A_IDS}: {e} — the D3a driver's ids are required; absence is a failure")
    });
    serde_json::from_str(&raw).expect("the D3a cases file parses")
}

impl D3aFile {
    /// The driver's stamps against §2, the vendored bytes, and the loaded vocabulary.
    fn check_pins(&self) {
        let v = vocab();
        let (pin, p) = (vendored_vocab_sha256(), &self.pinned);
        assert_eq!(p.vocab_sha256, pin, "pinned.vocab_sha256");
        assert_eq!(self.inputs.vocab.sha256, pin, "inputs.vocab.sha256");
        assert_eq!(p.vocab_bytes, RANKS.len(), "pinned.vocab_bytes");
        assert_eq!(self.inputs.vocab.bytes, RANKS.len(), "inputs.vocab.bytes");
        assert_eq!((p.base, p.reserved, p.total), (248_044, 276, 248_320), "§2");
        assert_eq!(
            (p.base, p.total),
            (v.num_base(), v.n_vocab()),
            "pins against the loader"
        );
    }
}

/// The rows paired by case name, one per mode, as `(case count, cases whose two rows carry
/// different ids)` — the only cases that separate the specials-off encode from the specials-on
/// one.
fn cases_differing_between_modes(rows: &[D3aRow]) -> (usize, Vec<&str>) {
    let mut per_case: BTreeMap<&str, Vec<(Mode, &[u32])>> = BTreeMap::new();
    for row in rows {
        per_case
            .entry(row.name.as_str())
            .or_default()
            .push((row.mode, row.ids.as_slice()));
    }
    let differ = per_case
        .iter()
        .filter_map(|(name, rows)| {
            let [(a, on), (b, off)] = rows.as_slice() else {
                panic!("case {name}: {} rows, want one per mode", rows.len())
            };
            assert_ne!(a, b, "case {name}: both rows are one mode");
            (on != off).then_some(*name)
        })
        .collect();
    (per_case.len(), differ)
}

/// The segment door on the README conversation: the README's printed ids. The text is the
/// decode of those ids. The same text encoded flat, specials allowed, must NOT give them — the
/// user's literal `<think>` is what separates the two.
///
/// **The split is the D3a driver's hand split (`d3a_ids.py` `readme_selftest`), NOT upstream's
/// tagging.** It allows specials over the system turn and user opener, turns them off over the
/// user's text, and allows them from the turn end through the generation prompt — a split
/// consistent with the README ids, nothing more. Upstream's encoder tags system CONTENT as data
/// (`encoding_qwen4.py` `_render_system`), which this README's system text cannot tell apart.
/// The D3b chat cases are what pin tagging; this pins only the door.
#[test]
fn the_segment_door_reproduces_the_readme_ids() {
    const USER_OPEN: &str = "<|im_start|>user\n";
    const TURN_END: &str = "<|im_end|>";
    let ids = readme_ids(README);
    let tok = reference_tokenizer();
    let text = tok.decode_all(&ids).unwrap();
    let start = text.find(USER_OPEN).expect("README user turn") + USER_OPEN.len();
    let end = start
        + text[start..]
            .find(TURN_END)
            .expect("README user turn closed");
    assert!(
        text[start..end].contains("<think>"),
        "no literal <think> in the user text: the row separates nothing"
    );
    let segments = [
        (&text[..start], SpecialMode::Allowed),
        (&text[start..end], SpecialMode::Ordinary),
        (&text[end..], SpecialMode::Allowed),
    ]
    .map(|(text, specials)| Segment {
        text: text.to_owned(),
        specials,
    });
    assert_eq!(tok.encode_segments(&segments).unwrap(), ids, "segment door");
    assert_ne!(
        tok.encode(&text).unwrap(),
        ids,
        "the flat specials-on encode gives the README ids: the user <think> separates nothing"
    );
}

/// A segment boundary is part of the ids: two adjacent data segments, each a D3a row whose
/// specials-off ids are first-party, encode through the door to the concatenation of those ids,
/// while the joined text encodes to something else. `"hello   "` + `"   hello"`: joined, the
/// pattern's `\s+(?!\S)` takes five of the six spaces as one piece.
#[test]
fn a_segment_boundary_stops_a_merge() {
    let file = d3a_file();
    let row = |name: &str| {
        let off = |r: &&D3aRow| r.name == name && r.mode == Mode::DisallowedSpecialEmpty;
        file.results
            .iter()
            .find(off)
            .unwrap_or_else(|| panic!("no specials-off D3a row {name}"))
    };
    let (a, b) = (row("ws_trailing"), row("ws_leading"));
    let (ta, tb) = (a.text(), b.text());
    let want = [a.ids.as_slice(), b.ids.as_slice()].concat();
    let segments = [ta.as_str(), tb.as_str()].map(|text| Segment {
        text: text.to_owned(),
        specials: SpecialMode::Ordinary,
    });
    let tok = reference_tokenizer();
    assert_eq!(
        tok.encode_segments(&segments).unwrap(),
        want,
        "two data segments"
    );
    assert_ne!(
        vocab()
            .encode_as(&format!("{ta}{tb}"), SpecialMode::Ordinary)
            .unwrap(),
        want,
        "joining the two segments changes no id: the row separates nothing"
    );
}

/// The ids file's `cases` and `driver` stamps against the vendored files, recomputed from disk.
#[test]
fn d3a_stamps_match_vendored_cases_and_driver() {
    use sha2::{Digest, Sha256};
    let inputs = d3a_file().inputs;
    for (label, stamp, file) in [
        ("inputs.cases", inputs.cases, "cases.json"),
        ("inputs.driver", inputs.driver, "d3a_ids.py"),
    ] {
        let path = format!("{}/tests/qwen4-moe-d3a/{file}", env!("CARGO_MANIFEST_DIR"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            stamp.sha256,
            "{label}.sha256 ({path})"
        );
        assert_eq!(bytes.len(), stamp.bytes, "{label}.bytes ({path})");
    }
}
