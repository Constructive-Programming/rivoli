//! Qwen4-35B-A3B's chat encoder (`rivoli_artifact::chatml_segments`) against the D3b goldens:
//! the first-party `encoding_qwen4.py`, hash-pinned and executed once in the consented sandbox
//! (`tests/qwen4-moe-d3b/`, under decision D3 of `docs/investigations/qwen4-35b-a3b-port.md` §5), its segments tokenized by first-party tiktoken over the
//! vendored vocabulary. The file is read at RUN time; **a missing file is a failure, not a skip**.
//!
//! Every encode case is scored, by the outcome the file records:
//!
//! * **ids** — our segments equal upstream's (text and mode, empty texts dropped as the
//!   driver's id loop drops them) and our ids equal the first-party ids;
//! * **refusal** — we refuse, with the message fragment the case records;
//! * **observe** (the media class) — upstream renders placeholders; we refuse by name, the
//!   departure decision D5 of the port plan's §5 argues (v1 is text-only), and the record is
//!   asserted to still show the placeholder;
//! * **observe** (round 2, every other class) — scored by what upstream did: its ids where it
//!   rendered, its whole message where it refused; and where it rendered but this port refuses
//!   on purpose, the case is NAMED in [`DELIBERATE_REFUSALS`] with its reason and our fragment;
//! * **reply** cases belong to the reply parser (decision D8, text-level), not to this module:
//!   counted and
//!   NAMED as owed in [`OWED_REPLY`], never skipped silently.
//!
//! Two populations are derived and must be non-empty, because a passing ids case proves
//! nothing about tagging unless a control spelling sits in its data: the cases a flat
//! string-then-tokenize encode gets wrong, and, per data kind, the cases whose data holds a
//! control spelling (so a kind tagged as scaffolding would change the ids).

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use common::qwen4_moe::{REFERENCE_DIR, reference_tokenizer};
use rivoli_artifact::chatml_segments::{
    self, ChatArgs, ChatRequest, ChatSegment, Effort, THINKING_MAPPING,
};
use rivoli_artifact::tiktoken::SpecialMode;
use rivoli_artifact::tokenizer::{Tokenizer, segment::Segment};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::sync::OnceLock;

/// The D3b driver's output, vendored byte-for-byte.
const D3B_CASES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/qwen4-moe-d3b-cases.json"
);

/// The encoder the driver executed, in [`REFERENCE_DIR`]; its stamp's byte count must match.
const ENCODER: &str = "encoding_qwen4.py.upstream";

/// The reply cases, in file order: `parse_assistant_response_ids`'s, owed by the reply parser.
const OWED_REPLY: [&str; 10] = [
    "reply_think_and_content",
    "reply_no_think_prefix_no_im_end",
    "reply_one_tool_call_typed_by_json",
    "reply_content_then_two_tool_calls",
    "reply_d8_literal_tool_call_as_text",
    "reply_text_after_im_end_ignored",
    "reply_incomplete_think",
    "reply_incomplete_tool_call",
    "reply_invalid_tool_markup",
    "reply_not_strict_utf8",
];

/// The observe cases upstream renders and this port refuses on purpose, in file order:
/// `(case, reason, our refusal's fragment)`. Checked both ends: a listed case that is accepted,
/// or that upstream refused, reddens, and a refusing observe case not listed is scored as ids
/// and reddens there.
static DELIBERATE_REFUSALS: [(&str, &str, &str); 5] = [
    (
        "r2_call_id_bool_vs_string",
        "upstream keys ids by str(), so the result id true matches the call id \"True\"",
        "tool call id true is neither a string nor an integer",
    ),
    (
        "r2_call_id_float",
        "upstream keys ids by str(); a float's str() is not reproduced here",
        "tool call id 1.0 is neither a string nor an integer",
    ),
    (
        "r2_number_small_float_in_schema",
        "Python's repr writes 1e-05 where python_json writes 0.00001",
        "refused number",
    ),
    (
        "r2_number_big_int_in_arguments",
        "serde_json rounds an integer literal past u64 where Python keeps every digit",
        "refused number",
    ),
    (
        "r2_number_in_range_floats",
        "-0.0 is indistinguishable from the integer literal -0, which Python writes as 0",
        "refused number -0.0",
    ),
];

/// Upstream's data tags whose mode a control spelling in some case pins at the ID level.
const PINNED_DATA_KINDS: [&str; 7] = [
    "asst/content",
    "asst/think",
    "sys/content",
    "tc/body",
    "tool/content",
    "tools/schema",
    "user/content",
];

/// The one data tag no case can pin by ids: the call-format example is a fixed text with no
/// control spelling, so only the segment comparison holds its mode.
const UNPINNED_DATA_KINDS: [&str; 1] = ["tools/ex"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Category {
    Ids,
    Refusal,
    MediaRefusedByName,
    DeliberateRefusal,
    OwedReply,
}

fn file() -> &'static Value {
    static FILE: OnceLock<Value> = OnceLock::new();
    FILE.get_or_init(|| {
        let raw = std::fs::read_to_string(D3B_CASES).unwrap_or_else(|e| {
            panic!("{D3B_CASES}: {e} — the D3b goldens are required; absence is a failure")
        });
        serde_json::from_str(&raw).expect("the D3b cases file parses")
    })
}

fn results() -> &'static [Value] {
    file()["results"].as_array().expect("a results array")
}

/// A string field; its absence is a change in the file this reader must see.
fn field<'v>(v: &'v Value, key: &str) -> &'v str {
    v[key]
        .as_str()
        .unwrap_or_else(|| panic!("field {key} is not a string"))
}

fn name(row: &Value) -> &str {
    field(row, "name")
}

/// The scoring a row gets, from its `kind` and `expect`. An unknown pair panics rather than
/// falling through to any scorer.
fn category(row: &Value) -> Category {
    match (field(row, "kind"), field(row, "expect")) {
        ("reply", _) => Category::OwedReply,
        (_, "ids") => Category::Ids,
        (_, "refusal") => Category::Refusal,
        ("chat", "observe") => observed(row),
        pair => panic!("{}: unknown (kind, expect) {pair:?}", name(row)),
    }
}

/// An observe case, by its class and what upstream did. An unknown outcome panics.
fn observed(row: &Value) -> Category {
    let listed = deliberate(name(row)).is_some();
    match (field(row, "class"), field(&row["outcome"], "kind")) {
        ("media", _) => Category::MediaRefusedByName,
        (_, "ids") if listed => Category::DeliberateRefusal,
        (_, "ids") => Category::Ids,
        (_, "refusal") => Category::Refusal,
        pair => panic!("{}: unknown observe (class, outcome) {pair:?}", name(row)),
    }
}

/// The [`DELIBERATE_REFUSALS`] row for `case`.
fn deliberate(case: &str) -> Option<&'static (&'static str, &'static str, &'static str)> {
    DELIBERATE_REFUSALS.iter().find(|(c, _, _)| *c == case)
}

fn rows(category_wanted: Category) -> Vec<&'static Value> {
    results()
        .iter()
        .filter(|r| category(r) == category_wanted)
        .collect()
}

/// A case's request, owned so a [`ChatRequest`] can borrow it, with D3a's long-text generator
/// expanded.
struct OwnedRequest {
    messages: Vec<Value>,
    tools: Option<Value>,
    options: Value,
}

impl OwnedRequest {
    fn of(row: &Value) -> Self {
        let request = &row["request"];
        let messages = request["messages"].as_array().expect("request.messages");
        Self {
            messages: messages.iter().map(|m| expanded(name(row), m)).collect(),
            tools: request.get("tools").cloned(),
            options: request["options"].clone(),
        }
    }

    fn request(&self) -> anyhow::Result<ChatRequest<'_>> {
        Ok(ChatRequest {
            messages: &self.messages,
            tools: self.tools.as_ref(),
            args: ChatArgs::from_options(&self.options)?,
        })
    }

    fn encode(&self) -> anyhow::Result<Vec<ChatSegment>> {
        chatml_segments::encode(&self.request()?)
    }

    fn ids(&self, tok: &Tokenizer) -> anyhow::Result<Vec<u32>> {
        chatml_segments::encode_ids(tok, &self.request()?)
    }
}

/// A `content` of the form `{"gen": {prefix, repeat, count, suffix}, "expect_len": n}` is
/// D3a's generator (`d3a_ids.py` `expand`), its expansion held to `expect_len` code points.
fn expanded(case: &str, message: &Value) -> Value {
    let spec = &message["content"];
    let Some(generator) = spec.get("gen") else {
        return message.clone();
    };
    let known = ["prefix", "repeat", "count", "suffix"];
    let keys = generator.as_object().expect("gen is an object");
    assert!(
        keys.keys().all(|k| known.contains(&k.as_str())),
        "{case}: gen keys"
    );
    let part = |k: &str| generator[k].as_str().unwrap_or("");
    assert!(!part("repeat").is_empty(), "{case}: gen.repeat is empty");
    let count = usize::try_from(generator["count"].as_u64().expect("gen.count")).unwrap();
    let text = format!(
        "{}{}{}",
        part("prefix"),
        part("repeat").repeat(count),
        part("suffix")
    );
    let want = spec["expect_len"].as_u64().expect("expect_len");
    assert_eq!(text.chars().count() as u64, want, "{case}: expansion");
    let mut out = message.clone();
    out["content"] = Value::String(text);
    out
}

/// Upstream's segments as `(text, allow_special, tag)`, empty texts dropped (the driver's id
/// loop skips them, `tokenization_qwen4.py:245`).
fn reference_segments(row: &Value) -> Vec<(&str, bool, &str)> {
    let segments = row["outcome"]["segments"]
        .as_array()
        .expect("outcome.segments");
    segments
        .iter()
        .map(|s| {
            let text = s[0].as_str().expect("segment text");
            let tag = s[2].as_str().expect("segment tag");
            (text, s[1].as_bool().expect("allow_special"), tag)
        })
        .filter(|(text, _, _)| !text.is_empty())
        .collect()
}

fn reference_ids(row: &Value) -> Vec<u32> {
    serde_json::from_value(row["outcome"]["ids"].clone()).expect("outcome.ids")
}

fn first_difference<T: Debug + PartialEq>(ours: &[T], theirs: &[T]) -> String {
    let at = ours.iter().zip(theirs).position(|(a, b)| a != b);
    let at = at.unwrap_or(ours.len().min(theirs.len()));
    format!(
        "first difference at {at} (lengths {} vs {}): ours {:?}, first-party {:?}",
        ours.len(),
        theirs.len(),
        ours.get(at),
        theirs.get(at)
    )
}

/// One ids case: segments, then ids, each against the record.
fn score_ids(tok: &Tokenizer, row: &Value) -> Result<(), String> {
    let case = name(row);
    let request = OwnedRequest::of(row);
    let segments = request
        .encode()
        .map_err(|e| format!("{case}: refused: {e:#}"))?;
    let ours: Vec<(&str, bool)> = segments
        .iter()
        .map(|s| (s.text.as_str(), s.specials == SpecialMode::Allowed))
        .collect();
    let theirs: Vec<(&str, bool)> = reference_segments(row)
        .into_iter()
        .map(|(text, special, _)| (text, special))
        .collect();
    if ours != theirs {
        return Err(format!(
            "{case}: segments {}",
            first_difference(&ours, &theirs)
        ));
    }
    let ids = request
        .ids(tok)
        .map_err(|e| format!("{case}: ids: {e:#}"))?;
    let want = reference_ids(row);
    if ids != want {
        return Err(format!("{case}: ids {}", first_difference(&ids, &want)));
    }
    Ok(())
}

/// A refusal case's fragment: the recorded `refusal_match` of an expected refusal, and for an
/// observe case upstream's whole message.
fn refusal_fragment(row: &Value) -> &str {
    match field(row, "expect") {
        "refusal" => field(row, "refusal_match"),
        _ => field(&row["outcome"], "message"),
    }
}

/// One refusal case: refused, and for the reason the file records.
fn score_refusal(row: &Value) -> Result<(), String> {
    let fragment = refusal_fragment(row);
    assert!(
        field(&row["outcome"], "message").contains(fragment),
        "{}: the file's own outcome lacks its fragment",
        name(row)
    );
    refused_with(row, fragment, "first party refused")
}

/// One deliberate refusal: upstream renders it, and we refuse with the listed fragment.
fn score_deliberate(row: &Value) -> Result<(), String> {
    let (_, reason, fragment) = deliberate(name(row)).expect("listed");
    refused_with(row, fragment, reason)
}

/// `row` refuses with `fragment`; `why` says what an acceptance contradicts.
fn refused_with(row: &Value, fragment: &str, why: &str) -> Result<(), String> {
    let case = name(row);
    match OwnedRequest::of(row).encode() {
        Ok(_) => Err(format!("{case}: accepted; want {fragment:?} ({why})")),
        Err(e) if format!("{e:#}").contains(fragment) => Ok(()),
        Err(e) => Err(format!(
            "{case}: refused for another reason: {e:#} (want {fragment:?})"
        )),
    }
}

/// The type of the first non-text content part, the one the refusal must name.
fn first_media_type(row: &Value) -> &str {
    let messages = row["request"]["messages"].as_array().expect("messages");
    let parts = messages
        .iter()
        .filter_map(|m| m["content"].as_array())
        .flatten();
    let mut media = parts
        .filter_map(|p| p["type"].as_str())
        .filter(|t| *t != "text");
    media.next().expect("a media case holds a media part")
}

/// One media case: the record still shows upstream's placeholder, and we refuse it by name.
fn score_media(row: &Value) -> Result<(), String> {
    let case = name(row);
    let placeholder = reference_segments(row)
        .iter()
        .any(|(text, special, _)| *special && text.contains("_pad|>"));
    assert!(
        field(&row["outcome"], "kind") == "ids" && placeholder,
        "{case}: the first-party record shows no placeholder; decision D5's departure needs re-arguing"
    );
    let kind = first_media_type(row);
    match OwnedRequest::of(row).encode() {
        Ok(_) => Err(format!("{case}: media part {kind:?} accepted")),
        Err(e) => {
            let message = format!("{e:#}");
            let named = message.contains("unsupported media content part")
                && message.contains(&format!("{kind:?}"));
            if named {
                Ok(())
            } else {
                Err(format!("{case}: refused, but not by name: {message}"))
            }
        }
    }
}

/// Score every row of one category; zero rows and any wrong row both fail.
fn score_all(category_wanted: Category, score: impl Fn(&Value) -> Result<(), String>) {
    let cases = rows(category_wanted);
    let wrong: Vec<String> = cases
        .iter()
        .copied()
        .filter_map(|row| score(row).err())
        .collect();
    eprintln!(
        "{category_wanted:?}: {} of {} scored green",
        cases.len() - wrong.len(),
        cases.len()
    );
    assert!(!cases.is_empty(), "{category_wanted:?}: zero cases parsed");
    assert_eq!(
        wrong,
        Vec::<String>::new(),
        "{category_wanted:?} cases that differ"
    );
}

#[test]
fn every_ids_case_reproduces_the_first_party_segments_and_ids() {
    let tok = reference_tokenizer();
    score_all(Category::Ids, |row| score_ids(&tok, row));
}

#[test]
fn every_refusal_case_refuses_with_its_recorded_fragment() {
    score_all(Category::Refusal, score_refusal);
}

#[test]
fn every_media_case_is_refused_by_name() {
    score_all(Category::MediaRefusedByName, score_media);
}

/// Every [`DELIBERATE_REFUSALS`] row names, in order, an observe case upstream rendered, and
/// each refuses with its fragment.
#[test]
fn every_deliberate_refusal_is_a_named_rendered_case() {
    let listed: Vec<&str> = rows(Category::DeliberateRefusal)
        .into_iter()
        .map(name)
        .collect();
    let named: Vec<&str> = DELIBERATE_REFUSALS.iter().map(|(c, _, _)| *c).collect();
    assert_eq!(listed, named, "deliberate refusals found against listed");
    score_all(Category::DeliberateRefusal, score_deliberate);
}

/// The outcome kind the file must record for a row this reader put in `category`.
fn outcome_agrees(category: Category, outcome: &str) -> bool {
    match category {
        Category::Ids | Category::MediaRefusedByName | Category::DeliberateRefusal => {
            outcome == "ids"
        }
        Category::Refusal => outcome == "refusal",
        Category::OwedReply => matches!(outcome, "parsed" | "refusal"),
    }
}

/// The file's own census: no driver mismatch, scored equal to parsed, the per-class counts
/// summing to it, the rows equal to it, and every row's recorded outcome the one its category
/// implies. The (encode or reply, outcome) table is derived from the rows and printed.
fn check_file_census(f: &Value) {
    assert_eq!(f["mismatches"], json!([]), "the driver's own mismatches");
    let census = &f["census"];
    let parsed = census["parsed"].as_u64().expect("census.parsed");
    assert_eq!(
        census["scored"].as_u64(),
        Some(parsed),
        "census scored against parsed"
    );
    let classes = census["by_class"].as_object().expect("census.by_class");
    let by_class: u64 = classes.values().filter_map(Value::as_u64).sum();
    assert_eq!(by_class, parsed, "census per-class counts against parsed");
    assert_eq!(results().len() as u64, parsed, "rows against census.parsed");
    let mut sides: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for row in results() {
        let outcome = field(&row["outcome"], "kind");
        let cat = category(row);
        assert!(
            outcome_agrees(cat, outcome),
            "{}: {cat:?} recorded {outcome}",
            name(row)
        );
        let side = if cat == Category::OwedReply {
            "reply"
        } else {
            "encode"
        };
        *sides.entry((side, outcome)).or_default() += 1;
    }
    eprintln!("D3b (side, outcome) counts from the rows: {sides:?}");
}

/// Every row lands in exactly one category, the file's own census holds
/// ([`check_file_census`]), every scored category is non-empty, and the owed rows are exactly
/// [`OWED_REPLY`].
#[test]
fn the_census_partitions_every_case_and_names_the_owed_ones() {
    let f = file();
    let mut per: BTreeMap<Category, Vec<&str>> = BTreeMap::new();
    for row in results() {
        per.entry(category(row)).or_default().push(name(row));
    }
    let counts: Vec<(Category, usize)> = per.iter().map(|(c, v)| (*c, v.len())).collect();
    let owed = per.get(&Category::OwedReply).cloned().unwrap_or_default();
    eprintln!("D3b census {counts:?}; owed to the reply parser: {owed:?}");
    let total: usize = per.values().map(Vec::len).sum();
    assert_eq!(total, results().len(), "every row in exactly one category");
    check_file_census(f);
    for scored in [
        Category::Ids,
        Category::Refusal,
        Category::MediaRefusedByName,
        Category::DeliberateRefusal,
    ] {
        assert!(
            per.get(&scored).is_some_and(|v| !v.is_empty()),
            "{scored:?}: zero cases"
        );
    }
    assert_eq!(owed, OWED_REPLY, "the reply cases owed to the reply parser");
    let stamp = &f["inputs"]["encoder"];
    assert_eq!(
        stamp["sha256"], f["pinned"]["encoder_sha256"],
        "encoder stamp against pin"
    );
    let on_disk = std::fs::metadata(format!("{REFERENCE_DIR}/{ENCODER}"))
        .expect("the vendored encoder")
        .len();
    assert_eq!(
        stamp["bytes"].as_u64(),
        Some(on_disk),
        "encoder stamp against the file"
    );
}

/// The cases a flat encode (the joined text, specials allowed) gets wrong: without at least one,
/// a string-then-tokenize encoder would pass every ids case.
#[test]
fn segment_wise_encoding_separates_from_a_flat_encode() {
    let tok = reference_tokenizer();
    let separating: Vec<&str> = rows(Category::Ids)
        .into_iter()
        .filter(|row| {
            let joined: String = reference_segments(row).iter().map(|s| s.0).collect();
            tok.encode(&joined).unwrap() != reference_ids(row)
        })
        .map(name)
        .collect();
    eprintln!(
        "flat encode differs on {}: {separating:?}",
        separating.len()
    );
    assert!(
        !separating.is_empty(),
        "no case separates segment-wise from flat encoding"
    );
}

/// Whether `text` holds a special spelling: its specials-on and specials-off ids differ.
fn holds_control_spelling(tok: &Tokenizer, text: &str) -> bool {
    let ids = |specials: SpecialMode| tok.encode_segments(&[Segment { text, specials }]).unwrap();
    ids(SpecialMode::Allowed) != ids(SpecialMode::Ordinary)
}

/// Per data kind, the cases whose data segment of that kind holds a control spelling: there,
/// tagging the kind as scaffolding would change the ids. Every data tag in the file is
/// classified, so a new kind cannot arrive unpinned and unnoticed.
#[test]
fn every_data_kind_is_pinned_by_a_control_spelling() {
    let tok = reference_tokenizer();
    let mut seen = BTreeSet::new();
    let mut pinned: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for row in rows(Category::Ids) {
        let data = reference_segments(row).into_iter().filter(|s| !s.1);
        for (text, _, tag) in data {
            seen.insert(tag);
            if holds_control_spelling(&tok, text) {
                pinned.entry(tag).or_default().push(name(row));
            }
        }
    }
    eprintln!("data kinds pinned by a control spelling: {pinned:?}");
    let classified: BTreeSet<&str> = PINNED_DATA_KINDS
        .into_iter()
        .chain(UNPINNED_DATA_KINDS)
        .collect();
    assert_eq!(
        seen, classified,
        "data tags in the file against the classified kinds"
    );
    let unpinned: Vec<&&str> = PINNED_DATA_KINDS
        .iter()
        .filter(|k| !pinned.contains_key(**k))
        .collect();
    assert!(unpinned.is_empty(), "data kinds no case pins: {unpinned:?}");
}

/// The mapping case's key, `(enable_thinking, reasoning_effort)` with null as `None`.
fn mapping_key(row: &Value) -> (Option<bool>, Option<Effort>) {
    let options = &row["request"]["options"];
    let effort = options["reasoning_effort"].as_str();
    let effort = effort.map(|e| Effort::from_name(e).expect("a supported effort"));
    (options["enable_thinking"].as_bool(), effort)
}

/// `THINKING_MAPPING` row by row: one mapping case per row, refusing exactly where the row is a
/// conflict, and the table's conflict count equals the file's refusing mapping cases.
#[test]
fn the_thinking_table_has_one_case_per_row() {
    let cases: Vec<&Value> = results()
        .iter()
        .filter(|r| field(r, "class") == "mapping")
        .collect();
    assert_eq!(
        cases.len(),
        THINKING_MAPPING.len(),
        "mapping cases against table rows"
    );
    for (enable, effort, effective) in THINKING_MAPPING {
        let hits: Vec<&&Value> = cases
            .iter()
            .filter(|r| mapping_key(r) == (enable, effort))
            .collect();
        assert_eq!(hits.len(), 1, "cases for row {:?}", (enable, effort));
        let refuses = category(hits[0]) == Category::Refusal;
        assert_eq!(refuses, effective.is_none(), "row {:?}", (enable, effort));
    }
    let conflicts = THINKING_MAPPING.iter().filter(|r| r.2.is_none()).count();
    let refusing = cases
        .iter()
        .filter(|r| category(r) == Category::Refusal)
        .count();
    assert_eq!(
        conflicts, refusing,
        "conflict rows against refusing mapping cases"
    );
}

/// No default for `add_generation_prompt`: unstated, null or non-bool is refused, and an
/// unknown option key is refused rather than ignored. The departures the D3b cases cannot ask
/// about, since every case states the flag.
#[test]
fn add_generation_prompt_must_be_stated_and_unknown_options_refuse() {
    for options in [
        json!({}),
        json!({"add_generation_prompt": null}),
        json!({"add_generation_prompt": 1}),
    ] {
        let err = ChatArgs::from_options(&options).expect_err("unstated flag must refuse");
        let message = format!("{err:#}");
        assert!(
            message.contains("add_generation_prompt must be stated"),
            "{message}"
        );
    }
    let unknown = json!({"add_generation_prompt": true, "tokenize": false});
    let err = ChatArgs::from_options(&unknown).expect_err("unknown key must refuse");
    assert!(
        format!("{err:#}").contains("unknown chat option"),
        "{err:#}"
    );
    assert!(ChatArgs::from_options(&json!({"add_generation_prompt": false})).is_ok());
}

/// One user turn, one assistant turn carrying `calls`, then `results`, with `tools`, at
/// defaults and a generation prompt.
fn tool_round(calls: Value, results: Value, tools: Value) -> anyhow::Result<Vec<ChatSegment>> {
    let mut messages = vec![
        json!({"role": "user", "content": "Go."}),
        json!({"role": "assistant", "content": "", "tool_calls": calls}),
    ];
    messages.extend(results.as_array().cloned().unwrap_or_default());
    let args = ChatArgs::from_options(&json!({"add_generation_prompt": true}))?;
    let request = ChatRequest {
        messages: &messages,
        tools: Some(&tools),
        args,
    };
    chatml_segments::encode(&request)
}

/// One `tool_round` input: calls, the messages after them, tools.
type Round = (Value, Value, Value);

/// A round whose only call is `f` with `arguments`, as an object or as the JSON string a
/// client sends.
fn argument_round(arguments: Value) -> Round {
    (
        json!([{"name": "f", "arguments": arguments}]),
        json!([]),
        json!(null),
    )
}

/// A round with no calls whose one tool schema has this `minimum`.
fn schema_round(minimum: Value) -> Round {
    (
        json!([]),
        json!([]),
        json!([{"name": "f", "parameters": {"minimum": minimum}}]),
    )
}

/// Every row refuses with its fragment.
fn assert_refused(rows: Vec<(Round, &str)>) {
    for ((calls, results, tools), fragment) in rows {
        let err = tool_round(calls, results, tools).expect_err(fragment);
        assert!(format!("{err:#}").contains(fragment), "{fragment}: {err:#}");
    }
}

/// The concatenated text of an accepted round.
fn accepted_text((calls, results, tools): Round) -> String {
    let segments = tool_round(calls, results, tools).expect("the round is accepted");
    segments.iter().map(|s| s.text.as_str()).collect()
}

/// The two departures no first-party case can score, because upstream accepts these inputs:
/// a call id that is neither a string nor an integer (upstream keys it by `str()`), and a
/// number whose `json.dumps` rendering this crate does not reproduce (a float below `1e-4`, an
/// integer literal past `u64`). Each refuses by name; integer ids and in-range floats pass, and
/// an integer id still reorders its result.
#[test]
fn ids_and_numbers_outside_the_reproduced_renderings_refuse() {
    let call = |id: Value| json!({"id": id, "name": "f", "arguments": {}});
    let result =
        |id: Value, content: &str| json!({"role": "tool", "tool_call_id": id, "content": content});
    assert_refused(vec![
        (
            (json!([call(json!(true))]), json!([]), json!(null)),
            "tool call id true is neither",
        ),
        (
            (
                json!([call(json!("a"))]),
                json!([result(json!(1.0), "x")]),
                json!(null),
            ),
            "tool call id 1.0",
        ),
        (argument_round(json!({"x": 0.00001})), "refused number"),
        (
            argument_round(json!("{\"x\": 123456789012345678901234567890}")),
            "refused number",
        ),
        (schema_round(json!(1e-7)), "refused number"),
        (argument_round(json!("5.5")), "<class 'float'>"),
        (argument_round(json!("1e5")), "<class 'float'>"),
    ]);
    let calls = json!([call(json!(7)), call(json!("b"))]);
    let results = json!([
        result(json!("b"), "result-bee"),
        result(json!(7), "result-seven")
    ]);
    let (_, _, tools) = schema_round(json!(0.0001));
    let text = accepted_text((calls, results, tools));
    let at = |needle: &str| text.find(needle).expect(needle);
    assert!(
        at("result-seven") < at("result-bee"),
        "the integer id did not reorder: {text}"
    );
}

/// The number rule on each of its bounds, one row per side: 2^53 and `1e16` refuse while the
/// largest `f64` below 2^53 renders; `9e-5` refuses while `1e-4` renders; the integer literal
/// `-0` (parsed as `-0.0`, where Python keeps the int `0`) refuses; a non-string content value
/// goes through the same walk; and a long literal in a JSON-string argument renders with every
/// digit it was sent with, which holds only under `serde_json`'s `float_roundtrip`.
#[test]
fn the_number_rule_holds_on_each_bound() {
    // A user turn after the call round whose content is a bare number.
    let content_round = |content: Value| {
        let (calls, _, tools) = argument_round(json!({}));
        (calls, json!([{"role": "user", "content": content}]), tools)
    };
    assert_refused(vec![
        (
            schema_round(json!(9_007_199_254_740_992.0)),
            "refused number",
        ),
        (schema_round(json!(1e16)), "refused number"),
        (schema_round(json!(9e-5)), "refused number"),
        (argument_round(json!("{\"x\": -0}")), "refused number"),
        (content_round(json!(0.00001)), "refused number"),
    ]);
    for (round, written) in [
        (
            schema_round(json!(9_007_199_254_740_991.0)),
            "9007199254740991.0",
        ),
        (schema_round(json!(1e-4)), "0.0001"),
        (
            argument_round(json!("{\"x\": 0.15838287025480557}")),
            "\n0.15838287025480557\n",
        ),
    ] {
        let text = accepted_text(round);
        assert!(text.contains(written), "{written} not written: {text}");
    }
}
