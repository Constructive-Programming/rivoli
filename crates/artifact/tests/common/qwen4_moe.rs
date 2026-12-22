//! Qwen4-35B-A3B's vendored reference directory and D3b goldens, shared by its tokenizer, chat
//! and reply gates, and by the server's read-back gate (`crates/cli/src/serve/chatml/tests.rs`),
//! which compiles this file in by `#[path]`: one reader of the record for the parser and for the
//! server that answers with it.

use rivoli_artifact::tiktoken::Vocab;
use rivoli_artifact::tokenizer::Tokenizer;
use serde_json::Value;
use std::sync::OnceLock;

/// A path under the workspace root, from either includer: the artifact and cli manifests both
/// sit two levels below the root, so `CARGO_MANIFEST_DIR/../..` is the root for each.
macro_rules! in_workspace {
    ($path:literal) => {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../", $path)
    };
}

/// The vendored reference directory, which holds `tiktoken.model` and its config and no
/// `tokenizer.json`, so `Tokenizer::load` opens it on the tiktoken arm as it would an artifact.
pub const REFERENCE_DIR: &str = in_workspace!("docs/measurement/qwen4-35b-a3b-reference");

/// The vendored tokenizer, through the public door.
pub fn reference_tokenizer() -> Tokenizer {
    Tokenizer::load(REFERENCE_DIR).expect("the vendored reference loads on the tiktoken arm")
}

/// The vendored vocabulary itself, for the strict decode a finished reply is read back with.
pub fn reference_vocab() -> Vocab {
    Vocab::load(REFERENCE_DIR).expect("the vendored tiktoken vocabulary loads")
}

/// The D3b driver's output, vendored byte-for-byte.
const D3B_CASES: &str = in_workspace!("crates/artifact/tests/data/qwen4-moe-d3b-cases.json");

/// The D3b reply cases, in file order: `parse_assistant_response_ids`'s outcomes. The chat gate
/// holds its reply rows to this list and the reply gate scores exactly these, so a reply row
/// added to the file reddens both until it is named here.
pub const REPLY_CASES: [&str; 37] = [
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
    "r4_reply_crlf_framing",
    "r4_reply_text_between_and_after_calls",
    "r4_reply_open_inside_block",
    "r4_reply_tool_call_inside_think",
    "r4_reply_im_end_inside_think",
    "r4_reply_think_not_first",
    "r4_reply_param_value_holds_close_tag",
    "r4_reply_junk_before_parameter",
    "r4_reply_function_close_twice",
    "r4_reply_missing_newline_after_open",
    "r4_reply_json_values",
    "r4_reply_duplicate_parameter",
    "r4_reply_empty",
    "r4_reply_empty_think_only",
    "r4_reply_unclosed_second_call",
    "r4_reply_invalid_second_block",
    "r4_reply_name_padded",
    "r4_reply_name_empty",
    "r4_reply_crlf_inside_value",
    "r5_reply_junk_before_tool_close",
    "r5_reply_literal_tool_close_in_value",
    "r5_reply_literal_think_close_in_content",
    "r5_reply_literal_think_close_in_reasoning",
    "r5_reply_literal_im_end_in_content",
    "r5_reply_literal_think_open_first",
    "r5_reply_malformed_block_then_call",
    "r5_reply_utf8_split_across_tokens",
];

/// The parsed D3b file, read at RUN time: a missing file is a failure, not a skip.
pub fn d3b_file() -> &'static Value {
    static FILE: OnceLock<Value> = OnceLock::new();
    FILE.get_or_init(|| {
        let raw = std::fs::read_to_string(D3B_CASES).unwrap_or_else(|e| {
            panic!("{D3B_CASES}: {e} — the D3b goldens are required; absence is a failure")
        });
        serde_json::from_str(&raw).expect("the D3b cases file parses")
    })
}

/// The file's executed rows.
pub fn d3b_results() -> &'static [Value] {
    d3b_file()["results"].as_array().expect("a results array")
}

/// The file's data-only entries: cases read as data, with no executed outcome.
pub fn data_only() -> &'static [Value] {
    d3b_file()["data_only"]
        .as_array()
        .expect("a data_only array")
}

/// The file's reply rows, in file order.
pub fn reply_rows() -> Vec<&'static Value> {
    d3b_results()
        .iter()
        .filter(|r| field(r, "kind") == "reply")
        .collect()
}

/// A reply row's recorded body ids, think prefill included.
pub fn recorded_ids(row: &Value) -> Vec<u32> {
    serde_json::from_value(row["outcome"]["input_ids"].clone()).expect("outcome.input_ids")
}

/// The reply cases the text-level reader departs from on purpose, in file order: `(case,
/// reason, our result)`. The parser's gate holds each to its listed result; the server's gate
/// holds each to disagreeing with its record.
pub static DEPARTURES: [(&str, &str, &str); 7] = [
    (
        "reply_d8_literal_tool_call_as_text",
        "KNOWN DEVIATION (D8, ruled text-level 2026-12-14): a <tool_call> spelled as plain \
         tokens decodes to the control's text, so it parses as a call",
        r#"{"reasoning_content": "", "content": "Use ",
            "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]}"#,
    ),
    (
        "r4_reply_name_padded",
        "qwen4_detector.py:107 strips the name; the id-level reader keeps it",
        r#"{"reasoning_content": null, "content": null,
            "tool_calls": [{"name": "f", "arguments": {}}]}"#,
    ),
    (
        "r4_reply_name_empty",
        "qwen4_detector.py:108-109 drops a call whose name strips empty; the id-level reader \
         keeps it",
        r#"{"reasoning_content": null, "content": null, "tool_calls": []}"#,
    ),
    (
        "r4_reply_crlf_inside_value",
        "qwen4_detector.py:105 normalises \\r\\n in the body; the id-level reader keeps it",
        r#"{"reasoning_content": null, "content": null,
            "tool_calls": [{"name": "f", "arguments": {"k": "a\nb"}}]}"#,
    ),
    (
        "r5_reply_literal_think_close_in_reasoning",
        "KNOWN DEVIATION (D8): a </think> spelled as plain tokens inside the reasoning ends it",
        r#"{"reasoning_content": "a", "content": "b</think>c", "tool_calls": []}"#,
    ),
    (
        "r5_reply_literal_im_end_in_content",
        "KNOWN DEVIATION (D8): an <|im_end|> spelled as plain tokens cuts the reply",
        r#"{"reasoning_content": null, "content": "ok ", "tool_calls": []}"#,
    ),
    (
        "r5_reply_literal_think_open_first",
        "KNOWN DEVIATION (D8): a <think> spelled as plain tokens at position 0 opens reasoning",
        r#"{"reasoning_content": "a", "content": "b", "tool_calls": []}"#,
    ),
];

/// The listed departure for `case`, if it is one.
pub fn departure(case: &str) -> Option<&'static (&'static str, &'static str, &'static str)> {
    DEPARTURES.iter().find(|(c, _, _)| *c == case)
}

/// Whether `got` is the row's recorded outcome: `Ok(result)` that `same` holds equal to the
/// recorded result, or `Err(message)` carrying the row's `refusal_match`. Each reader compares
/// results in its own shape through `same`; an outcome kind neither knows panics.
pub fn agrees(
    row: &Value,
    got: Result<&Value, &str>,
    same: impl Fn(&Value, &Value) -> bool,
) -> bool {
    let outcome = &row["outcome"];
    match field(outcome, "kind") {
        "parsed" => got.is_ok_and(|result| same(result, &outcome["result"])),
        "refusal" => {
            let fragment = field(row, "refusal_match");
            assert!(
                field(outcome, "message").contains(fragment),
                "{}: the row's own outcome lacks its fragment",
                case_name(row)
            );
            got.is_err_and(|message| message.contains(fragment))
        }
        other => panic!("{}: unknown reply outcome {other}", case_name(row)),
    }
}

/// A string field; its absence is a change in the file this reader must see.
pub fn field<'v>(v: &'v Value, key: &str) -> &'v str {
    v[key]
        .as_str()
        .unwrap_or_else(|| panic!("field {key} is not a string"))
}

/// A row's `name`.
pub fn case_name(row: &Value) -> &str {
    field(row, "name")
}

/// Score every row under `label`; zero rows and any wrong row both fail, the wrong ones listed.
pub fn score_rows(label: &str, cases: &[&Value], score: impl Fn(&Value) -> Result<(), String>) {
    let wrong: Vec<String> = cases
        .iter()
        .copied()
        .filter_map(|row| score(row).err())
        .collect();
    eprintln!(
        "{label}: {} of {} scored green",
        cases.len() - wrong.len(),
        cases.len()
    );
    assert!(!cases.is_empty(), "{label}: zero cases parsed");
    assert_eq!(wrong, Vec::<String>::new(), "{label} cases that differ");
}

/// A `content` of the form `{"gen": {prefix, repeat, count, suffix}, "expect_len": n}` is
/// D3a's generator (`d3a_ids.py` `expand`), its expansion held to `expect_len` code points.
pub fn expanded(case: &str, message: &Value) -> Value {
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
    let count = usize::try_from(generator["count"].as_u64().expect("gen.count"))
        .expect("gen.count fits usize");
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
