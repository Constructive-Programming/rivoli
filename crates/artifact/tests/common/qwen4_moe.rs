//! Qwen4-35B-A3B's vendored reference directory and D3b goldens, shared by its tokenizer, chat
//! and reply gates.

use rivoli_artifact::tiktoken::Vocab;
use rivoli_artifact::tokenizer::Tokenizer;
use serde_json::Value;
use std::sync::OnceLock;

/// The vendored reference directory, which holds `tiktoken.model` and its config and no
/// `tokenizer.json`, so `Tokenizer::load` opens it on the tiktoken arm as it would an artifact.
pub const REFERENCE_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/measurement/qwen4-35b-a3b-reference"
);

/// The vendored tokenizer, through the public door.
pub fn reference_tokenizer() -> Tokenizer {
    Tokenizer::load(REFERENCE_DIR).expect("the vendored reference loads on the tiktoken arm")
}

/// The vendored vocabulary itself, for the strict decode a finished reply is read back with.
pub fn reference_vocab() -> Vocab {
    Vocab::load(REFERENCE_DIR).expect("the vendored tiktoken vocabulary loads")
}

/// The D3b driver's output, vendored byte-for-byte.
const D3B_CASES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/qwen4-moe-d3b-cases.json"
);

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
