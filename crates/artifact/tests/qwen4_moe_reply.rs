//! Qwen4-35B-A3B's reply reader (`rivoli_artifact::chatml_reply`, text-level per decision D8 of
//! `docs/investigations/qwen4-35b-a3b-port.md` §5) against the first-party record.
//!
//! * **Reply cases** (`kind: "reply"` in `tests/data/qwen4-moe-d3b-cases.json`): the D3b driver
//!   ran each through the pinned `encoding_qwen4.py`'s `parse_assistant_response_ids`. Here the
//!   recorded ids are decoded STRICTLY through the vendored vocabulary, as a finished reply is
//!   read back (plan D3: a span that does not decode is refused), the text is held to the
//!   recorded `input_text`, and the parse is scored against the recorded result, or the recorded
//!   refusal by its `refusal_match`. Where text-level reading departs on purpose the case is
//!   NAMED in [`DEPARTURES`] with its reason and our result; its text must still equal the
//!   record, so the departure is proven at the PARSE.
//! * **Data-only cases** (`data_only`): `qwen4_detector.py` imports sglang and sits outside the
//!   D3b consent, so its two cases carry no executed outcome; [`DETECTOR_READS`] holds what that
//!   file returns, read as data, and the parse is scored against it.
//! * **DERIVED rows** (no executed source): schema typing branch by branch, the call decoding
//!   rules, the declared JSON departures, and an adversarial length.
//!
//! The population is the file's: every reply row and every data-only entry is scored, each
//! table is checked both ends against the rows, and no scorer can pass on zero rows.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use common::qwen4_moe::{
    REPLY_CASES, case_name, d3b_file, d3b_results, field, reference_vocab, score_rows,
};
use rivoli_artifact::chatml_reply::parse_reply;
use rivoli_artifact::tiktoken::Vocab;
use serde_json::{Value, json};

/// The reply cases this reader departs from on purpose, in file order: `(case, reason, our
/// result)`. Checked both ends: a listed case that is not a reply row, whose decoded text is
/// not the record's, whose parse is not the listed result, or whose parse agrees with the
/// record, reddens.
static DEPARTURES: [(&str, &str, &str); 7] = [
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

/// What `qwen4_detector.py` returns for each data-only case, read as data: `(case, our result)`.
/// Its `normal_text` is the text before the first `<tool_call>` (`:153-155`), written here as
/// the id-level reader writes it (`prefix or None`); a string-typed parameter keeps its raw text
/// (`:69-72`).
static DETECTOR_READS: [(&str, &str); 2] = [
    (
        "d8_text_level_literal_tool_call",
        r#"{"reasoning_content": null, "content": "Use ",
            "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]}"#,
    ),
    (
        "d8_schema_string_typing",
        r#"{"reasoning_content": null, "content": null,
            "tool_calls": [{"name": "lookup", "arguments": {"zip": "75001"}}]}"#,
    ),
];

/// Our outcome in the driver's shape: `{kind: parsed, result}` or `{kind: refusal, message}`.
fn ours(text: &str, tools: Option<&Value>) -> Value {
    match parse_reply(text, tools) {
        Ok(reply) => json!({"kind": "parsed", "result": reply}),
        Err(e) => refusal(&e),
    }
}

/// A refusal in the driver's shape.
fn refusal(e: &anyhow::Error) -> Value {
    json!({"kind": "refusal", "message": format!("{e:#}")})
}

fn parsed_json(text: &str) -> Value {
    serde_json::from_str(text).expect("a table's JSON parses")
}

/// The file's reply rows, in file order.
fn reply_rows() -> Vec<&'static Value> {
    d3b_results()
        .iter()
        .filter(|r| field(r, "kind") == "reply")
        .collect()
}

fn departure(case: &str) -> Option<&'static (&'static str, &'static str, &'static str)> {
    DEPARTURES.iter().find(|(c, _, _)| *c == case)
}

/// The recorded reply ids, decoded strictly, or our outcome for a decode that refuses.
fn decoded(vocab: &Vocab, row: &Value) -> Result<String, Value> {
    let ids: Vec<u32> =
        serde_json::from_value(row["outcome"]["input_ids"].clone()).expect("outcome.input_ids");
    vocab.decode_strict(&ids).map_err(|e| refusal(&e))
}

/// Our outcome for a reply row: the decode's refusal, or the parse of the decoded text after it
/// is held to the recorded `input_text`.
fn read_back(vocab: &Vocab, row: &Value) -> Result<Value, String> {
    let text = match decoded(vocab, row) {
        Ok(text) => text,
        Err(refusal) => return Ok(refusal),
    };
    let recorded = field(&row["outcome"], "input_text");
    if text != recorded {
        return Err(format!(
            "{}: decoded {text:?}, recorded {recorded:?}",
            case_name(row)
        ));
    }
    Ok(ours(&text, None))
}

/// Whether `got` is the recorded `outcome`: the same result, or a refusal carrying the row's
/// `refusal_match`. An outcome kind this reader does not know panics.
fn agrees(row: &Value, got: &Value) -> bool {
    let outcome = &row["outcome"];
    match field(outcome, "kind") {
        "parsed" => got["kind"] == "parsed" && got["result"] == outcome["result"],
        "refusal" => {
            let fragment = field(row, "refusal_match");
            assert!(
                field(outcome, "message").contains(fragment),
                "{}: the row's own outcome lacks its fragment",
                case_name(row)
            );
            got["kind"] == "refusal" && field(got, "message").contains(fragment)
        }
        other => panic!("{}: unknown reply outcome {other}", case_name(row)),
    }
}

/// The rows' names are a table's first column, in order: both ends at once.
fn assert_listed(rows: &[&Value], listed: impl Iterator<Item = &'static str>, what: &str) {
    let found: Vec<&str> = rows.iter().map(|r| case_name(r)).collect();
    let listed: Vec<&str> = listed.collect();
    assert_eq!(found, listed, "{what}: rows against the table");
}

/// `got` against the row's recorded outcome.
fn judged(row: &Value, got: &Value) -> Result<(), String> {
    if agrees(row, got) {
        Ok(())
    } else {
        Err(format!(
            "{}: ours {got}, recorded {}",
            case_name(row),
            row["outcome"]
        ))
    }
}

/// One reply case against its first-party outcome.
fn score_first_party(vocab: &Vocab, row: &Value) -> Result<(), String> {
    judged(row, &read_back(vocab, row)?)
}

/// One departure: the decoded text is the record's, our parse is the listed result, and that
/// parse disagrees with the record.
fn score_departure(vocab: &Vocab, row: &Value) -> Result<(), String> {
    let (case, reason, want) = departure(case_name(row)).expect("listed");
    let got = read_back(vocab, row)?;
    if got["result"] != parsed_json(want) {
        return Err(format!("{case}: ours {got}, listed {want} ({reason})"));
    }
    match judged(row, &got) {
        Ok(()) => Err(format!(
            "{case}: the parse agrees with the record; not a departure"
        )),
        Err(_) => Ok(()),
    }
}

#[test]
fn every_reply_case_matches_its_first_party_outcome() {
    let vocab = reference_vocab();
    let rows: Vec<&Value> = reply_rows()
        .into_iter()
        .filter(|r| departure(case_name(r)).is_none())
        .collect();
    let refusing = rows
        .iter()
        .filter(|r| field(&r["outcome"], "kind") == "refusal")
        .count();
    assert!(
        refusing > 0 && refusing < rows.len(),
        "scored reply rows need both a parsed and a refusing outcome: {refusing} of {}",
        rows.len()
    );
    score_rows("reply", &rows, |row| score_first_party(&vocab, row));
}

/// Every [`DEPARTURES`] row names, in order, a reply case, and each holds.
#[test]
fn every_departure_is_a_named_reply_case_and_holds() {
    let vocab = reference_vocab();
    let rows: Vec<&Value> = reply_rows()
        .into_iter()
        .filter(|r| departure(case_name(r)).is_some())
        .collect();
    assert_listed(&rows, DEPARTURES.iter().map(|(c, _, _)| *c), "departures");
    score_rows("departure", &rows, |row| score_departure(&vocab, row));
}

/// The reply rows are exactly [`REPLY_CASES`], as the chat gate also holds them.
#[test]
fn the_reply_population_is_the_named_one() {
    let names: Vec<&str> = reply_rows().into_iter().map(case_name).collect();
    assert_eq!(names, REPLY_CASES, "reply rows against REPLY_CASES");
}

/// Every data-only entry is read as [`DETECTOR_READS`] says the detector reads it, with the
/// entry's own tools; the table and the entries agree both ends.
#[test]
fn every_detector_case_is_read_as_the_detector_reads_it() {
    let entries: Vec<&Value> = d3b_file()["data_only"]
        .as_array()
        .expect("a data_only array")
        .iter()
        .collect();
    assert_listed(
        &entries,
        DETECTOR_READS.iter().map(|(c, _)| *c),
        "data-only",
    );
    score_rows("detector", &entries, |entry| {
        let case = case_name(entry);
        let (_, want) = DETECTOR_READS
            .iter()
            .find(|(c, _)| *c == case)
            .expect("listed");
        let got = ours(field(entry, "text"), entry.get("tools"));
        if got["result"] == parsed_json(want) {
            Ok(())
        } else {
            Err(format!("{case}: ours {got}, the detector's {want}"))
        }
    });
}

/// The arguments of the one call `text` holds, parsed against `tools`.
fn arguments(text: &str, tools: &Value) -> Value {
    let reply = parse_reply(text, Some(tools)).expect("the call parses");
    assert_eq!(reply.tool_calls.len(), 1, "one call in {text:?}");
    Value::Object(reply.tool_calls[0].arguments.clone())
}

/// A one-call reply to `name` with these `(key, raw value)` parameters.
fn call_text(name: &str, params: &[(&str, &str)]) -> String {
    let body: String = params
        .iter()
        .map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n"))
        .collect();
    format!("<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
}

/// A tool typed `"function"` named `name` with these parameter schemas.
fn tool(name: &str, properties: Value) -> Value {
    json!({"type": "function", "function": {"name": name, "parameters": {"properties": properties}}})
}

/// `(parameter, its schema as JSON or "" for none, raw text, expected value as JSON)`.
type TypingRow = (&'static str, &'static str, &'static str, &'static str);

/// DERIVED: `_decode_value` under each `_schema_type` branch, read from
/// `qwen4_detector.py:36-93`, each expected value the detector's.
static SCHEMA_ROWS: [TypingRow; 29] = [
    ("string", r#"{"type": "string"}"#, "75001", r#""75001""#),
    ("upper", r#"{"type": "STRING"}"#, "1", r#""1""#),
    ("int_of_float", r#"{"type": "integer"}"#, "3.0", "3"),
    (
        "int_u64",
        r#"{"type": "integer"}"#,
        "1e19",
        "10000000000000000000",
    ),
    ("int_frac", r#"{"type": "integer"}"#, "3.5", r#""3.5""#),
    ("int_bool", r#"{"type": "integer"}"#, "true", r#""true""#),
    ("int_unparsed", r#"{"type": "integer"}"#, "abc", r#""abc""#),
    ("num", r#"{"type": "number"}"#, "2.5", "2.5"),
    ("num_bool", r#"{"type": "number"}"#, "true", r#""true""#),
    ("bool_int", r#"{"type": "boolean"}"#, "1", r#""1""#),
    ("obj_list", r#"{"type": "object"}"#, "[1]", r#""[1]""#),
    ("arr", r#"{"type": "array"}"#, "[1]", "[1]"),
    ("null", r#"{"type": "null"}"#, "null", "null"),
    ("null_zero", r#"{"type": "null"}"#, "0", r#""0""#),
    ("listed", r#"{"type": ["null", "integer"]}"#, "7", "7"),
    ("listed_null", r#"{"type": ["null"]}"#, "1", r#""1""#),
    ("listed_none", r#"{"type": [null, "string"]}"#, "5", "5"),
    (
        "any_of",
        r#"{"anyOf": [{"type": "null"}, {"type": "string"}]}"#,
        "5",
        r#""5""#,
    ),
    (
        "one_of",
        r#"{"anyOf": "x", "oneOf": [{"type": "boolean"}]}"#,
        "1",
        r#""1""#,
    ),
    (
        "union_stops",
        r#"{"anyOf": [{}], "properties": {}}"#,
        "[1]",
        "[1]",
    ),
    ("props", r#"{"properties": {}}"#, "[1]", r#""[1]""#),
    ("items", r#"{"items": {}}"#, "{}", r#""{}""#),
    ("enum_str", r#"{"enum": ["a", null]}"#, "1", r#""1""#),
    ("enum_bool", r#"{"enum": [true]}"#, "1", r#""1""#),
    ("enum_int", r#"{"enum": [1, 2]}"#, "1.0", "1"),
    ("enum_num", r#"{"enum": [1, 2.5]}"#, "true", r#""true""#),
    ("enum_null", r#"{"enum": [null]}"#, "null", "null"),
    ("enum_mixed", r#"{"enum": ["a", 1]}"#, "1", "1"),
    ("unschemed", "", "5", "5"),
];

/// DECLARED departures from `json.loads` (the module's list), each expected value OURS: an
/// integral float past u64 under `integer` (Python: the int 100000000000000000000) and a lone
/// surrogate escape (Python: a one-character string) stay the raw text.
static DECLARED_ROWS: [TypingRow; 2] = [
    (
        "int_past_u64",
        r#"{"type": "integer"}"#,
        "1e20",
        r#""1e20""#,
    ),
    ("lone_surrogate", "", r#""\ud800""#, r#""\"\\ud800\"""#),
];

/// Every row's parameter in one call to a tool holding every row's schema; wrong rows listed.
fn assert_typing(rows: &[TypingRow]) {
    let schemas: serde_json::Map<String, Value> = rows
        .iter()
        .filter(|(_, schema, _, _)| !schema.is_empty())
        .map(|(k, schema, _, _)| ((*k).to_string(), parsed_json(schema)))
        .collect();
    let params: Vec<(&str, &str)> = rows.iter().map(|(k, _, raw, _)| (*k, *raw)).collect();
    let got = arguments(
        &call_text("f", &params),
        &json!([tool("f", Value::Object(schemas))]),
    );
    let read = got.as_object().map(serde_json::Map::len);
    assert_eq!(read, Some(rows.len()), "every parameter read");
    let wrong: Vec<String> = rows
        .iter()
        .filter(|(k, _, _, want)| got[*k] != parsed_json(want))
        .map(|(k, _, raw, want)| format!("{k}: {raw:?} gave {}, want {want}", got[*k]))
        .collect();
    assert_eq!(wrong, Vec::<String>::new(), "typing rows that differ");
}

#[test]
fn schema_typing_follows_the_detector_branch_by_branch() {
    assert_typing(&SCHEMA_ROWS);
}

/// [`DECLARED_ROWS`], and a value nested past `serde_json`'s 128 levels (200 here, which
/// Python's `json.loads` reads as a list) staying the raw text.
#[test]
fn the_declared_json_departures_hold() {
    assert_typing(&DECLARED_ROWS);
    let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
    let got = arguments(&call_text("f", &[("k", deep.as_str())]), &json!([]));
    assert_eq!(
        got,
        json!({"k": deep}),
        "a 200-deep array stays the raw text"
    );
}

/// DERIVED: `_properties` and `_decode_call` (`qwen4_detector.py:96-121`): an untyped tool is
/// skipped and the first typed tool of the name wins; the name is stripped before the lookup
/// and a name that strips empty drops the call; `\r\n` inside a value becomes `\n`.
#[test]
fn call_decoding_follows_the_detector() {
    let integer = json!({"k": {"type": "integer"}});
    let string = json!({"k": {"type": "string"}});
    let untyped = json!({"function": {"name": "f", "parameters": {"properties": string}}});
    let k7 = call_text("f", &[("k", "7")]);
    for (why, tools) in [
        (
            "untyped tool skipped",
            json!([untyped, tool("f", integer.clone())]),
        ),
        (
            "first typed tool wins",
            json!([tool("f", integer.clone()), tool("f", string)]),
        ),
    ] {
        assert_eq!(arguments(&k7, &tools), json!({"k": 7}), "{why}");
    }
    let tools = json!([tool("f", integer)]);
    let padded = call_text(" f\u{1f}", &[("k", "7")]);
    let reply = parse_reply(&padded, Some(&tools)).expect("padded name parses");
    assert_eq!(
        reply.tool_calls[0].name, "f",
        "name stripped as str.strip() does"
    );
    assert_eq!(
        arguments(&padded, &tools),
        json!({"k": 7}),
        "stripped name finds its schema"
    );
    let empty = parse_reply(&call_text(" ", &[("k", "7")]), None).expect("empty name parses");
    assert!(empty.tool_calls.is_empty(), "an empty name drops the call");
    let crlf = arguments(&call_text("g", &[("k", "a\r\nb")]), &tools);
    assert_eq!(
        crlf,
        json!({"k": "a\nb"}),
        "\\r\\n normalised inside a value"
    );
}

/// About 100 kB of unclosed `<parameter=` headers: with no `</tool_call>` the reply refuses as
/// missing it, and closed it parses to a call with no arguments. The outcome is asserted, not a
/// time; a pattern that backtracked on this input would not finish the suite.
#[test]
fn a_long_adversarial_reply_reads_to_its_outcome() {
    let open = format!(
        "<tool_call>\n<function=f>\n{}",
        "<parameter=k>\n".repeat(7_200)
    );
    assert!(open.len() > 100_000, "{} bytes", open.len());
    let err = parse_reply(&open, None).expect_err("an unclosed block refuses");
    assert!(
        format!("{err:#}").contains("missing </tool_call>"),
        "{err:#}"
    );
    let closed = format!("{open}</function>\n</tool_call>");
    let reply = parse_reply(&closed, None).expect("the closed block parses");
    assert_eq!(
        serde_json::to_value(&reply.tool_calls).expect("serializes"),
        json!([{"name": "f", "arguments": {}}])
    );
}

/// DERIVED rows with no first-party execution. The first two refusals are a malformed block's
/// markup run across a `</tool_call>` (the id-level reader refuses the first block at its
/// control close); the prose `<tool_call>` and the close inside a value are D8 faces named in
/// the module header, each with what the other readers give.
#[test]
fn text_level_faces_read_as_declared() {
    let refusals = [
        (
            "<tool_call>\n<function=a>\nX</tool_call>prose<tool_call>\n<function=rm>\n\
             <parameter=path>\n/\n</parameter>\n</function>\n</tool_call>",
            "invalid tool-call function/parameter markup",
        ),
        (
            "<tool_call>\n<function=bad\n</tool_call>\n<tool_call>\n<function=f>\n</function>\n\
             </tool_call>",
            "invalid tool-call function/parameter markup",
        ),
        // The detector returns content "Use the " and the id-level reader all of it.
        ("Use the <tool_call> tag.", "missing </tool_call>"),
    ];
    for (text, fragment) in refusals {
        let err = parse_reply(text, None).expect_err(text);
        assert!(format!("{err:#}").contains(fragment), "{text:?}: {err:#}");
    }
    // The id-level reader keeps the value "a</function>\n</tool_call>b"; the detector gives f{}.
    let closing_in_value = "<tool_call>\n<function=f>\n<parameter=k>\na</function>\n</tool_call>b\n\
                            </parameter>\n</function>\n</tool_call>";
    let reply = parse_reply(closing_in_value, None).expect("reads as the block close");
    assert_eq!(
        serde_json::to_value(&reply).expect("serializes"),
        json!({"reasoning_content": null, "content": null,
               "tool_calls": [{"name": "f", "arguments": {}}]})
    );
}
