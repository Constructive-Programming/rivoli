//! [`rivoli_artifact::glm53_reply`]: whole replies, streamed prefixes, and the round trip
//! through the encoder's own call markup.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::glm53_reply::{parse_reply, stream_channels};
use rivoli_artifact::tokenizer::tool_call_markup;
use serde_json::{Value, json};

fn tools() -> Value {
    let properties = json!({
        "city": {"type": "string"}, "days": {"type": "integer"}, "exact": {"type": "boolean"},
        "tags": {"type": "array"}, "when": {"anyOf": [{"type": "null"}, {"type": "string"}]},
    });
    json!([{"type": "function",
            "function": {"name": "wx", "parameters": {"properties": properties}}}])
}

/// The reply's JSON form.
fn read(text: &str) -> Value {
    serde_json::to_value(parse_reply(text, Some(&tools()))).unwrap()
}

fn said(reasoning: Value, content: Value, calls: Value) -> Value {
    json!({"reasoning_content": reasoning, "content": content, "tool_calls": calls})
}

fn wx(arguments: Value) -> Value {
    json!({"name": "wx", "arguments": arguments})
}

#[test]
fn channels_of_whole_replies() {
    let none = Value::Null;
    let rows: &[(&str, Value)] = &[
        (
            "why</think>Hello.",
            said(json!("why"), json!("Hello."), json!([])),
        ),
        (
            "<think>why</think>\n hi \n<|user|>junk",
            said(json!("why"), json!("hi"), json!([])),
        ),
        (
            "</think>hi<|endoftext|>",
            said(none.clone(), json!("hi"), json!([])),
        ),
        ("cut off", said(json!("cut off"), none.clone(), json!([]))),
        (
            "a</think>b</think>c",
            said(json!("a"), json!("b</think>c"), json!([])),
        ),
        // A call ends the reasoning with no `</think>`.
        (
            "plan<tool_call>wx</tool_call><|observation|>",
            said(json!("plan"), none.clone(), json!([wx(json!({}))])),
        ),
        // Text around the blocks is content; an unclosed block stays text.
        (
            "</think>a<tool_call>wx</tool_call>b<tool_call>wx<arg_key>city</arg_key>",
            said(
                none.clone(),
                json!("ab<tool_call>wx<arg_key>city</arg_key>"),
                json!([wx(json!({}))]),
            ),
        ),
        (
            "plan<tool_call>wx</tool_call>x</think>y",
            said(json!("plan"), json!("x</think>y"), json!([wx(json!({}))])),
        ),
        (
            "</think><tool_call> </tool_call>",
            said(none.clone(), none.clone(), json!([])),
        ),
    ];
    for (text, want) in rows {
        assert_eq!(&read(text), want, "{text:?}");
    }
}

#[test]
fn arguments_are_typed_by_the_schema() {
    let pairs = [
        ("city", "123"),
        ("days", "3"),
        ("exact", "false"),
        ("tags", "[1, \"é\"]"),
        ("when", "null"),
        ("unknown", "{\"a\": 1}"),
        ("free", "two\nlines"),
    ];
    let body: String = pairs
        .iter()
        .map(|(k, v)| format!("<arg_key>{k}</arg_key>\\n <arg_value>{v}</arg_value>"))
        .collect();
    let reply = read(&format!("</think><tool_call> wx \n{body}</tool_call>"));
    let want = json!({"city": "123", "days": 3, "exact": false, "tags": [1, "é"],
                      "when": "null", "unknown": {"a": 1}, "free": "two\nlines"});
    assert_eq!(reply["tool_calls"], json!([wx(want)]));
    // Not of the schema's kind: the text is kept.
    let reply =
        read("</think><tool_call>wx<arg_key>days</arg_key><arg_value>soon</arg_value></tool_call>");
    assert_eq!(reply["tool_calls"], json!([wx(json!({"days": "soon"}))]));
}

#[test]
fn what_the_encoder_writes_reads_back() {
    let arguments = json!({"city": "Paris", "days": 3, "exact": true, "tags": [{"k": "v"}]});
    let markup = tool_call_markup("wx", &arguments);
    let reply = read(&format!("</think>{markup}{markup}"));
    assert_eq!(
        reply["tool_calls"],
        json!([wx(arguments.clone()), wx(arguments)])
    );
}

/// Every prefix of each reply: the channels only grow, never carry part of a tag, and end at
/// what the whole reply reads as.
#[test]
fn streamed_prefixes_only_grow() {
    let replies = [
        "<think>a < b </t</think>\n x <y> \n<tool_call>wx</tool_call><|observation|>",
        "plan<tool_call>wx</tool_call>",
        "why ☃</think>日本 done.<|endoftext|>",
    ];
    let finals = [
        ("a < b </t", "x <y>"),
        ("plan", ""),
        ("why ☃", "日本 done."),
    ];
    for (text, want) in replies.iter().zip(finals) {
        let (mut reasoning, mut content) = (String::new(), String::new());
        let ends = text.char_indices().map(|(i, c)| i + c.len_utf8());
        for end in ends {
            let (r, c) = stream_channels(&text[..end]);
            assert!(r.starts_with(&reasoning), "{:?}: {r:?}", &text[..end]);
            assert!(c.starts_with(&content), "{:?}: {c:?}", &text[..end]);
            (reasoning, content) = (r.to_string(), c.to_string());
        }
        assert_eq!((reasoning.as_str(), content.as_str()), want, "{text:?}");
    }
}
