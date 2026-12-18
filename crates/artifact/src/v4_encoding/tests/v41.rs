//! The V4.1 DIALECT on the paths its five gold vectors miss — one test per numbered difference
//! in [`super::super::v41`]'s header, plus its refusals and the parser.
//!
//! Every expectation was produced by RUNNING the checkpoint's `encoding/encoding.py`
//! (2026-12-09), not by reading its README:
//!
//! ```text
//! cd /swarm/storage/ai/rivoli/deepseek-v4.1-flash-1017/encoding
//! python3 -c 'from encoding import encode_messages as e; print(repr(e([...], thinking_mode="chat")))'
//! ```

use super::*;

const EFFORT_75: &str = "Reasoning Effort: 75 (range 1-100, the higher the value, the more \
                         thorough the reasoning)\n\n";

/// `encode_messages(messages, thinking_mode=…, reasoning_effort=budget)` on V4.1.
fn prompt41(messages: &Value, thinking: ThinkingMode, budget: u8) -> Result<Prompt> {
    let opts = EncodeOpts {
        dialect: Dialect::V41(EffortBudget::new(budget).unwrap()),
        ..EncodeOpts::new(thinking)
    };
    encode_messages(
        messages_from_openai_v41(messages.as_array().unwrap().clone())?,
        &opts,
    )
}

fn enc41(messages: &Value, thinking: ThinkingMode, budget: u8) -> Result<String> {
    prompt41(messages, thinking, budget).map(Prompt::into_string)
}

fn chat41(messages: &Value) -> String {
    enc41(messages, ThinkingMode::Chat, 75).unwrap()
}

/// `user "go"` then an assistant turn calling `f` with `arguments` — the shape of every
/// arguments-rule row below.
fn call_with(arguments: Value) -> String {
    chat41(&json!([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "f", "arguments": arguments}}]},
    ]))
}

/// The DSML block `call_with` renders around `params` (already `\n`-joined).
fn v41_call(params: &str) -> String {
    format!(
        "<｜begin▁of▁sentence｜><｜User｜>go<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n\
         <｜DSML｜ invoke name=\"f\">\n{params}\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\
         <｜end▁of▁sentence｜>"
    )
}

/// Differences 2 and 3: the effort line is ALWAYS there in thinking mode and leads with
/// `<｜System｜>` even before a user turn; chat mode drops both, but a leading system message
/// still takes the token.
#[test]
fn effort_and_the_system_token() {
    let user = json!([{"role": "user", "content": "q"}]);
    assert_eq!(
        enc41(&user, ThinkingMode::Thinking, 75).unwrap(),
        format!("<｜begin▁of▁sentence｜><｜System｜>{EFFORT_75}<｜User｜>q<｜Assistant｜><think>")
    );
    assert!(
        enc41(&user, ThinkingMode::Thinking, 42)
            .unwrap()
            .contains("Reasoning Effort: 42 (range 1-100,")
    );
    assert_eq!(
        enc41(&user, ThinkingMode::Chat, 100).unwrap(),
        "<｜begin▁of▁sentence｜><｜User｜>q<｜Assistant｜></think>"
    );
    assert_eq!(
        chat41(&json!([{"role": "system", "content": "S"}, {"role": "user", "content": "q"}])),
        "<｜begin▁of▁sentence｜><｜System｜>S<｜User｜>q<｜Assistant｜></think>"
    );
    // The aliases are the reference's three, and nothing else.
    assert_eq!(EffortBudget::from_alias("low"), EffortBudget::new(50));
    assert_eq!(EffortBudget::from_alias("max"), EffortBudget::new(100));
    assert_eq!(EffortBudget::from_alias("medium"), None);
    assert_eq!((EffortBudget::new(0), EffortBudget::new(101)), (None, None));
}

/// Difference 3, mid-conversation: its own `<｜System｜>`, and it takes the generation prompt
/// like a user turn — `test_v41_mid_conversation_system_message`, budget 88.
#[test]
fn mid_conversation_system_prompts_a_reply() {
    let m = json!([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "system", "content": "mid sys"},
    ]);
    assert_eq!(
        enc41(&m, ThinkingMode::Thinking, 88).unwrap(),
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 88 (range 1-100, the higher the \
         value, the more thorough the reasoning)\n\nsys<｜User｜>q1<｜Assistant｜></think>a1\
         <｜end▁of▁sentence｜><｜System｜>mid sys<｜Assistant｜><think>"
    );
}

/// Difference 4: a user turn of tool results only does not move the last-user index, so `r2`
/// survives `drop_thinking` while the earlier `r1` does not — on V4 the tool-result turn WOULD
/// be the last user turn and `r2` would be dropped.
#[test]
fn tool_results_do_not_start_a_new_user_turn() {
    let m = json!([
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "reasoning_content": "r2", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "value"},
    ]);
    assert_eq!(
        enc41(&m, ThinkingMode::Thinking, 75).unwrap(),
        format!(
            "<｜begin▁of▁sentence｜><｜System｜>{EFFORT_75}<｜User｜>q1<｜Assistant｜></think>a1\
             <｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜><think>r2</think>\n\n<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"lookup\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\
             <｜end▁of▁sentence｜><｜User｜><tool_result>value</tool_result><｜Assistant｜><think>"
        )
    );
}

/// Difference 5, the whole `encode_arguments_to_dsml` table: an object per key, a
/// double-encoded string decoded twice, and every non-object end — a scalar decode, non-JSON,
/// a list — as ONE `arguments` parameter holding the original.
#[test]
fn the_arguments_rule() {
    let p = |k: &str, is_str: bool, v: &str| {
        format!("<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{v}</｜DSML｜ parameter>")
    };
    assert_eq!(
        call_with(json!({"a": 1, "b": "x"})),
        v41_call(&format!("{}\n{}", p("a", false, "1"), p("b", true, "x")))
    );
    assert_eq!(
        call_with(json!("\"{\\\"a\\\": 1}\"")),
        v41_call(&p("a", false, "1"))
    );
    for (args, is_str, rendered) in [
        (json!("5"), true, "5"),
        (json!("not json"), true, "not json"),
        (json!([1, 2]), false, "[1, 2]"),
    ] {
        assert_eq!(call_with(args), v41_call(&p("arguments", is_str, rendered)));
    }
}

/// Differences 6 and 8: images become the placeholder at any depth; a system turn's array keeps
/// only its text, where a tool result's names the unsupported block.
#[test]
fn images_and_array_content() {
    assert_eq!(
        chat41(&json!([
            {"role": "system", "content": [
                {"type": "text", "text": "A"}, {"type": "foo"},
                {"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "B"}]},
            {"role": "user", "content": "q"},
        ])),
        "<｜begin▁of▁sentence｜><｜System｜>A\n\n<｜deepseek_image｜>\n\nB<｜User｜>q<｜Assistant｜></think>"
    );
    assert_eq!(
        chat41(&json!([
            {"role": "user", "content": "go"},
            {"role": "tool", "tool_call_id": "c", "content": [
                {"type": "text", "text": "T"}, {"type": "image", "url": "u"}, {"type": "bar"}]},
        ])),
        "<｜begin▁of▁sentence｜><｜User｜>go\n\n<tool_result>T\n\n<｜deepseek_image｜>\n\n\
         [Unsupported bar]</tool_result><｜Assistant｜></think>"
    );
}

/// Every refusal the reference raises on these inputs (difference 7 and the image guards),
/// plus the one this port adds: a block `type` carrying the placeholder, which would render as
/// `[Unsupported …]` with a span the reference does not have (difference 9).
#[test]
fn refusals() {
    for (m, needle) in [
        (
            json!([{"role": "developer", "content": "d"}]),
            "unknown role: developer",
        ),
        (
            json!([{"role": "user", "content": "a<｜deepseek_image｜>"}]),
            "image token",
        ),
        (
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]),
            "no valid source",
        ),
        (
            json!([{"role": "user", "content": [{"type": "text", "text": "<｜deepseek_image｜>"}]}]),
            "image token",
        ),
        (
            json!([{"role": "user", "content": "go"}, {"role": "tool", "tool_call_id": "c",
                "content": [{"type": "x<｜deepseek_image｜>"}]}]),
            "`type` contains the image token",
        ),
        (
            json!([{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x",
                "content": "a<｜deepseek_image｜>b"}]}]),
            "tool_result block's content contains the image token",
        ),
    ] {
        // `{:#}`: the pre-pass refusals arrive under a `message {i}` context.
        let e = format!("{:#}", enc41(&m, ThinkingMode::Chat, 75).unwrap_err());
        assert!(e.contains(needle), "{m}: expected {needle:?} in {e:?}");
    }
}

/// Difference 9 without a checkpoint: which bytes are control tokens. Marker text in system,
/// user and tool content and in a tool-call name is text; the template's tokens, the DSML tags,
/// and a grounding marker in assistant content or an argument value are special, while the image
/// placeholder in an argument is text. The assistant content holds several markers, adjacent and
/// repeated, so `Prompt::marked`'s leftmost-match walk is exercised too. The expected list is the reference's own
/// `[str(p)[a:b] for a, b in p.special_spans]` for these messages (1214's `encode_messages`,
/// `thinking_mode="chat"`, run 2026-12-18); `v41_encoding_gold.rs` scores the same rule in ids
/// but skips where the checkpoint is absent, and this does not.
#[test]
fn control_token_spans() {
    let m = json!([
        {"role": "system", "content": "s <｜User｜> <｜box｜>"},
        {"role": "user", "content": "u <｜Assistant｜> <｜ref｜>"},
        {"role": "assistant", "content": "a <｜ref｜>x<｜/ref｜><｜box｜>1<｜/box｜> <｜box｜>", "tool_calls": [{"id": "c1",
            "type": "function", "function": {"name": "f<｜box｜>",
            "arguments": "{\"k\": \"<｜deepseek_image｜> <｜box｜>\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "t <｜box｜> </think>"},
    ]);
    let prompt = prompt41(&m, ThinkingMode::Chat, 75).unwrap();
    let special: Vec<&str> = prompt
        .segments()
        .filter_map(|s| match s {
            Segment::Special(t) => Some(t),
            Segment::Text(_) => None,
        })
        .collect();
    let dsml3 = [DSML; 3];
    let expected = [
        &[
            "<｜begin▁of▁sentence｜>",
            "<｜System｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "</think>",
        ][..],
        &[
            "<｜ref｜>",
            "<｜/ref｜>",
            "<｜box｜>",
            "<｜/box｜>",
            "<｜box｜>",
        ],
        &dsml3,
        &["<｜box｜>"],
        &dsml3,
        &[
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "</think>",
        ],
    ]
    .concat();
    assert_eq!(special, expected);
    assert!(
        prompt.as_str().ends_with(
            "<｜User｜><tool_result>t <｜box｜> </think></tool_result><｜Assistant｜></think>"
        ),
        "{}",
        prompt.as_str()
    );
}

/// Difference 1 on the way back: the reference's `V41_TOOL_CALL_OUTPUT` parses with the spaced
/// tags, and V4's unspaced spelling of the same completion is refused
/// (`test_v41_parse_rejects_unspaced_v4_dsml`).
#[test]
fn parser_reads_spaced_dsml_only() {
    let out = "  reason  </think>summary\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
               <｜DSML｜ parameter name=\"query\" string=\"true\">value</｜DSML｜ parameter>\n\
               <｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>\n\
               </｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
    let p = parse_v41_completion_text(out, ThinkingMode::Thinking).unwrap();
    assert_eq!(
        (p.reasoning_content.as_str(), p.content.as_str()),
        ("  reason  ", "summary")
    );
    assert_eq!(
        p.tool_calls,
        vec![ParsedToolCall {
            name: "lookup".into(),
            arguments: r#"{"query": "value", "limit": 2}"#.into(),
        }]
    );
    let v4 = out
        .replace("｜DSML｜ calls", "｜DSML｜tool_calls")
        .replace("｜DSML｜ invoke", "｜DSML｜invoke")
        .replace("｜DSML｜ parameter", "｜DSML｜parameter");
    assert!(parse_v41_completion_text(&v4, ThinkingMode::Thinking).is_err());
}
