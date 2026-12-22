//! The PARSER: malformed output is REFUSED, not repaired — the reference's own note says it "is
//! designed to handle well-formatted model output only." Every input in
//! [`parse_refuses_malformed_output`] and [`parse_refuses_malformed_tool_calls`] RAISES in 1214's
//! `parse_message_from_completion_text` (run 2026-12-19; the reference's message is beside each
//! case); the one input it ACCEPTS, a truncated block, is [`a_truncated_block_yields_its_calls`].
//! See [`super`] for why this module lives in `src/`.

use super::*;

/// A V4.1 DSML tool-call block calling `f` with `params`, as the model emits it.
fn calls(params: Vec<String>) -> String {
    dsml_calls(&[("f", params)])
}

#[track_caller]
fn refused(text: &str, mode: ThinkingMode, needle: &str) {
    assert_refused(&parse_v41_completion_text(text, mode).unwrap_err(), needle);
}

#[test]
fn parse_refuses_malformed_output() {
    let think = ThinkingMode::Thinking;
    // "Invalid format: missing EOS token"
    refused("R</think>hello", think, "missing EOS");
    refused("", ThinkingMode::Chat, "missing EOS");
    // "Invalid thinking format: missing </think>" — and tool calls before `</think>` stop the
    // reasoning read on the block and report the missing close rather than being swallowed.
    refused(&format!("hello{EOS}"), think, "missing </think>");
    refused(
        &format!("{}{EOS}", calls(vec![])),
        think,
        "missing </think>",
    );
    // "Unexpected content at end"
    refused(
        &format!("R</think>a{EOS}b{EOS}"),
        think,
        "unexpected content at end",
    );
    // "Unexpected content after tool calls"
    refused(
        &format!("R</think>{}tail{EOS}", calls(vec![])),
        think,
        "after tool calls",
    );
    // "Duplicate parameter name: 'k'"
    let dup = vec![dsml_param("k", Str("1")), dsml_param("k", Str("2"))];
    refused(
        &format!("R</think>{}{EOS}", calls(dup)),
        think,
        "duplicate parameter",
    );
    // "Unexpected special token '<think>' in content": a control token inside prose means the
    // framing of everything after it is a guess.
    refused(
        &format!("R</think>he<think>llo{EOS}"),
        think,
        "special token '<think>'",
    );
    refused(
        &format!("R</think>a{DSML}b{EOS}"),
        think,
        "special token '｜DSML｜'",
    );
}

/// The block's own framing, each defect planted into an otherwise well-formed one-call block.
#[test]
fn parse_refuses_malformed_tool_calls() {
    let think = ThinkingMode::Thinking;
    let block = calls(vec![dsml_param("k", Str("v"))]);
    let planted = |from: &str, to: &str| {
        assert!(block.contains(from), "{from:?} is not in {block:?}");
        format!("R</think>{}{EOS}", block.replacen(from, to, 1))
    };
    // "Tool name format error: ' nam=\"f\">\n'"
    refused(
        &planted("invoke name=", "invoke nam="),
        think,
        "tool name format error",
    );
    // "Parameter format error: ' name=\"k\" string=\"maybe\">v<'"
    refused(
        &planted("string=\"true\"", "string=\"maybe\""),
        think,
        "parameter format error: ' name",
    );
    // "Tool call format error: expected '>\n' but got '>X\n'"
    refused(
        &planted("calls>\n", "calls>X\n"),
        think,
        "tool call format error",
    );
    // "Parameter format error: expected '>\n' but got '>X\n'"
    refused(
        &planted("parameter>\n", "parameter>X\n"),
        think,
        "parameter format error: expected",
    );
    // "Missing special token in tool calls": the text ends just inside the opening tag.
    refused(
        &format!("R</think>\n\n<{DSML} calls>\n"),
        think,
        "missing special token in tool calls",
    );
}

/// The reference's loop runs `while index < len(text)`, so a block cut off after its first
/// invoke's name, or at that invoke's close, yields the call with no parameters rather than an
/// error: `tool_calls=[{"name": "f", "arguments": "{}"}]` for both (1214, run 2026-12-19).
#[test]
fn a_truncated_block_yields_its_calls() {
    let open = format!("R</think>\n\n<{DSML} calls>\n<{DSML} invoke name=\"f\">\n");
    for text in [open.clone(), format!("{open}</{DSML} invoke")] {
        let p = parse_v41_completion_text(&text, ThinkingMode::Thinking).unwrap();
        assert_eq!(
            (p.reasoning_content.as_str(), p.content.as_str()),
            ("R", ""),
            "{text:?}"
        );
        assert_eq!(
            p.tool_calls,
            vec![ParsedToolCall {
                name: "f".into(),
                arguments: "{}".into()
            }],
            "{text:?}"
        );
    }
}
