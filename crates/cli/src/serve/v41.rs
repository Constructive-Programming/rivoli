//! DeepSeek-V4.1's half of the OpenAI door: the request's prompt string, the reply's channels,
//! and its DSML tool calls.
//!
//! Split out of [`super`] on [`super::inkling`]'s argument: the dispatch lives in `serve/mod.rs`, a
//! model's framing does not. The encoder itself is `rivoli_artifact::v4_encoding`, gated
//! byte-for-byte on the checkpoint's own vectors; what lives HERE is only what an OpenAI body needs
//! that `encoding.py` does not define — each decision below says where it came from.
//!
//! Until this landed V4.1 was framed with GLM's template, and a live request answered
//! `<｜end▁of▁sentence｜>` as its first token and never stopped (2026-12-09): outside its own turn
//! structure the model's stop token is just text. The other half of that failure — no stop ids
//! at all, because the checkpoint ships no `generation_config.json` — is `Tokenizer::load`'s
//! `tokenizer_config.json` fallback.

use anyhow::{Context, Result, ensure};
use rivoli_artifact::v4_encoding::{
    EOS, EffortBudget, EncodeOpts, IMAGE, Prompt, ThinkingMode, encode_messages,
    messages_from_openai_v41, parse_v41_completion_text,
};
use serde_json::{Value, json};

use super::oai::{TemplateArgs, messages, promote_developer};
use super::tool_calls::{Opener, ParsedCall};

/// Where a reply's tool calls begin — `encoding.py`'s `tool_calls_start_token`.
const CALLS_OPEN: Opener = Opener("\n\n<｜DSML｜ calls");

/// V4.1's prompt STRING for one request.
///
/// Three adaptations of an OpenAI body, none of them inventions:
///
/// 1. **`developer` becomes `system`** ([`promote_developer`]) — `encoding.py` raises on the role.
/// 2. **Top-level `tools` attach to a leading system message, or to a new empty one** — the
///    checkpoint's own `chat_template.jinja` ("Top-level tools attach to a leading system
///    message, or to a new empty one"), since `encoding.py` reads tools only off a message.
///    A leading system that already declares tools keeps its own, as there.
/// 3. **OpenAI's effort words map as that template maps them** — see [`budget`].
///
/// `think` comes from `thinking_mode`, so the server's default (off unless `--think` or the
/// request asks; `ChatOpts::thinking` argues why) holds here as on every arch. A prompt holding
/// `<｜deepseek_image｜>` is refused: the boundary already refuses the token in text, so it can
/// only have come from an image block, and this engine has no vision path to give it pixels.
pub fn v41_prompt(body: &Value, args: TemplateArgs<'_>) -> Result<Prompt> {
    let mut messages: Vec<Value> = messages(body)?.iter().map(promote_developer).collect();
    if let Some(tools) = args
        .tools
        .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()))
    {
        attach_tools(&mut messages, tools);
    }
    let thinking = if args.think {
        ThinkingMode::Thinking
    } else {
        ThinkingMode::Chat
    };
    let opts = EncodeOpts {
        effort: budget(args.effort)?,
        ..EncodeOpts::new(thinking)
    };
    let prompt = encode_messages(messages_from_openai_v41(messages)?, &opts)?;
    ensure!(
        !prompt.as_str().contains(IMAGE),
        "image content is not supported: this engine is text-only"
    );
    Ok(prompt)
}

/// Rule 2 of [`v41_prompt`].
fn attach_tools(messages: &mut Vec<Value>, tools: &Value) {
    match messages.first_mut() {
        Some(first) if first.get("role").and_then(Value::as_str) == Some("system") => {
            let declares = first
                .get("tools")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
            if !declares {
                first["tools"] = tools.clone();
            }
        }
        _ => messages.insert(0, json!({"role": "system", "content": "", "tools": tools})),
    }
}

/// The request's `reasoning_effort` as V4.1's budget.
///
/// `encoding.py` knows `low`/`high`/`max`; OpenAI clients also send `none`, `minimal`, `medium`
/// and `xhigh`, which the checkpoint's `chat_template.jinja` maps "like DeepSeek's Chat
/// Completions adapter" (`none`/`medium`/`xhigh` → 75, `minimal` → 50). `none` reaches here only
/// to pick a budget the chat-mode prompt never renders. Anything else is refused, as the
/// reference refuses it — a misspelled effort that silently became the default is the failure.
fn budget(effort: Option<&str>) -> Result<EffortBudget> {
    let alias = match effort {
        None | Some("none" | "medium" | "xhigh") => "high",
        Some("minimal") => "low",
        Some(other) => other,
    };
    EffortBudget::from_alias(alias).with_context(|| {
        format!(
            "reasoning_effort {alias:?} is not one V4.1 takes: low, high, max (or OpenAI's \
             none, minimal, medium, xhigh)"
        )
    })
}

/// Split a V4.1 generation into `(reasoning, content)`.
///
/// Thinking mode's prompt ends at an open `<think>`, so reasoning runs to `</think>`; chat mode
/// closed it in the prompt, so everything is content. NOT `oai::split_think`: that trims the
/// content's leading whitespace, which would eat the `\n\n` that opens a DSML block and leave
/// [`v41_tool_calls`] nothing to find.
///
/// On a PREFIX (`complete == false`) the content is cut before the DSML block and before any
/// partial `\n\n<｜DSML｜ calls` at its end — the block goes out as structured `tool_calls` at
/// the end, never as text.
pub fn split_v41(text: &str, think: bool, complete: bool) -> (String, String) {
    let (reasoning, content) = match (think, text.split_once("</think>")) {
        (false, _) => ("", text),
        (true, Some(split)) => split,
        (true, None) => (text, ""),
    };
    let content = if complete {
        content
    } else {
        CALLS_OPEN.streamable(content)
    };
    (reasoning.to_owned(), content.to_owned())
}

/// Pull the DSML tool calls out of a finished reply's content, returning the prose and the calls
/// in OpenAI shape.
///
/// The reader is the checkpoint parser's own port, run in chat mode over the content (the
/// reasoning is already split off) with the EOS the engine stops on — and does not emit —
/// written back. A content it refuses (a call cut off by the budget, a stray control token)
/// comes back whole as prose with no calls: visible, rather than a guessed-at call.
pub fn v41_tool_calls(content: &str, id: &str) -> (String, Vec<Value>) {
    match parse_v41_completion_text(&format!("{content}{EOS}"), ThinkingMode::Chat) {
        Ok(parsed) => {
            let calls = parsed
                .tool_calls
                .into_iter()
                .enumerate()
                .map(|(i, c)| {
                    let call = ParsedCall {
                        name: c.name,
                        arguments: c.arguments,
                    };
                    call.into_json(id, i)
                })
                .collect();
            (parsed.content, calls)
        }
        Err(e) => {
            tracing::warn!("V4.1 reply did not parse ({e:#}); returning it as prose");
            (content.to_owned(), Vec::new())
        }
    }
}

#[cfg(test)]
mod tests {
    // `unwrap` names the fixture that failed to parse; the workspace denies it outside tests.
    #![allow(clippy::unwrap_used)]

    use super::super::reply::read_back;
    use super::super::{Ask, tests::ask_for, tests::generated};
    use super::*;
    use rivoli_core::legality::Arch;

    const REPLY: &str = "plan</think>Let me look.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"wx\">\n\
                         <｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
                         <｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n\
                         </｜DSML｜ invoke>\n</｜DSML｜ calls>";

    fn ask(think: bool) -> Ask {
        ask_for(Arch::V41, think, "X")
    }

    fn args<'a>(
        tools: Option<&'a Value>,
        think: bool,
        effort: Option<&'a str>,
    ) -> TemplateArgs<'a> {
        TemplateArgs {
            tools,
            think,
            effort,
        }
    }

    /// The arch DISPATCH, both halves: `frame_prompt`'s V4.1 arm emits V4.1's markers (not
    /// GLM's), and `read_back` reads a V4.1 reply into reasoning, prose and one OpenAI call.
    #[test]
    fn v41_requests_frame_and_read_back_in_v41s_own_format() {
        let body = json!({
            "messages": [{"role": "developer", "content": "S"}, {"role": "user", "content": "q"}],
            "tools": [{"type": "function", "function": {"name": "wx", "parameters": {}}}],
        });
        let prompt = v41_prompt(&body, args(body.get("tools"), false, None))
            .unwrap()
            .into_string();
        assert!(
            prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>S\n\n## Tools")
                && prompt.contains("<｜DSML｜ calls>")
                && prompt.ends_with("<｜User｜>q<｜Assistant｜></think>"),
            "{prompt:?}"
        );

        let rb = read_back(&generated(REPLY), &ask(true));
        assert_eq!(
            (rb.reasoning.as_str(), rb.prose.as_str()),
            ("plan", "Let me look.")
        );
        assert_eq!(
            rb.calls,
            vec![json!({"id": "call_X_0", "type": "function", "function": {
                "name": "wx", "arguments": r#"{"city": "Paris", "days": 3}"#}})]
        );
    }

    /// Tools with no system message get a new empty one (the checkpoint template's rule), and
    /// the server's thinking default renders V4.1's effort line at the mapped budget.
    #[test]
    fn tools_without_a_system_and_effort_words() {
        let body = json!({"messages": [{"role": "user", "content": "q"}]});
        let tools = json!([{"type": "function", "function": {"name": "wx"}}]);
        let p = v41_prompt(&body, args(Some(&tools), true, Some("minimal")))
            .unwrap()
            .into_string();
        assert!(
            p.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 (")
                && p.contains("\n\n\n\n## Tools")
                && p.ends_with("<｜User｜>q<｜Assistant｜><think>"),
            "{p:?}"
        );
        assert!(v41_prompt(&body, args(None, true, Some("extreme"))).is_err());
        let image = json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "x"}}]}]});
        let e = v41_prompt(&image, TemplateArgs::default()).unwrap_err();
        assert!(e.to_string().contains("text-only"), "{e}");
    }

    /// Streaming never shows DSML: every prefix's content is a prefix of the finished prose, so
    /// the delta stream never has to shrink — and the finished split leaves the block for
    /// `v41_tool_calls`.
    #[test]
    fn prefixes_hold_back_the_dsml_block() {
        let (_, prose) = split_v41(REPLY, true, true);
        let (want, _) = v41_tool_calls(&prose, "X");
        for end in REPLY.char_indices().map(|(i, _)| i) {
            let (_, content) = split_v41(&REPLY[..end], true, false);
            assert!(want.starts_with(&content), "prefix {end}: {content:?}");
        }
        assert_eq!(split_v41("hi", false, false), (String::new(), "hi".into()));
    }

    /// A reply the parser refuses comes back whole as prose, not as a guessed call.
    #[test]
    fn a_truncated_block_is_prose() {
        let cut = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"wx\">\n<｜DSML｜ param";
        assert_eq!(v41_tool_calls(cut, "X"), (cut.to_owned(), vec![]));
    }
}
