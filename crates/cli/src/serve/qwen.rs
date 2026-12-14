//! Qwen3.8-Flash-Next's prompt string for one request. Its reply is read back by GLM's
//! `</think>` splitter and [`super::tool_calls::parse_qwen_tool_calls`]; only the framing is
//! Qwen's own.
//!
//! Its tests also hold Qwen4-35B-A3B's door bail from the port's Q1 to its Q6: the member is
//! this family's, and the one door of the three that needs serve's private `Framing` is here.

use anyhow::Result;
use rivoli_artifact::qwen_encoding::{JinjaFlag, QwenChatOpts, render};
use serde_json::Value;

use super::oai::TemplateArgs;

/// The raw `messages` array through the checkpoint's own template, generation prompt on.
///
/// Unlike [`super::oai::template_input`]'s renderers, the effort is passed through as given and
/// `think` is the template's own `enable_thinking` flag: this template has both axes, so neither
/// has to stand in for the other. `tools` go to the template as-is.
pub fn qwen_prompt(body: &Value, args: TemplateArgs<'_>) -> Result<String> {
    let effort = args.effort.map(|s| Value::String(s.to_owned()));
    render(
        super::oai::messages(body)?,
        &QwenChatOpts {
            add_generation_prompt: true,
            enable_thinking: if args.think {
                JinjaFlag::True
            } else {
                JinjaFlag::False
            },
            reasoning_effort: effort.as_ref(),
            tools: args.tools,
            ..QwenChatOpts::default()
        },
    )
}

#[cfg(test)]
mod tests {
    // `expect_used` only, as in `main.rs`'s tests: a fixed argv that fails to parse IS the report.
    #![allow(clippy::expect_used)]

    use crate::args::Args;
    use crate::serve::{Framing, TemplateArgs, prompt_text};
    use rivoli_core::legality::Arch;

    /// **Qwen4-35B-A3B is refused by name at each of the three doors** (the port's Q1 item 4):
    /// `main`'s dispatch, bench's framing and serve's framing. The member shares the sibling's
    /// legality row, so a bare invocation passes the table and these bails are what stop the
    /// sibling's arm from silently taking the checkpoint; from Q1 to Q6 this test carries the
    /// premise of the no-flags tests (`main.rs`'s `the_arms_and_the_legality_table_agree_…`).
    ///
    /// The fragments are this test's own literals, not the constant, so the wording is pinned
    /// rather than compared with itself. Each door is CALLED, so one door handing the member the
    /// sibling's arm (an `Arch::QwenFlashNext | Arch::Qwen4Moe` pattern) reddens here by name:
    /// the dispatch then fails loading `DIR`'s config, and either framing returns `Ok`.
    #[test]
    fn qwen4_moe_is_refused_by_name_at_all_three_doors() {
        const FRAGMENTS: [&str; 2] = [
            "Qwen4-35B-A3B engine arm not built yet",
            "docs/investigations/qwen4-35b-a3b-port.md",
        ];
        let a = <Args as clap::Parser>::try_parse_from(["rivoli", "DIR", "--port", "8080"])
            .expect("`rivoli DIR --port 8080` must parse");
        let body = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
        let serve = prompt_text(&body, Framing::of(Arch::Qwen4Moe), TemplateArgs::default());
        let doors = [
            (
                "main's dispatch",
                crate::dispatch(Arch::Qwen4Moe, &a, |_| Ok(())).err(),
            ),
            (
                "bench's framing",
                crate::bench::framing(Arch::Qwen4Moe, "hi").err(),
            ),
            ("serve's prompt_text", serve.err()),
        ];
        for (door, err) in doors {
            let msg = err.as_ref().map(|e| format!("{e:#}"));
            assert!(
                msg.as_deref()
                    .is_some_and(|m| FRAGMENTS.iter().all(|f| m.contains(f))),
                "{door} must refuse Qwen4Moe with the not-built message; got {msg:?}"
            );
        }
    }
}
