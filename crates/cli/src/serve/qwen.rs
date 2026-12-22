//! Qwen3.8-Flash-Next's prompt string for one request. Its reply is read back by GLM's
//! `</think>` splitter and [`super::tool_calls::parse_qwen_tool_calls`]; only the framing is
//! Qwen's own.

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
