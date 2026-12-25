//! GLM-5.3-Flash's prompt: a port of its `chat_template.jinja`
//! (`docs/measurement/glm53-flash-reference/`), rendered to a string. The ids are that string
//! tokenized whole, as `apply_chat_template` does it, so a control spelling typed inside a
//! message becomes the control id here too.
//!
//! **Gate.** `crates/artifact/tests/glm53_chat.rs`, against the template's own output as
//! rendered by `glm53_template_driver.py`.
//!
//! # Departures, each a refusal or the server's own preprocessing
//!
//! - Image, video and audio parts are refused by name (the template renders placeholders; this
//!   build runs text only).
//! - A role outside `system`, `user`, `assistant`, `tool` is refused; the template renders
//!   nothing for it.
//! - `function.arguments` may be a JSON object written as a string, the OpenAI wire form, which
//!   a server parses before the template sees it; anything that is not an object is refused.
//! - Content that is neither a string, a list nor null is refused.
//! - `tools` that is not a list is refused.
//! - A float is written as `serde_json` writes it, which differs from Python's `repr` for large
//!   and small exponents (`v4_encoding`'s header).

use crate::py_str::{str_or_dumps, strip};
use crate::tokenizer::{
    json_truthy, tool_call_markup, tool_json, tool_response_markup, tools_system_turn,
};
use anyhow::{Context, Result, bail};
use serde_json::Value;

/// The template's keyword arguments.
#[derive(Debug, Clone, Copy)]
pub struct Glm53ChatOpts<'a> {
    /// `low` and `high` are written as `Low` and `High`; anything else, absent included, `Max`.
    pub reasoning_effort: Option<&'a str>,
    /// Drop the reasoning of assistant turns before the last user turn.
    pub clear_thinking: bool,
    /// End the prompt with `<|assistant|><think>`, so the reply starts inside the reasoning.
    pub add_generation_prompt: bool,
}

impl Default for Glm53ChatOpts<'_> {
    fn default() -> Self {
        Self {
            reasoning_effort: None,
            clear_thinking: false,
            add_generation_prompt: true,
        }
    }
}

/// `messages` and the OpenAI `tools` array as the checkpoint's template renders them.
pub fn render(
    messages: &[Value],
    tools: Option<&Value>,
    opts: &Glm53ChatOpts<'_>,
) -> Result<String> {
    let tools = functions(tools)?;
    let mut out = preamble(&tools, opts.reasoning_effort);
    let last_user = messages.iter().rposition(|m| role(m) == Some("user"));
    for (i, m) in messages.iter().enumerate() {
        match role(m) {
            Some(r @ ("user" | "system")) => {
                out.push_str(&format!("<|{r}|>{}", visible_text(m.get("content"))?));
            }
            Some("assistant") => {
                let keep = !opts.clear_thinking || last_user.is_none_or(|u| i > u);
                assistant(&mut out, m, keep)?;
            }
            // One observation turn answers for a whole run of results, written at its first.
            Some("tool") if i == 0 || role(&messages[i - 1]) != Some("tool") => {
                observation(&mut out, messages, i, &tools)?;
            }
            Some("tool") => {}
            other => bail!("messages[{i}]: role {other:?} is not one this template renders"),
        }
    }
    if opts.add_generation_prompt {
        out.push_str("<|assistant|><think>");
    }
    Ok(out)
}

fn role(m: &Value) -> Option<&str> {
    m.get("role").and_then(Value::as_str)
}

/// The function objects of `tools`, each out of its `{"type","function"}` envelope if it has one.
fn functions(tools: Option<&Value>) -> Result<Vec<&Value>> {
    let Some(tools) = tools.filter(|t| json_truthy(t)) else {
        return Ok(Vec::new());
    };
    let list = tools.as_array().context("tools is not a list")?;
    Ok(list
        .iter()
        .map(|t| t.get("function").unwrap_or(t))
        .collect())
}

/// What precedes the conversation: the effort turn, always, and the tool declarations. A
/// deferred tool is not declared here; a `tool_reference` result brings it in.
fn preamble(tools: &[&Value], effort: Option<&str>) -> String {
    let effort = match effort {
        Some("low") => "Low",
        Some("high") => "High",
        _ => "Max",
    };
    let mut out = format!("[gMASK]<sop><|system|>Reasoning Effort: {effort}");
    if !tools.is_empty() {
        let listed = tools
            .iter()
            .copied()
            .filter(|f| !f.get("defer_loading").is_some_and(json_truthy));
        out.push_str("<|system|>");
        out.push_str(&tools_system_turn(listed));
    }
    out
}

/// The template's `visible_text`: a string, or the text of a list of parts.
fn visible_text(content: Option<&Value>) -> Result<String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => parts.iter().map(part_text).collect(),
        Some(other) => bail!("content is neither text nor a list of parts: {other}"),
    }
}

fn part_text(part: &Value) -> Result<String> {
    match part.get("type").and_then(Value::as_str) {
        Some("text") => Ok(part.get("text").map(str_or_dumps).unwrap_or_default()),
        Some(
            kind @ ("image" | "image_url" | "video" | "video_url" | "audio" | "audio_url"
            | "input_audio"),
        ) => bail!("`{kind}` content parts are not supported: this model runs text only"),
        _ => Ok(part.as_str().unwrap_or_default().to_string()),
    }
}

/// An assistant turn: its reasoning block, its content, its calls.
fn assistant(out: &mut String, m: &Value, keep: bool) -> Result<()> {
    let text = visible_text(m.get("content"))?;
    let (reasoning, content) = split_reasoning(m, &text);
    out.push_str("<|assistant|><think>");
    out.push_str(reasoning.filter(|_| keep).unwrap_or_default());
    out.push_str("</think>");
    out.push_str(strip(content));
    for call in calls(m) {
        out.push_str(&call_markup(call)?);
    }
    Ok(())
}

/// The `reasoning_content` field, else what an inline `</think>` splits off the content.
fn split_reasoning<'a>(m: &'a Value, content: &'a str) -> (Option<&'a str>, &'a str) {
    if let Some(r) = m.get("reasoning_content").and_then(Value::as_str) {
        return (Some(r), content);
    }
    let Some((head, _)) = content.split_once("</think>") else {
        return (None, content);
    };
    let reasoning = head.rsplit("<think>").next();
    let tail = content.rsplit("</think>").next().unwrap_or_default();
    (reasoning, tail)
}

/// A turn's `tool_calls`, none when the field is absent or empty.
fn calls(m: &Value) -> &[Value] {
    m.get("tool_calls")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn call_markup(call: &Value) -> Result<String> {
    let f = call
        .get("function")
        .filter(|f| json_truthy(f))
        .unwrap_or(call);
    let name = f
        .get("name")
        .and_then(Value::as_str)
        .context("a tool call has no name")?;
    let arguments = match f.get("arguments") {
        Some(Value::String(s)) => serde_json::from_str(s)
            .with_context(|| format!("tool call {name}: arguments are not JSON"))?,
        Some(v) => v.clone(),
        None => Value::Null,
    };
    if !arguments.is_object() {
        bail!("tool call {name}: arguments are not a JSON object");
    }
    Ok(tool_call_markup(name, &arguments))
}

/// One result to write: a whole `tool` message, or one entry of a message that lists several
/// `output`s.
#[derive(Clone, Copy)]
enum Answer<'v> {
    Message(&'v Value),
    Entry(&'v Value),
}

impl<'v> Answer<'v> {
    fn of(message: &'v Value) -> Vec<Self> {
        match message.get("content").and_then(Value::as_array) {
            Some(entries) if entries.first().is_some_and(|e| e.get("output").is_some()) => {
                entries.iter().map(Self::Entry).collect()
            }
            _ => vec![Self::Message(message)],
        }
    }

    fn id(self) -> String {
        match self {
            Self::Message(v) | Self::Entry(v) => id_of(v),
        }
    }

    fn render(self, tools: &[&Value]) -> Result<String> {
        let body = match self {
            Self::Message(m) => m.get("content"),
            Self::Entry(e) => e.get("output"),
        };
        match body.and_then(Value::as_array) {
            Some(refs) if is_reference(refs.first()) => referenced(refs, tools),
            _ => Ok(tool_response_markup(&visible_text(body)?)),
        }
    }
}

fn is_reference(part: Option<&Value>) -> bool {
    part.and_then(|p| p.get("type")).and_then(Value::as_str) == Some("tool_reference")
}

/// The declarations a `tool_reference` result names, deferred ones included.
fn referenced(refs: &[Value], tools: &[&Value]) -> Result<String> {
    if tools.is_empty() {
        bail!("a tool_reference result needs `tools` to resolve against");
    }
    let mut body = String::from("<tools>\n");
    for reference in refs {
        for f in tools
            .iter()
            .filter(|f| f.get("name") == reference.get("name"))
        {
            body.push_str(&tool_json(f));
            body.push('\n');
        }
    }
    body.push_str("</tools>");
    Ok(tool_response_markup(&body))
}

/// A call's or a result's id, empty when it has none.
fn id_of(v: &Value) -> String {
    ["tool_call_id", "id"]
        .iter()
        .find_map(|k| v.get(*k).filter(|id| json_truthy(id)))
        .map(str_or_dumps)
        .unwrap_or_default()
}

/// The run of results starting at `start`, in the order of the calls they answer when the ids
/// allow it, else as written.
fn observation(out: &mut String, messages: &[Value], start: usize, tools: &[&Value]) -> Result<()> {
    let mut answers: Vec<Answer<'_>> = messages[start..]
        .iter()
        .take_while(|m| role(m) == Some("tool"))
        .flat_map(Answer::of)
        .collect();
    let asked = messages[..start]
        .last()
        .filter(|m| role(m) == Some("assistant"))
        .map_or(&[][..], calls);
    if let Some(order) = call_order(&answers, asked) {
        let mut placed: Vec<_> = order.into_iter().zip(answers).collect();
        placed.sort_by_key(|&(at, _)| at);
        answers = placed.into_iter().map(|(_, a)| a).collect();
    }
    out.push_str("<|observation|>");
    for answer in answers {
        out.push_str(&answer.render(tools)?);
    }
    Ok(())
}

/// Each answer's position among the calls, or `None` when the ids cannot decide the order: no
/// calls, a missing or repeated id on either side, or an answer to no call.
fn call_order(answers: &[Answer<'_>], asked: &[Value]) -> Option<Vec<usize>> {
    let ids: Vec<String> = asked.iter().map(id_of).collect();
    if asked.is_empty() || !distinct(ids.iter()) {
        return None;
    }
    let order: Vec<usize> = answers
        .iter()
        .map(|a| ids.iter().position(|id| *id == a.id()))
        .collect::<Option<_>>()?;
    distinct(order.iter())
        .then_some(order)
        .filter(|_| !ids.iter().any(String::is_empty))
}

fn distinct<T: std::hash::Hash + Eq>(mut items: impl Iterator<Item = T>) -> bool {
    let mut seen = std::collections::HashSet::new();
    items.all(|i| seen.insert(i))
}
