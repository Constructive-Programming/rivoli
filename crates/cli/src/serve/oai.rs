//! The OpenAI chat-completion semantics, engine-free: an OpenAI `messages` array in, the
//! checkpoint template's turns out; a generation in, `reasoning_content` / `content` /
//! `tool_calls` out.
//!
//! Everything here is a pure function of JSON and text — no socket, no tokenizer, no
//! engine — which is what makes this the file the tests live in. The wire framing is
//! [`super::http`] and the request lifecycle is [`super`].
//!
//! Tool calling is the checkpoint's own, hand-ported from its `chat_template.jinja`
//! alongside the rest of the framing: declarations go out as the template's `# Tools`
//! system turn, calls come back as `<tool_call>…` markup and are parsed into OpenAI
//! `tool_calls`, and results return as `<|observation|><tool_response>`. The parsing half
//! lives in [`super::tool_calls`], which carries both syntaxes (GLM's `arg_key` pairs and
//! Qwen's `<function=…>` blocks); the renderer
//! (`rivoli_artifact::tokenizer::tool_call_markup`) and that parser are deliberate mirrors.

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

/// OpenAI `content` is either a string or an array of typed parts, and the chat UIs send
/// both shapes within one conversation.
///
/// A non-text part becomes the template's own `<reminder>` sentence rather than being
/// dropped. That is `visible_text()` in `chat_template.jinja` verbatim, and it is the
/// difference between the model answering "the image shows..." about an image it never
/// received and it saying it cannot see images — this engine is text-only, and a silent
/// drop makes the model confabulate.
fn content_text(c: Option<&Value>) -> String {
    fn part(p: &Value) -> Option<String> {
        if let Some(t) = p.as_str() {
            return Some(t.to_string());
        }
        match p.get("type").and_then(Value::as_str)? {
            "text" => p.get("text").and_then(Value::as_str).map(str::to_string),
            ty => {
                let media = ty.replace("_url", "").replace("input_", "");
                Some(format!(
                    "<reminder>You are unable to process this {media} because you don't have \
                     multi-modal input ability. Try different methods.</reminder>"
                ))
            }
        }
    }
    match c {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts.iter().filter_map(part).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

/// The roles the hand-ported template can frame.
const ROLES: [&str; 5] = ["system", "developer", "user", "assistant", "tool"];

/// Flatten an OpenAI `messages` array into the template's turns.
///
/// Two shapes do not survive one-message-per-turn and are folded here rather than in the
/// tokenizer, because both are facts about the OpenAI wire format and not about the
/// template:
/// - an assistant message carries `tool_calls` alongside (or instead of) its content, which
///   the template renders as markup INSIDE the assistant turn;
/// - consecutive `tool` results share ONE `<|observation|>` turn, so a run of them becomes a
///   single turn whose content is their concatenated `<tool_response>` blocks.
pub fn messages_to_turns(body: &Value) -> Result<Vec<(String, String)>> {
    let msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .context("`messages` must be an array")?;
    ensure!(!msgs.is_empty(), "`messages` is empty");
    let mut turns: Vec<(String, String)> = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        // **Refused, not defaulted to `"user"`** (review, 2026-08-17). The default made this
        // function and `glimmer_encoding::render` disagree about what the role IS: render
        // reads the same key with `unwrap_or("")`, and `""` hits its `_ => String::new()` arm,
        // so a message with an absent or non-string `role` passed validation here and then
        // rendered as NOTHING there — a 200 with a plausible reply and the user's question
        // never in the prompt. Architecture-dependent too, since GLM's arm framed it fine.
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .with_context(|| format!("messages[{i}] has no string `role`"))?;
        ensure!(
            ROLES.contains(&role),
            "messages[{i}].role is {role:?}; this server frames {ROLES:?} only"
        );
        let mut content = content_text(m.get("content"));
        match role {
            // A run of tool results is one observation turn. `last_mut` rather than a
            // look-ahead: the previous turn IS the run so far.
            "tool" => {
                let block = rivoli_artifact::tokenizer::tool_response_markup(&content);
                match turns.last_mut() {
                    Some((r, c)) if r == "observation" => c.push_str(&block),
                    _ => turns.push(("observation".to_string(), block)),
                }
                continue;
            }
            "assistant" => content.push_str(&rendered_calls(m, i)?),
            _ => {}
        }
        // `developer` is OpenAI's newer name for a system message; the template has no such
        // turn, so it frames as one.
        let role = if role == "developer" { "system" } else { role };
        turns.push((role.to_string(), content));
    }
    Ok(turns)
}

/// One assistant message's `tool_calls`, rendered back as the markup the template writes
/// them in — the tail of that turn's content, after whatever prose came with it.
fn rendered_calls(m: &Value, i: usize) -> Result<String> {
    let mut out = String::new();
    for (j, tc) in m
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let f = tc.get("function").unwrap_or(tc);
        let name = f
            .get("name")
            .and_then(Value::as_str)
            .with_context(|| format!("messages[{i}].tool_calls[{j}] has no function name"))?;
        // OpenAI sends `arguments` as a JSON *string*; a client that sends an object
        // instead is accepted rather than argued with.
        let args = match f.get("arguments") {
            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
            Some(v) => v.clone(),
            None => json!({}),
        };
        out.push_str(&rivoli_artifact::tokenizer::tool_call_markup(name, &args));
    }
    Ok(out)
}

/// Split a GLM-FRAMED generation into `(reasoning, content)` — and DeepSeek-V4's and K3's,
/// which take GLM's framing on this door (see `super::frame_prompt`). Muse Glimmer's reader is
/// `super::glimmer::split_glimmer`, which needs no `thinking` flag because its channels are
/// named in the generated text.
///
/// With thinking ON the prompt ends at an OPEN `<think>`, so the model emits its reasoning
/// first and closes it — everything after `</think>` is the answer. With thinking off the
/// prompt already closed it and no tags appear at all, which is why this needs to be told
/// which mode it is in rather than guessing from the text.
///
/// A generation that hits the token budget mid-reasoning has no close, so it is all
/// reasoning and no content. Reporting that honestly is the point: the alternative is
/// presenting a half-finished train of thought as the answer.
pub fn split_think(full: &str, thinking: bool) -> (&str, &str) {
    if !thinking {
        return ("", full);
    }
    match full.split_once("</think>") {
        Some((reasoning, content)) => (reasoning, content.trim_start()),
        None => (full, ""),
    }
}

/// What a STRING-rendering template (Glimmer's, Inkling's) is handed from an OpenAI body: the
/// raw `messages` array with `developer` rewritten to `system`, and the effort word to render.
///
/// **One home for the two decisions both renderers make identically.** Neither template has a
/// `developer` arm (Glimmer's renders it as NOTHING, Inkling's raises), so the rewrite makes it
/// behave exactly like `system` — what each costs is argued at [`super::glimmer::glimmer_prompt`]
/// and [`super::inkling::inkling_prompt`].
///
/// **`think == false` OUTRANKS an explicit effort, decided rather than fallen into** (review,
/// 2026-08-17). `thinking_mode` lets `enable_thinking: false` win over `reasoning_effort`, so
/// `{"enable_thinking": false, "reasoning_effort": "high"}` arrives as `(false, Some("high"))`.
/// The first draft read `effort.or(…)`, which rendered `high` — the opposite of what GLM's arm
/// does with the same body, where `thinking: false` closes `<think>` and the effort is
/// decoration. The specific instruction is "do not think"; a strength word is what to do IF
/// thinking. Pinned per template by `glimmer.rs`'s five-cell test and `inkling.rs`'s.
pub fn template_input<'e>(
    body: &Value,
    (think, effort): (bool, Option<&'e str>),
) -> Result<(Vec<Value>, Option<&'e str>)> {
    let messages = messages(body)?.iter().map(promote_developer).collect();
    Ok((messages, if think { effort } else { Some("none") }))
}

/// What a request asks of its template beyond the messages: the declared tools
/// (`tool_declarations`), whether to think and the effort word (`thinking_mode`). One value
/// because every framing takes the three together from the same parse.
#[derive(Clone, Copy, Default)]
pub struct TemplateArgs<'a> {
    pub tools: Option<&'a Value>,
    pub think: bool,
    pub effort: Option<&'a str>,
}

impl<'a> TemplateArgs<'a> {
    /// The `(think, effort)` pair, for the string templates that take no tools.
    pub fn think_effort(&self) -> (bool, Option<&'a str>) {
        (self.think, self.effort)
    }
}

/// The request's raw `messages` array, refused when absent or not an array: every string template
/// would otherwise render a system block and a bare generation prompt, and the model would answer
/// nobody. One refusal, one wording, for every renderer that reads the raw array.
pub fn messages(body: &Value) -> Result<&[Value]> {
    body.get("messages")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .context("a request needs a `messages` array")
}

/// One message with OpenAI's `developer` role rewritten to `system`. Shared with
/// [`super::v41`], whose `encoding.py` has no `developer` role either.
pub fn promote_developer(message: &Value) -> Value {
    let mut promoted = message.clone();
    if promoted.get("role").and_then(Value::as_str) == Some("developer") {
        promoted["role"] = Value::String("system".to_owned());
    }
    promoted
}

/// `s` with a trailing fragment that could still grow into one of `markers` dropped.
///
/// The streaming twin of [`delta`]'s U+FFFD rule: a decoded PREFIX can end mid-marker
/// (`"…blue.<"` is a few tokens from `"…blue.<|eot|>"`), and emitting that `<` puts a character
/// in the stream the finished text does not contain, which wedges `delta`'s `strip_prefix` for
/// the rest of the request. Holding it back costs one token of latency. Every marker of the
/// templates that call this starts `<|`, so the last `'<'` is the only place one can begin.
pub fn hold_partial_marker<'a>(s: &'a str, markers: &[&str]) -> &'a str {
    match s.rfind('<') {
        Some(i) if markers.iter().any(|m| m.starts_with(&s[i..])) => &s[..i],
        _ => s,
    }
}

/// The new text a token added, given everything already sent — `None` when it added
/// nothing emittable yet.
///
/// Byte-level BPE splits one codepoint across several tokens, so decoding a PREFIX of the
/// generation can end in U+FFFD: a stub the next token completes into a real character.
/// Emitting it would leave a permanent replacement char in the stream, so it is held back
/// and the next decode supersedes it. `Tokenizer::decode_all` names this the streaming
/// detok footgun and says server mode is where it gets paid. This is that payment.
pub fn delta<'a>(sent: &str, full: &'a str) -> Option<&'a str> {
    let stable = full.trim_end_matches('\u{FFFD}');
    // `strip_prefix` rather than slicing at `sent.len()`: if a decode ever fails to extend
    // what we already sent, emitting nothing is wrong but harmless, and a panic is not.
    stable.strip_prefix(sent).filter(|d| !d.is_empty())
}

/// `tool_calls` outranks `stop` — an agent loop branches on this field, and a reply
/// carrying calls but reporting `stop` reads as "the model is done talking to you",
/// which is the opposite of what it means. `length` still wins over both: a call cut
/// off by the budget may be incomplete, and saying `tool_calls` would assert it is not.
///
/// EOS is the only way a decode ends short of its budget, so reaching it IS `length`.
pub fn stop_reason(calls: &[Value], generated: usize, ngen: usize) -> &'static str {
    match (generated >= ngen, calls.is_empty()) {
        (true, _) => "length",
        (false, false) => "tool_calls",
        (false, true) => "stop",
    }
}

/// Who is answering, repeated verbatim on every frame of one reply.
///
/// A named bundle rather than three parameters threaded through the emitters: a client
/// reassembling a stream keys on `id`, so a frame that carried a different one would be a
/// different completion as far as it is concerned, and three loose arguments are three
/// chances to hand one emitter a stale copy. (`chunk` took all three plus its payload and
/// was the file's one Excess-Arguments finding, CodeScene 2026-08-16 — this is the
/// abstraction it was naming.)
pub struct Completion {
    pub id: String,
    /// Unix seconds, echoed on every frame and on the final body.
    pub created: u64,
    /// The model name the client asked for, echoed back — not necessarily the one loaded.
    pub model: String,
}

impl Completion {
    /// One streamed frame: a `delta` to merge, or a `finish_reason` to stop on.
    pub fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created,
               "model": self.model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    }
}

pub fn err_body(msg: &str) -> Value {
    json!({"error": {"message": msg, "type": "invalid_request_error"}})
}

/// Unix seconds, which is what OpenAI's `created` carries on both a completion and a model
/// listing. A clock before the epoch is reported as 0 rather than refused: `created` is
/// informational, and no request should fail on it.
pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // a test harness that cannot parse its own fixture should panic
mod tests {
    use super::*;

    /// No `messages` array is a 400, not an empty conversation: both string templates
    /// (Glimmer's, Inkling's — the two callers) would happily render a system block and a bare
    /// generation prompt, and the model would answer nobody. One refusal, one wording.
    #[test]
    fn a_body_without_messages_is_refused() {
        for body in [json!({}), json!({"messages": 7}), json!({"prompt": "hi"})] {
            let Err(e) = template_input(&body, (true, None)) else {
                panic!("no `messages` array must refuse: {body}");
            };
            assert!(
                e.to_string().contains("a request needs a `messages` array"),
                "unexpected refusal for {body}: {e}"
            );
        }
    }

    #[test]
    fn flattens_both_content_shapes() {
        let b: Value = serde_json::from_str(
            r#"{"messages":[{"role":"system","content":"be terse"},
                            {"role":"user","content":[{"type":"text","text":"hi"},
                                                      {"type":"image_url","image_url":{"url":"x"}},
                                                      {"type":"text","text":" there"}]}]}"#,
        )
        .unwrap();
        // The image becomes the template's own reminder rather than vanishing. Dropping it
        // used to be the behaviour and it made the model describe images it never got.
        assert_eq!(
            messages_to_turns(&b).unwrap(),
            vec![
                ("system".to_string(), "be terse".to_string()),
                (
                    "user".to_string(),
                    "hi<reminder>You are unable to process this image because you don't have \
                     multi-modal input ability. Try different methods.</reminder> there"
                        .to_string()
                ),
            ]
        );
    }

    #[test]
    fn no_messages_is_an_error_not_an_empty_prompt() {
        assert!(messages_to_turns(&json!({"messages": []})).is_err());
        assert!(messages_to_turns(&json!({"prompt": "hi"})).is_err());
    }

    #[test]
    fn developer_is_a_system_turn_and_an_unknown_role_is_refused() {
        // OpenAI renamed `system` to `developer`; the template has only the one turn token.
        assert_eq!(
            messages_to_turns(&json!({"messages": [{"role": "developer", "content": "x"}]}))
                .unwrap(),
            vec![("system".to_string(), "x".to_string())]
        );
        let e = messages_to_turns(&json!({"messages": [{"role": "wizard", "content": "x"}]}))
            .unwrap_err()
            .to_string();
        assert!(e.contains("wizard"), "{e}");
    }

    #[test]
    fn a_tool_round_trip_folds_into_the_template_turns() {
        let b = json!({"messages": [
            {"role": "user", "content": "weather in Paris and Rome?"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function",
                 "function": {"name": "wx", "arguments": "{\"city\":\"Paris\"}"}},
                {"id": "b", "type": "function",
                 "function": {"name": "wx", "arguments": "{\"city\":\"Rome\"}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "18C"},
            {"role": "tool", "tool_call_id": "b", "content": "24C"},
        ]});
        assert_eq!(
            messages_to_turns(&b).unwrap(),
            vec![
                ("user".to_string(), "weather in Paris and Rome?".to_string()),
                // Calls render INSIDE the assistant turn, in order, after its (empty) prose.
                (
                    "assistant".to_string(),
                    "<tool_call>wx<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>\
                     <tool_call>wx<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>"
                        .to_string()
                ),
                // BOTH results share ONE observation turn — the template opens it once per
                // consecutive run, not once per result.
                (
                    "observation".to_string(),
                    "<tool_response>18C</tool_response><tool_response>24C</tool_response>"
                        .to_string()
                ),
            ]
        );
    }

    #[test]
    fn split_think_needs_to_be_told_which_mode_it_is_in() {
        // Thinking off: the prompt already closed <think>, so nothing is reasoning. Guessing
        // from the text would make a whole answer disappear into the reasoning channel.
        assert_eq!(
            split_think("the sky is blue", false),
            ("", "the sky is blue")
        );
        // Thinking on: the open <think> is in the PROMPT, so the generation starts inside it.
        assert_eq!(
            split_think("hmm, scattering</think>The sky is blue.", true),
            ("hmm, scattering", "The sky is blue.")
        );
        // Budget ran out mid-reasoning — all reasoning, no answer, and say so rather than
        // presenting a half-finished train of thought as the reply.
        assert_eq!(split_think("hmm, scatter", true), ("hmm, scatter", ""));
    }

    #[test]
    fn delta_holds_back_a_split_codepoint_until_it_completes() {
        // A byte-level BPE token can end mid-codepoint: the prefix decodes to a lone
        // U+FFFD stub, and the next token completes it. Emitting the stub would leave a
        // replacement character in the stream forever.
        assert_eq!(delta("ok ", "ok \u{FFFD}"), None);
        assert_eq!(delta("ok ", "ok é"), Some("é"));
        assert_eq!(delta("ok é", "ok é!"), Some("!"));
        assert_eq!(delta("ok", "ok"), None);
        // Defensive: a decode that does not extend what was sent emits nothing, not a panic.
        assert_eq!(delta("ok", "different"), None);
    }

    /// The contract an agent loop branches on. `length` outranks `tool_calls` because a
    /// call cut off by the budget may be incomplete.
    #[test]
    fn stop_reason_ranks_length_over_calls_over_stop() {
        let call = vec![json!({"id": "call_X_0"})];
        assert_eq!(stop_reason(&[], 8, 8), "length");
        assert_eq!(stop_reason(&call, 8, 8), "length");
        assert_eq!(stop_reason(&call, 3, 8), "tool_calls");
        assert_eq!(stop_reason(&[], 3, 8), "stop");
    }
}
