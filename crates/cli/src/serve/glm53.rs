//! GLM-5.3-Flash's half of the OpenAI door: the request's prompt string, the reply's channels
//! while it streams, and the finished read-back. The encoder is
//! `rivoli_artifact::glm53_encoding` and the parser `rivoli_artifact::glm53_reply`; what lives
//! here is what an OpenAI body needs that the checkpoint's template does not define.
//!
//! **Every reply starts inside `<think>`.** The generation prompt ends `<|assistant|><think>` and
//! the template has no switch to close it, so nothing here reads `--think` or `enable_thinking`
//! when splitting a reply (`Framing::reply_think`).

use anyhow::{Result, bail};
use rivoli_artifact::glm53_encoding::{Glm53ChatOpts, render};
use rivoli_artifact::glm53_reply::{parse_reply, stream_channels};
use serde_json::Value;

use super::Ask;
use super::chatml::told;
use super::oai::{TemplateArgs, messages, promote_developer};
use super::reply::{Generation, ReadBack};

/// The raw `messages` array through the checkpoint's template, generation prompt on, its
/// `clear_thinking` default kept. `developer` becomes `system`: the encoder refuses the role.
///
/// The template cannot turn thinking off, so a request that explicitly asks for none
/// (`enable_thinking: false`, or `reasoning_effort: "none"`) gets the lowest effort rather than a
/// refusal. The server's own `--think` default is not such a request: it leaves the template's
/// default effort.
pub fn glm53_prompt(body: &Value, args: TemplateArgs<'_>) -> Result<String> {
    let none = body["enable_thinking"] == false || args.effort == Some("none");
    let messages: Vec<Value> = messages(body)?.iter().map(promote_developer).collect();
    let opts = Glm53ChatOpts {
        reasoning_effort: effort(if none { Some("low") } else { args.effort })?,
        ..Glm53ChatOpts::default()
    };
    render(&messages, args.tools, &opts)
}

/// The request's `reasoning_effort` in the template's words, OpenAI's extra ones mapped as
/// `v41`'s budget maps them. The template writes any word it does not know as `Max`, so an
/// unknown one is refused here rather than silently becoming the highest.
fn effort(asked: Option<&str>) -> Result<Option<&str>> {
    Ok(match asked {
        Some("minimal") => Some("low"),
        Some("medium" | "xhigh") => Some("high"),
        None | Some("low" | "high" | "max") => asked,
        Some(other) => bail!(
            "reasoning_effort {other:?} is not one GLM-5.3-Flash takes: low, high, max (or \
             OpenAI's none, minimal, medium, xhigh)"
        ),
    })
}

/// A generation's `(reasoning, content)` as far as it is safe to stream. The finished reply is
/// [`read_back`]'s.
pub(super) fn split(text: &str) -> (String, String) {
    let (reasoning, content) = stream_channels(text);
    (reasoning.to_owned(), content.to_owned())
}

/// The finished reply, its argument values typed by the request's tool schemas. The parser never
/// refuses: what is not a call stays text.
pub(super) fn read_back(generation: &Generation, ask: &Ask) -> ReadBack {
    told(
        parse_reply(&generation.text, ask.tools.as_ref()),
        &ask.who.id,
    )
}

#[cfg(test)]
mod tests {
    // `expect` names what the fixture owed; the workspace denies it outside tests.
    #![allow(clippy::expect_used)]

    use super::super::chatml::tests::reference_tokenizer;
    use super::super::reply::{Streamed, read_back};
    use super::super::{Framing, Opts, Rendered, ask_from, prompt_text};
    use super::super::{
        tests::ask_for, tests::assert_wx_reply, tests::generated, tests::wx_request,
    };
    use super::*;
    use rivoli_core::legality::Arch;
    use serde_json::json;

    const REPLY: &str = "plan</think>Let me look.\n\n<tool_call>wx<arg_key>city</arg_key>\
                         <arg_value>Paris</arg_value><arg_key>days</arg_key>\
                         <arg_value>3</arg_value></tool_call>";

    /// The prompt the server's dispatch renders for the arch.
    fn framed(body: &Value, think: bool, effort: Option<&str>) -> Result<String> {
        let args = TemplateArgs {
            tools: body.get("tools"),
            think,
            effort,
        };
        match prompt_text(body, Framing::of(Arch::Glm5Next), args)? {
            Rendered::Text(text) => Ok(text),
            _ => bail!("not framed as GLM-5.3-Flash's string"),
        }
    }

    #[test]
    fn requests_frame_in_this_templates_own_markers() {
        let body = wx_request();
        let prompt = framed(&body, false, None).expect("it renders");
        assert!(
            prompt.starts_with("[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>")
                && prompt.contains("<|system|>S<|user|>q")
                && prompt.ends_with("<|assistant|><think>"),
            "{prompt:?}"
        );
    }

    #[test]
    fn effort_words_and_requests_for_no_thinking() {
        let plain = json!({"messages": [{"role": "user", "content": "q"}]});
        let mut off = plain.clone();
        off["enable_thinking"] = json!(false);
        for (body, asked, written) in [
            (&plain, Some("none"), "Low"),
            (&plain, Some("minimal"), "Low"),
            (&plain, Some("medium"), "High"),
            (&plain, Some("xhigh"), "High"),
            (&plain, Some("max"), "Max"),
            (&off, None, "Low"),
            (&off, Some("high"), "Low"),
        ] {
            let prompt = framed(body, false, asked).expect("it renders");
            let line = format!("Reasoning Effort: {written}<|user|>");
            assert!(prompt.contains(&line), "{body} {asked:?}: {prompt:?}");
        }
        let refused = framed(&plain, true, Some("extreme")).expect_err("an unknown word");
        assert!(refused.to_string().contains("extreme"), "{refused}");
    }

    /// No setting makes the server read a reply as starting outside `<think>`.
    #[test]
    fn a_request_for_no_thinking_still_reads_the_reply_inside_think() {
        let opts = Opts {
            port: 0,
            model_id: String::new(),
            think: false,
            arch: Arch::Glm5Next,
        };
        let body =
            json!({"messages": [{"role": "user", "content": "q"}], "enable_thinking": false});
        let tok = reference_tokenizer();
        let ask = ask_from(body.to_string().as_bytes(), &tok, &opts, 1 << 20).expect("accepted");
        assert!(ask.think);
    }

    #[test]
    fn a_tool_call_reply_reads_back_into_reasoning_prose_and_one_call() {
        let rb = read_back(&generated(REPLY), &ask_for(Arch::Glm5Next, true, "X"));
        assert_wx_reply(&rb, r#"{"city":"Paris","days":3}"#);
    }

    /// Fed every prefix, the stream only ever extends, and ends at the finished text.
    #[test]
    fn every_streamed_prefix_is_a_prefix_of_the_finished_text() {
        let ask = ask_for(Arch::Glm5Next, true, "X");
        let rb = read_back(&generated(REPLY), &ask);
        let mut sent = Streamed::default();
        for end in REPLY.char_indices().map(|(i, _)| i) {
            sent.advance(&REPLY[..end], &ask);
            assert!(
                rb.reasoning.starts_with(&sent.reasoning) && rb.prose.starts_with(&sent.content),
                "prefix {end}: {:?} {:?}",
                sent.reasoning,
                sent.content
            );
        }
        assert_eq!((sent.reasoning, sent.content), (rb.reasoning, rb.prose));
    }
}
