//! The reply half of one request's lifecycle: the SSE decode loop, the stream epilogue, the JSON
//! body, and the per-request log line.

use super::{Ask, Ctx, Framing, chatml, glm53, http, oai, split_channels, tool_calls, v41};
use anyhow::{Result, bail};
use rivoli_artifact::tokenizer::Tokenizer;
use rivoli_engine::Decoded;
use serde_json::{Value, json};
use std::io::Write;

/// A finished generation, decoded once for the log line and for every reader.
pub(super) struct Generation {
    /// The whole generation as text: the strict decode where the framing's reader takes one and
    /// it succeeded, else the lossy decode.
    pub(super) text: String,
    /// Why the strict decode refused, for a framing whose reader requires one; `None` when it
    /// decoded or the reader takes the lossy text. The message rather than the error, because
    /// the reader is handed this generation by reference and re-raises it as its refusal.
    pub(super) undecodable: Option<String>,
}

impl Generation {
    /// Decode `ids` as `framing`'s reader reads them. The member's parser
    /// (`chatml_reply::parse_reply`) takes a strict decode: a reply whose bytes are not UTF-8 is
    /// a first-party refusal (`reply_not_strict_utf8`), not a reply with U+FFFD in it. The
    /// text-split readers take the lossy decode they have always taken.
    pub(super) fn decode(tok: &Tokenizer, ids: &[u32], framing: Framing) -> Result<Self> {
        let (text, undecodable) = match framing {
            Framing::Qwen4Moe => match tok.decode_strict(ids) {
                Ok(text) => (text, None),
                Err(e) => (tok.decode_all(ids)?, Some(format!("{e:#}"))),
            },
            Framing::GlmChat
            | Framing::Glm53
            | Framing::Glimmer
            | Framing::Inkling
            | Framing::Qwen
            | Framing::V41 => (tok.decode_all(ids)?, None),
        };
        Ok(Self { text, undecodable })
    }

    /// The text a strict reader parses, or the strict decode's refusal.
    pub(super) fn strict(&self) -> Result<&str> {
        match &self.undecodable {
            Some(refusal) => bail!("{refusal}"),
            None => Ok(&self.text),
        }
    }
}

/// The generation, read back the way the protocol reports it.
///
/// ONE reading per reply, which the streaming epilogue and the JSON body both answer from, so
/// the two cannot disagree about where the reasoning ended.
pub(super) struct ReadBack {
    /// Owned, not borrowed, since M11b: Glimmer's reasoning is CONCATENATED from however many
    /// `to=self` turns the model emitted, so there is no single slice of the generation to
    /// point at. GLM's one span pays a copy per reply on a path that spends seconds per token.
    pub(super) reasoning: String,
    pub(super) prose: String,
    pub(super) calls: Vec<Value>,
    /// Why the reply's parser refused it, when it did; `None` on every text-split framing,
    /// whose readers keep a block they cannot parse as prose rather than refuse. Why a refusal
    /// is answered rather than turned into an error is argued at `chatml::read_back`.
    pub(super) refusal: Option<String>,
}

impl ReadBack {
    /// The calls as a stream delta carries them: each with its `index`, as OpenAI's streamed
    /// tool-call shape keys them.
    pub(super) fn streamed_calls(&self) -> Vec<Value> {
        let indexed = self.calls.iter().enumerate().map(|(i, c)| {
            let mut c = c.clone();
            c["index"] = json!(i);
            c
        });
        indexed.collect()
    }
}

/// `chat`'s step from the generated ids to what it answers: the text for the log line and the
/// one [`ReadBack`] both arms reply from.
pub(super) fn read_generation(
    tok: &Tokenizer,
    ids: &[u32],
    ask: &Ask,
) -> Result<(String, ReadBack)> {
    let generation = Generation::decode(tok, ids, ask.framing)?;
    let rb = read_back(&generation, ask);
    Ok((generation.text, rb))
}

/// The generation read with the reader of the template that framed it.
pub(super) fn read_back(generation: &Generation, ask: &Ask) -> ReadBack {
    let parse_calls: fn(&str, &str) -> (String, Vec<Value>) = match ask.framing {
        // The member's reply is read whole, reasoning and prose included, by its own parser
        // (D8: text level), which departs from the sibling's on purpose: a schema-typed argument
        // and a malformed block's refusal, among the recorded first-party cases.
        Framing::Qwen4Moe => return chatml::read_back(generation, ask),
        // Read whole by its own parser too: it types arguments by the request's tool schemas.
        Framing::Glm53 => return glm53::read_back(generation, ask),
        Framing::Qwen => tool_calls::parse_qwen_tool_calls,
        Framing::V41 => v41::v41_tool_calls,
        // GLM's `<tool_call>name<arg_key>…</arg_key>` parser. Glimmer and Inkling withhold
        // `tools` from their templates (`glimmer::glimmer_prompt`, `inkling::inkling_prompt`), so
        // this finds nothing and passes prose through there.
        Framing::GlmChat | Framing::Glimmer | Framing::Inkling => tool_calls::parse_tool_calls,
    };
    let (reasoning, content) = split_channels(&generation.text, ask, true);
    let (prose, calls) = parse_calls(&content, &ask.who.id);
    ReadBack {
        reasoning,
        prose,
        calls,
        refusal: None,
    }
}

/// What the stream has sent on each channel so far.
#[derive(Default)]
pub(super) struct Streamed {
    pub(super) reasoning: String,
    pub(super) content: String,
}

impl Streamed {
    /// The deltas a decoded prefix `full` adds, each beside its field, with what was sent
    /// advanced past them. A partial marker at the prefix's end is held back until the next
    /// token settles it, so text after the generation's LAST token that is still held back is
    /// never sent: the finished read is not replayed into the stream.
    pub(super) fn advance(&mut self, full: &str, ask: &Ask) -> Vec<(&'static str, String)> {
        let (reasoning, content) = split_channels(full, ask, false);
        let mut deltas = Vec::new();
        for (field, sent, target) in [
            ("reasoning_content", &mut self.reasoning, reasoning.as_str()),
            // Prose only. Tool calls leave as one structured delta once the whole
            // reply is parseable — streaming their markup would hand the client
            // `<tool_call>` to render as text.
            (
                "content",
                &mut self.content,
                tool_calls::streamable(&content),
            ),
        ] {
            if let Some(d) = oai::delta(sent, target) {
                sent.push_str(d);
                deltas.push((field, d.to_string()));
            }
        }
        deltas
    }
}

/// Decode with an SSE delta per token, returning the generation and whether the client hung
/// up mid-stream.
pub(super) fn stream_decode(
    w: &mut impl Write,
    cx: &mut Ctx<'_, '_>,
    ask: &Ask,
) -> Result<(Decoded, bool)> {
    let tok = cx.tok;
    http::sse_head(w)?;
    http::sse(w, &ask.who.chunk(json!({"role": "assistant"}), None))?;
    // Decode the whole prefix each token and send what it added. O(n^2) over a
    // generation that arrives at ~3 tok/s, i.e. free — the alternative is an
    // incremental detokenizer, and `oai::delta` documents why that is the fiddly one.
    // ponytail: prefix re-decode; revisit only if generations get long AND fast.
    //
    // Two channels, because `</think>` moves text from one to the other: the token
    // that closes it can legitimately extend the reasoning AND start the content in
    // the same step, so both are checked every time rather than switching once.
    // `reasoning_content` is the field Open WebUI and the OpenAI-compatible
    // ecosystem already read for a collapsible thinking section.
    let mut acc = Vec::with_capacity(ask.ngen);
    let (mut sent, mut live) = (Streamed::default(), true);
    let mut on_tok = |t: u32| {
        acc.push(t);
        let Ok(full) = tok.decode_all(&acc) else {
            return true;
        };
        for (field, d) in sent.advance(&full, ask) {
            // A write failure IS the client hanging up. Stop the decode: the GPU is
            // sole tenant, so finishing a generation nobody will read is time stolen
            // from the next request.
            if http::sse(w, &ask.who.chunk(json!({ field: d }), None)).is_err() {
                live = false;
                break;
            }
        }
        live
    };
    let out = cx.engine.generate(ask.spec(tok), &mut on_tok)?;
    Ok((out, !live))
}

/// What a finished stream still owes the client: the tool calls, the stop reason, `[DONE]`.
///
/// It answers from the one [`ReadBack`] `chat` read, which the JSON body would answer from too.
fn stream_epilogue(w: &mut impl Write, ask: &Ask, rb: &ReadBack, generated: usize) -> Result<()> {
    // Tool calls go out whole rather than as fragments: the markup is only parseable once
    // closed, and OpenAI's streamed tool-call shape (per-call `index`, arguments assembled
    // across deltas) is a reassembly protocol a client is free to receive in one piece.
    if !rb.calls.is_empty() {
        let indexed = rb.streamed_calls();
        http::sse(w, &ask.who.chunk(json!({ "tool_calls": indexed }), None))?;
    }
    let reason = oai::stop_reason(&rb.calls, generated, ask.ngen);
    http::sse(w, &ask.who.chunk(json!({}), Some(reason)))?;
    http::sse_done(w)
}

fn json_reply(w: &mut impl Write, ask: &Ask, rb: &ReadBack, generated: usize) -> Result<()> {
    let mut message = json!({"role": "assistant", "content": rb.prose});
    // Only when there is some: a client that does not know the field should not have to
    // filter an empty one out of every non-thinking response.
    if !rb.reasoning.is_empty() {
        message["reasoning_content"] = json!(rb.reasoning);
    }
    if !rb.calls.is_empty() {
        // OpenAI pairs `tool_calls` with a null content, not an empty string — a client
        // that renders content unconditionally would otherwise print a blank message.
        if rb.prose.is_empty() {
            message["content"] = Value::Null;
        }
        message["tool_calls"] = json!(rb.calls);
    }
    let prompt = ask.prompt_ids.len();
    http::send_json(
        w,
        200,
        &json!({"id": ask.who.id, "object": "chat.completion", "created": ask.who.created,
                "model": ask.who.model,
                "choices": [{"index": 0,
                             "finish_reason": oai::stop_reason(&rb.calls, generated, ask.ngen),
                             "message": message}],
                "usage": {"prompt_tokens": prompt, "completion_tokens": generated,
                          "total_tokens": prompt + generated}}),
    )
}

/// The per-request log line, plus the one quality check server mode must not be allowed to
/// skip.
///
/// The repo's standing rule: a looped generation is not a slow generation, it is a broken
/// one, and it benchmarks FASTER because it re-routes to the same few experts. Server mode
/// must not be the one path that hides it.
pub(super) fn report(out: &Decoded, text: &str, wall_s: f64, hung_up: bool) {
    tracing::info!(
        "chat: {} tokens in {wall_s:.1}s ({:.2} tok/s), {} expert hits, {} misses{}",
        out.ids.len(),
        out.stats.tok_s,
        out.stats.hits,
        out.stats.misses,
        if hung_up { " (client hung up)" } else { "" },
    );
    let rep = rivoli_engine::telemetry::degeneracy::repetition_report(text);
    if rivoli_engine::telemetry::degeneracy::is_degenerate(&rep) {
        tracing::warn!(
            "STRUCTURALLY DEGENERATE response: one line repeats {}x and the distinct-word \
             ratio is {:.3} (healthy band 0.42-0.53)",
            rep.top_line,
            rep.distinct,
        );
    }
}

/// The reply to a socket that is still reading: the stream's epilogue or the JSON body, from
/// the one [`ReadBack`].
///
/// A reply its parser refused is logged here, once, with the parser's own message: the client
/// is answered with the text and no calls, so the operator's log is where a malformed call
/// shows up as malformed.
pub(super) fn finish(w: &mut impl Write, ask: &Ask, rb: &ReadBack, generated: usize) -> Result<()> {
    if let Some(e) = &rb.refusal {
        tracing::warn!("reply refused by its parser, answered as text with no tool calls: {e}");
    }
    match ask.stream {
        true => stream_epilogue(w, ask, rb, generated),
        false => json_reply(w, ask, rb, generated),
    }
}
