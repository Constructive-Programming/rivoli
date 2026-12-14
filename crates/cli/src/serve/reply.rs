//! The reply half of one request's lifecycle: the SSE decode loop, the stream epilogue, the JSON
//! body, and the per-request log line.

use super::{Ask, Ctx, http, oai, read_back, split_channels, tool_calls};
use anyhow::Result;
use rivoli_engine::Decoded;
use serde_json::{Value, json};
use std::io::Write;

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
    let (mut sent_r, mut sent_c, mut live) = (String::new(), String::new(), true);
    let mut on_tok = |t: u32| {
        acc.push(t);
        let Ok(full) = tok.decode_all(&acc) else {
            return true;
        };
        let (reasoning, content) = split_channels(&full, ask, false);
        for (field, sent, target) in [
            ("reasoning_content", &mut sent_r, reasoning.as_str()),
            // Prose only. Tool calls leave as one structured delta once the whole
            // reply is parseable — streaming their markup would hand the client
            // `<tool_call>` to render as text.
            ("content", &mut sent_c, tool_calls::streamable(&content)),
        ] {
            let Some(d) = oai::delta(sent, target) else {
                continue;
            };
            // A write failure IS the client hanging up. Stop the decode: the GPU is
            // sole tenant, so finishing a generation nobody will read is time stolen
            // from the next request.
            if http::sse(w, &ask.who.chunk(json!({ field: d }), None)).is_err() {
                live = false;
                break;
            }
            sent.push_str(d);
        }
        live
    };
    let out = cx.engine.generate(ask.spec(tok), &mut on_tok)?;
    Ok((out, !live))
}

/// What a finished stream still owes the client: the tool calls, the stop reason, `[DONE]`.
///
/// It takes the text `chat` decoded once, because the streaming arm used to decode the whole
/// generation a SECOND time to build it.
fn stream_epilogue(w: &mut impl Write, ask: &Ask, text: &str, generated: usize) -> Result<()> {
    let rb = read_back(text, ask);
    // Tool calls go out whole rather than as fragments: the markup is only parseable once
    // closed, and OpenAI's streamed tool-call shape (per-call `index`, arguments assembled
    // across deltas) is a reassembly protocol a client is free to receive in one piece.
    if !rb.calls.is_empty() {
        let indexed: Vec<Value> = rb
            .calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut c = c.clone();
                c["index"] = json!(i);
                c
            })
            .collect();
        http::sse(w, &ask.who.chunk(json!({ "tool_calls": indexed }), None))?;
    }
    let reason = oai::stop_reason(&rb.calls, generated, ask.ngen);
    http::sse(w, &ask.who.chunk(json!({}), Some(reason)))?;
    http::sse_done(w)
}

fn json_reply(w: &mut impl Write, ask: &Ask, text: &str, generated: usize) -> Result<()> {
    let rb = read_back(text, ask);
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

/// The reply to a socket that is still reading: the stream's epilogue or the JSON body.
pub(super) fn finish(w: &mut impl Write, ask: &Ask, text: &str, generated: usize) -> Result<()> {
    match ask.stream {
        true => stream_epilogue(w, ask, text, generated),
        false => json_reply(w, ask, text, generated),
    }
}
