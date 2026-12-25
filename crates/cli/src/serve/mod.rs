//! OpenAI-compatible HTTP server (`--port`) — the shape llama-swap, Open WebUI and every
//! OpenAI client already speak, so rivoli becomes a swappable backend without a wrapper
//! process in front of it.
//!
//! **Hand-rolled HTTP/1.1 over `std::net`, no HTTP crate, no async runtime, one request at
//! a time.** That is not a shortcut around a missing feature: this engine decodes at ~3
//! tok/s on a GPU that CLAUDE.md requires be sole-tenant, so concurrency here could only
//! queue what the device already serialises. Every response carries `Connection: close` —
//! one request per connection — which removes the keep-alive state machine entirely and is
//! what a reverse proxy in front of us opens anyway.
//!
//! **This is an inference backend, not a chat product.** Open WebUI and the Hermes agent
//! already own the conversation surface; everything here exists to be called BY them. That
//! is why thinking and tool calling are expressed as the protocol fields those clients
//! already send and read — `enable_thinking`/`reasoning_content`, `tools`/`tool_calls` —
//! and nothing here renders, orchestrates or loops.
//!
//! **Almost nothing here is model-shaped, and the exception is named.** The engine arrives as
//! `rivoli_engine::Engine`, the one seam, and every architecture-specific decision — which
//! kernels, which KV layout, whether speculative decode exists — is on the far side of it.
//! There is not one `#[cfg]` in this module for the same reason `main.rs` has none: `Engine`
//! is a type in the featureless build too (an uninhabited one), so this whole subtree
//! compiles, lints and runs its tests under a plain `cargo test --workspace`. All still true.
//!
//! > **AMENDED 2026-08-17 (M11b).** This said "Nothing here is model-shaped", and that had
//! > stopped being true in the worst way: with no architecture here, **every** request was
//! > framed with GLM's template and read back with GLM's markers, Glimmer's included. Framing
//! > cannot go behind the seam (a template is a property of the CHECKPOINT), so [`Opts::arch`]
//! > carries it and **two exhaustive matches, one function each** decide it: [`frame_prompt`] in
//! > and [`split_channels`] out. Another model's turn markers put it outside its turn structure,
//! > where its stop ids are unreachable — the failure behind the old tree's 56-run retraction.
//!
//! Split by cohesion:
//! - [`http`] — the HTTP/1.1 and SSE wire format, generic over `BufRead`/`Write`.
//! - [`glimmer`] / [`inkling`] / [`v41`] / [`glm53`] — each model's own request framing and reply channels,
//!   cut by MODEL (Glimmer's pair left `oai` at M11b, over the 800-line soft cap).
//! - [`oai`] — the OpenAI chat-completion semantics: `messages` → template turns, tool-call
//!   parsing, think splitting, streaming deltas. Pure functions, and where the tests are.
//! - [`reply`] — the reply half of a request: the SSE decode loop, the stream epilogue, the
//!   JSON body and the per-request log line.
//! - [`chatml`] — the segment-framed ChatML prompt, and its finished reply read whole by
//!   `chatml_reply::parse_reply`.
//! - this file — the socket loop, request parsing and framing.
//!
//! Deliberately absent, so nobody goes looking:
//! - **Sampling.** The engine is greedy argmax and every number in `docs/measurement/` is
//!   measured that way. `temperature`/`top_p` are accepted and IGNORED with one warning per
//!   process — dropping them silently would leave a client believing its own determinism story.
//! - **Forcing a call.** `tool_choice` accepts `"auto"` and `"none"` (which drops the
//!   declarations, genuinely preventing calls) and REFUSES `"required"` or a named function:
//!   answering prose to a client that demanded a call would look like compliance.
//! - **`/v1/completions`.** A raw prompt leaves the model outside an assistant turn, where its
//!   EOS ids are unreachable — see `Tokenizer::encode_chat`. That endpoint would serve the
//!   failure mode by construction.
//! - **Auth, TLS, batching, multi-model.** llama-swap owns model swapping and fronting;
//!   the bind is loopback-only.
//!
//! The context window is fixed at startup (`--ctx`): the KV slabs are allocated once, in
//! `Engine::open`, so a request that will not fit is a 400 rather than a reallocation. The
//! ceiling is read back from the engine (`Engine::max_ctx`) rather than carried here a
//! second time — see that method for why a copy would be free to drift.

mod chatml;
mod glimmer;
mod glm53;
mod http;
mod inkling;
mod oai;
mod qwen;
mod reply;
mod tool_calls;
mod v41;

/// `--bench` frames its one-turn prompt through these: one renderer per template rather than a
/// second copy of each one's options in `bench.rs`.
pub(crate) use {
    chatml::chatml_prompt, glimmer::glimmer_prompt, glm53::glm53_prompt, inkling::inkling_prompt,
    oai::TemplateArgs, qwen::qwen_prompt,
};

use anyhow::{Context, Result, ensure};
use reply::{finish, read_generation, report, stream_decode};
use rivoli_artifact::tokenizer::{ChatOpts, Tokenizer, segment::Segment};
use rivoli_core::legality::Arch;
use rivoli_engine::{Engine, GenSpec};
use serde_json::{Value, json};
use std::io::{BufReader, Write};
use std::net::TcpStream;
use std::time::Duration;

pub struct Opts {
    pub port: u16,
    /// Reported back as `model` when the request does not name one.
    pub model_id: String,
    /// `--think`: reason before answering unless the request says otherwise. Why the
    /// default inverts the checkpoint's is `ChatOpts::thinking`'s argument — one home.
    pub think: bool,
    /// **Which chat template frames a request and reads its reply back** — the one
    /// architecture-shaped fact this module carries. See the header's dated amendment.
    ///
    /// An `Arch` rather than a pair of closures: `rivoli_core::legality` already owns the
    /// enum, both matches below are EXHAUSTIVE, and a fifth architecture is then a compile
    /// error rather than whichever arm someone wrote first. That exhaustiveness is the whole
    /// value — an `if arch == MuseGlimmer { … } else { …GLM… }` would have left DeepSeek-V4
    /// silently framed with GLM's markers, which is what this field exists to stop.
    pub arch: Arch,
}

// NOTE on what `Opts` does NOT carry: the reference server passed `mtp`/`mtp_min_conf` to every
// decode, but `GenSpec` has no speculative knob and `rivoli_core::legality` refuses `--mtp`
// everywhere it could matter. A field kept against the day it returns would be a second
// authority on whether speculative decode exists, and the seam is the first.

/// Token budget when a request names none. OpenAI's own default is "until the context runs
/// out", which at this engine's speed is a ~45-minute answer to a client asking a question.
const DEFAULT_MAX_TOKENS: usize = 512;

/// A client that connects and then says nothing — or stops reading mid-stream — must
/// not be able to wedge a single-threaded server.
const CLIENT_TIMEOUT: Duration = Duration::from_secs(30);

/// Everything a request handler needs from the process. The three travel together (`handle`,
/// `chat` and `parse_ask` had spelled the same list out separately), which keeps `&mut Engine`
/// where it belongs: threaded through, never cloned, exactly one live borrow at a time.
struct Ctx<'a, 'e> {
    engine: &'a mut Engine<'e>,
    tok: &'a Tokenizer,
    opts: &'a Opts,
}

/// Serve until killed. llama-swap owns the process lifetime — it spawns on demand and
/// kills on TTL — so there is no shutdown endpoint and no graceful drain to write.
///
/// The accept is BLOCKING. The reference server polled with a 100 ms nap only to beat a wedge
/// watchdog from the idle loop (an idle server generates no tokens and would read as hung). This
/// tree has no watchdog, so the poll would be a spin with nothing to feed.
pub fn serve(engine: &mut Engine<'_>, tok: &Tokenizer, opts: &Opts) -> Result<()> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", opts.port))
        .with_context(|| format!("bind 127.0.0.1:{}", opts.port))?;
    // Logged only once the pin and the KV slabs are built, so the port opening IS the
    // readiness signal: llama-swap's health check gets connection-refused until then,
    // which it treats as "not up yet" exactly as it does for llama.cpp. Pin build is
    // ~1 minute, so its `healthCheckTimeout` has to clear that.
    tracing::info!(
        "serving on http://127.0.0.1:{} — POST /v1/chat/completions, GET /v1/models, \
         GET /health | ctx {} tokens, model id {:?}",
        opts.port,
        engine.max_ctx(),
        opts.model_id,
    );
    loop {
        let (sock, _) = listener.accept().context("accept")?;
        sock.set_read_timeout(Some(CLIENT_TIMEOUT))?;
        sock.set_write_timeout(Some(CLIENT_TIMEOUT))?;
        // Nagle would hold a one-token SSE frame back waiting for company, which is
        // precisely the latency streaming exists to remove.
        sock.set_nodelay(true)?;
        // A per-request failure is the CLIENT's problem, never the server's: log it and
        // keep the (~1 minute to rebuild) engine alive.
        let mut cx = Ctx { engine, tok, opts };
        if let Err(e) = handle(&sock, &mut cx) {
            tracing::warn!("request failed: {e:#}");
        }
    }
}

fn handle(sock: &TcpStream, cx: &mut Ctx<'_, '_>) -> Result<()> {
    let mut r = BufReader::new(sock);
    let Some(req) = http::read_req(&mut r)? else {
        return Ok(()); // bare connect, no request
    };
    let mut w = sock;
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => http::send_json(&mut w, 200, &json!({"status": "ok"})),
        ("GET", "/v1/models") => http::send_json(
            &mut w,
            200,
            &json!({"object": "list", "data": [{
                "id": cx.opts.model_id, "object": "model",
                "created": oai::now_secs(), "owned_by": "rivoli",
            }]}),
        ),
        ("POST", "/v1/chat/completions") => chat(&mut w, &req.body, cx),
        _ => {
            let msg = format!("no route {} {}", req.method, req.path);
            http::send_json(&mut w, 404, &oai::err_body(&msg))
        }
    }
}

/// What the request asked for, once it is known to be answerable, plus the identity the
/// reply carries. One bundle rather than a parameter list threaded through both arms.
struct Ask {
    prompt_ids: Vec<u32>,
    ngen: usize,
    stream: bool,
    /// Whether the prompt left `<think>` open, which on GLM's framing is the only way to
    /// know how to read the generation back — see `oai::split_think`. Inert on Glimmer, whose
    /// channels are named in the generated text (`oai::split_glimmer`). Read off the prompt's
    /// own ids where the framing allows it ([`Framing::reply_think`]).
    think: bool,
    /// Which template framed this request, carried so the reply is read back with the SAME
    /// one. On `Ask` rather than threaded through `reply`'s `stream_epilogue`/`json_reply`/the streaming
    /// closure, because it is a property OF THE REQUEST that the reader needs, exactly like
    /// `think` beside it — and because the mismatch this prevents is silent: a Glimmer reply
    /// read with GLM's markers yields an empty `content` or leaks `to=user<|message|>` to the
    /// user's screen. A [`Framing`] rather than the `Arch`, so the readers match on templates
    /// and the architecture grouping is stated once, in [`Framing::of`].
    framing: Framing,
    /// The request's `tools` as [`tool_declarations`] leaves them, kept for the reader: the
    /// member's parser types each argument by the named tool's parameter schema
    /// (`qwen4_detector.py:69-72` returns a `string`-typed `75001` as text), so the schemas must
    /// outlive the parsed body.
    tools: Option<Value>,
    /// Who is answering — see [`oai::Completion`] for why the three fields travel together.
    who: oai::Completion,
}

impl Ask {
    /// The decode arguments, in ONE place: the two arms below differ only in the per-token
    /// callback (stream an SSE delta, or do nothing until the end), and a second copy of
    /// the list is where a future knob would go missing from one arm.
    fn spec<'s>(&'s self, tok: &'s Tokenizer) -> GenSpec<'s> {
        GenSpec {
            prompt: &self.prompt_ids,
            ngen: self.ngen,
            eos: &tok.eos,
            progress: false,
        }
    }
}

/// `tools`, as the request's `tool_choice` leaves them — `None` when the client asked for
/// no calls at all.
///
/// `tool_choice` is accepted only in the forms this can honour. `"none"` is honoured by
/// dropping the declarations, which genuinely prevents calls; `"required"` is refused
/// rather than faked, because nothing here can force the model's hand and a client that
/// asked for a guaranteed call must not get prose that looks like compliance.
fn tool_declarations(body: &Value) -> Result<Option<&Value>> {
    // One match over the whole value: the string form, the object form (naming a
    // function), and anything else (a number, an array) all land in an arm — the old
    // two-check shape silently ignored the last group (review 2026-08-16).
    let none = match body.get("tool_choice") {
        None => false,
        Some(Value::String(s)) if s == "auto" => false,
        Some(Value::String(s)) if s == "none" => true,
        Some(other) => anyhow::bail!(
            "`tool_choice` {other} is not supported — this server can do \"auto\" or \
             \"none\"; it cannot force a call"
        ),
    };
    Ok(body.get("tools").filter(|_| !none))
}

/// Whether to reason first, and at what stated effort.
///
/// The request wins, the server's `--think` is the default, and the checkpoint template's
/// own default (on) is deliberately not inherited — see [`Opts`]. `reasoning_effort:
/// "none"` is how OpenAI clients say "don't", so honour that too.
fn thinking_mode(body: &Value, default: bool) -> (bool, Option<&str>) {
    let effort = body.get("reasoning_effort").and_then(Value::as_str);
    let think = match body.get("enable_thinking").and_then(Value::as_bool) {
        Some(t) => t,
        None => match effort {
            Some("none") => false,
            Some(_) => true,
            None => default,
        },
    };
    (think, effort)
}

/// Frame one request in the CHECKPOINT's own chat template.
///
/// **Exhaustive, and the arms differ in SHAPE rather than in a parameter.** GLM flattens
/// `messages` into `(role, content)` turns and builds a token-ID list; Muse Glimmer renders
/// the raw array to a STRING, because its template reads seven optional per-message fields
/// (`tool_calls`, `reasoning_content`, `recipient`, `end_turn`, `name`, `tool_call_id`,
/// content-as-parts) that a flattened turn has already discarded.
///
/// **`messages_to_turns` runs on BOTH arms, and on the Glimmer one only for its refusals** —
/// its flattened output is discarded there. Named because "called for side effects" deserves
/// to be: it refuses a `messages` that is absent, not an array, or empty; a role outside
/// `system|developer|user|assistant|tool`; and a `tool_calls` entry with no `function.name`.
/// The first two are exactly the holes Glimmer's no-`else` role chain leaves open — an
/// unrecognised role renders as NOTHING there. The third is STRICTER than Glimmer's template,
/// which renders a nameless call as `to=`: a 400 naming the message index beats a prompt
/// teaching the model that nameless calls are normal.
///
/// Returns the [`Framing`] it used beside the ids: the pairing with [`split_channels`] is then
/// carried by a value, not by two matches that must agree.
fn frame_prompt(
    body: &Value,
    tok: &Tokenizer,
    arch: Arch,
    args: TemplateArgs<'_>,
) -> Result<(Vec<u32>, Framing)> {
    let turns = oai::messages_to_turns(body)?;
    let framing = Framing::of(arch);
    let ids = match prompt_text(body, framing, args)? {
        Rendered::Text(text) => tok.encode(&text),
        Rendered::Marked(prompt) => tok.encode_prompt(&prompt),
        Rendered::Segments(segments) => tok.encode_segments(&segments),
        Rendered::GlmTurns => tok.encode_chat_turns(
            &turns
                .iter()
                .map(|(r, c)| (r.as_str(), c.as_str()))
                .collect::<Vec<_>>(),
            &ChatOpts {
                thinking: args.think,
                reasoning_effort: args.effort,
                tools: args.tools,
            },
        ),
    }?;
    Ok((ids, framing))
}

/// A request in its template, short of the tokenizer.
enum Rendered {
    /// Tokenized whole, control spellings recognised throughout.
    Text(String),
    /// Tokenized piece by piece, control spellings recognised only in the template's own pieces.
    Segments(Vec<Segment>),
    /// V4.1's, which marks the bytes that are control tokens.
    Marked(rivoli_artifact::v4_encoding::Prompt),
    /// GLM's framing, which is built as ids and so is [`frame_prompt`]'s.
    GlmTurns,
}

/// The request rendered by its template.
fn prompt_text(body: &Value, framing: Framing, args: TemplateArgs<'_>) -> Result<Rendered> {
    match framing {
        Framing::Glimmer => glimmer::glimmer_prompt(
            body,
            args.think_effort(),
            &rivoli_artifact::glimmer_encoding::utc_date(std::time::SystemTime::now()),
        )
        .map(Rendered::Text),
        Framing::V41 => v41::v41_prompt(body, args).map(Rendered::Marked),
        Framing::GlmChat => Ok(Rendered::GlmTurns),
        Framing::Glm53 => glm53::glm53_prompt(body, args).map(Rendered::Text),
        // Qwen renders its OWN template (`qwen_encoding::render`) rather than falling into the
        // GLM group above: its `chat_template.jinja` carries a `reasoning_effort` axis and its
        // own tool-call markup, so the GLM renderer would frame the wrong turns.
        Framing::Qwen => qwen::qwen_prompt(body, args).map(Rendered::Text),
        Framing::Qwen4Moe => chatml::chatml_prompt(body, args).map(Rendered::Segments),
        // Inkling 2 Mini (S5, 2026-11-24): its own OpenAI-body renderer, which quotes the
        // checkpoint's `reasoning_effort` axis rather than collapsing it into a boolean — the
        // provider field `reasoning_effort` is passed through verbatim by `thinking_mode`.
        Framing::Inkling => inkling::inkling_prompt(body, args.think_effort()).map(Rendered::Text),
    }
}

/// **Which chat template frames a request and reads its reply back**, resolved from the
/// architecture ONCE, by [`Framing::of`], and carried on [`Ask`] so [`split_channels`] and
/// `reply::read_back` read the reply with the template [`frame_prompt`] framed it in. The
/// matches used to repeat the architecture grouping each; now none of them names an
/// architecture.
///
/// Which architectures take which template is the data in [`Framing::of`]'s exhaustive match
/// (GLM's template serves three), so a new architecture is a compile error there until it states
/// its framing.
#[derive(Clone, Copy, Debug)]
enum Framing {
    /// GLM's `[gMASK] <sop>` turns, built as a token-ID list; read back by `oai::split_think`.
    GlmChat,
    /// GLM-5.3-Flash's own template, not GLM-5.2's ([`glm53`]); every reply starts in `<think>`.
    Glm53,
    /// Muse Glimmer's `<|start|>…<|message|>…<|eot|>` string; read back by `split_glimmer`.
    Glimmer,
    /// Inkling 2's `<|message_model|><|content_*|>` string; read back by `split_inkling`.
    Inkling,
    /// Qwen's `<|im_start|>` string with `<think>` channels and `<function=…>` tool calls.
    Qwen,
    /// Qwen4-35B-A3B's `encoding_qwen4.py` framing: its own variant so no match hands it the
    /// sibling's renderer or reader by grouping. Read back at text level (D8, the plan's §5,
    /// ruled 2026-12-14) by its own parser, `chatml_reply::parse_reply`, through [`chatml`].
    Qwen4Moe,
    /// V4.1's dialect of the V4 encoder; read back by `split_v41` and its DSML tool calls.
    V41,
}

impl Framing {
    fn of(arch: Arch) -> Self {
        match arch {
            Arch::MuseGlimmer => Self::Glimmer,
            // **Kimi-K3 takes GLM's framing as a KNOWN GAP, not a decision**: K3 ships no
            // template and `main` refuses `--port` for it. Closing it needs its own id-pinned
            // comparison, as Glimmer's did.
            Arch::GlmMoeDsa | Arch::KimiK3 => Self::GlmChat,
            // V4.1 closed its gap 2026-12-09 ([`v41`], over `rivoli_artifact::v4_encoding`).
            Arch::V41 => Self::V41,
            Arch::QwenFlashNext => Self::Qwen,
            Arch::Qwen4Moe => Self::Qwen4Moe,
            // **BOTH members (S6, 2026-11-25).** The two checkpoints ship a byte-identical
            // `chat_template.jinja` (asserted by `inkling_pins.rs`), so one renderer and one
            // splitter serve both.
            Arch::Inkling2Loop | Arch::Inkling2 => Self::Inkling,
            Arch::Glm5Next => Self::Glm53,
        }
    }

    /// Whether the reply is read as starting inside `<think>`: the request's `requested` flag,
    /// except where the prompt's tail says it outright. The member's renderer closes the block
    /// at effort `off` whatever `enable_thinking` asked (`encoding_qwen4.py:309-316`), so its
    /// readers take what the prompt ended with ([`chatml::leaves_think_open`]). GLM-5.3-Flash's
    /// template has no way to close it, so its replies always start inside.
    fn reply_think(self, tok: &Tokenizer, prompt: &[u32], requested: bool) -> Result<bool> {
        match self {
            Self::Qwen4Moe => chatml::leaves_think_open(tok, prompt),
            Self::Glm53 => Ok(true),
            Self::GlmChat | Self::Glimmer | Self::Inkling | Self::Qwen | Self::V41 => Ok(requested),
        }
    }
}

/// Split a generation into `(reasoning, content)` using the CHECKPOINT's own channel marking.
///
/// Feeds `reply::ReadBack`, which then asks the tool-call question on top.
///
/// The mirror of [`frame_prompt`], and it has to be: a reply framed with one model's markers
/// and read with another's yields either an empty `content` (the split looks for a `</think>`
/// that is not there and calls everything reasoning) or one that leaks raw
/// `to=user<|message|>` into the user's screen. Wiring the request half alone was written and
/// then REVERTED during M11b for exactly that reason; the two halves land together or not
/// at all.
///
/// **`complete` is the parameter the P0 was made of.** `false` comes from `stream_decode`,
/// once per generated token, on a PREFIX; `true` from `reply::read_back`, once, on the finished
/// text. `oai::split_glimmer`'s doc carries why a prefix must not take the whole-text fallback
/// — it streamed the raw turn header and then wedged the channel for the rest of the request.
///
/// Owned `String`s rather than `&str` slices, because Glimmer's channels are interleaved turns
/// that must be concatenated while GLM's are one span each. That is an allocation per token in
/// the streaming arm — on a path that already re-decodes the whole prefix at a few tok/s, which
/// is the measurement that makes it not worth avoiding.
fn split_channels(text: &str, ask: &Ask, complete: bool) -> (String, String) {
    match ask.framing {
        Framing::Glimmer => glimmer::split_glimmer(text, complete),
        Framing::V41 => v41::split_v41(text, ask.think, complete),
        Framing::Glm53 => glm53::split(text),
        // Qwen's template closes reasoning with GLM's `</think>`, so one reader serves both.
        Framing::GlmChat | Framing::Qwen => {
            let (r, c) = oai::split_think(text, ask.think);
            (r.to_string(), c.to_string())
        }
        // The OTHER half of the framing pair (S5, 2026-11-24): `inkling_prompt` renders
        // `<|message_model|><|content_thinking|>…` and `split_inkling` reads exactly those
        // markers back. Wiring one without the other is the M11b revert this pair prevents.
        Framing::Inkling => inkling::split_inkling(text, complete),
        // The member's channels split where its parser splits them, so the stream says what the
        // finished read says.
        Framing::Qwen4Moe => chatml::split(text, ask.think, complete),
    }
}

fn parse_ask(body: &[u8], cx: &Ctx<'_, '_>) -> Result<Ask> {
    ask_from(body, cx.tok, cx.opts, cx.engine.max_ctx())
}

/// [`parse_ask`] given the context window rather than the engine that owns it: the request's
/// whole reading, callable without a device (`Engine` is uninhabited in the deviceless build).
fn ask_from(body: &[u8], tok: &Tokenizer, opts: &Opts, max_ctx: usize) -> Result<Ask> {
    let body: Value = serde_json::from_slice(body).context("body is not JSON")?;
    let tools = tool_declarations(&body)?;
    let (think, effort) = thinking_mode(&body, opts.think);
    let (prompt_ids, framing) = frame_prompt(
        &body,
        tok,
        opts.arch,
        TemplateArgs {
            tools,
            think,
            effort,
        },
    )?;
    let asked = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .map_or(DEFAULT_MAX_TOKENS, |n| n as usize);
    // The decode loop decides token T before checking the budget, so 0 would come back
    // as one token labelled `finish_reason: "length"` — a reply the client asked not to
    // get. Refused as a 400 instead (review 2026-08-16).
    ensure!(asked >= 1, "max_tokens must be at least 1, got {asked}");
    if body.get("temperature").is_some() || body.get("top_p").is_some() {
        warn_sampling_ignored();
    }
    let created = oai::now_secs();
    Ok(Ask {
        ngen: asked.min(room_for(prompt_ids.len(), max_ctx)?),
        stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
        think: framing.reply_think(tok, &prompt_ids, think)?,
        prompt_ids,
        framing,
        tools: tools.cloned(),
        who: oai::Completion {
            id: format!("chatcmpl-{created}"),
            created,
            model: body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(&opts.model_id)
                .to_string(),
        },
    })
}

/// How many tokens are left to generate after a prompt of `prompt` tokens.
///
/// One slot beyond the prompt for the token the last forward produces; `forward` refuses
/// `pos >= max_ctx`, so this bound is the server's half of that contract. A conversation
/// that does not fit is refused here — the KV slabs were allocated once, at startup, and
/// there is nothing to grow.
fn room_for(prompt: usize, max_ctx: usize) -> Result<usize> {
    max_ctx
        .checked_sub(prompt + 1)
        .filter(|r| *r > 0)
        .with_context(|| {
            format!(
                "prompt is {prompt} tokens and this server was started with --ctx \
                 {max_ctx}; restart it with a larger --ctx, or send a shorter conversation"
            )
        })
}

/// Once per process, not once per request: a chat UI sends `temperature` on every turn
/// and the warning would drown the decode log it shares.
fn warn_sampling_ignored() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            "`temperature`/`top_p` are IGNORED — this engine decodes greedy argmax, which \
             is what every published number is measured against. Output is deterministic \
             no matter what the client asks for."
        );
    });
}

fn chat(w: &mut impl Write, body: &[u8], cx: &mut Ctx<'_, '_>) -> Result<()> {
    let tok = cx.tok;
    let ask = match parse_ask(body, cx) {
        Ok(a) => a,
        Err(e) => return http::send_json(w, 400, &oai::err_body(&format!("{e:#}"))),
    };
    tracing::info!(
        "chat: {} prompt tokens, up to {} generated, stream={}, thinking={}",
        ask.prompt_ids.len(),
        ask.ngen,
        ask.stream,
        ask.think
    );
    let t0 = std::time::Instant::now();
    let (out, hung_up) = match ask.stream {
        true => stream_decode(w, cx, &ask)?,
        false => (cx.engine.generate(ask.spec(tok), &mut |_| true)?, false),
    };
    let (text, rb) = read_generation(tok, &out.ids, &ask)?;
    report(&out, &text, t0.elapsed().as_secs_f64(), hung_up);
    // Nothing more to say to a socket that stopped reading, and the prose already went out
    // chunk by chunk.
    if hung_up {
        return Ok(());
    }
    finish(w, &ask, &rb, out.ids.len())
}

#[cfg(test)]
mod tests {
    // As in `main.rs`'s module: `expect_used` only, so every panic below still names what it
    // expected. `unwrap_used` stays denied.
    #![allow(clippy::expect_used)]

    use super::reply::{Generation, ReadBack, read_back};
    use super::*;

    pub(super) fn ask_for(arch: Arch, think: bool, id: &str) -> Ask {
        Ask {
            prompt_ids: vec![],
            ngen: 1,
            stream: false,
            think,
            framing: Framing::of(arch),
            tools: None,
            who: oai::Completion {
                id: id.to_string(),
                created: 0,
                model: String::new(),
            },
        }
    }

    /// A request with a `developer` turn, a user turn and the one tool `wx`.
    pub(super) fn wx_request() -> Value {
        json!({
            "messages": [{"role": "developer", "content": "S"}, {"role": "user", "content": "q"}],
            "tools": [{"type": "function", "function": {"name": "wx", "parameters": {}}}],
        })
    }

    /// A reply that reasoned `plan`, said `Let me look.` and called `wx` once, as completion `X`.
    pub(super) fn assert_wx_reply(rb: &ReadBack, arguments: &str) {
        assert_eq!(
            (rb.reasoning.as_str(), rb.prose.as_str()),
            ("plan", "Let me look.")
        );
        let call = json!({"id": "call_X_0", "type": "function", "function": {
            "name": "wx", "arguments": arguments}});
        assert_eq!(rb.calls, vec![call]);
    }

    /// A finished generation whose strict decode, where its framing asks for one, succeeded.
    pub(super) fn generated(text: &str) -> Generation {
        Generation {
            text: text.to_string(),
            undecodable: None,
        }
    }

    /// **The arch DISPATCH, which is the pairing the M11b revert was about.**
    ///
    /// Both leaves are gated in `oai` — `split_glimmer` by six cases plus a prefix-monotonicity
    /// sweep, `split_think` by its own test — and until this existed the `match` that pairs a
    /// request's framing with its reply's reader was not. That is precisely the seam that
    /// failed: the reverted draft framed Glimmer requests with Glimmer's template and read the
    /// replies back with GLM's, and every leaf test stayed green while doing it.
    ///
    /// One text, both arms, opposite answers. Glimmer's markers are inert to `split_think`
    /// (it hunts `</think>`), so a mis-wired dispatch shows up as the raw turn header reaching
    /// `content` — exactly what a user would have seen.
    #[test]
    fn the_reply_is_read_back_with_the_same_template_that_framed_it() {
        let reply = " to=user<|message|>hi<|eot|>";
        let split = |arch| split_channels(reply, &ask_for(arch, true, ""), true);
        for (arch, want, why) in [
            (
                Arch::MuseGlimmer,
                (String::new(), "hi".to_string()),
                "the Glimmer arm must strip the turn markers",
            ),
            (
                Arch::GlmMoeDsa,
                (reply.to_string(), String::new()),
                "the GLM arm must be left alone; if this ever equals the Glimmer answer, the \
                 dispatch has collapsed and nothing else here would notice",
            ),
            (
                Arch::QwenFlashNext,
                (reply.to_string(), String::new()),
                "the Qwen arm must split `<think>` channels identically to GLM",
            ),
        ] {
            assert_eq!(split(arch), want, "{why}");
        }
    }

    /// **The Inkling round trip (S5 for Mini, S6 for Small).** A reply in Inkling's own channel
    /// markers — the pair `inkling_prompt` frames and `split_inkling` reads — must come back as
    /// (thinking, content), with no marker text in either. A dispatch wired to GLM's `</think>`
    /// reader would put the whole string in `reasoning` and leave `content` empty.
    #[test]
    fn inkling_mini_and_small_share_the_same_channel_splitter() {
        let mini_reply = "<|message_model|><|content_thinking|>plan<|end_message|>\
                          <|message_model|><|content_text|>hi<|end_message|>";
        let (reasoning, content) =
            split_channels(mini_reply, &ask_for(Arch::Inkling2Loop, true, ""), true);
        assert_eq!(
            (reasoning.trim(), content.trim()),
            ("plan", "hi"),
            "the Mini arm must read its thinking and content channels without leaking markers"
        );
        assert_eq!(
            split_channels(mini_reply, &ask_for(Arch::Inkling2, true, ""), true),
            (reasoning, content),
            "Small must read its channels exactly as Mini does — one template, one splitter"
        );
    }

    #[test]
    fn read_back_dispatches_qwen_tool_calls_to_the_qwen_parser() {
        let qwen_ask = ask_for(Arch::QwenFlashNext, false, "D");
        let qwen_reply = "<tool_call>\n<function=wx>\n<parameter=city>\nParis\n</parameter>\n\
                          </function>\n</tool_call>";
        let rb = read_back(&generated(qwen_reply), &qwen_ask);
        assert_eq!(
            (
                rb.prose.as_str(),
                rb.calls.len(),
                rb.calls[0]["function"]["name"].as_str(),
                rb.calls[0]["function"]["arguments"].as_str(),
            ),
            ("", 1, Some("wx"), Some(r#"{"city":"Paris"}"#)),
        );

        // GLM `<arg_key>` markup is refused on the Qwen arm rather than returning XML as the name.
        let glm_reply =
            "<tool_call>wx<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>";
        let rb_bad = read_back(&generated(glm_reply), &qwen_ask);
        assert_eq!(
            (rb_bad.calls.is_empty(), rb_bad.prose.as_str()),
            (true, glm_reply)
        );
    }

    /// The ceiling contract, stated on the arithmetic rather than on a socket: one slot is
    /// reserved beyond the prompt for the token the last forward produces, and a prompt
    /// that leaves no room is an error (which `chat` turns into a 400) rather than a
    /// silently truncated conversation.
    #[test]
    fn room_leaves_one_slot_for_the_last_forward() {
        assert_eq!(room_for(10, 100).ok(), Some(89));
        // Exactly one slot short of the ceiling: no room to generate anything.
        for prompt in [99, 100, 4096] {
            assert!(
                room_for(prompt, 100).is_err(),
                "prompt {prompt} must not fit in 100"
            );
        }
    }

    /// The refusal names both numbers, because "restart with a larger --ctx" is only
    /// actionable if the operator can see by how much.
    #[test]
    fn an_over_long_prompt_says_what_it_was_and_what_the_ceiling_is() {
        let e = match room_for(9000, 4096) {
            Ok(r) => panic!("9000 tokens fit in 4096? room {r}"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("9000") && e.contains("4096"), "{e}");
    }

    #[test]
    fn tool_choice_none_drops_the_declarations_and_required_is_refused() {
        let with_tools = json!({"tools": [{"type": "function"}]});
        assert!(tool_declarations(&with_tools).ok().flatten().is_some());
        let none = json!({"tools": [{"type": "function"}], "tool_choice": "none"});
        assert!(tool_declarations(&none).ok().flatten().is_none());
        // Refused, not faked: nothing here can force the model's hand.
        for bad in [
            json!({"tool_choice": "required"}),
            json!({"tool_choice": {"function": {"name": "wx"}}}),
        ] {
            assert!(tool_declarations(&bad).is_err(), "{bad} must be refused");
        }
    }

    /// The request outranks `--think` in BOTH directions, and `reasoning_effort` is the
    /// fallback channel for clients that do not know the vendor field.
    #[test]
    fn the_request_overrides_the_servers_think_default() {
        for (body, default, want) in [
            (json!({}), true, (true, None)),
            (json!({}), false, (false, None)),
            (json!({"enable_thinking": false}), true, (false, None)),
            (json!({"enable_thinking": true}), false, (true, None)),
            // `reasoning_effort` only decides when `enable_thinking` is absent.
            (
                json!({"reasoning_effort": "none"}),
                true,
                (false, Some("none")),
            ),
            (
                json!({"reasoning_effort": "high"}),
                false,
                (true, Some("high")),
            ),
            (
                json!({"enable_thinking": false, "reasoning_effort": "high"}),
                true,
                (false, Some("high")),
            ),
        ] {
            assert_eq!(
                thinking_mode(&body, default),
                want,
                "body={body} default={default}"
            );
        }
    }
}
