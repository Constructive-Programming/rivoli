//! The `--bench` invocation: resolve the prompt, decode N tokens, report, and write the
//! `--dump-ids` record.
//!
//! **Split out of `main.rs` on 2026-08-16**, when `--ppl` pushed that file past the
//! 800-line soft cap the CLI's own build script warns at. The cut is the one the file
//! already had: `main` parses, sniffs and opens, and each of the three invocations owns
//! its own module — `serve`, `nll`, and now this.
//!
//! Moved verbatim EXCEPT the `RunInfo` + `export_decode` block at the end of `run_bench`,
//! which is new. It is worth saying why it is new: **`export_decode` had no caller at all
//! before this** (`git grep export_decode 264758c` finds the definition and a doc link,
//! nothing else), so the whole OTLP half of `telemetry` was exporting nothing — the same
//! "a profile nothing fills" trap `ProfileSummary`'s doc names, one level up. This is its
//! first caller.

use crate::{BENCH_PROMPT, args::Args, serve};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::chatml_segments::{ChatSegment, segments_to_ids};
use rivoli_artifact::tokenizer::Tokenizer;
use rivoli_core::legality::{ATTNS, Arch, MODES, name_in};
use rivoli_engine::{Engine, GenSpec};
use std::io::Write as _;

/// The `--bench` arm's fixed input, resolved before any weight is placed.
pub(crate) struct Bench<'a> {
    /// Printed back on stdout ahead of the completion, so the two read together.
    text: std::borrow::Cow<'a, str>,
    ids: Vec<u32>,
    ngen: usize,
}

/// Frame the bench prompt in the architecture's OWN chat template.
///
/// **The two encoders share no framing**, which is why this is a match and not a default:
/// GLM builds a token-ID list from ids looked up by name, DeepSeek-V4 builds a string with its
/// markers written out and then tokenizes it. Feeding a V4 checkpoint GLM's `[gMASK] <sop>`
/// prefix is not a near-miss — it is text the model never saw, and an instruct model outside
/// its turn structure does document continuation and never emits a stop token, which is the
/// failure that invalidated 56 benchmark runs in the old tree.
///
/// > **THE GLIMMER GAP IS CLOSED, M11b 2026-08-17.** This said: "Muse Glimmer takes GLM's
/// > framing here and that is a KNOWN GAP, not a decision. `rivoli_artifact::glimmer_encoding`
/// > exists and is not wired to this door; it predates this arm and is left exactly as it was,
/// > because changing it is a Glimmer change owed its own id-pinned comparison rather than a
/// > line inside a V4 port." The comparison exists now
/// > (`glimmer_template.rs::rendered_prompts_tokenize_to_the_vendored_ids`, 31/31 cases
/// > `render` → the shipped tokenizer → `apply_chat_template`'s own ids), so the arm is split
/// > and Glimmer renders its own template. **This CHANGES Glimmer bench ids**, which is why it
/// > is its own commit and why no fp8 A/B may straddle it.
pub(crate) fn frame_prompt(tok: &Tokenizer, arch: Arch, text: &str) -> Result<Vec<u32>> {
    match framing(arch, text)? {
        Framed::Text(s) => tok.encode(&s),
        Framed::Segments(segments) => segments_to_ids(tok, &segments),
        Framed::GlmChat => tok.encode_chat(text),
    }
}

/// What [`frame_prompt`] hands the tokenizer. GLM's encoder builds its markers itself, from ids
/// looked up by name, so only the other arms are a string or a segment list here.
enum Framed<'t> {
    /// Tokenized as-is: a rendered template, or the raw prompt.
    Text(std::borrow::Cow<'t, str>),
    /// Tokenized piece by piece, so a control spelling in the prompt stays text.
    Segments(Vec<ChatSegment>),
    GlmChat,
}

/// The architecture's own framing of `text`, short of the tokenizer — see [`frame_prompt`].
fn framing(arch: Arch, text: &str) -> Result<Framed<'_>> {
    use rivoli_artifact::glimmer_encoding;
    Ok(match arch {
        // **A STRING then tokenized, unlike GLM's id list** — Glimmer's template is a hand-port
        // that emits `<|start|>`/`<|message|>`/`<|eot|>` as literal text, and that those become
        // single ids is the shipped tokenizer's doing rather than this crate's. That dependency
        // is measured, not assumed: the id pin cited above runs `Tokenizer::encode` over
        // `render`'s bytes and compares against the ids `apply_chat_template` produced.
        //
        // **The date reaches the prompt, and the consequence is stated rather than dodged.**
        // The template's synthesised system block carries `Current date: YYYY-MM-DD.`, so a
        // Glimmer bench framed today and the same bench framed tomorrow differ in a handful of
        // ids. `utc_date`'s own doc puts that decision here — "the CLI, which is where 'what
        // day is it' is a legitimate question" — and the alternative, passing `""`, renders a
        // system block no reference renderer can produce. Prompt LENGTH is invariant (the date
        // is always ten characters), so tok/s is unaffected; what a recorded run must carry is
        // the DATE, which is why this arm logs it. Without that line a recorded Glimmer bench
        // is unreproducible for a reason nothing in its output names.
        //
        // **`think == false`, so the effort rendered is `"none"`, not the template's default
        // `"high"`.** Glimmer's Jinja has no thinking boolean — it always renders `Reasoning
        // strength: <s>.` — so a bench that said nothing would opt INTO maximal reasoning, and
        // `--bench N` would spend its whole budget in the `to=self` channel (review 2026-08-17).
        Arch::MuseGlimmer => {
            let date = glimmer_encoding::utc_date(std::time::SystemTime::now());
            tracing::info!("glimmer framing: own chat template, current_date {date}");
            Framed::Text(glimmer_text(text, &date)?.into())
        }
        Arch::GlmMoeDsa => Framed::GlmChat,
        // RAW, deliberately. This line inherited GLM's `encode_chat` until M9, which would
        // have fed a K3 checkpoint `[gMASK] <sop>` markers it never saw; a bench prompt is
        // document continuation, and raw encoding is the honest spelling of that.
        //
        // > **CORRECTED 2026-08-16.** This said "K3 ships no chat template in ANY tree
        // > (`convert_k3`'s header records it), so there is no 'its own framing' to render".
        // > Both halves were wrong. The checkpoint ships `encoding_k3.py`, a first-party XTML
        // > renderer, so a framing to render DOES exist — it is a `chat_template` that does
        // > not, which is the narrower true claim ([`crate::K3_PORT_HAS_NO_CHAT_ENCODING`]
        // > carries it). And the cross-reference was dangling: `convert_k3`'s module header
        // > records no such thing; the note lives beside its `AUX` list.
        Arch::KimiK3 => Framed::Text(text.into()),
        // Qwen's own template, with thinking off: `--bench N` is timing the decode, and a
        // reasoning block would spend the whole budget in the thinking channel — the Glimmer
        // arm above takes `reasoning_effort: Some("none")` for exactly that reason.
        Arch::QwenFlashNext => Framed::Text(
            serve::qwen_prompt(&one_turn(text), serve::TemplateArgs::default())?.into(),
        ),
        Arch::Qwen4Moe => Framed::Segments(chatml_segments(text)?),
        // RAW, on K3's argument: V4.1 ships a chat template (S6 owns its hand-port), but a
        // bench prompt is document continuation and raw encoding is the honest spelling of
        // that. Framing it in another model's markers would be the failure `frame_prompt`
        // exists to stop.
        Arch::V41 => Framed::Text(text.into()),
        // Inkling 2 Mini (S5, 2026-11-24): its own chat template, rendered as a STRING and
        // then tokenized — Glimmer's shape, not GLM's id list, and not V4's encoder. That the
        // markers become single ids is the shipped tokenizer's doing; feeding this checkpoint
        // any other model's turn markers is the failure `frame_prompt`'s header describes.
        //
        // `think == false` (effort `"none"`) on the Glimmer arm's argument above, not the
        // template's default `0.9`: `--bench N` is timing the decode, and a reasoning block
        // would spend the whole budget in the thinking channel.
        //
        // **BOTH members share it (S6, 2026-11-25).** Mini and Small ship the same text stack
        // and the same `chat_template.jinja` — `inkling_pins.rs` asserts the two files are
        // byte-identical — so one arm renders for both and there is no small-only framing to
        // get wrong.
        Arch::Inkling2Loop | Arch::Inkling2 => Framed::Text(inkling_text(text)?.into()),
    })
}

/// The bench prompt as the string Glimmer's arm tokenizes: one user turn through the serve
/// renderer, `think == false`. Split out so the test below pins the bytes without a tokenizer.
fn glimmer_text(text: &str, date: &str) -> Result<String> {
    serve::glimmer_prompt(&one_turn(text), (false, None), date)
}

/// Inkling's twin of [`glimmer_text`].
fn inkling_text(text: &str) -> Result<String> {
    serve::inkling_prompt(&one_turn(text), (false, None))
}

/// One user turn at effort `high`, unlike the arms above: the checkpoint's published prompt ids
/// are framed at it, so a bench of that prompt is comparable with the reference's decode.
fn chatml_segments(text: &str) -> Result<Vec<ChatSegment>> {
    let mut body = one_turn(text);
    body["reasoning_effort"] = "high".into();
    serve::chatml_prompt(&body, serve::TemplateArgs::default())
}

fn one_turn(text: &str) -> serde_json::Value {
    serde_json::json!({"messages": [{"role": "user", "content": text}]})
}

pub(crate) fn bench_input<'a>(
    tok: &Tokenizer,
    arch: Arch,
    a: &'a Args,
    ngen: usize,
) -> Result<Bench<'a>> {
    let text = match (&a.prompt, &a.prompt_file) {
        (_, Some(path)) => std::borrow::Cow::Owned(
            std::fs::read_to_string(path).with_context(|| format!("read --prompt-file {path}"))?,
        ),
        (Some(p), None) => std::borrow::Cow::Borrowed(p.as_str()),
        (None, None) => std::borrow::Cow::Borrowed(BENCH_PROMPT),
    };
    let ids = frame_prompt(tok, arch, &text)?;
    // The KV slab is sized once from `--ctx`; a run that outgrows it fails somewhere in the
    // token loop, minutes in, so it is refused here instead.
    ensure!(
        ids.len() + ngen <= a.ctx,
        "{} prompt + {ngen} generated tokens exceed --ctx {} — raise it (~51 KB of device \
         memory per token) or shorten the run",
        ids.len(),
        a.ctx
    );
    Ok(Bench { text, ids, ngen })
}

pub(crate) fn run_bench(
    eng: &mut Engine<'_>,
    tok: &Tokenizer,
    a: &Args,
    b: &Bench<'_>,
) -> Result<()> {
    #[cfg(all(feature = "rocm", feature = "verify-probe"))]
    if let Some(k) = a.verify_probe {
        return verify_probe(eng, b, k);
    }
    // Armed BEFORE the decode and written after it — the log is held in memory precisely so
    // the measurement is not perturbed by its own instrument.
    #[cfg(all(feature = "rocm", feature = "corruption-probe"))]
    if a.divergence_log.is_some() {
        let folds = a.divergence_folds.unwrap_or_default();
        tracing::info!("divergence probe: folds = {}", folds.label());
        eng.arm_divergence_log(folds)?;
    }
    #[cfg(all(feature = "rocm", feature = "pred-probe"))]
    if a.route_probe.is_some() {
        eng.arm_route_probe()?;
    }
    let out = eng.generate(
        GenSpec {
            prompt: &b.ids,
            ngen: b.ngen,
            eos: &tok.eos,
            progress: a.progress,
        },
        &mut |_| true,
    )?;

    // stdout: the prompt and its completion, the way the reference engine reports a bench —
    // reading them together is what tells you whether the run answered the question.
    println!("{}{}", b.text, tok.decode_all(&out.ids)?);
    // stderr, and NOT through `tracing`: the engine logs its own DECODE line at `info`, but
    // a benchmark number that disappears under `RUST_LOG=warn` is a number someone will one
    // day fail to find. The prompt length is here and not there, which is the other half of
    // why this is not a restatement: decode stats deliberately EXCLUDE the prefill.
    eprintln!(
        "BENCH {:.2} tok/s | {} prompt + {} generated tokens in {:.1} s | {} expert hits, \
         {} misses",
        out.stats.tok_s,
        b.ids.len(),
        out.ids.len(),
        out.stats.decode_s,
        out.stats.hits,
        out.stats.misses
    );
    // The OTLP export (a no-op without the `otlp` feature + endpoint): the phase profile the
    // engine just reported, labelled with WHAT THIS RUN WAS so two runs stay two series.
    let run = rivoli_engine::telemetry::RunInfo {
        model: a.model.clone(),
        mode: name_in(&MODES, a.mode).to_string(),
        cache_policy: a.cache_policy.clone(),
        attn: name_in(&ATTNS, a.attn).to_string(),
        max_mem_gib: a.max_mem,
        // Speculative decode does not exist in this tree yet (`--mtp` is refused on
        // every arm); the gate value arrives with M12.
        mtp_min_conf: None,
        bench_tokens: Some(b.ngen),
        prompt: Some(b.text.to_string()),
        // (3, 64): the reference engine's thresholds (`old:src/main.rs`) — at least 3
        // verbatim copies of a block up to 64 tokens long counts as a wedged tail.
        degenerate: rivoli_engine::telemetry::detect_loop(&out.ids, 3, 64),
    };
    rivoli_engine::telemetry::export_decode(&out.profile, out.ids.len(), &run);
    // After the run, never during it (see `arm_divergence_log` above).
    #[cfg(all(feature = "rocm", feature = "corruption-probe"))]
    if let Some(path) = &a.divergence_log {
        eng.write_divergence_log(path)?;
    }
    #[cfg(all(feature = "rocm", feature = "pred-probe"))]
    if let Some(path) = &a.route_probe {
        eng.write_route_probe(path)?;
    }
    match &a.dump_ids {
        Some(path) => write_ids(path, a, &b.ids, &out.ids),
        None => Ok(()),
    }
}

/// `--verify-probe`: the k-row verify scored against serial greedy on this bench's input. The
/// report goes to stderr beside the BENCH line's convention; the verdict is the exit code.
#[cfg(all(feature = "rocm", feature = "verify-probe"))]
fn verify_probe(
    eng: &mut Engine<'_>,
    b: &Bench<'_>,
    k: rivoli_engine::inkling::verify_tally::VerifyRows,
) -> Result<()> {
    let tally = eng.verify_probe(&b.ids, b.ngen, k)?;
    for line in tally.report() {
        eprintln!("{line}");
    }
    tally.verdict(k, b.ngen)
}

/// Write the generated ids, one per line, under a header naming the configuration and a second
/// `#` line carrying the prompt's ids (2026-12-03), so prompt lookup — which also proposes from
/// the prompt — can be replayed offline from a dump. In-tree readers drop `^#` lines (smoke-*,
/// parity-glm) or keep `^[0-9]+$` (determinism-glm), so no id comparison changes; a hash of the
/// RAW file does (the V4 baseline sha in `docs/measurement/rocm10-migration.md` hashes the file).
///
/// The header is why this exists at all: two dump files from different modes, policies or
/// attention settings must not be silently comparable. `backend=rocm` is spelled into the
/// literal because a build that reaches here has one — a backendless build refuses at
/// `Engine::open`, long before a token exists to dump. It is still EMITTED, because a
/// field that vanishes once it becomes constant makes old dumps unreadable against new
/// ones; a second backend puts the `{}` back.
fn write_ids(path: &str, a: &Args, prompt: &[u32], ids: &[u32]) -> Result<()> {
    let mut w = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("create {path}"))?,
    );
    writeln!(
        w,
        "# rivoli-ids v1 backend=rocm mode={} policy={} attn={} tokens={}",
        name_in(&MODES, a.mode),
        a.cache_policy,
        name_in(&ATTNS, a.attn),
        ids.len(),
    )?;
    let prompt: Vec<String> = prompt.iter().map(u32::to_string).collect();
    writeln!(w, "# prompt-ids {}", prompt.join(" "))?;
    for id in ids {
        writeln!(w, "{id}")?;
    }
    w.flush().context("flush --dump-ids")?;
    tracing::info!("wrote {} token ids to {path}", ids.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)] // a render that fails on the fixed bench prompt IS the report
    use super::*;

    /// **The bytes `--bench` hands the tokenizer on the three string-template arms, pinned.**
    ///
    /// Routing bench through the serve renderers must not move a byte: the renderers' own bytes
    /// are pinned to first-party ids elsewhere (`glimmer_template.rs`, `inkling_tokenizer.rs`),
    /// and this pins what bench hands them. The literals were captured at `124cd11` from the
    /// then-current bench expressions — `render` with `reasoning_strength: Some("none")` /
    /// `reasoning_effort: Some("none")` on one user turn — before either arm was rewired
    /// (2026-12-10).
    #[test]
    fn the_bench_prompt_renders_byte_identically_through_the_serve_renderers() {
        let glimmer = glimmer_text(BENCH_PROMPT, "2026-12-10").expect("glimmer render");
        assert_eq!(
            glimmer,
            "<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\n\
             Knowledge cutoff: 2026-01-04.\nCurrent date: 2026-12-10.\n\n\
             Reasoning strength: none.\n\n# Valid recipients: \"self\", \"user\".<|eot|>\
             <|start|>user<|message|>The sky is blue because<|eot|><|start|>assistant"
        );
        // Qwen's, captured 2026-12-10 from `8bd89d4`'s bench expression (`qwen_encoding::render`
        // with `enable_thinking: False` on one user turn) before it was routed through
        // `serve::qwen_prompt`.
        let qwen = serve::qwen_prompt(&one_turn(BENCH_PROMPT), serve::TemplateArgs::default())
            .expect("qwen render");
        assert_eq!(
            qwen,
            "<|im_start|>user\nThe sky is blue because<|im_end|>\n<|im_start|>assistant\n\
             <think>\n\n</think>\n\n"
        );
        let inkling = inkling_text(BENCH_PROMPT).expect("inkling render");
        assert_eq!(
            inkling,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
             <|message_user|><|content_text|>The sky is blue because<|end_message|>"
        );
    }
}
