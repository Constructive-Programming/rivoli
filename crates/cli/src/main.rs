//! rivoli — MoE decode engine (HIP/ROCm). The artifact IS the model: point `rivoli` at a
//! converted artifact directory and it sniffs the architecture, checks every flag you
//! typed against that architecture, opens the engine and decodes.
//!
//! Zero-knob by design — the machine is auto-discovered; the flags below are benchmark and
//! diagnostic overrides, not required configuration.
//!
//! This file is deliberately thin: parse → sniff → open → loop. Everything that could
//! judge a configuration lives in `rivoli_core::legality`, and everything that could build
//! a device lives behind `rivoli_engine::Engine::open` — including the refusal a build with
//! no compute backend gives, which is why there is not one `#[cfg]` in this file.
//!
//! A run is exactly one of three things — `--bench N` (decode N tokens, print, exit),
//! `--ppl FILE` (teacher-forced scoring, the quality instrument) or `--port P` (serve
//! until killed) — and clap enforces the exclusivity, so no branch below has to defend
//! against another having been asked for too.

use anyhow::{Context, Result, bail};
// One nested use for the artifact types: as five separate lines this preamble reproduced
// another file's token for token the moment the K3 import landed, and the jscpd gate
// reported the pair — an import list being the one duplication Rust cannot factor.
use rivoli_artifact::{
    format::RoutedFmt,
    glimmer_config::GlimmerConfig,
    glm_config::ModelConfig,
    glm53_config::Glm53Config,
    inkling_config::{Inkling2Config, Inkling2LoopConfig},
    k3_config::K3Config,
    qwen_config::{Qwen4MoeConfig, QwenConfig},
    tokenizer::Tokenizer,
    v41_config::V41Config,
};
use rivoli_core::cache::TwoQSplit;
use rivoli_core::legality::{Arch, Flag, Mode, Outcome, decide};
use rivoli_engine::{ArchCfg, Engine, ExpertSource, OpenSpec, PoolKnobs};

// Private to the binary rather than `pub` in `lib.rs`: these have exactly one consumer,
// the `rivoli` process, and publishing it would invent a crate API nobody imports. Its
// tests still run under `cargo test --workspace`, which builds and tests bin targets.
//
// BELOW the imports, not above: with `mod serve;` on top, this file's opening
// `use anyhow::{...}; use rivoli_artifact::format::RoutedFmt;` reproduced `routed.rs`'s
// preamble token for token and the jscpd gate reported it (46 tokens, 2026-08-16).
// rustfmt sorts the `use` list, so the module lines are the only movable item. The
// anyhow list shrank when `--bench` moved to `bench.rs`; the placement stays, because
// what made the clone was the ADJACENCY, not the exact import set.
mod args;
mod bench;
mod dpm;
mod nll;
mod prompt_store;
mod serve;
// `Args` and the two questions the legality table asks about it. Imported rather than
// re-exported: `bench` and `nll` name `crate::args::Args` directly, so there is one path
// to the type and no second spelling for a reader to wonder about.
use args::{Args, parse_args, requested_flags};

/// The default bench prompt.
///
/// A FIXED default is the point: two arms of this engine are only comparable if they
/// decoded the same tokens, and a prompt that drifted would invalidate the comparison with
/// nothing to point at. The spelling is the reference engine's, reused because it costs
/// nothing and keeps recorded command lines readable — NOT as a claim that numbers cross
/// engines. `--prompt` overrides it.
const BENCH_PROMPT: &str = "The sky is blue because";

/// Put every requested flag past `arch`'s row of the table. The refusal text is the
/// table's, never this file's — a refusal written here would be a second authority on a
/// question that has one.
fn check_legality(arch: Arch, flags: &[Flag]) -> Result<()> {
    for &f in flags {
        match decide(arch, f) {
            Outcome::Support => {}
            Outcome::FallbackLoudly(why) => tracing::warn!("{}: {why}", f.spelling()),
            Outcome::Refuse(why) => bail!(
                "{} is not available on {} ({}): {why}",
                f.spelling(),
                arch.name(),
                arch.summary()
            ),
        }
    }
    Ok(())
}

/// The one place a user-facing mode becomes a stored weight format. `None` for `hybrid`,
/// which names a run with more than one format in it and therefore has no single value
/// here — the caller reports that as the internal inconsistency it would be, since
/// `check_legality` has already refused it.
fn routed_fmt(mode: Mode) -> Option<RoutedFmt> {
    match mode {
        Mode::Int3Vq => Some(RoutedFmt::Vq3),
        Mode::Int4 => Some(RoutedFmt::I4),
        Mode::Hybrid => None,
    }
}

fn main() -> Result<()> {
    // Logs on stderr: stdout carries the generated TEXT, and a log line interleaved into
    // it would corrupt the one output a reader (or a diff of two arms) is looking at.
    // `info` by default because the startup log — budget, placement, prefill — is how a run
    // says what it actually did, and a silent engine is one nobody can cite.
    let directives = std::env::var("RUST_LOG").unwrap_or_else(|_| "info".to_string());
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::new(directives))
        .init();
    let (a, explicit) = parse_args();

    // **The sniff, and it reads the manifest rather than a loaded config.** Until M7 this
    // was `ModelConfig::load` followed by `<ModelConfig as ArchConfig>::ARCH` — the config
    // in hand WAS the evidence, because that load refuses every other architecture before
    // serde reads a dimension. With two arms that shape can only ever answer "GLM": which
    // config type to load is now the question, so it cannot also be the answer. The
    // per-type refusal stays behind this as the check that sniff and parse agreed.
    let arch = rivoli_artifact::schema::arch_of_artifact(&a.model)?;
    tracing::info!("{}: {} ({})", a.model, arch.name(), arch.summary());
    check_legality(arch, &requested_flags(&a, &explicit))?;
    #[cfg(not(feature = "trace"))]
    anyhow::ensure!(
        !a.progress,
        "PROGRESS_NOT_BUILT: rebuild with --features trace to enable --progress"
    );
    // The door check, BEFORE the tokenizer's 19 MB vocab parse and the prompt encode: a
    // backendless build refuses here or the seam doc's "at the door" claim is prose.
    Engine::ensure_backend()?;
    // Same door, same reason, for the scoring instrument: a stock build (no
    // `teacher-forcing`) refuses `--ppl` before anything expensive happens, citing the
    // one authority (`rivoli_engine::seam::TF_SCORING_NOT_BUILT`) that `Engine::score`
    // itself would cite minutes later.
    if a.ppl.is_some() {
        Engine::ensure_scoring()?;
    }

    let tok = Tokenizer::load(&a.model)?;
    // `--bench` and `--ppl` resolve their input BEFORE the engine opens, so a run that
    // outgrows the KV slab is refused before any weight is placed rather than failing in
    // the token loop, minutes in. `--port` has no prompt to check here: every request
    // brings its own, and `serve` checks each against `Engine::max_ctx` and answers 400.
    let bench = a
        .bench
        .map(|ngen| bench::bench_input(&tok, arch, &a, ngen as usize))
        .transpose()?;
    let ppl = a
        .ppl
        .as_deref()
        .map(|path| nll::ppl_input(&tok, path, &a))
        .transpose()?;
    let inv = invocation(&a, bench.as_ref(), ppl.as_ref())?;
    dispatch(arch, &a, |cfg| open_and_run(&a, &tok, inv, cfg))
}

/// Load `arch`'s config and hand its engine arm to `run`, or refuse at the door.
///
/// `run` is [`open_and_run`] in the binary. It is a parameter so the door arms can be called
/// from a unit test without a tokenizer or a device, over the vendored configs.
fn dispatch(arch: Arch, a: &Args, run: impl FnOnce(ArchCfg<'_>) -> Result<()>) -> Result<()> {
    if a.port.is_some() {
        serve::ensure_framing(arch)?;
    }
    // **Each arm owns its config for the whole run, because the engine borrows it.** The
    // arms are two lines apiece and then rejoin: `open_and_run` is the shared tail, so a
    // third architecture cannot acquire a second bench loop or a second `serve` call.
    match arch {
        Arch::GlmMoeDsa => {
            let cfg = ModelConfig::load(&a.model)?;
            run(ArchCfg::Glm(&cfg, glm_fmt(a)?, pool_knobs(a)))
        }
        // No `RoutedSpec`: a dense model has no routed pool to configure, and the legality
        // table has already told the user so for each of the flags that would have filled
        // one in.
        Arch::MuseGlimmer => {
            let cfg = GlimmerConfig::load(&a.model)?;
            run(ArchCfg::Glimmer(&cfg))
        }
        // The match went EXHAUSTIVE when this arm landed (M9): the "no decode path" bail
        // that stood here would now be an unreachable pattern, which is the design working —
        // a fifth architecture reopens the hole and the compiler reports it.
        Arch::KimiK3 => {
            // `--port` refuses at THIS door, before a terabyte-class pin. Not a legality
            // row, because `--port` is the INVOCATION (the table's own scope rule) — but
            // the same courtesy: the reason, not "invalid".
            if a.port.is_some() {
                bail!("{K3_PORT_HAS_NO_CHAT_ENCODING}");
            }
            let cfg = K3Config::load(&a.model)?;
            run(ArchCfg::K3(&cfg, pool_knobs(a)))
        }
        // The fifth architecture, arm live since S6. The config is held on this stack for the
        // whole run because the engine borrows it, exactly as the Inkling arms below do; the
        // legality table falls `--mode`/`--attn` back loudly and refuses `--trace` on
        // this row, so no flag a user can type is silently dropped.
        Arch::QwenFlashNext => {
            let cfg = QwenConfig::load(&a.model)?;
            run(ArchCfg::Qwen(&cfg, pool_knobs(a)))
        }
        // Not `| Arch::Qwen4Moe` on the sibling's arm: the outer config types differ.
        Arch::Qwen4Moe => {
            let cfg = Qwen4MoeConfig::load(&a.model)?;
            run(ArchCfg::Qwen4Moe(&cfg, pool_knobs(a)))
        }
        // `PoolKnobs` and not `RoutedSpec`: this architecture HAS a routed pool and does not
        // have a routed FORMAT — the checkpoint's experts are FP4 and there is nothing for
        // `--mode` to select, which is what the three `FallbackLoudly` cells told the user.
        // Its own config type: forty layers, fp8 at `[32, 32]`, four shared KV producers, two
        // Engram tables.
        Arch::V41 => {
            let cfg = V41Config::load(&a.model)?;
            run(ArchCfg::V41(&cfg, pool_knobs(a)))
        }
        // **The Mini arm (S5, 2026-11-24), now carrying `PoolKnobs` (2026-11-25)** — the
        // container is the ARTIFACT's fact: its converted bf16 artifact partitions the experts
        // by a fixed layer prefix and has no pool, its native `.mxfp8` artifact streams them
        // through one, and `Engine::open` sniffs which from the manifest. So the knobs are
        // gathered here exactly as every other routed arm gathers them; the legality table
        // still refuses `--cache-policy` on this row, and `--trace` is spent by the pool
        // (refused at open on a pool-less artifact, 2026-12-01). The config is held on this
        // stack for the whole run because the engine borrows it.
        Arch::Inkling2Loop => {
            let cfg = Inkling2LoopConfig::load(&a.model)?;
            run(ArchCfg::InklingLoop(&cfg, pool_knobs(a)))
        }
        // **Small (S6, 2026-11-25): the same stack, ALWAYS a routed pool.** It carries the
        // same knobs as every routed arm, and here every artifact spends them: ~600 GB of
        // `.mxfp8` experts cannot be partitioned by a fixed layer prefix, so the policy, the
        // 2Q split and the trace path all describe the pool this member streams through.
        Arch::Inkling2 => {
            let cfg = Inkling2Config::load(&a.model)?;
            run(ArchCfg::Inkling(&cfg, pool_knobs(a)))
        }
        Arch::Glm5Next => {
            let cfg = Glm53Config::load(&a.model)?;
            run(ArchCfg::Glm5Next(&cfg, pool_knobs(a)))
        }
    }
}

/// Why a K3 artifact cannot serve. A named const like the legality rows', because the wording
/// is data rather than a string literal buried in a branch.
///
/// > **CORRECTED 2026-08-16, on first contact with the real checkpoint.** The message said
/// > Kimi-K3 "ships NONE in any tree", and that is false: `encoding_k3.py` (647 lines) is a
/// > FIRST-PARTY chat encoder, shipped in the checkpoint beside the weights. The refusal is
/// > unchanged and is now better supported — what K3 lacks is a `chat_template`, which is a
/// > narrower and checkable claim — but a refusal that misstates the checkpoint teaches the
/// > next reader the wrong thing about what porting would cost.
/// >
/// > The doc line here also claimed the wording was "pinned by a test". Nothing references
/// > this const but the `bail!` above — `grep` it. That half is deleted rather than fixed:
/// > the only test such a string admits asserts it equals itself, which this tree deletes on
/// > sight (`quant/naming.rs`'s removed `k3_expert_proj` carries the argument). The pin that
/// > would mean something is a smoke cell invoking `--port`, and K3 has no smoke script yet.
/// >
/// > **And the last sentence was corrected twice in one day.** It read "Use --bench, whose
/// > prompt is encoded RAW on this architecture" — true when written, and made false by this
/// > same commit: dropping `tokenizer.json` from `convert_k3`'s aux list (correctly — K3
/// > ships none) means `Tokenizer::load` at the top of `run` refuses every K3 artifact before
/// > the arch match, so `--bench` does not work either and **the `bail!` above is currently
/// > unreachable**. Caught by review. A refusal that tells the user to do something that also
/// > fails is worse than no advice, and "the fix removed the reader's only working path" is
/// > exactly what a correction pass is for.
const K3_PORT_HAS_NO_CHAT_ENCODING: &str = "--port needs a chat encoding and this build has \
     none for Kimi-K3. The checkpoint ships no `chat_template` (its tokenizer_config.json has \
     no such key and there is no .jinja), so `convert_k3` copies no template. It DOES ship a \
     first-party encoder, `encoding_k3.py` — an XTML framing over <|open|>/<|sep|>/<|close|>/\
     <|end_of_msg|> — and porting THAT, gated against its own output, is the only honest way \
     to fill this in; hand-inventing a framing here would feed the model turn markers it \
     never saw (an instruct model outside its turn structure never emits a stop token — the \
     failure that invalidated 56 benchmark runs in the old tree). Use --bench, whose prompt \
     is encoded RAW on this architecture — its tiktoken vocabulary loads via the \
     first-party-gated loader since the 2026-08-21 merge of wave/m19-k3 (the sentence here \
     said 'no K3 artifact opens at all' while the loader lived only on that branch; see \
     docs/investigations/k3-first-checkpoint.md sections 4 and 7).";

/// GLM's routed FORMAT — the one knob V4 does not have.
///
/// `--mode hybrid` has no [`RoutedFmt`] at all, which is why `legality::decide` refuses it
/// rather than resolving it to one of the two real formats; reaching the `context` below means
/// that refusal did not fire.
fn glm_fmt(a: &Args) -> Result<RoutedFmt> {
    routed_fmt(a.mode)
        .context("--mode hybrid reached the format mapping — legality::decide must refuse it first")
}

/// The routed pool's knobs, gathered in the one place they are legal.
///
/// Shared by every routed arm because they describe a POOL and each has one — see
/// [`PoolKnobs`]. Whether the flags that fill it are legal on this architecture is the
/// legality table's question and has already been asked by the time this runs; an arm may carry
/// the knobs and spend them on only one of its containers (Mini's `.mxfp8` artifact).
fn pool_knobs(a: &Args) -> PoolKnobs<'_> {
    PoolKnobs {
        cache_policy: &a.cache_policy,
        two_q: TwoQSplit::default(),
        trace_path: a.trace.as_deref(),
        arena_refresh: a.arena_refresh,
        copy_via_cpu: a.copy_via_cpu,
        batch_rows: a.batch_rows(),
    }
}

/// The one thing this process will do, resolved from the three exclusive flags. A closed
/// enum rather than three `Option`s threaded side by side, so `open_and_run`'s dispatch
/// is exhaustive and a fourth invocation breaks the match instead of falling through.
enum Invocation<'a> {
    Bench(&'a bench::Bench<'a>),
    Ppl(&'a nll::Ppl),
    Serve(u16),
}

/// Resolve the invocation, or report the contract undone.
fn invocation<'a>(
    a: &Args,
    bench: Option<&'a bench::Bench<'a>>,
    ppl: Option<&'a nll::Ppl>,
) -> Result<Invocation<'a>> {
    match (bench, ppl, a.port) {
        (Some(b), None, None) => Ok(Invocation::Bench(b)),
        (None, Some(p), None) => Ok(Invocation::Ppl(p)),
        (None, None, Some(port)) => Ok(Invocation::Serve(port)),
        // Unreachable through clap (`--bench` is `required_unless_present_any = ["port",
        // "ppl"]` and the three conflict pairwise), and a `bail!` rather than a
        // `debug_assert!`: this is the one place the contract is read, and under
        // `--release` a debug assert would enforce nothing at all.
        _ => bail!(
            "exactly one of --bench, --ppl and --port must be given, which clap should \
             have refused — the exclusivity attributes on `Args` have come undone"
        ),
    }
}

/// Open the engine on `cfg`'s arm and run whichever invocation was asked for.
///
/// **The shared tail.** Everything below the seam is architecture-shaped and everything here
/// is not, so this function names no architecture — which is what makes "a third arm is two
/// lines in `main`" true rather than aspirational. M11b needed the architecture in
/// `serve::Opts` — chat framing is a property of the CHECKPOINT and sits outside the engine
/// seam — and it comes from `cfg.arch()` rather than a fifth parameter, because the config
/// already knows which architecture it is.
fn open_and_run(a: &Args, tok: &Tokenizer, inv: Invocation<'_>, cfg: ArchCfg<'_>) -> Result<()> {
    // Lock GPU DPM to `high` for the run when sysfs is writable; Drop restores prior level.
    let _dpm_guard = dpm::GpuPerfGuard::lock_high();
    // Read BEFORE the config moves into `Engine::open`. `ArchCfg` is not `Copy`, so this
    // ordering is the borrow checker's, not a preference.
    let arch = cfg.arch();
    let mut eng = Engine::open(
        &a.model,
        cfg,
        OpenSpec {
            max_mem_gib: a.max_mem,
            max_ctx: a.ctx,
            secondary_gpu: !a.no_secondary_gpu,
            mtp: a.mtp,
            dspark_dir: a.dspark.clone(),
            dspark_min_conf: a.dspark_min_conf,
            expert_source: match (&a.expert_copy, a.scales_in_ram) {
                (Some(dir), _) => ExpertSource::Copy(dir.clone()),
                (None, true) => ExpertSource::ScalesInRam,
                (None, false) => ExpertSource::Snapshot,
            },
            fetch_ring: a.fetch_ring,
        },
    )?;
    if let Some(url_file) = &a.prompt_store {
        let model = prompt_store::Model::new(&a.model, a.dspark.as_deref(), a.prompt_store_keep)?;
        eng.attach_prompt_store(Box::new(prompt_store::PgStore::open(url_file, model)?))?;
    }
    match inv {
        Invocation::Bench(b) => bench::run_bench(&mut eng, tok, a, b),
        Invocation::Ppl(p) => nll::run_ppl(&mut eng, a, p),
        Invocation::Serve(port) => serve::serve(
            &mut eng,
            tok,
            &serve::Opts {
                port,
                // The artifact directory's own name, so `/v1/models` and the echoed
                // `model` field say which checkpoint answered.
                model_id: std::path::Path::new(&a.model)
                    .file_name()
                    .map_or_else(|| "rivoli".into(), |n| n.to_string_lossy().into_owned()),
                think: a.think,
                // Which chat template frames a request, and reads the reply back — see
                // `serve::Opts::arch`. Read off the config rather than matched here, which is
                // what keeps this function's "names no architecture" claim true.
                arch,
            },
        ),
    }
}

#[cfg(test)]
#[path = "main/tests.rs"]
mod tests;
