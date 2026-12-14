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
    inkling_config::{Inkling2Config, Inkling2LoopConfig},
    k3_config::K3Config,
    qwen_config::QwenConfig,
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
/// from a unit test without a tokenizer or a device: the Qwen4-35B-A3B bail below is asserted
/// that way (`serve::qwen::tests`), which needs no model on disk.
fn dispatch(arch: Arch, a: &Args, run: impl FnOnce(ArchCfg<'_>) -> Result<()>) -> Result<()> {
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
        // legality table falls `--mode`/`--attn` back loudly and refuses `--trace`/`--mtp` on
        // this row, so no flag a user can type is silently dropped.
        Arch::QwenFlashNext => {
            let cfg = QwenConfig::load(&a.model)?;
            run(ArchCfg::Qwen(&cfg, pool_knobs(a)))
        }
        // Its own arm, NOT `| Arch::Qwen4Moe` on the sibling's: the legality row is shared, the
        // engine is not, and the sibling's arm would load this checkpoint as Qwen3.8-Flash-Next.
        // Removed at Q6, when the member's `ArchCfg` arm exists.
        Arch::Qwen4Moe => bail!("{QWEN4_MOE_ARM_NOT_BUILT}"),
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
    }
}

/// Why a Qwen4-35B-A3B artifact cannot decode yet, quoted by all three doors: `dispatch`,
/// `bench::framing` and serve's `prompt_text`, so the three cannot drift. **Not a legality
/// cell**: the member shares Qwen3.8-Flash-Next's row, so a bare invocation passes the table and
/// this is the first refusal the user meets. Its shape is `V41_ARM_NOT_BUILT`'s. Deleted with
/// the three bails at the port's Q6, when the engine arm and the member's chat encoding land.
const QWEN4_MOE_ARM_NOT_BUILT: &str = "Qwen4-35B-A3B engine arm not built yet — the artifact is \
     recognised and its legality row is decided, but no converter, chat encoding or decode loop \
     targets it yet; the port's plan of record is docs/investigations/qwen4-35b-a3b-port.md";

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
mod tests {
    // Only `expect_used`, and only here: a firing panic IS a test's report, and the workspace
    // denies it at bin level. `unwrap_used` stays denied — every panic below names what it
    // expected, which is the half of the rule worth keeping in a test.
    #![allow(clippy::expect_used)]

    use super::*;
    // Test-only, so they sit here rather than at the crate root: an import the binary does
    // not use is a deny-level warning, and `Explicit`/`PRESENCE`/`MODES` are read by the
    // assertions below and by nothing in the pipeline above.
    use crate::args::{Explicit, PRESENCE};
    use clap::CommandFactory;
    use rivoli_core::legality::MODES;
    use std::collections::HashSet;

    /// The rows clap must refuse, each with why beside it. The table is data and the test
    /// below is the loop, so a new illegal combination is one row here, not a new test.
    const REFUSED: [&[&str]; 16] = [
        &["rivoli", "DIR"],                                          // no invocation
        &["rivoli", "DIR", "--bench", "4", "--port", "8080"],        // two invocations
        &["rivoli", "DIR", "--bench", "4", "--think"],               // --think is server-only
        &["rivoli", "DIR", "--port", "8080", "--prompt", "x"],       // requests bring prompts
        &["rivoli", "DIR", "--port", "8080", "--prompt-file", "/x"], // requests bring prompts
        &[
            "rivoli",
            "DIR",
            "--bench",
            "4",
            "--prompt",
            "x",
            "--prompt-file",
            "/x",
        ], // two prompt sources
        &[
            "rivoli",
            "DIR",
            "--ppl",
            "c.txt",
            "--ppl-out",
            "/x.nll",
            "--prompt-file",
            "/p",
        ], // --ppl has its own corpus
        &["rivoli", "DIR", "--port", "8080", "--dump-ids", "/x"],    // one run, many replies
        // --ppl is its own invocation: exclusive with the other two, inseparable
        // from --ppl-out (the .nll file IS the deliverable), and --ppl-out without
        // --ppl has nothing to write.
        &["rivoli", "DIR", "--ppl", "c.txt"],
        &["rivoli", "DIR", "--ppl-out", "/x.nll"],
        &["rivoli", "DIR", "--ppl-top2-out", "/x.top2"],
        &[
            "rivoli",
            "DIR",
            "--bench",
            "4",
            "--ppl",
            "c.txt",
            "--ppl-out",
            "/x.nll",
        ],
        &[
            "rivoli",
            "DIR",
            "--port",
            "8080",
            "--ppl",
            "c.txt",
            "--ppl-out",
            "/x.nll",
        ],
        // A scoring run never decodes free-running text, so a trace of "the decode's
        // expert selections" would be a file about a run that did not happen.
        &[
            "rivoli",
            "DIR",
            "--ppl",
            "c",
            "--ppl-out",
            "/x",
            "--trace",
            "/t",
        ],
        &["rivoli", "DIR", "--port", "8080", "--progress"],
        &[
            "rivoli",
            "DIR",
            "--ppl",
            "c",
            "--ppl-out",
            "/x",
            "--progress",
        ],
    ];

    /// The rows that must PARSE, so the refusal table cannot pass by refusing everything.
    const ACCEPTED: [&[&str]; 8] = [
        &["rivoli", "DIR", "--bench", "4"],
        &["rivoli", "DIR", "--bench", "4", "--progress"],
        &["rivoli", "DIR", "--bench", "4", "--prompt-file", "/p.txt"],
        &["rivoli", "DIR", "--port", "8080"],
        &["rivoli", "DIR", "--port", "8080", "--think"],
        &["rivoli", "DIR", "--ppl", "c.txt", "--ppl-out", "/x.nll"],
        &[
            "rivoli",
            "DIR",
            "--ppl",
            "c.txt",
            "--ppl-top2-out",
            "/x.top2",
            "--ppl-out",
            "/x.nll",
        ],
        // The sweep knobs stay legal under --ppl — mode/policy/budget ARE the cells
        // a paired comparison distinguishes.
        &[
            "rivoli",
            "DIR",
            "--ppl",
            "c",
            "--ppl-out",
            "/x",
            "--mode",
            "int4",
            "--max-mem",
            "70",
        ],
    ];

    /// The invocation contract, PARSED rather than trusted to an attribute.
    ///
    /// This exists because the first spelling was `requires = "port"` / `requires =
    /// "bench"`, and it is INERT in clap 4.6.6: `rivoli DIR --bench 4 --think` parsed clean
    /// and went on to load a model. Nothing but a parse test tells two attribute spellings
    /// apart, and an exclusivity nobody can see fail is decoration. [`ACCEPTED`] is judged
    /// here too, so this cannot pass by refusing everything.
    #[test]
    fn exactly_one_of_bench_and_port_and_the_bench_only_flags_say_so() {
        for argv in REFUSED {
            assert!(
                Args::command().try_get_matches_from(argv).is_err(),
                "clap accepted {argv:?}, which is not a legal invocation"
            );
        }
        for argv in ACCEPTED {
            assert!(
                Args::command().try_get_matches_from(argv).is_ok(),
                "clap refused {argv:?}, which is a legal invocation"
            );
        }
    }

    /// Every id in [`PRESENCE`] must name a real argument. Without this the strings are
    /// unchecked: renaming a field would leave its flag permanently unrequested, and the
    /// legality table would go quietly blind to it while every test above stayed green.
    #[test]
    fn presence_flag_ids_name_real_arguments() {
        let real: HashSet<String> = Args::command()
            .get_arguments()
            .map(|arg| arg.get_id().as_str().to_string())
            .collect();
        for (id, flag) in PRESENCE {
            assert!(
                real.contains(id),
                "{} is checked under an unknown clap id {id:?}",
                flag.spelling()
            );
        }
    }

    /// The D6 knobs' two refusals that are clap's rather than the table's: the two expert
    /// sources exclude each other, and a ring that is not a power of two is refused at parse
    /// time. `tests/smoke-v41.sh` quotes the same two fragments from the binary's stderr.
    #[test]
    fn expert_read_flags_refuse_at_parse_time() {
        let err = |argv: &[&str]| {
            <Args as clap::Parser>::try_parse_from(argv)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        let both = [
            "rivoli",
            "DIR",
            "--bench",
            "1",
            "--scales-in-ram",
            "--expert-copy",
            "C",
        ];
        assert!(err(&both).contains("cannot be used with"), "{}", err(&both));
        let ring = ["rivoli", "DIR", "--bench", "1", "--fetch-ring", "48"];
        assert!(
            err(&ring).contains("is not a power of two"),
            "{}",
            err(&ring)
        );
        let ok = ["rivoli", "DIR", "--bench", "1", "--fetch-ring", "64"];
        assert!(err(&ok).is_empty(), "{}", err(&ok));
    }

    /// The converse: every presence-judged flag in the table's vocabulary is ASKED about. A row
    /// missing here would leave that flag accepted and ignored on every architecture the table
    /// refuses it on — the legality table is the only refusal `--fetch-ring` or `--scales-in-ram`
    /// gets off V4.1.
    #[test]
    fn every_presence_judged_flag_is_checked() {
        for flag in Flag::ALL {
            let by_value = matches!(flag, Flag::Mode(_) | Flag::Attn(_));
            assert!(
                by_value || PRESENCE.iter().any(|(_, f)| *f == flag),
                "{} is never put to the legality table",
                flag.spelling()
            );
        }
    }

    /// The value-carrying half of the same claim: `--mode` and `--attn` are judged on
    /// their resolved value, so they must not ALSO be in [`PRESENCE`] — a flag checked
    /// twice would report a refusal twice and, worse, invite the two checks to diverge.
    #[test]
    fn value_carrying_flags_are_not_also_presence_flags() {
        for (id, _) in PRESENCE {
            assert!(
                id != "mode" && id != "attn",
                "{id} is judged by value, not presence"
            );
        }
    }

    /// **Which refusal a `--mtp` invocation actually PRINTS.**
    ///
    /// `rivoli_core::legality`'s rows answer `--mtp` with their own wording (qwen's is 964
    /// characters), and a reader — including whoever writes `tests/smoke-qwen.sh`'s `--mtp`
    /// cell — could assume the first flag typed is the first flag judged. It is not:
    /// [`requested_flags`] puts `Flag::Mode` first, so the `--mode` cell decides whether a
    /// `--mtp` run ever reaches its own cell. Since S6 every architecture with an arm answers
    /// `--mode` with a LOUD FALLBACK rather than a refusal, so the `--mtp` cell IS reached and
    /// the user reads the row's own draft-stack text; while an architecture was armless its
    /// `--mode` refusal was what a `--mtp` run printed instead.
    ///
    /// **The name is the S1 claim, kept for the two cross-references in
    /// `docs/investigations/qwen-flash-next-port.md`.** What the test asserts today is the
    /// structural half of it — `--mode` really is the first cell judged — plus the ordering
    /// consequence on the three armed rows.
    ///
    /// **Both shapes of the answer, since S5 (2026-11-24), and one shape since S6.** Mini was
    /// the counter-example the first half existed to make visible; Qwen's arm landed last, so
    /// all three rows asserted below are armed and the armless half is gone. That is what
    /// `tests/smoke-qwen.sh`'s and `tests/smoke-inkling.sh`'s `mtp` cells assert, gated here so
    /// the two cannot drift — asserted as "a refusal on the `--mtp` cell while `--mode` falls
    /// back", not against the wording, which stays the table's.
    ///
    /// > **CORRECTED 2026-12-14 (qwen4-35b-a3b Q1).** Four rows now, and one is not armed:
    /// > `Arch::Qwen4Moe` shares the Qwen row, so its cells are the sibling's, while its
    /// > `dispatch` arm is a door bail until Q6. The ordering claim holds for it unchanged.
    ///
    /// Asserted on the ORDER and on the outcome of the first flag, not on a formatted string:
    /// the wording belongs to the table, and re-asserting it here would be the second
    /// authority `check_legality`'s own doc refuses to become.
    #[test]
    fn a_qwen_mtp_invocation_is_refused_by_the_mode_cell_first() {
        let Ok(a) =
            <Args as clap::Parser>::try_parse_from(["rivoli", "DIR", "--bench", "1", "--mtp"])
        else {
            panic!("`rivoli DIR --bench 1 --mtp` must parse — the invocation contract has moved");
        };
        let flags = requested_flags(&a, &Explicit::from(["mtp".to_string()]));
        assert!(
            matches!(flags.first(), Some(Flag::Mode(_))),
            "--mode must be the first flag judged, or the refusal a --mtp run prints is not \
             the one this test and the smoke script reason about; got {flags:?}"
        );
        assert!(
            flags.contains(&Flag::Mtp),
            "--mtp was typed and must be among the requested flags: {flags:?}"
        );
        let first = *flags.first().expect("at least --mode");
        // The architectures whose `--mode` cell falls back loudly: that is what makes
        // `--mtp` the first refusal `check_legality` meets on each, which is the ordering the
        // smoke scripts quote. A row flipping back to `Refuse` must redden here, because the
        // cell the CLI prints is `--mode`'s. `Qwen4Moe` shares the Qwen row (2026-12-14), so a
        // `--mtp` run on it meets the same refusal before `dispatch`'s door bail.
        for arch in [
            Arch::QwenFlashNext,
            Arch::Qwen4Moe,
            Arch::Inkling2Loop,
            Arch::Inkling2,
        ] {
            assert!(
                matches!(decide(arch, first), Outcome::FallbackLoudly(_)),
                "{}'s --mode cell must fall back loudly: a refusal here would make the \
                 smoke script's mtp cell quote the wrong text",
                arch.name()
            );
            assert!(
                matches!(decide(arch, Flag::Mtp), Outcome::Refuse(_)),
                "{}'s --mtp cell must refuse",
                arch.name()
            );
        }
    }

    /// **Every architecture `main` can dispatch to must accept a bare invocation.**
    ///
    /// `main` sniffs, runs `check_legality`, and only then dispatches on the architecture; its
    /// `match` is exhaustive over `Arch`, so the set of arms is `Arch::ALL` by the compiler's
    /// own check rather than by a hand-written list. The table half is the other side: a
    /// `Refuse` on either default flag is a model that cannot be started without knowing which
    /// flag to work around, which is `rivoli_core::legality`'s
    /// `every_architecture_with_an_arm_decodes_with_no_flags_typed` from the other direction.
    ///
    /// > **CORRECTED 2026-12-01 (qwen S6).** This compared the table against a hand-written
    /// > `ARMS` list until the fifth arm landed. Every architecture now has a live arm, so the
    /// > list became `&Arch::ALL` and the `has_arm` half of the assertion became a constant
    /// > `true` — the biconditional had lost its second list. The list is deleted rather than
    /// > re-hand-written (it was a 35-token jscpd clone of `Arch::ALL`); what binds `main`'s
    /// > dispatch is the compiler's exhaustive `match`, which a new variant breaks.
    ///
    /// > **CORRECTED 2026-12-14 (qwen4-35b-a3b Q1).** "Every architecture now has a live arm" is
    /// > false again: `Arch::Qwen4Moe`'s `dispatch` arm is a named BAIL until the port's Q6, so
    /// > `Arch::ALL` is the set of arms the compiler checks but not the set that decode. This
    /// > test stays green because the shared Qwen row's two default cells fall back loudly; that
    /// > the member is then refused by name, not silently started, is carried from Q1 to Q6 by
    /// > `serve::qwen::tests::qwen4_moe_is_refused_by_name_at_all_three_doors`. Corrected again at
    /// > Q6, when the bail becomes the arm.
    ///
    /// The defaults come from PARSING a bare invocation through the same two functions
    /// `main` uses, not from restating clap's `default_value` attributes — a restatement is
    /// free to drift from what the binary actually asks for, which is the whole failure this
    /// file's other parse tests exist for.
    #[test]
    fn the_arms_and_the_legality_table_agree_about_who_can_start() {
        // No arm list: `main`'s `match` is exhaustive over `Arch`, so `Arch::ALL` IS the set of
        // arms the compiler sees. What is left to assert is the table half.
        let Ok(a) = <Args as clap::Parser>::try_parse_from(["rivoli", "DIR", "--bench", "1"])
        else {
            panic!("`rivoli DIR --bench 1` must parse — the invocation contract has moved");
        };
        let defaults = requested_flags(&a, &Explicit::new());
        assert_eq!(
            defaults.len(),
            2,
            "a no-flag run asks for --mode and --attn and nothing else; got {defaults:?}"
        );
        for arch in Arch::ALL {
            let refused = defaults
                .iter()
                .any(|&f| matches!(decide(arch, f), Outcome::Refuse(_)));
            assert!(
                !refused,
                "{}: the table refuses a flag a bare invocation asks for — the model cannot \
                 be started without knowing which flag to work around",
                arch.name()
            );
        }
    }

    /// Only `hybrid` lacks a stored format; the other two must map, or a legal mode would
    /// die at the `context` line instead of decoding.
    #[test]
    fn every_supported_mode_has_a_stored_format() {
        for (name, mode) in MODES {
            let mapped = routed_fmt(mode).is_some();
            let legal = decide(Arch::GlmMoeDsa, Flag::Mode(mode)) == Outcome::Support;
            assert_eq!(
                mapped, legal,
                "{name}: legality and the format mapping disagree"
            );
        }
    }

    /// **The secondary-GPU opt-out is a default, not an `Option` a run must fill.**
    ///
    /// `open_and_run` passes `secondary_gpu: !a.no_secondary_gpu`, so a stock invocation
    /// must DISCOVER a secondary device and only a typed flag may suppress it. Both
    /// directions are parsed through the same clap door the binary uses: a test that only
    /// checked the flag would not notice the default inverting, which is the failure a user
    /// meets as a silent offload they never asked for.
    #[test]
    fn secondary_gpu_is_on_unless_the_opt_out_is_typed() {
        let parse = |extra: &[&str]| {
            let mut argv = vec!["rivoli", "DIR", "--bench", "1"];
            argv.extend_from_slice(extra);
            <Args as clap::Parser>::try_parse_from(argv).expect("invocation must parse")
        };
        assert!(
            !parse(&[]).no_secondary_gpu,
            "default keeps secondary GPU on"
        );
        assert!(
            parse(&["--no-secondary-gpu"]).no_secondary_gpu,
            "--no-secondary-gpu must set the opt-out"
        );
    }
}
