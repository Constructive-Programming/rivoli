//! The one engine seam: [`Engine`], the closed set of per-architecture decode loops that
//! `main` and (next) `serve` program against.
//!
//! **A closed enum, not a trait object.** Every architecture's loop is a different shape —
//! MLA vs MQA vs KDA, streamed experts vs none — so a `dyn Engine` would either grow a
//! method per architecture or hide the differences behind a lowest common denominator.
//! An enum keeps the dispatch exhaustive (a new arm breaks every match until it is
//! handled), costs no vtable on a path taken once per token, and lets each arm keep its
//! own state type verbatim.
//!
//! **The lifetime is deliberate.** `Engine<'a>` borrows the `ModelConfig` its caller owns
//! — exactly as `GlmPin` and `GlmEngine` already do. `main` keeps the config on its stack
//! and the engine borrows it for the run; that is why there is no self-referential
//! construction here and no crate to make one.
//!
//! **[`Engine::open`] is the only place that knows the featureless build cannot decode.**
//! A backendless `rivoli` still has to compile — `cargo test --workspace` and the
//! featureless clippy run build every target, and that is what keeps the
//! backend-independent half honest — so the refusal is a runtime one, taken at the door,
//! before a tokenizer is loaded or a prompt is encoded. Consumers therefore carry no
//! `#[cfg]` of their own: `main.rs` is the same source in both builds.

mod budget;
#[cfg(feature = "rocm")]
mod helpers;
mod open;
#[cfg(all(
    feature = "rocm",
    any(feature = "corruption-probe", feature = "pred-probe")
))]
mod probes;

pub(crate) use budget::check_context_bounds;
#[cfg(feature = "rocm")]
pub(crate) use helpers::{PrefillProgress, prefill_tokens};
pub use open::{ArchCfg, ExpertSource, OpenSpec, PoolKnobs};

use anyhow::Result;

/// One generation request. Bundled (like the pool's `PoolCfg`) so `generate`'s signature
/// stays readable and a new knob cannot push it past the argument budget.
pub struct GenSpec<'a> {
    pub prompt: &'a [u32],
    /// Token budget for the GENERATED tail (the prompt is not counted).
    pub ngen: usize,
    /// Any of these ends the run (and is not emitted).
    pub eos: &'a [u32],
    /// Emit shared per-step prefill progress and ETA (`--progress`, `trace` feature).
    pub progress: bool,
}

/// What a decode measured about itself — the two numbers that make its cost citeable.
/// The per-phase decomposition that used to be "deferred to the first benchmark" landed
/// with M10 and rides [`Decoded::profile`] alongside this, not inside it: these are the
/// run's cost, that is where the cost went.
pub struct DecodeStats {
    pub decode_s: f64,
    pub tok_s: f64,
    /// Weight fetches that found what they needed already resident, and those that did not —
    /// **at the ARM's own streaming granularity**, which is the one thing these two fields do
    /// not carry. GLM counts routed experts (~2 MB apiece); Glimmer counts whole layer slots
    /// (967.942 MB apiece). The RATIO is comparable across arms and the counts are not, so no
    /// report may put them in one column.
    pub hits: u64,
    pub misses: u64,
}

/// What a decode produced: the ids, and what the run measured about itself.
///
/// A named pair rather than the arm's own `(Vec<u32>, DecodeStats)` tuple, because this is
/// the seam's public result and it is about to have two consumers in two crates. `.0` and
/// `.1` read the same whichever way round they are, which is how a swapped destructuring
/// survives review; `ids` and `stats` do not.
pub struct Decoded {
    pub ids: Vec<u32>,
    pub stats: DecodeStats,
    /// The per-token phase decomposition of `stats.decode_s` — built by
    /// `greedy::Emit::finish` from the spans the arm's loop stamped, so an arm cannot ship ids
    /// without also shipping where their time went. `main` hands it to `telemetry::export_decode`.
    pub profile: crate::telemetry::ProfileSummary,
}

/// The two highest-scoring ids in one teacher-forced row, in the device argmax's tie order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoredTop2 {
    pub first: u32,
    pub first_logit: f32,
    pub second: u32,
    pub second_logit: f32,
}

/// What a teacher-forced scoring run produced (`Engine::score`) — one NLL per forced
/// position, plus what the run verified and spent along the way.
///
/// Ungated even though only a `teacher-forcing` build can construct one, for the same
/// reason [`Engine`] has a featureless variant: `Engine::score`'s SIGNATURE must exist in
/// every build so `main.rs` stays free of `#[cfg]`, and a signature needs its types.
pub struct Scored {
    /// `-ln p(ids[i+1] | ids[..=i])` for every position that has a target — `ids.len()-1`
    /// entries. f32 because that is what the `.nll` v1 format has always carried; the
    /// softmax itself accumulates in f64 (see `score::nll_of`).
    pub nlls: Vec<f32>,
    /// The device argmax at every scored position, in the same order as `nlls`. Kept separate
    /// from the NLL file so the historical byte format stays unchanged; `--ppl-ids-out` emits it.
    pub ids: Vec<u32>,
    /// The top two ids and logits at each scored position, in the same order as `ids`.
    /// Optional `--ppl-top2-out` emits them; the historical NLL and id files are unchanged.
    pub top2: Vec<ScoredTop2>,
    /// Positions where the engine's OWN argmax equalled the forced target. Reported, not
    /// gated: on ordinary text this is just next-token accuracy. The per-position check
    /// that IS load-bearing — host argmax over the D2H'd row must equal the device
    /// argmax — lives in `score::score_row` and refuses the whole run on a mismatch.
    pub agree: usize,
    /// Weight-fetch hits/misses over the scoring run, at the arm's own granularity —
    /// [`DecodeStats`]'s caveat applies verbatim. They feed the `.nll` header's
    /// `hit_pct`, which is how a cache-starved scoring run stays distinguishable from a
    /// warm one in the file itself.
    pub hits: u64,
    pub misses: u64,
}

/// One run's weight-fetch counters, rebased to the arm's own start — the pair that already
/// rides together everywhere it lands ([`DecodeStats`], [`Scored`], the `.nll` header's
/// `hit_pct`), bundled at the two protocol doors (`greedy::Emit::finish`,
/// `score::Tally::into_scored`) so no arm can hand one without the other or swap them
/// silently: two bare `u64`s read the same whichever way round they are — the argument
/// [`Decoded`] makes against the bare tuple, one level down. The granularity caveat on
/// [`DecodeStats::hits`] applies verbatim.
///
/// Ungated for [`Scored`]'s reason: `into_scored` compiles in every build, and a signature
/// needs its types.
#[derive(Clone, Copy)]
pub struct Fetched {
    pub hits: u64,
    pub misses: u64,
}

impl Fetched {
    pub fn new(hits: u64, misses: u64) -> Fetched {
        Fetched { hits, misses }
    }

    /// The counters this run added on top of `start` — the arm's closing rebase, mirroring
    /// [`crate::telemetry::Phases::since`]. Totals are read at the arm's own starting
    /// instant and subtracted ONCE, here: four arms each writing the two subtractions out
    /// longhand is exactly the five-line clone the duplication gate reported when they did
    /// (2026-08-21, glm ↔ v4, 76 tokens).
    pub fn since(self, start: Fetched) -> Fetched {
        Fetched {
            hits: self.hits - start.hits,
            misses: self.misses - start.misses,
        }
    }

    /// Make this reading the baseline [`Self::since`] rebases against — the arm's per-run
    /// counters, written once rather than as the same two assignments in every arm.
    pub fn rebase(self, hits: &mut u64, misses: &mut u64) {
        *hits = self.hits;
        *misses = self.misses;
    }
}

/// Why a build without the `teacher-forcing` feature refuses `--ppl`. One authority: the
/// CLI door check and `Engine::score`'s own guard both cite this, so the two refusals
/// cannot drift apart.
pub const TF_SCORING_NOT_BUILT: &str = "teacher-forced scoring (--ppl) is not in this \
     build. Rebuild with `--features teacher-forcing` — instruments live behind a cargo \
     feature AND a flag, and the stock binary carries neither the extra logits D2H nor \
     the code that spends it.";

/// A caller's token sink: called with each token the moment it lands, BEFORE the next forward.
/// **Returning false stops the run** — `serve` returns false when the client hangs up,
/// otherwise a closed connection would keep the sole-tenant GPU busy for the rest of the
/// budget.
///
/// An alias and not a spelled-out type at each of the four `decode`/`generate` signatures: at
/// full width it pushes every one of them past this workspace's line limit, and rustfmt then
/// breaks them into a five-line block that is byte-identical across two arms — which is what
/// `build.rs`'s duplication gate reported the moment the third arm landed.
pub type TokenSink<'a> = &'a mut dyn FnMut(u32) -> bool;

/// The V4.1 arm: the decode engine and, when `--dspark` names an artifact, the 3-layer
/// drafter resident on the secondary GPU.
///
/// The pair travels together because the speculative loop needs both and nothing outside
/// this arm may reach either — every other caller of the seam sees the engine alone.
#[cfg(feature = "rocm")]
pub struct V41Arm<'a> {
    eng: crate::v41::engine::V41Engine<'a>,
    drafter: Option<crate::v41::dspark::DsparkDrafter>,
    dspark_min_conf: f32,
}

#[cfg(feature = "rocm")]
impl V41Arm<'_> {
    /// Greedy decode, speculative when a drafter is resident.
    fn generate(&mut self, req: GenSpec<'_>, sink: TokenSink<'_>) -> Result<Decoded> {
        match self.drafter.as_mut() {
            Some(d) => crate::v41::decode::dspark_decode(
                &mut self.eng,
                (d, self.dspark_min_conf),
                req,
                sink,
            ),
            None => self.eng.decode(req, sink),
        }
    }
}

/// The decode engines, one variant per architecture that has a loop.
///
/// GLM-5.2 (MoE, streamed experts), Muse Glimmer-30B (dense, streamed whole layers), Kimi-K3,
/// Qwen3.8-Flash-Next, DeepSeek-V4.1, GLM-5.3-Flash, and BOTH Inkling 2 members behind ONE variant: a 24-layer
/// looped stack (bf16 slabs or `.mxfp8` slots) and a 48-layer `.mxfp8` pool differ in the pin, not
/// in the input, the decode loop or the output. The two Qwen members share one variant too. Every
/// `rivoli_core::legality::Arch` has an arm here; `rivoli_core::legality::decide` is what tells a user which of its flags that arm honours,
/// and why.
///
/// **`large_enum_variant` is allowed, and boxing would be the wrong fix here.** The arms are
/// 1792 and 632 bytes (clippy, 2026-08-16), so the enum is the larger of the two — and that
/// lint is about values copied on a hot path. This one is built once per process and reached
/// through `&mut` afterwards, so a `Box` would only add an indirection. If an `Engine` is ever
/// stored per request or in a collection, box the arms rather than widening this allowance.
#[cfg(feature = "rocm")]
#[allow(clippy::large_enum_variant)]
pub enum Engine<'a> {
    Glm(crate::glm::engine::GlmEngine<'a>),
    Glimmer(crate::glimmer::engine::GlimmerEngine<'a>),
    K3(crate::k3::engine::K3Engine<'a>),
    Inkling(crate::inkling::engine::InklingEngine<'a>),
    Qwen(crate::qwen::engine::QwenEngine<'a>),
    Glm53(crate::glm53::engine::Glm53Engine),
    /// Boxed although the enum already allows large variants: this arm's state is the largest
    /// of the six (forty window caches plus four shared compressed regions), and the box
    /// costs one allocation at startup against a per-request-sized value on `main`'s stack.
    V41(Box<V41Arm<'a>>),
}

/// A backendless build has no arm at all, and says so in the type: `Infallible` makes the
/// variant unconstructible, so [`Engine::open`]'s refusal is the ONLY way this type can be
/// reached — `generate` is unreachable by construction rather than by a runtime check.
/// The `PhantomData` keeps `'a` used, which a variantless enum cannot do.
#[cfg(not(feature = "rocm"))]
pub enum Engine<'a> {
    Never(std::convert::Infallible, std::marker::PhantomData<&'a ()>),
}

impl Engine<'_> {
    /// Whether this build can decode AT ALL — the door check.
    ///
    /// The old tree's backendless binary discovered memory, loaded the manifest, built
    /// the tokenizer and encoded the prompt before admitting it could not decode; then
    /// this tree's first CLI did the tokenizer-and-prompt half of that again (review
    /// 2026-08-16 — the seam doc claimed the fix, the call order had drifted). main calls
    /// THIS before touching the tokenizer, so the claim is now a call site, not prose.
    pub fn ensure_backend() -> Result<()> {
        #[cfg(not(feature = "rocm"))]
        anyhow::bail!(
            "rivoli was built with NO compute backend and cannot decode. Rebuild with \
             `--features rocm` (HIP/ROCm), the only backend."
        );
        #[cfg(feature = "rocm")]
        Ok(())
    }

    /// The KV ceiling this engine was BUILT with, in tokens.
    ///
    /// Exists so a long-lived caller can refuse a request before decoding it. `serve`
    /// answers "does this conversation fit?" on every request, and the honest source of
    /// that number is the engine that allocated the slabs: [`OpenSpec::max_ctx`] passed a
    /// SECOND time alongside the engine would be a copy free to drift the moment `open`
    /// ever clamps or rounds it, and the drift would surface as a `forward` refusal minutes
    /// into a decode instead of as a 400 at the door.
    pub fn max_ctx(&self) -> usize {
        match self {
            #[cfg(feature = "rocm")]
            Engine::Glm(e) => e.max_ctx(),
            #[cfg(feature = "rocm")]
            Engine::Glimmer(e) => e.max_ctx(),
            #[cfg(feature = "rocm")]
            Engine::K3(e) => e.max_ctx(),
            #[cfg(feature = "rocm")]
            Engine::Inkling(e) => e.max_ctx(),
            #[cfg(feature = "rocm")]
            Engine::Qwen(e) => e.max_ctx(),
            #[cfg(feature = "rocm")]
            Engine::Glm53(e) => e.max_ctx(),
            #[cfg(feature = "rocm")]
            Engine::V41(e) => e.eng.max_ctx(),
            #[cfg(not(feature = "rocm"))]
            Engine::Never(never, _) => match *never {},
        }
    }

    /// Greedy-decode `req`, streaming each token to `sink` the moment it lands; return
    /// false from it to stop early. The delegating match is the whole seam — everything
    /// architecture-shaped is on the other side of it.
    ///
    /// **The two builds are separate blocks rather than one `#[cfg]`-attributed match**:
    /// featureless, the only arm is uninhabited, so anything after the match would be
    /// `unreachable_code`, an error under `-D warnings`.
    pub fn generate(&mut self, req: GenSpec<'_>, sink: TokenSink<'_>) -> Result<Decoded> {
        #[cfg(not(feature = "rocm"))]
        {
            let Engine::Never(never, _) = self;
            let _ = (req, sink);
            match *never {}
        }
        #[cfg(feature = "rocm")]
        {
            match self {
                // GLM adopted [`Decoded`] on 2026-08-16, closing the note that stood here
                // ("GLM should follow when that file is next opened" — M10 opened it for
                // the phase profile). Its method keeps the name `generate` (it is the one
                // arm whose loop wraps a prefill *and* a decode in a single async flow),
                // which is also what keeps these four arms token-distinct for the
                // duplication gate.
                Engine::Glm(e) => e.generate(req, sink),
                Engine::Glimmer(e) => e.decode(req, sink),
                Engine::K3(e) => e.decode(req, sink),
                Engine::Inkling(e) => e.decode(req, sink),
                Engine::Qwen(e) => e.decode(req, sink),
                Engine::Glm53(e) => e.decode(req, sink),
                Engine::V41(e) => e.generate(req, sink),
            }
        }
    }

    /// Keep served prompts' states in `store` so they survive a restart. Only the V4.1
    /// speculative arm resumes prompts at all ([`crate::v41::resume`]); every other arm
    /// refuses, because a store it never reads would be a flag that changes nothing.
    pub fn attach_prompt_store(
        &mut self,
        store: Box<dyn crate::prompt_store::PromptStore>,
    ) -> Result<()> {
        #[cfg(feature = "rocm")]
        if let Engine::V41(arm) = self
            && arm.drafter.is_some()
        {
            arm.eng.set_prompt_store(store);
            return Ok(());
        }
        let _ = store;
        anyhow::bail!(
            "--prompt-store needs a V4.1 run with --dspark: that is the only arm that resumes \
             a prompt"
        )
    }

    /// Teacher-forced scoring: one NLL per position of `ids`, each row scored against the
    /// token that is then FORCED as the consumed input — the producer `bin/ppl`'s paired
    /// statistics consume. See `crate::score` for the scoring arithmetic and the
    /// per-position device-vs-host argmax coherence check every run carries.
    ///
    /// **The scoring loop is the decode loop.** Each arm's `score` calls the same
    /// prefill/forward/argmax methods `generate` calls, in the same order, on the same
    /// scratch — the one addition is a read-only D2H of the logits row. That construction
    /// (rather than a parallel forward path) is what makes a `--ppl` number evidence about
    /// the engine that decodes; the P4-at-NLL gate and the coherence check are what verify
    /// it stayed true.
    ///
    /// Three builds, three bodies, same shape as [`Self::generate`]'s split: backendless
    /// diverges on the uninhabited variant; a rocm build without `teacher-forcing` refuses
    /// with [`TF_SCORING_NOT_BUILT`] (the same text the CLI door cites); the instrumented
    /// build dispatches.
    pub fn score(&mut self, ids: &[u32]) -> Result<Scored> {
        #[cfg(not(feature = "rocm"))]
        {
            let Engine::Never(never, _) = self;
            let _ = ids;
            match *never {}
        }
        #[cfg(all(feature = "rocm", not(feature = "teacher-forcing")))]
        {
            let _ = ids;
            anyhow::bail!(TF_SCORING_NOT_BUILT)
        }
        #[cfg(all(feature = "rocm", feature = "teacher-forcing"))]
        {
            match self {
                Engine::Glm(e) => e.score(ids),
                Engine::Glimmer(e) => e.score(ids),
                Engine::K3(e) => e.score(ids),
                Engine::Inkling(e) => e.score(ids),
                Engine::Qwen(e) => e.score(ids),
                Engine::Glm53(e) => e.score(ids),
                Engine::V41(e) => e.eng.score(ids),
            }
        }
    }

    /// Whether this build can teacher-force at all — the `--ppl` door check, called by
    /// `main` BEFORE the tokenizer loads and the engine opens, for the same reason
    /// [`Self::ensure_backend`] is: a refusal that arrives after a nine-gigabyte pin is a
    /// refusal delivered minutes late.
    pub fn ensure_scoring() -> Result<()> {
        #[cfg(not(feature = "teacher-forcing"))]
        anyhow::bail!(TF_SCORING_NOT_BUILT);
        #[cfg(feature = "teacher-forcing")]
        Ok(())
    }
}
