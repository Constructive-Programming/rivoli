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

use anyhow::Result;
use rivoli_artifact::format::RoutedFmt;
use rivoli_artifact::glimmer_config::GlimmerConfig;
use rivoli_artifact::glm_config::ModelConfig;
use rivoli_artifact::inkling_config::{Inkling2Config, Inkling2LoopConfig};
// `rocm`-gated with its only user, `open_inkling`: a deviceless build has no arm that opens an
// Inkling pin, and `warnings = deny` makes an unused import a build error.
#[cfg(feature = "rocm")]
use crate::resident::PinCfg;
#[cfg(feature = "rocm")]
use rivoli_artifact::inkling_config::InklingTextConfig;
use rivoli_artifact::k3_config::K3Config;
use rivoli_artifact::v4_config::V4Config;
use rivoli_artifact::v41_config::V41Config;
use rivoli_core::cache::TwoQSplit;
use rivoli_core::legality::Arch;

/// One generation request. Bundled (like the pool's `PoolCfg`) so `generate`'s signature
/// stays readable and a new knob cannot push it past the argument budget.
pub struct GenSpec<'a> {
    pub prompt: &'a [u32],
    /// Token budget for the GENERATED tail (the prompt is not counted).
    pub ngen: usize,
    /// Any of these ends the run (and is not emitted).
    pub eos: &'a [u32],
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
    /// The per-token phase decomposition of `stats.decode_s` — built by [`Emit::finish`]
    /// from the spans the arm's loop stamped, so an arm cannot ship ids without also
    /// shipping where their time went. `main` hands it to `telemetry::export_decode`.
    pub profile: crate::telemetry::ProfileSummary,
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
/// `hit_pct`), bundled at the two protocol doors ([`Emit::finish`],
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

/// The token-emission protocol every decode loop shares — **one author for "is this token
/// output?", "may the run continue?" and "what did the run measure?".**
///
/// The arms' LOOPS stay separate — GLM's async flow around a streamed pool, Glimmer's
/// synchronous host memcpy — but the protocol around them must not be reimplemented per arm.
///
/// **`old:` has the receipt.** Its Glimmer driver pushed the stop token and then tested for
/// it, so an EOS-terminated run rendered the marker into the printed completion and reported
/// one token more than it produced — two decode drivers in one binary disagreeing about
/// whether the terminator is output, which a golden comparison inherits silently. That is a
/// second-authority bug, and the fix is one authority rather than a second careful copy.
/// `build.rs`'s duplication gate reported the second copy the moment this arm landed, which
/// is the gate arriving at the same conclusion.
///
/// `#[cfg(feature = "rocm")]` because its only consumers are the arms, which are — exactly
/// like [`OS_RESERVE`] below. A backendless build has no loop to run this protocol for.
#[cfg(feature = "rocm")]
pub(crate) struct Emit<'a> {
    eos: &'a [u32],
    ngen: usize,
    ids: Vec<u32>,
}

#[cfg(feature = "rocm")]
impl<'a> Emit<'a> {
    pub(crate) fn new(spec: &GenSpec<'a>) -> Self {
        Self {
            eos: spec.eos,
            ngen: spec.ngen,
            ids: Vec::with_capacity(spec.ngen),
        }
    }

    /// Offer the token decided at the current position. **False means stop.**
    ///
    /// A stop token ends the run WITHOUT being pushed or handed to `sink` — it is not part of
    /// the output. `sink` sees every emitted token before the next forward starts: `serve`
    /// streams from it and returns false when the client hangs up, otherwise a closed
    /// connection would keep the sole-tenant GPU busy for the rest of the budget.
    pub(crate) fn offer(&mut self, tok: u32, sink: &mut dyn FnMut(u32) -> bool) -> bool {
        // The zero-budget check lives HERE, at the protocol's one author: the push-then-check
        // shape below emits one token at ngen 0, and a library caller can land on it.
        if self.ngen == 0 || self.eos.contains(&tok) {
            return false;
        }
        self.ids.push(tok);
        // `sink` is called before the budget is consulted, exactly as the two hand-written
        // loops did: the caller is told about the token it just got even when it is the last.
        sink(tok) && self.ids.len() < self.ngen
    }

    /// The budget a speculative step clamps its verify block against.
    pub(crate) fn remaining(&self) -> usize {
        self.ngen.saturating_sub(self.ids.len())
    }

    /// Close the run: the ids, the stats over `decode`, and the phase profile — built and
    /// REPORTED here, at the protocol's one author, so no arm can ship a decode whose
    /// buckets were silently never printed.
    ///
    /// The elapsed time is the ARM's, not a clock this owns, and that is deliberate: stats
    /// describe steady-state decode and must EXCLUDE the cold prefill, so the instant they
    /// start from is a point inside the arm's own flow (GLM's is inside its `block_on`).
    /// `phases` is rebased by the arm for the same reason, with `Phases::since`, exactly
    /// as `hits`/`misses` arrive as deltas.
    pub(crate) fn finish(
        self,
        decode: std::time::Duration,
        fetched: Fetched,
        phases: &crate::telemetry::Phases,
    ) -> Decoded {
        let Fetched { hits, misses } = fetched;
        let decode_s = decode.as_secs_f64();
        let stats = DecodeStats {
            decode_s,
            tok_s: self.ids.len() as f64 / decode_s.max(1e-9),
            hits,
            misses,
        };
        tracing::info!(
            "DECODE: {} tokens in {:.1} s = {:.2} tok/s | {} hits / {} misses",
            self.ids.len(),
            stats.decode_s,
            stats.tok_s,
            stats.hits,
            stats.misses,
        );
        let hit_pct = 100.0 * hits as f64 / (hits + misses).max(1) as f64;
        let profile =
            crate::telemetry::ProfileSummary::from_decode(phases, decode, self.ids.len(), hit_pct);
        profile.report();
        Decoded {
            ids: self.ids,
            stats,
            profile,
        }
    }
}

/// What [`Engine::open`] needs REGARDLESS of architecture: the run's device budget and the
/// context it will allocate KV for. Bundled for the same reason as [`GenSpec`].
///
/// **The routed knobs left this struct at M7**: they were GLM-shaped, so a dense arm filling
/// them in would be filling fields nothing spends (`rivoli_core::legality`'s exact lie).
pub struct OpenSpec {
    /// `--max-mem` in GiB, taken LITERALLY when present. `None` auto-sizes; see
    /// [`OS_RESERVE`].
    pub max_mem_gib: Option<u64>,
    /// KV-slab capacity in tokens — a hard per-run ceiling, allocated once at startup.
    pub max_ctx: usize,
    /// `--no-secondary-gpu`'s inverse: may a discovered secondary device hold the pinned hot tail + `lm_head`?
    pub secondary_gpu: bool,
    /// `--mtp`: DFlash/DFlash2 speculative decode; refused without `drafter/manifest.json`.
    pub mtp: bool,
    /// `--dspark`: the converted 3-layer DSpark drafter's directory. V4.1 only; `None` keeps
    /// the plain greedy loop, and `Some` also suppresses the target's secondary offload
    /// because the drafter owns that card's GDDR6 whole.
    pub dspark_dir: Option<String>,
    /// `--dspark-min-conf`: minimum top-16 softmax confidence (`0.0..=1.0`) for keeping a
    /// DSpark draft row; `0.0` disables confidence truncation.
    pub dspark_min_conf: f32,
}

/// The routed-expert pool's startup knobs — the ones that describe a POOL, which every routed
/// arm has and a dense architecture has none of. An arm may carry them and spend them on only
/// one of its artifacts (Mini's `.mxfp8` container has a pool; its bf16 one does not).
///
/// **The routed FORMAT is deliberately not here**, and its absence is what makes this one type
/// rather than two. GLM chooses between `.vq3` and `.i4` with `--mode`; V4's experts are `.f4`
/// because that is what the checkpoint stores, so it has nothing to choose and a field it
/// always filled the same way would be exactly the "recorded command line carrying a knob
/// nothing spent" `rivoli_core::legality` exists to stop. GLM carries its format as its own
/// arm of [`ArchCfg`] — one extra value on the architecture that has the choice, rather than
/// an `Option` two arms fill differently and a third could forget.
pub struct PoolKnobs<'a> {
    pub cache_policy: &'a str,
    pub two_q: TwoQSplit,
    pub trace_path: Option<&'a str>,
    /// ARENA REFRESH mitigation — see `fetch::stream` and
    /// `docs/investigations/glm-nondeterminism-worklog.md`.
    ///
    /// **A mitigation and a candidate FIX ride here, not behind a feature**: the acceptance
    /// protocol compares two release binaries differing in exactly one flag, and a fix that
    /// can only be reached in a probe build cannot be measured against a stock one. They apply
    /// to every routed arm because every routed arm has the same arena and the same suspected
    /// ordering gap (`kernels/async.hip::rivoli_pinned_alloc` (at tag `archive/hip-kernels`)). The investigation's nine
    /// diagnostic knobs rode here too until 2026-08-20 —
    /// `docs/investigations/glm-nondeterminism-closeout.md` is the record.
    pub arena_refresh: bool,
    /// `--copy-via-cpu`: the bounce→slot hop as a host memcpy on the reaper thread — the
    /// candidate FIX. After it, no GPU agent reads memory the NVMe wrote: the CPU reads the
    /// arena (the CQE's own guarantee) and writes the slot (the CPU→GPU coherence the resident
    /// tier's startup load already spends). See `fetch::stream::FetchKnobs::cpu_copy`.
    pub copy_via_cpu: bool,
    /// Token rows one routed submit may carry — [`crate::resident::PinCfg::batch_rows`].
    pub batch_rows: usize,
}

impl PoolKnobs<'static> {
    /// The STOCK knobs — [`PinCfg::stock`](crate::resident::PinCfg::stock)'s values, for a
    /// caller with no command line to read them from (a gate, or `serve`'s default).
    ///
    /// **Delegated rather than spelled out**, which is the whole point: a second five-field
    /// literal is how `arena_refresh` got updated in one place and not the other (see that
    /// function's own note), and it would also be a five-line copy `build.rs`'s duplication
    /// gate reports.
    ///
    /// `rocm`-gated because its ONE source of truth is [`crate::resident::PinCfg`], and
    /// `lib.rs` gates that module on the backend (every item there takes a `DeviceTier`). A
    /// deviceless build has no pin to take stock values from, and no engine to hand them to.
    #[cfg(feature = "rocm")]
    pub fn stock() -> PoolKnobs<'static> {
        let p = crate::resident::PinCfg::stock(0);
        PoolKnobs {
            cache_policy: p.cache_policy,
            two_q: p.two_q,
            trace_path: p.trace_path,
            arena_refresh: p.arena_refresh,
            copy_via_cpu: p.copy_via_cpu,
            batch_rows: p.batch_rows,
        }
    }
}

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

/// The sniffed architecture together with its config and its own startup knobs — the one
/// value [`Engine::open`] dispatches on.
///
/// **A closed enum for the same reason [`Engine`] is one**, and it is the other half of the
/// same seam: `Engine` is what a decode loop looks like from outside, this is what opening
/// one looks like. Adding an architecture breaks both matches until the new arm is handled.
///
/// **Each config type is already evidence of which architecture this is** — `ModelConfig`
/// and `GlimmerConfig` both refuse every other architecture by name before serde reads a
/// dimension (`rivoli_artifact::schema::parse_config`), so holding one is a proof rather
/// than a claim, and there is deliberately no `--arch` flag that could disagree with it.
/// That is why this carries the config and not an `Arch` beside one.
///
/// `GlimmerConfig`, not its `text_config`: a bare text dict is not evidence that the
/// wrapper around it was Glimmer's, and the wrapper is where `dtype` and
/// `quantization_config` are asserted. The engine reads `.text` on the other side of this.
pub enum ArchCfg<'a> {
    /// The routed format rides HERE and not in [`PoolKnobs`] — see that type for why.
    /// `Mode::Hybrid` has no [`RoutedFmt`] at all, which is why `rivoli_core::legality`
    /// refuses it rather than resolving it to one of the two real formats.
    Glm(&'a ModelConfig, RoutedFmt, PoolKnobs<'a>),
    Glimmer(&'a GlimmerConfig),
    V4(&'a V4Config, PoolKnobs<'a>),
    /// Routed like V4 — a pool, no format choice (the checkpoint ships MXFP4) — so the
    /// same `PoolKnobs` and the same absence of a `RoutedFmt`.
    K3(&'a K3Config, PoolKnobs<'a>),
    /// Inkling 2 Mini — the LOOPED member, and **the container is the artifact's fact, not a
    /// flag**. Its converted artifact holds the 24 expert blocks as dequantized bf16 (a fixed
    /// layer-prefix partition: no pool, nothing for [`PoolKnobs`] to describe), and its native
    /// `.mxfp8` artifact holds them as routed slots behind a pool — so the arm carries the
    /// knobs and [`open_inkling`] spends them only on the branch that has a pool.
    /// Mini refuses `--cache-policy`, falls back on `--mode`; `--trace` is refused per ARTIFACT in
    /// [`Engine::open`] (2026-12-01). The budget and the context ride in [`OpenSpec`].
    InklingLoop(&'a Inkling2LoopConfig, PoolKnobs<'a>),
    /// Inkling 2 Small — the same text stack with ~600 GB of native `.mxfp8` experts, so it
    /// takes [`PoolKnobs`] like every routed arm: the policy, the 2Q split and the trace path
    /// all describe a pool, and Small has one. Its format is NOT a knob — the checkpoint ships
    /// MXFP8 and the converter repacks it byte for byte — which is why this arm carries no
    /// [`RoutedFmt`] and `--mode` falls back loudly.
    Inkling(&'a Inkling2Config, PoolKnobs<'a>),
    /// DeepSeek-V4.1-Flash-1017 — routed like V4 (a `.f4` pool and no format choice), so the
    /// same [`PoolKnobs`], and the text config is the borrowed authority: its Engram tables
    /// and shared-attention schedule are read by the engine, never re-derived here.
    V41(&'a V41Config, PoolKnobs<'a>),
}

impl ArchCfg<'_> {
    /// Which architecture this config IS.
    ///
    /// **Here rather than at the call site.** `main` already matched on `Arch` once to pick
    /// which config type to load, and `serve` needs the same fact to pick a chat template
    /// (M11b). Threading it back out as a fifth parameter to `open_and_run` made three of
    /// `main`'s four arms clones of each other and the duplication gate refused the build —
    /// correctly: the answer was already inside the value being passed. jscpd's own report,
    /// quoted so the claim is checkable rather than inherited:
    ///
    /// ```text
    /// main.rs [370:9 - 375:3] (5 lines, 38 tokens) <-> main.rs [363:14 - 364:8]
    /// main.rs [389:9 - 394:3] (5 lines, 38 tokens) <-> main.rs [363:14 - 364:8]
    /// ```
    ///
    /// A total match over an enum with one variant per architecture, so a fifth arm is a
    /// compile error here rather than a wrong default anywhere downstream.
    pub fn arch(&self) -> Arch {
        match self {
            Self::Glm(..) => Arch::GlmMoeDsa,
            Self::Glimmer(..) => Arch::MuseGlimmer,
            Self::V4(..) => Arch::DeepseekV4,
            Self::K3(..) => Arch::KimiK3,
            Self::InklingLoop(..) => Arch::Inkling2Loop,
            Self::Inkling(..) => Arch::Inkling2,
            Self::V41(..) => Arch::V41,
        }
    }
}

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
/// GLM-5.2 (MoE, streamed experts), Muse Glimmer-30B (dense, streamed whole layers),
/// DeepSeek-V4-Flash, Kimi-K3, and BOTH Inkling 2 members behind ONE variant: a 24-layer looped
/// stack (bf16 slabs or `.mxfp8` slots) and a 48-layer `.mxfp8` pool differ in the pin, not in
/// the input, the decode loop or the output. `rivoli_core::legality::decide` is what tells a
/// user of the one artifact with no arm (Qwen) that there is none, in the same breath as it
/// tells them why.
///
/// **`large_enum_variant` is allowed, and boxing would be the wrong fix here.** The arms are
/// 1792 and 632 bytes (clippy, 2026-08-16), so the enum is the larger of the two — and that
/// lint is about values that get copied, collected or passed by value on a hot path. This one
/// is constructed exactly ONCE per process, moved once out of [`Engine::open`] onto `main`'s
/// stack, and reached through `&mut` for the rest of the run; `serve` holds the same single
/// value across every request. A `Box` would buy a 1.8 KB startup memcpy back and pay for it
/// with a heap allocation and an indirection on each of the two methods below.
///
/// What would change the answer: an `Engine` stored per request, per session or in a
/// collection. If one ever is, box the arms rather than widening this allowance.
#[cfg(feature = "rocm")]
#[allow(clippy::large_enum_variant)]
pub enum Engine<'a> {
    Glm(crate::glm::engine::GlmEngine<'a>),
    Glimmer(crate::glimmer::engine::GlimmerEngine<'a>),
    V4(crate::v4::engine::V4Engine<'a>),
    K3(crate::k3::engine::K3Engine<'a>),
    Inkling(crate::inkling::engine::InklingEngine<'a>),
    /// Boxed although the enum already allows large variants: this arm's state is the largest
    /// of the seven (forty window caches plus four shared compressed regions), and the box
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

/// What the auto budget leaves for everyone else when `--max-mem` is absent.
///
/// Memory here is unified LPDDR5 through GTT, so device bytes are host bytes: the
/// compositor, the page cache the expert stream reads through, and the process itself all
/// come out of the same pool. `--max-mem` is honoured literally — the user asked for that
/// size and is allowed to OOM at pin build — and the auto path just leaves this much free.
#[cfg(feature = "rocm")]
pub(crate) const OS_RESERVE: u64 = 16 << 30;

impl<'a> Engine<'a> {
    /// Open `dir` as a decode engine, on the arm `cfg` names.
    ///
    /// The config inside `cfg` is borrowed for the engine's whole life, so the caller must
    /// keep it — that borrow is what makes "the config this engine was built for"
    /// un-swappable. See [`ArchCfg`] for why the dispatch is on the config's TYPE rather
    /// than on an `Arch` handed alongside it.
    #[cfg(feature = "rocm")]
    pub fn open(dir: &str, cfg: ArchCfg<'a>, spec: OpenSpec) -> Result<Engine<'a>> {
        tracing::info!("secondary-GPU offload enabled: {}", spec.secondary_gpu);
        // `--trace` writes the pool's records; an Inkling artifact with no routed pool has no
        // arena to record, and the flag would otherwise be a recorded command line spending
        // nothing (the legality table's exact lie).
        if let ArchCfg::InklingLoop(_, k) | ArchCfg::Inkling(_, k) = &cfg {
            use rivoli_artifact::format::{has_f4_source, has_mxfp8_source};
            let pooled = has_f4_source(dir) || has_mxfp8_source(dir);
            let msg = rivoli_core::legality::INKLING_TRACE_NEEDS_POOL;
            anyhow::ensure!(pooled || k.trace_path.is_none(), "{msg}");
        }
        // One budget for every arm, computed before the match: a budget that differed by
        // architecture would look like a residency difference in every log line it produced.
        let capacity = device_budget(spec.max_mem_gib)?;
        match cfg {
            ArchCfg::Glm(cfg, fmt, knobs) => {
                let pin = pin_cfg(capacity, knobs, spec.secondary_gpu);
                let pin = crate::glm::pin::GlmPin::build(dir, cfg, fmt, pin)?;
                let e = crate::glm::engine::GlmEngine::new(pin, cfg, spec.max_ctx)?;
                Ok(Engine::Glm(e))
            }
            // `open_cfg` rather than a pin-then-new pair: Glimmer's floor CHARGES for its KV
            // cache and scratch, so one call computes the footprints that both the partition
            // and the allocation use.
            ArchCfg::Glimmer(cfg) => {
                let pin = crate::glimmer::pin::GlimmerPinCfg {
                    capacity,
                    n_ctx: spec.max_ctx,
                    secondary_gpu: spec.secondary_gpu,
                    mtp: spec.mtp,
                };
                let e = crate::glimmer::engine::GlimmerEngine::open_cfg(dir, &cfg.text, pin)?;
                Ok(Engine::Glimmer(e))
            }
            ArchCfg::V4(cfg, knobs) => {
                // No context door since M15: the scored selection lifted the positional
                // ceiling, and what remains (`max_ctx >= 2`) is `V4Engine::new`'s to say.
                let pin = pin_cfg(capacity, knobs, spec.secondary_gpu);
                let pin = crate::v4::pin::V4Pin::build(dir, cfg, pin)?;
                let e = crate::v4::engine::V4Engine::new(pin, cfg, spec.max_ctx)?;
                Ok(Engine::V4(e))
            }
            ArchCfg::K3(cfg, knobs) => {
                // Same door discipline as V4's, different ceiling: K3's is the attend
                // kernel's staging bound, and the pin behind it reads a terabyte-class
                // artifact — the most expensive load in the tree to refuse late.
                crate::k3::geometry::check_context(spec.max_ctx)?;
                let pin = pin_cfg(capacity, knobs, spec.secondary_gpu);
                let pin = crate::k3::pin::K3Pin::build(dir, &cfg.text, pin)?;
                let e = crate::k3::engine::K3Engine::new(pin, &cfg.text, spec.max_ctx)?;
                Ok(Engine::K3(e))
            }
            // Same shape as Glimmer's `open_cfg`: the constructor decides the floor's KV and
            // scratch once. **Which pin is the ARTIFACT's answer** (bf16 slabs, `.mxfp8`,
            // `.f4`), so the container choice lives in [`open_inkling`]: this arm stays one
            // statement, which also keeps `build.rs`'s duplication gate out of the argument.
            ArchCfg::InklingLoop(cfg, knobs) => {
                let budget = (capacity, knobs, spec.secondary_gpu);
                let e = open_inkling(dir, &cfg.text, budget, spec.max_ctx)?;
                Ok(Engine::Inkling(e))
            }
            // Small's floor charges KV and scratch before the pool is sized, and its experts
            // stream through a pool — the SAME container sniff Mini's arm does. Naming one
            // `open_*` here made the other container a load error.
            ArchCfg::Inkling(cfg, knobs) => Ok(Engine::Inkling(open_inkling(
                dir,
                &cfg.text,
                (capacity, knobs, spec.secondary_gpu),
                spec.max_ctx,
            )?)),
            ArchCfg::V41(cfg, knobs) => open_v41(dir, cfg.text(), (capacity, knobs), &spec),
        }
    }

    /// The refusal a build with no compute backend gives.
    #[cfg(not(feature = "rocm"))]
    pub fn open(dir: &str, cfg: ArchCfg<'a>, spec: OpenSpec) -> Result<Engine<'a>> {
        let _ = (dir, cfg, spec);
        Self::ensure_backend()?;
        unreachable!("ensure_backend errored above in a backendless build")
    }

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
            Engine::V4(e) => e.max_ctx(),
            #[cfg(feature = "rocm")]
            Engine::K3(e) => e.max_ctx(),
            #[cfg(feature = "rocm")]
            Engine::Inkling(e) => e.max_ctx(),
            #[cfg(feature = "rocm")]
            Engine::V41(e) => e.eng.max_ctx(),
            #[cfg(not(feature = "rocm"))]
            Engine::Never(never, _) => match *never {},
        }
    }

    /// The GLM arm, or the refusal `--divergence-log` gives everywhere else.
    ///
    /// **A refusal, not a silent no-op.** GLM is the arm that does not reproduce itself, so
    /// it is the only arm the folds are placed for; an arm that accepted the flag and wrote
    /// an empty log would be a recorded command line carrying a knob nothing spent, which is
    /// what [`rivoli_core::legality`] exists to stop. Delegated here rather than plumbed
    /// through [`OpenSpec`] for the same reason — a shared startup struct would gain a field
    /// three arms fill and never read.
    ///
    /// One accessor rather than the same `#[cfg]`-split match in both callers below, because
    /// that is exactly the pair `build.rs`'s duplication gate reported when they were two
    /// (2026-08-17). It also removes the fudge the split version needed: the writer used to
    /// return `Ok(())` on a non-GLM arm on the grounds that the door had already refused,
    /// which is a second, weaker copy of the same decision.
    /// Gated on `rocm` as well as its own feature, unlike every other method here: the probe
    /// IS part of the device path, so a deviceless build has no arm to point it at and
    /// [`Engine::open`] has already refused to decode. That also keeps the two callers below
    /// single-bodied — a `#[cfg]`-split body in each is the shape the duplication gate
    /// rejected in the first place.
    #[cfg(all(feature = "rocm", feature = "corruption-probe"))]
    fn glm_for_probe(&mut self) -> Result<&mut crate::glm::engine::GlmEngine<'a>> {
        match self {
            Engine::Glm(e) => Ok(e),
            // A bare `bail!` rather than a `rivoli_core::legality` row, unlike `--trace`'s
            // `DENSE_HAS_NO_EXPERT_TRACE`, and the reason is the DAG: the legality table lives in
            // `rivoli-core`, which cannot name a feature this crate declares — a row for a flag
            // that does not exist in most builds would have to be unconditional, and then the
            // table would advertise a flag `--help` does not show. If `corruption-probe` ever
            // becomes unconditional, this belongs in the table, where the smoke gate would
            // assert its message (nothing asserts this one).
            _ => anyhow::bail!(
                "--divergence-log is implemented for GLM only: it folds the routed-MoE \
                 quantities that split GLM's own run-to-run divergence, and no other arm has \
                 been shown not to reproduce itself"
            ),
        }
    }

    /// Arm `--divergence-log`: fold three per-layer quantities on the device so two runs of
    /// one input can be diffed to a (position, layer, quantity) coordinate.
    #[cfg(all(feature = "rocm", feature = "corruption-probe"))]
    pub fn arm_divergence_log(&mut self, folds: crate::probe::Folds) -> Result<()> {
        self.glm_for_probe()?.arm_divergence_log(folds)
    }

    /// Write the `--divergence-log`. After the run, never during it — the records are held in
    /// memory precisely so the measurement is not perturbed by its own instrument.
    #[cfg(all(feature = "rocm", feature = "corruption-probe"))]
    pub fn write_divergence_log(&mut self, path: &str) -> Result<()> {
        self.glm_for_probe()?.write_divergence_log(path)
    }

    /// Greedy-decode `req`, streaming each token to `sink` the moment it lands; return
    /// false from it to stop early. The delegating match is the whole seam — everything
    /// architecture-shaped is on the other side of it.
    ///
    /// **Every arm now returns [`Decoded`] itself**, so the match is five forwarding
    /// lines. It used to yield `(ids, stats)` and build the struct once below, because
    /// jscpd reported the two wrapping arms as the same twenty tokens; M10 gave `Decoded`
    /// a third field and moved GLM onto it, which left the arms textually distinct (each
    /// names its own method) and the hoist with nothing to do.
    ///
    /// **The two builds are separate blocks rather than one `#[cfg]`-attributed match**,
    /// which is the shape every other method here uses. The hoist forced it originally
    /// and it is kept for its own sake: featureless,
    /// the only surviving arm is the uninhabited one, so the match diverges and the `Ok`
    /// after it is `unreachable_code` — an error under this workspace's `-D warnings`. The
    /// split says the same thing without asking the compiler to reason about a match that
    /// has no reachable arms.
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
                Engine::V4(e) => e.decode(req, sink),
                Engine::K3(e) => e.decode(req, sink),
                Engine::Inkling(e) => e.decode(req, sink),
                Engine::V41(e) => e.generate(req, sink),
            }
        }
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
                Engine::V4(e) => e.score(ids),
                Engine::K3(e) => e.score(ids),
                Engine::Inkling(e) => e.score(ids),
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

/// Open the V4.1 engine arm and, when `--dspark` is set, its 3-layer drafter on the
/// secondary GPU (suppressing target offload so the two do not compete for GDDR6).
#[cfg(feature = "rocm")]
fn open_v41<'a>(
    dir: &str,
    cfg: &'a rivoli_artifact::v41_config::V41TextConfig,
    (capacity, knobs): (usize, PoolKnobs<'_>),
    spec: &OpenSpec,
) -> Result<Engine<'a>> {
    anyhow::ensure!(
        (0.0..=1.0).contains(&spec.dspark_min_conf),
        "--dspark-min-conf must be in 0.0..=1.0, got {}",
        spec.dspark_min_conf
    );
    let secondary = spec.secondary_gpu && spec.dspark_dir.is_none();
    let pin = crate::v41::pin::V41Pin::build(dir, cfg, pin_cfg(capacity, knobs, secondary))?;
    let drafter = match spec.dspark_dir.as_deref() {
        Some(d) => {
            tracing::info!(
                "DSpark drafter: {d} resident on the secondary GPU; target offload suppressed"
            );
            Some(crate::v41::dspark::DsparkDrafter::new(
                crate::v41::dspark::DsparkPin::load(d, cfg)?,
                cfg,
            )?)
        }
        None => None,
    };
    let eng = crate::v41::engine::V41Engine::new(dir, pin, cfg, spec.max_ctx)?;
    Ok(Engine::V41(Box::new(V41Arm {
        eng,
        drafter,
        dspark_min_conf: spec.dspark_min_conf,
    })))
}

/// Open the Inkling 2 member `dir` holds, on the pin its CONTAINER implies.
///
/// **Sniffed from the artifact, never from a flag.** `manifest.json`'s `f4_source`,
/// `mxfp8_source` and `nvfp4_source` are the converters' own statements that the experts are
/// routed slots, so the containers are told apart exactly as Glimmer's bf16 and fp8 ones are
/// (`ProjFmt::sniff`'s argument): a flag could disagree with the weights it describes, and
/// disagreeing here is not a crash but a wrong pin — the bf16 one reads expert slabs an
/// `.mxfp8`/`.f4` artifact does not carry, and fails at load.
///
/// The branches differ in ONE thing, residency: both members run the same text stack and the
/// same decode loop, so Mini's `.mxfp8` artifact is its own loop schedule over Small's pin
/// (`InklingPin::build_pooled`), its `.f4` artifact is the same pin over the smaller container,
/// and its native `.nvfp4` artifact is that pin over one pool per format block. A bf16 artifact
/// keeps the fixed layer-prefix partition and spends no knob — there is no pool for one to
/// describe. **Both members take this path** (Mini through
/// [`ArchCfg::InklingLoop`], Small through [`ArchCfg::Inkling`]), which is what makes an `.f4`
/// Small artifact open: before the `.f4` container existed, Small's arm named its pin directly
/// and a container it did not expect was a load error rather than a branch.
#[cfg(feature = "rocm")]
fn open_inkling<'a>(
    dir: &str,
    text: &'a InklingTextConfig,
    budget: (usize, PoolKnobs<'_>, bool),
    n_ctx: usize,
) -> Result<crate::inkling::engine::InklingEngine<'a>> {
    use crate::inkling::engine::InklingEngine;
    use rivoli_artifact::format::{has_f4_source, has_mxfp8_source, has_nvfp4_source};

    let (capacity, knobs, secondary_gpu) = budget;
    // `.nvfp4` FIRST: Mini's native artifact also carries the `.mxfp8` or `.f4` block for its
    // last layers. Every routed open reads the manifest's blocks through `routed_layer_plan`,
    // which refuses a gap or an overlap — so a directory two runs half-built is refused there.
    if has_nvfp4_source(dir) {
        InklingEngine::open_nvfp4(dir, text, pin_cfg(capacity, knobs, secondary_gpu), n_ctx)
    } else if has_f4_source(dir) {
        InklingEngine::open_f4(dir, text, pin_cfg(capacity, knobs, secondary_gpu), n_ctx)
    } else if has_mxfp8_source(dir) {
        InklingEngine::open_mxfp8(dir, text, pin_cfg(capacity, knobs, secondary_gpu), n_ctx)
    } else {
        InklingEngine::open_bf16(dir, text, (capacity, secondary_gpu), n_ctx)
    }
}

/// The run's budget joined to the pool knobs and the secondary-device gate — what a routed pin
/// takes. One function because every routed arm builds the identical value out of the same
/// inputs, and a second literal is what `build.rs`'s duplication gate reports.
#[cfg(feature = "rocm")]
fn pin_cfg(capacity: usize, knobs: PoolKnobs<'_>, secondary_gpu: bool) -> PinCfg<'_> {
    PinCfg {
        arena_refresh: knobs.arena_refresh,
        copy_via_cpu: knobs.copy_via_cpu,
        capacity,
        cache_policy: knobs.cache_policy,
        two_q: knobs.two_q,
        trace_path: knobs.trace_path,
        secondary_gpu,
        batch_rows: knobs.batch_rows,
    }
}

/// The device bytes a pin may use.
///
/// Lives here rather than in the CLI so that every consumer of the seam — `main` today,
/// `serve` next — spends the same budget: a budget that differed between two entry points
/// would look like a residency difference in every log line it produced.
#[cfg(feature = "rocm")]
fn device_budget(max_mem_gib: Option<u64>) -> Result<usize> {
    const GIB: f64 = (1u64 << 30) as f64;
    let (free, _total) = crate::device::mem_info()?;
    let Some(gib) = max_mem_gib else {
        let cap = free.saturating_sub(OS_RESERVE as usize);
        tracing::info!(
            "device pool budget {:.1} GiB (auto: free {:.1} GiB − {:.0} GiB OS reserve)",
            cap as f64 / GIB,
            free as f64 / GIB,
            OS_RESERVE as f64 / GIB,
        );
        return Ok(cap);
    };
    let bytes = (gib as usize) << 30;
    tracing::info!(
        "device pool budget {:.1} GiB (--max-mem, literal — no reserve; may OOM)",
        bytes as f64 / GIB
    );
    Ok(bytes)
}
