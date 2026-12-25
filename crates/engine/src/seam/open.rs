//! Opening an engine: what [`Engine::open`] is given ([`OpenSpec`], [`PoolKnobs`], [`ArchCfg`])
//! and the arms it builds from it.

use super::Engine;
#[cfg(feature = "rocm")]
use super::V41Arm;
#[cfg(feature = "rocm")]
use super::budget::{device_budget, pin_cfg};

use anyhow::Result;
use rivoli_artifact::format::RoutedFmt;
use rivoli_artifact::glimmer_config::GlimmerConfig;
use rivoli_artifact::glm_config::ModelConfig;
use rivoli_artifact::glm53_config::Glm53Config;
use rivoli_artifact::inkling_config::{Inkling2Config, Inkling2LoopConfig};
// `rocm`-gated with its only user, `open_inkling`: a deviceless build has no arm that opens an
// Inkling pin, and `warnings = deny` makes an unused import a build error.
#[cfg(feature = "rocm")]
use rivoli_artifact::inkling_config::InklingTextConfig;
use rivoli_artifact::k3_config::K3Config;
use rivoli_artifact::qwen_config::{Qwen4MoeConfig, QwenConfig};
use rivoli_artifact::v41_config::V41Config;
use rivoli_core::cache::TwoQSplit;
use rivoli_core::legality::Arch;

/// What [`Engine::open`] needs REGARDLESS of architecture: the run's device budget and the
/// context it will allocate KV for. Bundled for the same reason as [`GenSpec`].
///
/// **The routed knobs left this struct at M7**: they were GLM-shaped, so a dense arm filling
/// them in would be filling fields nothing spends (`rivoli_core::legality`'s exact lie).
pub struct OpenSpec {
    /// `--max-mem` in GiB, taken LITERALLY when present. `None` auto-sizes; see
    /// `budget::OS_RESERVE`.
    pub max_mem_gib: Option<u64>,
    /// KV-slab capacity in tokens — a hard per-run ceiling, allocated once at startup.
    pub max_ctx: usize,
    /// `--no-secondary-gpu`'s inverse: may a discovered secondary device hold the pinned hot tail + `lm_head`?
    pub secondary_gpu: bool,
    /// `--mtp`: speculative decode with the checkpoint's draft layers, which a converted artifact
    /// holds in its `drafter/`; refused without them.
    pub mtp: bool,
    /// `--dspark`: the converted 3-layer DSpark drafter's directory. V4.1 only; `None` keeps
    /// the plain greedy loop, and `Some` also suppresses the target's secondary offload
    /// because the drafter owns that card's GDDR6 whole.
    pub dspark_dir: Option<String>,
    /// `--dspark-min-conf`: minimum top-16 softmax confidence (`0.0..=1.0`) for keeping a
    /// DSpark draft row; `0.0` disables confidence truncation.
    pub dspark_min_conf: f32,
    /// `--scales-in-ram` (V4.1 only) / `--expert-copy` (V4.1 and GLM-5.3-Flash): where a miss's
    /// bytes come from.
    pub expert_source: ExpertSource,
    /// `--fetch-ring N`: the routed pool's fetch ring exactly (a power of two, refused below the
    /// one the batch needs), so an arm with one read per miss can be run at the two-read arm's
    /// ring as a control. V4.1 only.
    pub fetch_ring: Option<usize>,
}

impl OpenSpec {
    /// A run with none of these flags typed, at `max_ctx`.
    pub fn stock(max_ctx: usize) -> OpenSpec {
        OpenSpec {
            max_mem_gib: None,
            max_ctx,
            secondary_gpu: true,
            mtp: false,
            dspark_dir: None,
            dspark_min_conf: 0.0,
            expert_source: ExpertSource::Snapshot,
            fetch_ring: None,
        }
    }
}

/// Where a snapshot arm's routed miss reads its expert from (`standard-formats.md` §5 D6).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ExpertSource {
    /// The snapshot as converted: two raw reads per miss, scales then weights.
    #[default]
    Snapshot,
    /// Every expert's scale run rANS-packed into host RAM at load (charged to the budget, P6):
    /// a miss reads only the weight run and the GPU inflates the scales beside it.
    ScalesInRam,
    /// A copy directory written by `pack_snapshot`, one contiguous record per miss: V4.1's
    /// rANS-head records, GLM-5.3-Flash's fused ones, which the pool keeps as they are.
    Copy(String),
}

/// The routed-expert pool's startup knobs — the ones that describe a POOL, which every routed
/// arm has and a dense architecture has none of. An arm may carry them and spend them on only
/// one of its artifacts (Mini's `.mxfp8` container has a pool; its bf16 one does not).
///
/// **The routed FORMAT is deliberately not here**, and its absence is what makes this one type
/// rather than two. GLM chooses between `.vq3` and `.i4` with `--mode`; V4.1's experts are FP4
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
    /// Routed like V4.1 — a pool, no format choice (the checkpoint ships MXFP4) — so the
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
    /// Qwen3.8-Flash-Next (`qwen4_exp`): 36 GDN + 12 QSA layers, FP8 block-128 MoE every layer,
    /// 4-wide Gated Residual, hashed n-gram PLE at layer 1.
    Qwen(&'a QwenConfig, PoolKnobs<'a>),
    /// Qwen4-35B-A3B (`qwen4_moe`): the sibling's text schema and engine under its own root
    /// spellings, so it opens through the same [`open_qwen`].
    Qwen4Moe(&'a Qwen4MoeConfig, PoolKnobs<'a>),
    /// DeepSeek-V4.1-Flash — a `.f4`-shaped pool and no format choice, so the same
    /// [`PoolKnobs`], and the text config is the borrowed authority: its Engram tables
    /// and shared-attention schedule are read by the engine, never re-derived here.
    V41(&'a V41Config, PoolKnobs<'a>),
    /// GLM-5.3-Flash — a pool over the snapshot's FP8 experts and no format choice.
    Glm5Next(&'a Glm53Config, PoolKnobs<'a>),
}

/// The refusals [`Engine::open`] can give from the config alone, so every build makes them
/// before it touches a device.
fn check_door(cfg: &ArchCfg<'_>, spec: &OpenSpec) -> Result<()> {
    if let ArchCfg::Glm5Next(cfg, _) = cfg {
        super::check_context_bounds(
            spec.max_ctx,
            cfg.text.max_position_embeddings,
            "GLM-5.3-Flash's native ceiling, which nothing extends",
        )?;
    }
    Ok(())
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
            Self::K3(..) => Arch::KimiK3,
            Self::InklingLoop(..) => Arch::Inkling2Loop,
            Self::Inkling(..) => Arch::Inkling2,
            Self::Qwen(..) => Arch::QwenFlashNext,
            Self::Qwen4Moe(..) => Arch::Qwen4Moe,
            Self::V41(..) => Arch::V41,
            Self::Glm5Next(..) => Arch::Glm5Next,
        }
    }
}

impl<'a> Engine<'a> {
    /// Open `dir` as a decode engine, on the arm `cfg` names.
    ///
    /// The config inside `cfg` is borrowed for the engine's whole life, so the caller must
    /// keep it — that borrow is what makes "the config this engine was built for"
    /// un-swappable. See [`ArchCfg`] for why the dispatch is on the config's TYPE rather
    /// than on an `Arch` handed alongside it.
    #[cfg(feature = "rocm")]
    pub fn open(dir: &str, cfg: ArchCfg<'a>, spec: OpenSpec) -> Result<Engine<'a>> {
        check_door(&cfg, &spec)?;
        // Before anything this process allocates on the device, or the guard counts it.
        crate::device::guard_sole_tenant()?;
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
            ArchCfg::K3(cfg, knobs) => {
                // A context door before the pin, and its ceiling is the attend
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
            ArchCfg::Qwen(cfg, knobs) => open_qwen(dir, &cfg.text, (capacity, knobs), &spec),
            ArchCfg::Qwen4Moe(cfg, knobs) => open_qwen(dir, &cfg.text, (capacity, knobs), &spec),
            ArchCfg::V41(cfg, knobs) => open_v41(dir, cfg.text(), (capacity, knobs), &spec),
            // Its floor charges the context's state and the passes' scratch, as Qwen's does.
            ArchCfg::Glm5Next(cfg, knobs) => {
                let pin = crate::resident::PinCfg {
                    expert_source: &spec.expert_source,
                    fetch_ring: spec.fetch_ring,
                    ..pin_cfg(capacity, knobs, spec.secondary_gpu)
                };
                use crate::glm53::engine::{DRAFTS, Glm53Engine};
                let run = (spec.max_ctx, if spec.mtp { DRAFTS } else { 0 });
                let e = Glm53Engine::open(dir, &cfg.text, pin, run)?;
                Ok(Engine::Glm53(e))
            }
        }
    }

    /// The refusal a build with no compute backend gives.
    #[cfg(not(feature = "rocm"))]
    pub fn open(dir: &str, cfg: ArchCfg<'a>, spec: OpenSpec) -> Result<Engine<'a>> {
        let _ = dir;
        check_door(&cfg, &spec)?;
        Self::ensure_backend()?;
        unreachable!("ensure_backend errored above in a backendless build")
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
    let pin = crate::resident::PinCfg {
        expert_source: &spec.expert_source,
        fetch_ring: spec.fetch_ring,
        ..pin_cfg(capacity, knobs, secondary)
    };
    let pin = crate::v41::pin::V41Pin::build(dir, cfg, pin)?;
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

/// Open either Qwen member: everything past the outer config is the shared text schema.
#[cfg(feature = "rocm")]
fn open_qwen<'a>(
    dir: &str,
    text: &'a rivoli_artifact::qwen_config::QwenTextConfig,
    (capacity, knobs): (usize, PoolKnobs<'_>),
    spec: &OpenSpec,
) -> Result<Engine<'a>> {
    crate::qwen::geometry::check_context(text, spec.max_ctx)?;
    let pin = pin_cfg(capacity, knobs, spec.secondary_gpu);
    let pin = crate::qwen::pin::QwenPin::build(
        dir,
        text,
        pin,
        (spec.max_ctx, crate::qwen::geometry::Speculative(spec.mtp)),
    )?;
    let e = crate::qwen::engine::QwenEngine::new(pin, text, spec.max_ctx)?;
    Ok(Engine::Qwen(e))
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

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)] // tests: panic-on-failure is the idiom

    use super::*;

    /// [`Engine::open`]'s refusal of a GLM-5.3-Flash run at `max_ctx`. It is given before any
    /// device call, so this runs in either build without one.
    fn glm5_next_refusal(max_ctx: usize) -> String {
        const CONFIG: &str =
            include_str!("../../../../docs/measurement/glm53-flash-reference/config.json");
        let cfg: Glm53Config =
            rivoli_artifact::schema::parse_config(CONFIG).expect("the vendored config loads");
        let knobs = PoolKnobs {
            cache_policy: "2q",
            two_q: TwoQSplit::default(),
            trace_path: None,
            arena_refresh: false,
            copy_via_cpu: false,
            batch_rows: 1,
        };
        let opened = Engine::open("", ArchCfg::Glm5Next(&cfg, knobs), OpenSpec::stock(max_ctx));
        opened.err().expect("refused at the door").to_string()
    }

    #[test]
    fn glm5_next_is_refused_past_its_native_context() {
        let past = glm5_next_refusal(1_048_577);
        assert!(past.contains("exceeds 1048576: GLM-5.3-Flash's"), "{past}");
    }
}
