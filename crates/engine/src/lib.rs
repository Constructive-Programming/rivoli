//! # rivoli-engine — the imperative shell
//!
//! The interpreter for `rivoli-core`'s plans: io_uring fetch, slot/tier
//! executors, the per-architecture pins and layer loops (glm, v4, k3, glimmer —
//! four loop bodies in four files, a measured decision, not debt), the one
//! `enum Engine` seam that `serve` and `main` program against, the run record
//! (contention witness + paired-dNLL slots — an unwitnessed number is
//! structurally unciteable), and eval. Instrument features live here, each
//! behind a feature AND a flag, never an env var.

// A device test in here takes the pool helper of `tests/common`, which names the crate.
#[cfg(all(test, feature = "rocm"))]
extern crate self as rivoli_engine;

/// Declare `rocm`-gated submodules of an engine arm without repeating `#[cfg(feature = "rocm")]`.
macro_rules! rocm_mods {
    ($($m:ident),+ $(,)?) => {
        $(
            #[cfg(feature = "rocm")]
            pub mod $m;
        )+
    };
}

/// The pooled-block sparse-attention index: which blocks a query may attend, and the device
/// state that scores and ranks them. Ungated at the module and gated inside it, like `v4`.
pub mod block_index;
#[cfg(feature = "rocm")]
pub mod device;
pub mod fetch;
pub mod glimmer;
#[cfg(feature = "rocm")]
pub mod glm;
// Ungated at the module and gated inside it, like `v4`: its geometry touches no device.
pub mod glm53;
/// Greedy decoding: the request's admission, the argmax pick and its refusal, and the one
/// loop every synchronous arm runs.
pub mod greedy;
pub mod indexer;
pub mod inkling;
/// `--divergence-log`: the (position, layer, quantity) localiser for a run-to-run divergence,
/// behind its own feature rather than `trace`'s because `trace` adds the class of
/// `device_sync` that is recorded to MASK this fault. The pure host fold it is scored against
/// lives in `rivoli_core::hash`, so a build without this feature still compiles that oracle.
#[cfg(all(feature = "rocm", feature = "corruption-probe"))]
pub mod probe;
// Ungated at the module and gated inside it, like `v4`: the fold schedule, the router
// weighting and the composed widths are arithmetic over a config that touches no device,
// and they are the half where a wrong answer is silent. `k3.rs` carries the arm's table.
pub mod k3;
/// Kimi delta attention, the linear attention two arms run.
pub mod kda;
pub mod qwen;
/// The carry of a recurrent layer, saved and rolled back per step.
pub mod recurrent_carry;
/// The resident-set vocabulary every arm's pin shares — resolved weight types, the placers
/// that build them, and the weights-only [`rivoli_core::residency::Floor`]. Gated here rather
/// than inside, because every item takes a `DeviceTier`.
#[cfg(feature = "rocm")]
pub mod resident;
#[cfg(feature = "rocm")]
pub mod routed;
// UNGATED, and that is the whole point (2026-08-16, both code reviews). It was
// `#[cfg(feature = "teacher-forcing")]`, whose comment claimed "the deviceless test arm —
// the only arm CI compiles — is where they are exercised". **False, and checked:** CI runs
// `cargo test --workspace --locked --no-default-features`, CLAUDE.md prescribes that and
// `cargo test --workspace`, and `tests/feature-matrix.sh` runs `-p rivoli --test docs
// --test invariants` — NOT ONE of them enables `teacher-forcing`, so these tests were
// compiled by a clippy step and executed by nothing. Including the NaN-seed test that
// caught a live defect on its first run. A check nothing runs is not a check (P7).
//
// Ungating costs a stock build ~100 lines of host arithmetic it will not call, and buys
// every prescribed command the tests. `Scored` next door is ungated on exactly this
// argument. The per-arm `score()` loops stay behind the feature — they name a device.
/// The routed-MoE machinery the two `.f4` arms share: one algorithm, per-arm inputs.
#[cfg(feature = "rocm")]
pub(crate) mod moe_shared;
pub mod moe_table;
pub mod pool_slot;
pub mod prompt_store;
pub mod score;
pub mod seam;
/// Option 2's execution half: the logit head (and later a layer suffix) on a second, discrete
/// GPU. Gated because every item names a `DeviceId`/`DeviceBuf`, which do not exist without the
/// backend; the plan itself is ungated in `rivoli_core::secondary`.
#[cfg(feature = "rocm")]
pub mod secondary;
/// Option 2's EXPERT half: a static slice of the routed experts preloaded on the second,
/// discrete GPU and computed concurrently with the primary's remaining experts. Gated for
/// [`secondary`]'s reason — every item names a `DeviceId` or a `SecondaryBuf` — while the
/// decision itself is ungated in `rivoli_core::secondary::plan_expert_tier`.
#[cfg(feature = "rocm")]
pub mod secondary_moe;
/// `--mtp`'s bookkeeping and step, shared by the arms whose checkpoint ships a draft layer.
pub mod speculative;
pub mod telemetry;
// Ungated at the module and gated inside it, unlike `glm`: this arm's layer classes, rotary
// tables and row selection are arithmetic over a config that touches no device, and they are
// the half where a wrong answer is silent. `v4.rs` carries the argument.
pub mod v4;
/// DeepSeek-V4.1-Flash-1017's storage half — the resident set with its `.f4` routed pool and
/// the two row-addressed Engram tables. Gated like `v4`'s device modules, because every item
/// names a `DeviceTier` or an open side file; the schedule it reads is ungated in
/// `rivoli_core::v41_schedule`.
#[cfg(feature = "rocm")]
pub mod v41;

// The seam's vocabulary, hoisted to the crate root: `rivoli_engine::Engine` is what a
// consumer programs against, and making it name the module the enum happens to live in is
// one more detail the second consumer could get wrong.
pub use seam::{
    ArchCfg, DecodeStats, Decoded, Engine, ExpertSource, GenSpec, OpenSpec, PoolKnobs, Scored,
    ScoredTop2, TokenSink,
};
