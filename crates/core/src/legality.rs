//! The (architecture × flag) legality table — **one** decider for "may this run ask for
//! that", and the refusal text lives in the table beside the verdict.
//!
//! The old tree answered this in two places: `arch.rs` carried presentation policy (which flags
//! `--help` shows per architecture) while `main.rs` carried nine hand-written refusals. Two
//! authorities that can independently judge one configuration is the silent-wrong hazard — a
//! flag hidden from help but still accepted, or accepted and then dropped, and a recorded command
//! line carrying a knob nothing spent. Here [`decide`] is the only judge, [`Outcome`] is its only
//! vocabulary, and a refusal's wording is data rather than prose scattered through the CLI.
//!
//! **Why the identity enums live in `rivoli-core`.** The DAG runs core ← artifact ← engine ←
//! cli, so core cannot name an artifact type. The table keys on the architecture, so the
//! architecture *identity* is core's and the *recognition* — which manifest spellings name it —
//! stays with the manifest reader (`rivoli_artifact::arch::from_manifest_str`, which re-exports
//! [`Arch`]), the shape `ModelConfig::scoring` already uses.
//!
//! **[`Mode`] is not a weight format, deliberately.** `RoutedFmt` lives in `rivoli-artifact` so
//! core cannot express "residency selects arithmetic" (the old tree's hybrid defect, where
//! `--max-mem` changed the output text). `Mode` is what the user typed; `RoutedFmt` is what the
//! pool stores; the CLI is the one place one becomes the other, and `Mode::Hybrid` has no
//! `RoutedFmt` at all — which is why it refuses here rather than resolving to a real format.

/// Declares [`Arch`], [`Arch::ALL`], `ARCH_COUNT` and [`Arch::ordinal`] from ONE list, the
/// shape of `defects!` in `crates/oracles/src/v4oracle/breakages.rs`.
///
/// With `ALL` and the count written out beside the enum, a variant could land with its
/// `ordinal`, `name` and `decide` arms while `ALL` and the count left it out: that compiled,
/// and the variant escaped every legality product test (reproduced while scouting the
/// qwen4-35b-a3b port, `docs/investigations/qwen4-35b-a3b-port.md` Q1). Generated from one
/// list, a variant outside it does not exist, and one inside it reaches `ALL` and the count
/// by construction.
///
/// List order is `ALL` order. The ordinal is still written per entry rather than taken from
/// the position, because the ordinals predate the list (`V41` is declared second and is `6`)
/// and are the dense index the completeness checks score; the `const` assertion after the
/// invocation holds them dense in every build.
macro_rules! arches {
    ($( $(#[$m:meta])* $v:ident => $o:literal ),+ $(,)?) => {
        /// The architectures the engine has, or will have, a decode path for. Parsed from the
        /// artifact manifest's `architectures` / `model_type` by
        /// `rivoli_artifact::arch::from_manifest_str`; an unrecognised value must REFUSE at
        /// startup rather than fall back to a default. Falling back to GLM is the specific
        /// mistake worth naming: it is the only value that would look like it worked.
        ///
        /// There is deliberately **no `--model`/`--arch` flag**: the artifact IS the model, and
        /// a flag naming the architecture is a flag that can disagree with the weights it
        /// describes. Disagreeing is not a crash — it launches the wrong decode path and
        /// produces fluent wrong text.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Arch { $( $(#[$m])* $v ),+ }

        /// How many architectures [`Arch::ALL`] carries, counted from the same list.
        const ARCH_COUNT: usize = [$( Arch::$v ),+].len();

        impl Arch {
            /// Every architecture, exactly once — the legality product test's first axis.
            pub const ALL: [Arch; ARCH_COUNT] = [$( Arch::$v ),+];

            /// Dense index into `0..ARCH_COUNT`. Not `cfg(test)`: the `const` assertion
            /// after the invocation reads it, so every build checks the ordinals.
            const fn ordinal(self) -> usize {
                match self { $( Arch::$v => $o ),+ }
            }
        }
    };
}

arches! {
    /// GLM-5.2: MLA (multi-head latent attention) + q-LoRA, with the DSA lightning indexer.
    GlmMoeDsa => 0,
    /// DeepSeek-V4.1-Flash (the 1214 snapshot): a NEW architecture, not a V4-0731 revision.
    /// Shared-K=V MQA whose compressed KV and index keys come from 4 and 8 source layers, 384
    /// routed FP4 experts top-6, two streamed Engram n-gram tables, and — unlike V4 — no
    /// `tid2eid` hash-routed layers. Recognised at the ROOT spelling only
    /// (`DeepseekV41ForCausalLM` / `deepseek_v41`); the nested `deepseek_v41_text` and
    /// `deepseek_v41_vision` are refused so a trimmed sub-config cannot choose a decode
    /// path, the shape [`Arch::Inkling2`] and Qwen already establish.
    ///
    /// Its legality row is [`deepseek_v41`]. The port plan is `docs/investigations/v41-port.md`.
    V41 => 6,
    /// Kimi-K3: 69 KDA (linear-attention) layers interleaved with 24 gated MLA layers, and
    /// routed experts that run in a 3584-wide LATENT rather than at `hidden_size` 7168.
    KimiK3 => 1,
    /// Muse Glimmer-30B: the first DENSE model here — no experts, no routing, nothing
    /// streamed. 52 layers of GQA 32Q/2KV with a sigmoid output gate, three sliding-window
    /// (2048) layers to every full one, and RoPE on the sliding layers only.
    MuseGlimmer => 2,
    /// Qwen3.8-Flash-Next (`qwen4_exp`): 36 gated-delta linear layers interleaved 3:1 with 12
    /// indexed sparse-attention layers, MoE on EVERY layer, a 4-wide hyper-connected residual
    /// stream in place of pre-norms, and a hashed n-gram table injected at one layer.
    ///
    /// **The first variant here with no engine arm behind it**: the sniff recognises the
    /// artifact and everything past it is owed. `docs/investigations/qwen-flash-next-port.md` is
    /// the plan of record and `docs/reference/qwen-architecture.md` the math; landing before any
    /// of it is the point — a surface that would have to refuse cannot be added quietly later.
    QwenFlashNext => 3,
    /// Inkling 2 Mini — Thinking Machines Lab, `inkling2_loop`: the looped member. 24 layers
    /// whose middle 12 run three passes over a block-residual stream, MoE every layer, NVFP4
    /// experts on layers 0–19 and MXFP8 on 20–23 in the CHECKPOINT — the converted artifact
    /// stores them dequantized bf16, which is why `--mode` falls back loudly here. **Armed
    /// since S5 (2026-11-24)**; the port plan is `docs/investigations/inkling2-port.md` and the
    /// math `docs/reference/inkling2-architecture.md`.
    Inkling2Loop => 4,
    /// Inkling 2 Small — 48 layers, no loop, MXFP8 experts; the P1 bigger-than-memory case,
    /// sharing Mini's text stack. **Armed since S6 (2026-11-25)** on native `.mxfp8` slots.
    Inkling2 => 5,
    /// Qwen4-35B-A3B (`qwen4_moe`): Qwen3.8-Flash-Next's architecture at new config values, a
    /// second MEMBER rather than a new shape — 40 layers as 10 × (3 gated-delta linear + 1
    /// indexed sparse), 256 routed FP8 experts top-8 on every layer, F32 scale grids at the
    /// source, and native positions to the ceiling with no YaRN. A variant of its own because
    /// the members differ at the doors (vocabulary, chat encoder, reply parser, converter aux
    /// contract), and a variant makes each door match compile-forced instead of silently
    /// handing this member the sibling's encoder; the legality row is SHARED (see [`decide`]).
    /// Recognised at the ROOT pair only; the nested `qwen4_moe_text` and `qwen4_moe_vision`
    /// are refused. The port plan is `docs/investigations/qwen4-35b-a3b-port.md`.
    Qwen4Moe => 7,
    /// GLM-5.3-Flash (`glm5_next`): a new architecture, not a GLM-5.2 revision. 34 KDA
    /// (linear-attention) layers and 11 sparse MLA layers without RoPE whose indexer scores keys
    /// pooled by four, four hyper-connected residual streams, and 288 routed FP8 experts top-8
    /// from layer 3 on. Recognised at the ROOT pair only; the nested `glm5_next_text` and
    /// `glm5_next_vision` are refused.
    Glm5Next => 8,
}

// The list makes every variant an `ALL` entry; this makes the ordinals honest, in every
// build rather than only under `cargo test`. `ALL` has `ARCH_COUNT` entries, so "each ordinal
// below `ARCH_COUNT` and none seen twice" is, by pigeonhole, "each of `0..ARCH_COUNT` exactly
// once" — the dense permutation the product tests' domain relies on.
const _: () = {
    let mut seen = [false; ARCH_COUNT];
    let mut i = 0;
    while i < ARCH_COUNT {
        let o = Arch::ALL[i].ordinal();
        assert!(
            o < ARCH_COUNT && !seen[o],
            "Arch ordinals are not dense: one repeats or lies outside 0..ARCH_COUNT"
        );
        seen[o] = true;
        i += 1;
    }
};

impl Arch {
    /// Short kebab name, for help headers, log lines and refusals.
    pub fn name(self) -> &'static str {
        match self {
            Arch::GlmMoeDsa => "glm-moe-dsa",
            Arch::KimiK3 => "kimi-k3",
            Arch::MuseGlimmer => "muse-glimmer",
            // The docs scope and the kebab name are the same string on purpose (`SCOPES` in
            // `crates/cli/tests/docs.rs`), so a refusal and the doc it sends the reader to
            // are searchable by one word. Both Qwen members share it on the Inkling argument
            // below: one docs scope, and `summary()` tells them apart.
            Arch::QwenFlashNext | Arch::Qwen4Moe => "qwen",
            // Both members return the SCOPE string, generalising the convention above: the
            // docs scope is the search unit, and one port plan covers both members. `name()`
            // is presentation-only (main's refusal and tracing lines, test messages) — nothing
            // parses it back and no gate asks for injectivity — so two variants may share it;
            // `summary()` is what tells the members apart in a log line (2026-11-23).
            Arch::Inkling2Loop | Arch::Inkling2 => "inkling",
            // Its own kebab name rather than `deepseek-v4`: the two checkpoints do NOT share
            // a config schema ([32,32] blocks, Engram, layered KV sources), so a refusal that
            // sent a V4.1 user to V4's docs would name the wrong schema.
            Arch::V41 => "deepseek-v41",
            // Not `glm-moe-dsa`, on V4.1's argument: the two GLMs share no config schema.
            Arch::Glm5Next => "glm5-next",
        }
    }

    /// One line naming the attention family, since that is what actually differs between
    /// the four — and what a "no decode path for this artifact" refusal wants to quote.
    pub fn summary(self) -> &'static str {
        match self {
            Arch::GlmMoeDsa => "MLA + q-LoRA, DSA lightning indexer",
            Arch::KimiK3 => "69 KDA + 24 gated MLA (NoPE), latent-space routed experts",
            Arch::MuseGlimmer => "dense GQA 32Q/2KV, gated, 3 sliding (2048) per full layer",
            Arch::QwenFlashNext => {
                "36 gated-delta linear + 12 indexed sparse, MoE every layer, 4-wide residual"
            }
            Arch::Qwen4Moe => {
                "30 gated-delta linear + 10 indexed sparse, MoE 256 top-8, 4-wide residual"
            }
            Arch::Glm5Next => {
                "34 KDA linear + 11 indexed sparse MLA (NoPE), 4-stream residual, MoE 288 top-8"
            }
            Arch::Inkling2Loop => {
                "24 layers, middle 12 looped ×3, block-residual queries, sconv + sinks, MoE 128 top-8"
            }
            Arch::Inkling2 => {
                "48 layers, block-residual queries, sconv + sinks, MoE 384 top-8, MXFP8 experts"
            }
            Arch::V41 => {
                "40 layers, shared-K=V MQA with 4/8 KV-index producers, 384 FP4 experts top-6, \
                 two Engram n-gram tables"
            }
        }
    }
}

/// What the user asked the routed experts to be stored as. See this module's header for
/// why this is NOT `RoutedFmt`: `Hybrid` names a run with more than one format in it and
/// therefore has no single format to map onto.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// 3-bit vector quantization — the smallest, and the M6 default.
    Int3Vq,
    /// 4-bit scalar quantization — the best measured quality, and the slowest.
    Int4,
    /// int4 for the hot experts, vq3 for the cold ones.
    Hybrid,
}

/// How attention selects the rows it attends over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnKind {
    /// Every position attends every earlier position.
    Dense,
    /// A leading sink plus a trailing window.
    Streaming,
    /// The trained-in DSA lightning indexer picks `index_topk` rows.
    Dsa,
    /// The MISA paper's multi-head indexer selection.
    Misa,
}

mod v41_knob;
mod vocab;
pub use v41_knob::V41Knob;
pub use vocab::{ATTNS, MODES, name_in, parse_in};

/// One thing a run can ask for, **whose answer can differ by architecture**. Closed on
/// purpose: the domain is exactly the flags whose legality is an architectural question, so
/// there is no second, informal list of "flags nobody checks".
///
/// Two kinds of flag are deliberately absent, and the distinction is the table's scope:
/// - `--bench` and `--port`, plus the positional artifact path, are the INVOCATION — which
///   of the two things this process is — not knobs on it. Their exclusivity is clap's.
/// - `--think` is a knob, but an architecture-independent one: no architecture here answers it
///   differently, and a row that reads `Support` everywhere is noise whose cost is real
///   ([`Flag::ALL`], the ordinal permutation and the product test all widen). **The rule: a flag
///   earns a row when some architecture would answer it differently, and not before.** A flag
///   that later grows per-arch variance gets its row then.
/// - `--prompt` and `--dump-ids` had rows at first and lost them to the same rule
///   (review 2026-08-16): both are IO facts of the invocation. `--ctx` stays — the KV ceiling is
///   answered per-architecture in principle, since K3's recurrent KDA state has no per-token KV
///   growth at all.
///
/// Note the asymmetry among the rows that do exist: `Mode` and `Attn` carry their value
/// because the answer differs per value (int4 decodes, hybrid does not), while
/// `CachePolicy` does not because all three of its values stand or fall together on any
/// given architecture. `V41Knob` carries WHICH knob, not a value: its four flags are
/// presence-judged like `CachePolicy`, and grouped because one architecture supports them and
/// the rest refuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flag {
    Mode(Mode),
    Attn(AttnKind),
    CachePolicy,
    MaxMem,
    Ctx,
    Trace,
    Mtp,
    V41Knob(V41Knob),
}

/// Where the valueless flags' ordinals start.
const VALUELESS: usize = MODES.len() + ATTNS.len();

/// How many (arch, flag) columns exist. The `5` is the count of valueless [`Flag`]
/// variants — `CachePolicy`, `MaxMem`, `Ctx`, `Trace`, `Mtp` — and the `4` the [`V41Knob`]
/// knobs, hand-written so adding one cannot quietly skip [`Flag::ALL`]: the array type then
/// mismatches.
///
/// > **CORRECTED 2026-08-31 (S1 review).** This once said `the 7 is the count of valueless
/// > variants` while the expression has always been `VALUELESS + 5`. The five are now named,
/// > so the next drift is a visible disagreement rather than an arithmetic one.
const FLAG_COUNT: usize = VALUELESS + 5 + 4;

impl Flag {
    /// Every flag value the CLI can present, exactly once — the product test's second
    /// axis, and the thing that makes "the test covers the whole product" a checkable
    /// claim rather than a comment.
    pub const ALL: [Flag; FLAG_COUNT] = [
        Flag::Mode(Mode::Int3Vq),
        Flag::Mode(Mode::Int4),
        Flag::Mode(Mode::Hybrid),
        Flag::Attn(AttnKind::Dense),
        Flag::Attn(AttnKind::Streaming),
        Flag::Attn(AttnKind::Dsa),
        Flag::Attn(AttnKind::Misa),
        Flag::CachePolicy,
        Flag::MaxMem,
        Flag::Ctx,
        Flag::Trace,
        Flag::Mtp,
        Flag::V41Knob(V41Knob::ScalesInRam),
        Flag::V41Knob(V41Knob::ExpertCopy),
        Flag::V41Knob(V41Knob::FetchRing),
        Flag::V41Knob(V41Knob::Dspark),
    ];

    /// Dense index over the whole flag domain, an exhaustive match rather than a cast so a
    /// new variant stops the build here. The value-carrying arms index their own
    /// vocabulary, so a `Mode` variant that is missing from [`MODES`] lands on
    /// `usize::MAX` and fails the permutation check, while one that is present shifts
    /// [`VALUELESS`] and makes [`Flag::ALL`]'s array length wrong — a compile error.
    ///
    /// `cfg(test)` because the completeness check is its only consumer and a function with
    /// no caller is surface this workspace deletes on sight. [`Arch::ordinal`] differs: a
    /// `const` assertion reads it in every build.
    #[cfg(test)]
    fn ordinal(self) -> usize {
        match self {
            Flag::Mode(m) => MODES
                .iter()
                .position(|(_, v)| *v == m)
                .unwrap_or(usize::MAX),
            Flag::Attn(a) => {
                MODES.len()
                    + ATTNS
                        .iter()
                        .position(|(_, v)| *v == a)
                        .unwrap_or(usize::MAX)
            }
            Flag::CachePolicy => VALUELESS,
            Flag::MaxMem => VALUELESS + 1,
            Flag::Ctx => VALUELESS + 2,
            Flag::Trace => VALUELESS + 3,
            Flag::Mtp => VALUELESS + 4,
            Flag::V41Knob(V41Knob::ScalesInRam) => VALUELESS + 5,
            Flag::V41Knob(V41Knob::ExpertCopy) => VALUELESS + 6,
            Flag::V41Knob(V41Knob::FetchRing) => VALUELESS + 7,
            Flag::V41Knob(V41Knob::Dspark) => VALUELESS + 8,
        }
    }

    /// How the user spelled it, so a refusal can quote the command line back instead of
    /// naming an enum variant the user has never seen.
    pub fn spelling(self) -> String {
        match self {
            Flag::Mode(m) => format!("--mode {}", name_in(&MODES, m)),
            Flag::Attn(a) => format!("--attn {}", name_in(&ATTNS, a)),
            Flag::CachePolicy => "--cache-policy".to_string(),
            Flag::MaxMem => "--max-mem".to_string(),
            Flag::Ctx => "--ctx".to_string(),
            Flag::Trace => "--trace".to_string(),
            Flag::Mtp => "--mtp".to_string(),
            Flag::V41Knob(k) => k.spelling().to_string(),
        }
    }
}

/// The verdict on one (architecture, flag) cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The run may proceed and the flag does what it says.
    Support,
    /// The run proceeds, but not as asked. The message names what it fell back to AND
    /// why, and the caller must SAY it — a silent degrade is how a benchmark ends up
    /// measuring something other than its own command line.
    FallbackLoudly(&'static str),
    /// The run does not start. The message names the deferral, so the user learns "not
    /// yet, and here is what it is waiting on" rather than "invalid value".
    Refuse(&'static str),
}

// --- The table. One function per architecture, dispatched once; every message is a
// --- named const (in `legality/messages.rs`) so the verdicts read as rows rather than as prose.

pub use messages::INKLING_TRACE_NEEDS_POOL;
use messages::*;

mod messages;

/// **The** legality decider. Total over `Arch × Flag` by the compiler: adding an architecture
/// breaks this match, adding a flag breaks [`glm`], and either way the build stops until the new
/// cell has an argued answer.
pub fn decide(arch: Arch, flag: Flag) -> Outcome {
    match arch {
        Arch::GlmMoeDsa => glm(flag),
        Arch::MuseGlimmer => muse_glimmer(flag),
        Arch::V41 => deepseek_v41(flag),
        Arch::KimiK3 => kimi_k3(flag),
        // One row for both Qwen members, on V4.1's precedent: the members differ in config
        // values and at the doors (vocabulary, chat encoder, reply parser), not in any answer a
        // flag can ask for. So the row's texts name neither member's counts.
        Arch::QwenFlashNext | Arch::Qwen4Moe => qwen(flag),
        Arch::Inkling2Loop => inkling2_loop(flag),
        Arch::Inkling2 => inkling2(flag),
        Arch::Glm5Next => glm5_next(flag),
    }
}

/// Kimi-K3's row — M9's arm, and most of it is two facts worked out flag by flag: **the
/// checkpoint chose the expert format**, and **69 of 93 layers are a recurrence, not an
/// attention with rows to select.**
///
/// `--mode` falls back loudly, forced the same way V4's was (`Refuse` would kill the no-flags
/// invocation on a clap default; [`muse_glimmer`]'s doc carries the argument). `--attn dense` is
/// `Support` on Glimmer's precedent and not V4's: K3's 24 MLA layers genuinely attend the whole
/// causal prefix — NoPE, unconditionally causal — and the KDA layers are no row selection at
/// all, so the flag contradicts nothing; on V4 EVERY layer attends a window plus pooled blocks,
/// so `dense` describes no layer and that cell falls back.
///
/// `--cache-policy` and `--max-mem` govern every token: the routed set is ~1.3 TiB against
/// ~115 GiB of budget, so residency is never the tail of a working set. `--ctx` sizes the 24 MLA
/// caches ONLY (the KDA state is context-free — this row's answer to the header's "a flag earns
/// a row when some architecture answers it differently"). `--trace` is the one cell BETTER than
/// on GLM: prefill is already token-sequential, so the v2 trace's token-major recovery is exact.
/// `--mtp` refuses with K3's OWN two blockers, because a sibling's wording would tell a user to
/// wait for the wrong thing.
fn kimi_k3(flag: Flag) -> Outcome {
    match flag {
        // Every value together: the checkpoint's format is the same whichever was typed.
        Flag::Mode(Mode::Int3Vq | Mode::Int4 | Mode::Hybrid) => {
            Outcome::FallbackLoudly(K3_FORMAT_IS_THE_CHECKPOINTS)
        }
        Flag::Attn(AttnKind::Dense) => Outcome::Support,
        Flag::Attn(AttnKind::Streaming | AttnKind::Dsa | AttnKind::Misa) => {
            Outcome::Refuse(K3_SPARSE_ATTN_HAS_NO_SUBSTRATE)
        }
        Flag::CachePolicy | Flag::MaxMem | Flag::Ctx => Outcome::Support,
        // No fallback and no refusal: a token-sequential prefill IS token-major, so the
        // capture is faithful and costs the run nothing to be honest about.
        Flag::Trace => Outcome::Support,
        Flag::Mtp => Outcome::Refuse(K3_MTP_NEEDS_TWO_KERNELS),
        Flag::V41Knob(k) => k.on(Arch::KimiK3),
    }
}

/// GLM-5.2's row of the table.
fn glm(flag: Flag) -> Outcome {
    match flag {
        Flag::Mode(Mode::Int3Vq | Mode::Int4) => Outcome::Support,
        Flag::Mode(Mode::Hybrid) => Outcome::Refuse(HYBRID_IS_A_PLAN),
        Flag::Attn(AttnKind::Dense) => Outcome::Support,
        Flag::Attn(AttnKind::Streaming | AttnKind::Dsa | AttnKind::Misa) => {
            Outcome::Refuse(SPARSE_ATTN_DEFERRED)
        }
        Flag::Mtp => Outcome::Refuse(MTP_DEFERRED),
        // The engine already DOES this fallback (`GlmEngine::new` reads
        // `RoutedPool::tracing()`); the table is what makes it something the user is
        // TOLD rather than something buried in an info line.
        Flag::Trace => Outcome::FallbackLoudly(TRACE_IS_TOKEN_MAJOR),
        Flag::CachePolicy | Flag::MaxMem | Flag::Ctx => Outcome::Support,
        Flag::V41Knob(k) => k.on(Arch::GlmMoeDsa),
    }
}

/// Muse Glimmer-30B's row — the first DENSE architecture here, and most of this row is that one
/// fact worked out flag by flag.
///
/// `--mode` falls back loudly rather than refusing: `Support` would record a knob nothing spent,
/// and `Refuse` would kill `rivoli GLIMMER_DIR --bench 4` on the clap default's resolved value,
/// which the user never typed. `--cache-policy` and `--trace` are presence-judged, so refusing
/// them costs an untyped run nothing. `--attn dense` is genuinely this model's attention.
///
/// `--mtp` is `Support` as of Track 3C: the artifact's `drafter/` may carry a DFlash block
/// drafter, and the engine refuses a run whose `drafter/manifest.json` is absent. The table
/// cannot see the artifact, so a legality `Refuse` would deny the flag on artifacts that do
/// carry one.
fn muse_glimmer(flag: Flag) -> Outcome {
    match flag {
        // Every value, together: on a dense model they do not differ, which is the same
        // shape the header notes for `CachePolicy` on any architecture.
        Flag::Mode(Mode::Int3Vq | Mode::Int4 | Mode::Hybrid) => {
            Outcome::FallbackLoudly(DENSE_HAS_NO_ROUTED_FORMAT)
        }
        Flag::Attn(AttnKind::Dense) => Outcome::Support,
        // The three sparse selections are GLM-shaped in different ways — `dsa` names a
        // trained-in indexer this checkpoint does not ship at all — but the deferral is the
        // same one, so it quotes the same reason rather than inventing a second wording.
        Flag::Attn(AttnKind::Streaming | AttnKind::Dsa | AttnKind::Misa) => {
            Outcome::Refuse(SPARSE_ATTN_DEFERRED)
        }
        Flag::CachePolicy => Outcome::Refuse(DENSE_CACHE_POLICY_IS_ONE_ANSWER),
        Flag::Trace => Outcome::Refuse(DENSE_HAS_NO_EXPERT_TRACE),
        // Support, not a refusal: the artifact decides whether a drafter is present, and the
        // engine refuses a `--mtp` run whose `drafter/manifest.json` is absent.
        Flag::Mtp => Outcome::Support,
        // `--max-mem` is the knob that decides how many of the 52 layers are pinned, and
        // `--ctx` sizes a KV cache this arm's floor CHARGES for (unlike GLM's, which
        // budgets weights only) — so both are not merely accepted here, they are the two
        // numbers the partition is a function of.
        Flag::MaxMem | Flag::Ctx => Outcome::Support,
        Flag::V41Knob(k) => k.on(Arch::MuseGlimmer),
    }
}

/// DeepSeek-V4.1's row — most of it is one fact worked out flag by flag: **this
/// architecture chooses neither its expert format nor its attention selection.**
///
/// EVERY value-carrying flag falls back loudly, forced the same way Glimmer's `--mode` was.
/// `--mode` because the checkpoint owns the format; every `--attn` value because it owns the
/// attention too — a ring plus pooled blocks from shared compressors, with the trained-in block
/// indexer ranking blocks natively.
/// `Support` would record a knob nothing spent and `Refuse` would kill runs on a flag that
/// contradicts nothing the user can change ([`muse_glimmer`]'s doc carries the no-flags half).
/// Refusing `--attn dsa` on the one arm whose attention IS natively block-sparse would kill
/// exactly the runs the flag describes.
///
/// `--cache-policy` and `--max-mem` are real here for a sharper reason than on GLM: the routed
/// experts are read in place from the snapshot and cannot all be resident on any configuration
/// this machine has, so the policy governs every token. `--ctx` sizes the KV ring, the
/// compressed regions and the indexer's score scratch; memory is its only bound. `--mtp` is
/// refused (no R>1 expert kernel); DSpark is the speculative path.
fn deepseek_v41(flag: Flag) -> Outcome {
    match flag {
        // Every value together: the checkpoint's format is the same whichever was typed.
        Flag::Mode(Mode::Int3Vq | Mode::Int4 | Mode::Hybrid) => {
            Outcome::FallbackLoudly(EXPERT_FORMAT_IS_THE_SNAPSHOTS)
        }
        Flag::Attn(AttnKind::Dense) => {
            Outcome::FallbackLoudly(WINDOW_PLUS_BLOCKS_HAS_NO_DENSE_PATH)
        }
        // Every sparse value together, like `--mode`: the checkpoint's attention is the
        // same whichever was typed, and its own indexer does the selecting — the row doc
        // carries the argument.
        Flag::Attn(AttnKind::Streaming | AttnKind::Dsa | AttnKind::Misa) => {
            Outcome::FallbackLoudly(BLOCK_INDEXER_SELECTS_NATIVELY)
        }
        // The three knobs that are MORE real here than on GLM: the routed experts cannot all
        // be resident on this machine, so residency governs every token rather than the tail
        // of a working set — and `--ctx` sizes both the KV ring and the compressed region.
        Flag::CachePolicy | Flag::MaxMem | Flag::Ctx => Outcome::Support,
        Flag::Trace => Outcome::FallbackLoudly(TRACE_PREFILL_IS_ONE_PASS),
        // NOT the shared `MTP_DEFERRED`: that one says the head is not loaded and the verify
        // pass is not built, and describes a decode-loop increment on a batch shape already
        // designed in. Here the blocker is one instantiation lower down and no other arm
        // shares it, so quoting GLM's wording would tell a user to wait for the wrong thing.
        Flag::Mtp => Outcome::Refuse(MTP_NEEDS_A_MULTI_ROW_EXPERT_KERNEL),
        // The arm these knobs exist for: its snapshot is what they read.
        Flag::V41Knob(k) => k.on(Arch::V41),
    }
}

/// The Qwen row, shared by both members (Qwen3.8-Flash-Next's arm live since S6). `--mode` and
/// `--attn` fall back loudly because the checkpoint owns both the FP8 block-128 expert format and
/// the gated-delta / QSA attention schedule; `--cache-policy`, `--max-mem` and `--ctx` are
/// supported; `--trace` refuses (the arm does not hand its router's scores to the pool). `--mtp` is supported: an artifact without
/// `drafter/` is refused later, when the pin is built (`--mtp needs the artifact's drafter/`). The
/// texts name no member's counts: `the_shared_qwen_texts_name_no_member`.
fn qwen(flag: Flag) -> Outcome {
    routed_row(flag, QWEN)
}

const QWEN: RoutedCells = RoutedCells {
    arch: Arch::QwenFlashNext,
    format: EXPERT_FORMAT_IS_FP8_BLOCK128,
    dense: Outcome::FallbackLoudly(QWEN_ATTN_IS_GDN_PLUS_QSA),
    sparse: Outcome::FallbackLoudly(QWEN_ATTN_IS_GDN_PLUS_QSA),
    cache_policy: Outcome::Support,
    trace: Outcome::Refuse(QWEN_TRACE_NOT_AVAILABLE),
    mtp: Outcome::Support,
};

/// GLM-5.3-Flash's row. `--mode` and `--attn` fall back loudly because the checkpoint owns both
/// (`Refuse` would kill the no-flags invocation, [`muse_glimmer`]'s argument); the pool's knobs
/// and `--ctx` are real, and the engine bounds `--ctx` by the native 1,048,576 positions.
/// `--trace` degrades because the experts stream through the pool that writes it while prefill
/// is layer-major. `--mtp` drafts with the layer the checkpoint stores after the decoder's.
/// Everything else has no implementation on this architecture and refuses.
fn glm5_next(flag: Flag) -> Outcome {
    let own = RoutedCells {
        arch: Arch::Glm5Next,
        dense: Outcome::FallbackLoudly(GLM5_NEXT_ATTN_IS_THE_CHECKPOINTS),
        sparse: Outcome::FallbackLoudly(GLM5_NEXT_ATTN_IS_THE_CHECKPOINTS),
        trace: Outcome::FallbackLoudly(GLM5_NEXT_TRACE_PREFILL_IS_LAYER_MAJOR),
        ..QWEN
    };
    routed_row(flag, own)
}

/// **Inkling 2 Mini's row, as of S5 (2026-11-24)** — the looped bf16 member. Its own two
/// cells say what a fixed layer prefix costs: `--mode` names a container the converted artifact
/// no longer has, and `--cache-policy` names a choice a static prefix does not offer. Everything
/// else is [`SMALL`]'s. Pinned by `inkling2_loop_row_is_the_s5_truth`.
fn inkling2_loop(flag: Flag) -> Outcome {
    routed_row(flag, MINI)
}

const MINI: RoutedCells = RoutedCells {
    arch: Arch::Inkling2Loop,
    format: INKLING_MINI_FORMAT_IS_BF16,
    cache_policy: Outcome::Refuse(INKLING_MINI_CACHE_POLICY_IS_PREFIX),
    ..SMALL
};

/// **Inkling 2 Small's row, as of S6 (2026-11-25)** — the bigger-than-memory member, and the
/// first Inkling row with a routed pool: the ~600 GB `.mxfp8` set makes `--cache-policy`,
/// `--max-mem` and `--ctx` REAL where Mini refuses or ignores them (and `--trace`, which both
/// accept since 2026-12-01). The text stack is ONE stack, so Mini's
/// row is this one but for the cells [`MINI`] names. Pinned by `inkling2_row_is_the_s6_truth`.
fn inkling2(flag: Flag) -> Outcome {
    routed_row(flag, SMALL)
}

const SMALL: RoutedCells = RoutedCells {
    arch: Arch::Inkling2,
    format: INKLING_SMALL_FORMAT_IS_MXFP8,
    dense: Outcome::Support,
    sparse: Outcome::Refuse(INKLING_SPARSE_ATTN_UNSUPPORTED),
    cache_policy: Outcome::Support,
    // The ARTIFACT's fact (corrected 2026-12-01 from Mini's "bf16 arm" refusal): the pool
    // writes it, and `Engine::open` refuses a pool-less artifact with
    // [`INKLING_TRACE_NEEDS_POOL`]. Mini's `--mode`/`--cache-policy` cells share the stale
    // premise and are owed to their own change.
    trace: Outcome::Support,
    mtp: Outcome::Refuse(INKLING_MTP_NOT_LOADED),
};

/// What differs between the architectures [`routed_row`] answers for, named so a transposed
/// pair is visible. `arch` is the one the [`V41Knob`] cells are decided for.
#[derive(Clone, Copy)]
struct RoutedCells {
    arch: Arch,
    /// Why no `--mode` value changes how the experts are stored.
    format: &'static str,
    /// `--attn dense`.
    dense: Outcome,
    /// The three sparse selections, which stand or fall together.
    sparse: Outcome,
    cache_policy: Outcome,
    trace: Outcome,
    mtp: Outcome,
}

/// The row of a routed architecture whose CHECKPOINT fixes the expert format, so `--mode` falls
/// back loudly and the budget and the KV ceiling are real. BY VALUE, so a new flag is a compile
/// error here rather than a wildcard.
fn routed_row(flag: Flag, own: RoutedCells) -> Outcome {
    match flag {
        Flag::Mode(Mode::Int3Vq | Mode::Int4 | Mode::Hybrid) => Outcome::FallbackLoudly(own.format),
        Flag::Attn(AttnKind::Dense) => own.dense,
        Flag::Attn(AttnKind::Streaming | AttnKind::Dsa | AttnKind::Misa) => own.sparse,
        Flag::CachePolicy => own.cache_policy,
        Flag::MaxMem | Flag::Ctx => Outcome::Support,
        Flag::Trace => own.trace,
        Flag::Mtp => own.mtp,
        Flag::V41Knob(k) => k.on(own.arch),
    }
}

#[cfg(test)]
mod tests;
