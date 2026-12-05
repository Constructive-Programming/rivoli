//! The DeepSeek-V4.1-Flash-1017 arm: its resident weight set, its streamed `.f4` routed
//! experts, and the two row-addressed Engram tables.
//!
//! **A separate arm from [`crate::v4`], and the artifact crate already argued why at the
//! schema:** `V41Config` is not `V4Config` with optional fields — 40 text layers against 43,
//! fp8 at `[32, 32]` against `[128, 128]`, four shared KV producers instead of a compressor
//! per layer, an index-producer set that is a strict superset of the KV one, `rms_norm_eps
//! 1e-20` against `1e-6`, two 189 GiB Engram tables, and NO hash-routed layers. A pin
//! parameterised by an arch flag would be one `if` away from placing a V4 layer out of a V4.1
//! artifact, and every one of those differences is silent when it happens.
//!
//! **What is here is the storage half, not the loop.** [`pin`] resolves the resident set and
//! the routed pool; [`engram`] owns the two side files' row fetch. The engine, the layer loop
//! and the shared-KV/indexer/candidate state machine land together in the next change, and
//! this module deliberately does not guess at them: a half-written loop is a wrong-answer
//! path no shape check can see.
//!
//! **Gated on the backend**, unlike [`crate::v4`]'s arithmetic modules: every item below names
//! a `DeviceTier`, an `ExpertSet` or a `File` handle the engine opens. The schedule this arm
//! reads is ungated in `rivoli_core::v41_schedule`, so the state-machine rows are compiled and
//! scored on the deviceless CI arm whether or not this one builds.
//!
//! # The facts the two modules are built on
//!
//! | | V4-0731 | V4.1 |
//! |---|---|---|
//! | layers | 43 | 40 text + 3 DSpark (excluded by name) |
//! | routed | 256 FP4 experts, top-8 | 384 FP4 experts, top-6 |
//! | fp8 block | `[128, 128]` | `[32, 32]` |
//! | shared KV | one compressor per ratio-4 layer | 4 producers, 36 consumers |
//! | index keys | per layer | 8 producers, 4 of which own the key |
//! | Engram | none | layers 1 and 14, 188.98 GiB of side files |
//!
//! Nothing in that table is a parameter of [`crate::v4`]'s loop, and the port doc
//! (`docs/investigations/v41-port.md` §3) carries the full diff.

pub mod engram;
pub mod pin;

/// Rows one routed-expert submit carries.
///
/// `1` and not a preference: `moe_f4.rs` instantiates the FP4 expert range at `R = 1` only, so
/// a V4.1 decode is structurally single-row, exactly as V4's is. The batch shape the pool is
/// sized from is therefore `top_k · ROWS = 6` slots with no folded shared expert — V4.1's
/// shared expert is fp8 e4m3 and RESIDENT, so the `.f4` set holds 384 blocks per layer and
/// none of them is shared.
pub const ROWS: usize = 1;
