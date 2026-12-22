//! The V4-family helpers the DeepSeek-V4.1 arm ([`crate::v41`]) is built from: layer
//! classification and compressor shapes ([`geometry`]), the rotary tables ([`rope`]), the
//! window/compressed selection arithmetic ([`select`]), and on the device the pin skeleton
//! ([`f4_pin`]), the hyper-connection sandwich ([`forward`]), the shared engine helpers
//! ([`engine`]) and the bf16 weight narrowing ([`kvcompress`]).
//!
//! > **CORRECTED 2026-12-19.** This was the DeepSeek-V4-Flash-0731 engine arm — its pin
//! > (`V4Pin`), attention block, trained-in block indexer (`blocksel`), MoE bridge and decode
//! > engine (`V4Engine`) — plus the helpers V4.1 borrowed from it. V4-0731 was dropped
//! > (`docs/investigations/standard-formats.md`) and its arm deleted; the module keeps its name
//! > because the helpers are V4-family arithmetic that V4.1, Qwen's indexer and the shared MoE
//! > path still import by this path. The arm's history (the reference engine `old:src/f4gpu.rs`,
//! > the M8 port and M15's scored selection) is in `docs/investigations/v4-scored-selection.md`
//! > and the git history before this date.

// **Not gated on the backend, and the device half is.** These three are arithmetic over a
// config that touches no device: layer classes, rotary tables, and which rows a query may
// read. CI has no `rocm` job, so anything behind that gate is compiled as often as someone
// runs it here — and this is the half where a wrong answer is silent. `crate::glimmer`'s
// `geometry` carries the same argument and the `old:` finding that produced it.
pub mod geometry;
pub mod rope;
pub mod select;

/// The device half. Gated, unlike the three above: these need a backend, and a featureless
/// build has none to give them.
#[cfg(feature = "rocm")]
pub mod engine;
/// The pin skeleton `V41Pin` instantiates over the snapshot it opens.
#[cfg(feature = "rocm")]
pub mod f4_pin;
#[cfg(feature = "rocm")]
pub mod forward;
#[cfg(feature = "rocm")]
pub mod kvcompress;
