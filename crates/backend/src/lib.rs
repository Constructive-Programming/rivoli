//! # rivoli-backend — the waist
//!
//! One backend (HIP/ROCm, gfx1151), one seam: streams, events, signals,
//! `block_on`, the kernel launchers and their ABI wall, and the embedded `crates/kernels`
//! code object (every kernel, Rust since 2026-11-19; the C `kernels/*.hip` they replaced are
//! at tag `archive/hip-kernels` — `docs/investigations/rust-kernels.md`). Everything above imports
//! this seam and never a backend symbol; "bytes and spans, no format names" is the proven contract
//! — the old tree's memory substrate crossed the V4 port without one line of change
//! because this boundary held. Owns the `rocm` feature; without it the crate
//! compiles empty and the workspace still builds and tests (that featureless
//! build is a real, CI-tested configuration, not breakage).

pub mod abi;

#[cfg(feature = "rocm")]
pub mod gpustream;
#[cfg(feature = "rocm")]
pub mod hip;
// The ABI wall's macro invocations, split out of `hip.rs` 2026-08-15 under the 800-line
// file ceiling — and a third, `hip_attn`, split out of `hip_blocks` 2026-08-16 when the M9
// launchers landed, and a fourth, `hip_activation`, split out of `hip_linalg` 2026-11-18 by
// kernel family. PRIVATE and re-exported through `hip`, so the split is invisible from
// outside: `rivoli_backend::hip::launch_*` is still the only path, and which invocation file
// a launcher is declared in stays an authoring decision rather than an API one.
#[cfg(feature = "rocm")]
mod hip_activation;
#[cfg(feature = "rocm")]
mod hip_attn;
#[cfg(feature = "rocm")]
mod hip_blocks;
#[cfg(feature = "rocm")]
mod hip_decode_ops;
#[cfg(feature = "rocm")]
mod hip_latent;
#[cfg(feature = "rocm")]
mod hip_linalg;
#[cfg(feature = "rocm")]
mod hip_prefill_gemm;
#[cfg(feature = "rocm")]
mod hip_prefill_gr;
#[cfg(feature = "rocm")]
mod hip_prefill_ops;
#[cfg(feature = "rocm")]
mod hip_prefill_qsa;
#[cfg(feature = "rocm")]
mod hip_recurrent_rows;
// Direct FFI to libamdhip64 — the host half of HIP with no C++ shim (2026-11-18). `pub` for
// the engine's staging FFI (`fetch/stage.rs`), which named async.hip's symbols directly.
#[cfg(feature = "rocm")]
pub mod hiprt;
// The embedded Rust code object and the launch path (`crates/kernels`).
#[cfg(feature = "rocm")]
mod module;
// The gate's module-load reference (and the geometry it launches at) — see `module.rs`.
#[cfg(feature = "rocm")]
pub use module::{CodeObject, Geometry, KERNEL_ARCHS, LdsBytes};
/// The deviceless build embeds no code object.
#[cfg(not(feature = "rocm"))]
pub const KERNEL_ARCHS: &str = "none (deviceless build)";
// The Rust kernels' host halves — guards, geometry, launch — wrapped by `launchers!` rows,
// one module per kernel family.
#[cfg(feature = "rocm")]
mod launch;
#[cfg(feature = "rocm")]
pub use launch::{GEMV_SPLITK_MIN_IDIM, rivoli_hc_blend_only};
// The waist itself — Signal, block_on, NULL_STREAM, and the backend-neutral re-exports.
// Its items sit at the crate root (`rivoli_backend::Stream`), exactly where the old tree's
// `crate::backend::Stream` sat relative to its consumers.
#[cfg(feature = "rocm")]
mod waist;
#[cfg(feature = "rocm")]
pub use waist::*;
