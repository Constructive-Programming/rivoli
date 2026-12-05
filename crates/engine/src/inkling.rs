//! The Inkling 2 engine arm: the looped decoder (Mini applies its 12 core layers three times),
//! block-attention-residual query banks, short convolutions on every k/v path, attention sinks,
//! and the per-pass message gates. One arm per architecture — the loop body is unlike the four
//! on record (glm/glimmer/k3/v4), so it lives in its own files rather than behind an arch flag.
//!
//! `geometry` is NOT gated on the backend (arithmetic over a config, touching no device, built
//! and tested by the deviceless CI arm); the pin, the launch composition (`forward`), and the
//! decode driver (`decode`) are `rocm`-gated.

pub mod geometry;
pub mod names;

/// The attention sub-block over `nrow` rows — serial decode at one, the k-row verify at `k`.
#[cfg(feature = "rocm")]
pub mod attention;
#[cfg(feature = "rocm")]
pub mod decode;
/// The MLP half, split out of `decode` by the 800-line soft cap.
#[cfg(feature = "rocm")]
pub mod decode_mlp;
#[cfg(feature = "rocm")]
pub mod engine;
#[cfg(feature = "rocm")]
pub mod forward;
/// Small's routed `.mxfp8` dispatch — the two-stream MoE block, split out of `decode` by the
/// 800-line soft cap.
#[cfg(feature = "rocm")]
pub mod moe_mxfp8;
/// The loop's machinery between the layers: the block-residual attend, the MessageGates, and the
/// schedule's bookkeeping visits — split out of `decode` and `forward` by the 800-line soft cap.
#[cfg(feature = "rocm")]
pub mod passes;
#[cfg(feature = "rocm")]
pub mod pin;
/// The k-row speculative verify (`verify`) and the `--verify-probe` instrument that scores it
/// against serial greedy (`verify_probe`) — both behind the feature AND the flag.
#[cfg(all(feature = "rocm", feature = "verify-probe"))]
pub mod verify;
#[cfg(all(feature = "rocm", feature = "verify-probe"))]
pub mod verify_layer;
#[cfg(all(feature = "rocm", feature = "verify-probe"))]
pub mod verify_probe;
/// The probe's host half — the bit fold, the row bounds, the examined-count verdict. Ungated, so
/// the deviceless arm runs its tests (`crate::score`'s argument).
#[cfg(any(test, feature = "verify-probe"))]
pub mod verify_tally;
