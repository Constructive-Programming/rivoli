//! The GLM-5.2 engine arm: pin (resident placement + routed pool) and, next, the layer
//! loop. One arm per architecture — four loop bodies in four files is a measured
//! decision (`old:` zero cross-file clones between the loops), and a pin parameterised
//! by an arch flag is a GLM-shaped placement path one `if` away from running on the
//! wrong artifact.
//!
//! M4 scope (owner's design answers, 2026-08-15): single routed format per run, dense
//! attention, no MTP. The Rows dimension is designed in from day one anyway — Glimmer's
//! 72-minute prompt is what a rows retrofit costs — so [`MAXROW`] exists before anything
//! batches.
//!
//! **M12 (2026-08-17) spent that dimension**: `mtp.rs` is speculative decode, and the two-row
//! verify pass it rides needed no shape change anywhere — which is the retrofit that was
//! avoided, observed rather than predicted.

mod attn;
pub mod decode;
mod dsa;
pub mod engine;
mod forward;
mod mlp;
mod mtp;
pub mod pin;

/// The most token rows one forward pass may carry. 2 IS the MTP verify-pass shape, and since
/// M12 that pass exists: the real token at `pos` plus the head's draft for `pos + 1`, through
/// one read of every weight. The pin's batch bound and the loop's scratch were sized for it
/// from M4 because the union of `MAXROW` rows' expert picks is what
/// [`crate::routed::RoutedPool::submit`] must hold — a bound discovered mid-run is the
/// failure the pool's startup check exists to move to startup.
///
/// **Fixed at 2 by measurement, not taste.** Chained depth-2 drafts land at 4.4% acceptance on
/// this artifact (GLM-5.2 ships `num_nextn_predict_layers = 1`), so a three-row pass verifies
/// 1.559 tokens against 1.535 for two — more rows for no tokens. Reference engine's numbers,
/// not re-measured here.
pub const MAXROW: usize = 2;
