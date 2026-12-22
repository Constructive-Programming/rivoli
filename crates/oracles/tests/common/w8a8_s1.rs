//! S1's flips of the `module` family and of the real-weight rows, held in one place for every test
//! binary that pins them: the anchor's `w8a8_anchor/consumer.rs`, whose `S1_PINS` reads its module
//! rows from here, its `w8a8_anchor/real.rs`, and the engine's `qwen_expert_chain.rs` (through
//! `crates/engine/tests/w8a8/mod.rs`), which must reproduce them through the shipped kernels.
//! Included with `#[path]`, as `w8a8_goldens.rs` is.
//!
//! Provenance is `S1_PINS`'s, stated there.

/// The words of the golden `up.out` and `down.out` that S1's host model gets wrong, per weight
/// draw, summed over both salts, both module cases and both projections; in draw-name order (`BTreeMap` order, which the chain suite compares against).
pub const S1_MODULE_FLIPS: [(&str, usize); 2] = [("gauss", 42), ("uniform", 46)];

/// The same count on the real-weight golden, per layer (its records' prefix), over both
/// projections. Predicted 2026-12-22 by an exact-fma numpy replay of `Fp8Dot` over the vendored
/// bytes and the checkpoint's weights, before either reader ran.
pub const S1_REAL_FLIPS: [(&str, usize); 2] = [("L0", 8), ("L39", 14)];
