//! Qwen3.8-Flash-Next (`qwen4_exp`) engine arm: 48 layers as `12 × (3 × GatedDeltaNet +
//! 1 × QSA)`, 4-wide Gated Residual hyper-connections, hashed n-gram PLE embeddings at layer 1,
//! and FP8 block-128 MoE (512 experts, top-10 + 1 sigmoid-gated shared) on every layer.
//!
//! `geometry`, `ngram`, `indexer`, and `qsa` are ungated at the module level so the deviceless
//! CI arm compiles and tests the config-derived widths, YaRN schedules, residency floor
//! arithmetic, QSA/indexer host oracles, and n-gram hash state machine. The device-only modules
//! (`pin`, `ple`, `pool`, `gdn`, `engine`, `expert`, `forward`, `decode`) are `rocm`-gated.

pub mod geometry;
pub mod indexer;
pub mod ngram;
pub mod qsa;

rocm_mods!(
    decode, decode_moe, engine, expert, forward, gdn, mtp, pin, ple, pool, probe, step
);
