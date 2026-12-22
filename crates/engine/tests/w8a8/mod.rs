//! The vendored W8A8 operator goldens as the engine's suites read them: the oracle lane's golden
//! reader, its list of the seven files, its regenerated draws, its real-weight rows and S1's
//! pinned flips, each `#[path]`-included ONCE here, plus the one read every suite makes. Shared by
//! `kernel_silu_mul_bf16.rs` and `qwen_expert_chain.rs`; a second copy of the read in a suite
//! would be a second place for the member magic to drift.
//!
//! No pin is checked here: the anchor gate (`crates/oracles/tests/w8a8_anchor.rs`) holds each
//! file to its `len`, `fnv` and the sha256s of `w8a8_anchor/provenance.json`, and the draws to
//! the pinned inputs.
// Compiled into two binaries, neither of which names every item.
#![allow(dead_code)]

#[path = "../../../oracles/tests/w8a8_anchor/draws.rs"]
pub mod draws;
#[path = "../../../oracles/tests/common/golden_read.rs"]
pub mod golden_read;
#[path = "../../../artifact/tests/common/live.rs"]
pub mod live;
#[path = "../../../oracles/tests/common/w8a8_goldens.rs"]
pub mod w8a8_goldens;
#[path = "../../../oracles/tests/common/w8a8_real.rs"]
pub mod w8a8_real;
#[path = "../../../oracles/tests/common/w8a8_s1.rs"]
pub mod w8a8_s1;

use golden_read::{GoldenSet, read_member};
use rivoli_core::legality::Arch;

/// The goldens' two weight draws.
pub const DRAWS: [&str; 2] = ["uniform", "gauss"];

/// The golden of `kind` (`decode`, `prefill` or `tables`) and `salt`.
pub fn golden(kind: &str, salt: &str) -> GoldenSet {
    read_member(Arch::Qwen4Moe, w8a8_goldens::golden_bytes(kind, salt))
        .expect("vendored W8A8 golden")
}

/// One weight draw's (or real layer's) SwiGLU in a golden: the gate and up halves of
/// `{draw}.up.out` (rows `[gate | up]`, each `draws::INTER` wide) and the `{draw}.h` first-party
/// computed from them.
pub struct SwigluTap {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub h: Vec<f32>,
}

/// [`SwigluTap`] of `draw` in `g`, its shapes checked against each other; `origin` (salt and
/// case) names the golden in the refusal.
pub fn swiglu_tap(g: &GoldenSet, draw: &str, origin: &str) -> SwigluTap {
    let w = draws::INTER;
    let up = golden_read::float(g, &format!("{draw}.up.out")).1;
    let h = golden_read::float(g, &format!("{draw}.h")).1;
    assert!(
        !h.is_empty() && h.len().is_multiple_of(w) && up.len() == 2 * h.len(),
        "{origin} {draw}: up.out {} against h {}",
        up.len(),
        h.len()
    );
    let half = |at: usize| {
        up.chunks_exact(2 * w)
            .flat_map(|r| r[at..at + w].iter().copied())
            .collect()
    };
    SwigluTap {
        gate: half(0),
        up: half(w),
        h: h.to_vec(),
    }
}
