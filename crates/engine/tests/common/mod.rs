//! The device-free half of the kernel-oracle scaffolding — the GENERIC slice of the old
//! tree's tests/common/mod.rs (lines 1-737 there). The V4 toy-model helpers are `v4.rs`.
//!
//! Originally shared by ten test binaries:
//! `docs`, `invariants`, `kernel`, `f4_attn`, `kvcompress_kernel`, `kvcompress_probe`,
//! `headtail`, `blockindex_kernel`, `f4_kernel` and `v4_oracle`.
//!
//! It was copy-pasted per file until 2026-07-30, and the copies had already started to
//! drift: two spellings of the same `Lcg` bug note, two `assert_close` bodies with the
//! same tolerance, and `f16b`/`u16b` present in one file and re-derived in the other.
//!
//! **A helper that touches a device TYPE is `#[cfg(feature = "rocm")]`-gated here, not
//! banished to the file that owns it.**
//!
//! > **CORRECTED 2026-08-06, reconciling two same-day corrections that disagreed.** The old
//! > rule — device types stay in the owning test file — was argued from the two backends:
//! > `dev` was `DeviceBuf` under HIP and `Buf` under Vulkan, "and that difference is the
//! > point of having two files". Vulkan was retired 2026-08-06, so that argument names
//! > something that no longer exists.
//! >
//! > Two agents corrected this independently within hours and landed on opposite answers.
//! > One deleted the rule and moved `dev`/`zeros`/`back`/`ok` here. The other kept it,
//! > re-derived on stronger ground: this module compiles into EVERY binary listed above, and
//! > `docs` and `invariants` are GPU-free registry checks, so a device type here would put
//! > both behind a device.
//! >
//! > **The second argument is right and the first is safe, because of a fact neither stated:
//! > the moved helpers are `#[cfg(feature = "rocm")]`.** Verified — `cargo check --test docs`
//! > featureless, with them present, is 0 errors. So they can live here, and the constraint
//! > that survives is the gate, not the location. Move a device helper here ungated and you
//! > break `docs` and `invariants`, which is the failure the second agent predicted.
//!
//! **Five older oracle files still spell their own uploader** (`f4_kernel`, `f4_attn`,
//! `headtail`, `kvcompress_kernel`, `blockindex_kernel`) and survive the duplication
//! gate only because their `.expect` strings differ — a half-migration, not a design.
//!
//! `dead_code` is allowed because this module is compiled into EACH test binary and none
//! uses every helper. The alternative is per-consumer cfg gates on a test utility, which is
//! more machinery than the warning is worth.
//!
//! **SPLIT 2026-08-15** under the file-size gate: this file is the umbrella, and the six
//! submodules below hold the code, grouped by what a reader is looking for — `reference` (the
//! host side of a comparison: the draw source, the fixture draws, the formulas), `scoring` (the
//! metric, the tolerance and the line they print), `asserts` (those promoted to a panic),
//! `upload` (the byte codecs and the `rocm`-gated device buffers), `geometry` (the shape
//! bundles) and `moe` (the expert-range launch chain). Bodies and their comments moved verbatim.
//!
//! The `scoring`/`asserts` seam is the one place the grouping was decided by a MEASUREMENT
//! rather than by reading: together they score 9.68 on CodeScene's Primitive Obsession rule —
//! the `assert_*` surface is `&[f32], &[f32], &str` by design and the ratio is a whole-file
//! property — and 10.0 apiece once separated. `scoring.rs`'s header carries it.
//!
//! **The re-export is a glob per submodule, and that is the point**: every `use common::{…}`
//! in the oracle files above resolves exactly as it did, so the split is invisible from
//! outside it — a move, not a rewrite. A helper that finds a second consumer still arrives at
//! `common`; it just lands in the submodule whose argument it shares.
#![allow(dead_code)]
#![allow(clippy::expect_used)]
#![allow(clippy::unwrap_used)]

mod asserts;
mod bf16_fold;
mod classes;
mod fp8_fold;
mod geometry;
mod reference;
mod rows;
mod scoring;
mod timing;
mod upload;
mod v4;

// `#[allow(unused_imports)]` for the reason the header gives `dead_code`, one lint further on:
// this compiles into EVERY test binary and none of them names an item from every submodule —
// `headtail.rs` reaches `scoring`, `asserts` and `upload` only, and rustc reported
// `reference::*` as an unused import there the first time this file was a glob umbrella
// (measured 2026-08-15; `-D warnings` makes that a build failure, not a warning).
//
// ONE grouped `use` rather than an attribute per line, and the grouping is what keeps the
// suppression honest: the allow covers the re-export block and nothing else, so a genuinely
// dead `use` inside a submodule still reports. A file-level `#![allow(unused_imports)]` here
// would propagate down the module tree into every submodule and suppress exactly that — the
// same argument the `DeviceBuf` re-export in `upload.rs` makes about attributing ONE item.
#[allow(unused_imports)]
pub use {
    asserts::*, bf16_fold::*, classes::*, fp8_fold::*, geometry::*, reference::*, rows::*,
    scoring::*, timing::*, upload::*, v4::*,
};

#[cfg(feature = "rocm")]
mod answer;
#[cfg(feature = "rocm")]
#[allow(unused_imports)]
pub use answer::*;

#[cfg(feature = "rocm")]
mod refusals;
#[cfg(feature = "rocm")]
#[allow(unused_imports)]
pub use refusals::*;

#[cfg(feature = "rocm")]
pub mod moe;

#[cfg(feature = "rocm")]
mod pool;
#[cfg(feature = "rocm")]
#[allow(unused_imports)]
pub use pool::*;

#[cfg(feature = "rocm")]
pub mod rans;

/// The DeepSeek-V4.1-1214 snapshot: `RIVOLI_V41_ART`, else the shell gates' default
/// (`tests/v41-snapshot.path`, embedded here so the two cannot drift).
pub fn v41_snapshot_dir() -> String {
    std::env::var("RIVOLI_V41_ART").unwrap_or_else(|_| {
        include_str!("../../../../tests/v41-snapshot.path")
            .trim()
            .to_string()
    })
}

/// The V4.1-1214 snapshot's directory and its shards, opened in place.
pub fn open_v41_snapshot() -> (String, rivoli_artifact::format::Safetensors) {
    let dir = v41_snapshot_dir();
    let st = rivoli_artifact::format::Safetensors::open_dir(&dir).expect("open snapshot");
    (dir, st)
}

// (`walk` stayed with its consumers — the cli crate's registry meta-gates own the one
// copy; the kernel-oracle scaffolding here never walks the tree.)

// ---------------------------------------------------------------------------------------
// V4 toy-model scaffolding — `v4.rs`: the toy fixture and the one-layer prefill driver the
// checkpoint-free V4 oracle suites share.
// ---------------------------------------------------------------------------------------

/// The shipped GLM-5.3-Flash geometry; a test overwrites the widths it shrinks.
pub fn glm53_dims(max_ctx: usize, rows: usize) -> rivoli_engine::glm53::geometry::Dims {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/measurement/glm53-flash-reference"
    );
    let cfg = rivoli_artifact::glm53_config::Glm53Config::load(dir).unwrap();
    rivoli_engine::glm53::geometry::Dims::new(&cfg.text, max_ctx, rows).unwrap()
}
