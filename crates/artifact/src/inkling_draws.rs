//! The two real-byte weight draws `NVFP4_EXPERT_REL_TOL` was measured on
//! (`docs/investigations/inkling-nvfp4.md`, N0), written ONCE so the oracle gate that measures the
//! tolerance and the device suite that is scored at it run on the same experts, the same routing
//! weights and the same activations. A tolerance measured on one draw and applied to another is a
//! number without provenance.
//!
//! Small's draws hang off the same table for the same reason
//! (`docs/investigations/native-fp4-census.md`, S1): its shape (4608/2304) is twice Mini's
//! dot length, so its fp32 floor is measured there, not inherited, and the device suite must score
//! the same bytes the floor was measured on.

use crate::format::{Safetensors, mxfp8_expert_prefix};
use anyhow::{Result, ensure};

/// The Inkling 2 Mini source shard (NFS; read through its mmap, so only touched pages travel).
pub const MINI_SHARD: &str =
    "/swarm/storage/ai/rivoli/inkling-2-mini-src/model-00001-of-00001.safetensors";

/// The Inkling 2 Small source checkpoint: 24 shards behind `model.safetensors.index.json`.
pub const SMALL_SRC: &str = "/swarm/storage/ai/rivoli/inkling-2-small-nvfp4-src";

/// Inkling 2 Mini's NVFP4 expert geometry: `hidden_size` 2304, `intermediate_size` 1152.
pub const MINI_NVFP4: crate::quant::Nvfp4Layout = crate::quant::Nvfp4Layout {
    hidden: 2304,
    inter: 1152,
};

/// Inkling 2 Small's NVFP4 expert geometry: `hidden_size` 4608, `intermediate_size` 2304
/// (`small-nvfp4/config.json`). One expert block is 17,915,920 bytes in a 17,920,000 stride.
pub const SMALL_NVFP4: crate::quant::Nvfp4Layout = crate::quant::Nvfp4Layout {
    hidden: 4608,
    inter: 2304,
};

/// One draw: two experts of one NVFP4 layer, their routing weights, and the activation's seed.
#[derive(Clone, Copy, Debug)]
pub struct ExpertDraw {
    pub label: &'static str,
    pub layer: usize,
    pub experts: [usize; 2],
    pub weights: [f32; 2],
    pub seed: u64,
}

/// Layer 0 experts 0+1 — the pair the S2 first-party golden pins byte for byte — and layer 19
/// experts 77+126, the last NVFP4 layer and two experts nothing else reads.
pub const MINI_NVFP4_DRAWS: [ExpertDraw; 2] = [
    ExpertDraw {
        label: "L00 e0+e1",
        layer: 0,
        experts: [0, 1],
        weights: [0.625, 0.375],
        seed: 0x1A,
    },
    ExpertDraw {
        label: "L19 e77+e126",
        layer: 19,
        experts: [77, 126],
        weights: [0.7, 0.3],
        seed: 0x2B,
    },
];

/// Small's two draws: the first NVFP4 layer's first pair, and the last NVFP4 layer's edges
/// (layer 39, experts 200 and 383 — `E = 384`). One shard each (1 and 14), so the two draws also
/// exercise the index's shard resolution rather than one file's whole payload.
pub const SMALL_NVFP4_DRAWS: [ExpertDraw; 2] = [
    ExpertDraw {
        label: "Small L00 e0+e1",
        layer: 0,
        experts: [0, 1],
        weights: [0.625, 0.375],
        seed: 0x3C,
    },
    ExpertDraw {
        label: "Small L39 e200+e383",
        layer: 39,
        experts: [200, 383],
        weights: [0.7, 0.3],
        seed: 0x4D,
    },
];

/// One draw with its experts read by the caller's reader — each suite reads what it scores (raw
/// projections, packed blocks) while the draw's identity stays here.
pub struct Loaded<T> {
    pub label: &'static str,
    pub experts: Vec<T>,
    pub weights: Vec<f32>,
    pub x: Vec<f32>,
}

impl ExpertDraw {
    /// Read both experts with `read(layer, expert)` and draw the `hidden`-wide activation.
    pub fn load<T>(&self, hidden: usize, mut read: impl FnMut(usize, usize) -> T) -> Loaded<T> {
        Loaded {
            label: self.label,
            experts: self.experts.iter().map(|&e| read(self.layer, e)).collect(),
            weights: self.weights.to_vec(),
            x: self.activation(hidden),
        }
    }

    /// The draw's activation: `n` deterministic uniform values in `[-1, 1)` (the post-RMSNorm
    /// `xn` the experts read is O(1)).
    pub fn activation(&self, n: usize) -> Vec<f32> {
        let mut s = self.seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }
}

/// Every draw of [`MINI_NVFP4_DRAWS`], each expert read by `read(shard, layer, expert)`, or NONE
/// when the shard is absent and not REQUIRED ([`open_mini_shard`]'s policy — absent while
/// `RIVOLI_INKLING_REQUIRED` is set is an error, so a demanded gate cannot pass empty).
pub fn load_mini_draws<T>(
    hidden: usize,
    read: impl FnMut(&Safetensors, usize, usize) -> T,
) -> Result<Vec<Loaded<T>>> {
    let src = open_mini_shard()?;
    Ok(load_draws(&MINI_NVFP4_DRAWS, src.as_ref(), hidden, read))
}

/// [`load_mini_draws`] for Small, from the two shards [`open_small_shard`] resolves out of the
/// 24-shard index — NONE under the same skip policy.
pub fn load_small_draws<T>(
    hidden: usize,
    read: impl FnMut(&Safetensors, usize, usize) -> T,
) -> Result<Vec<Loaded<T>>> {
    let src = open_small_shard()?;
    Ok(load_draws(&SMALL_NVFP4_DRAWS, src.as_ref(), hidden, read))
}

/// The one loader both members share: an absent source is zero draws, not an error.
fn load_draws<T>(
    draws: &[ExpertDraw],
    src: Option<&Safetensors>,
    hidden: usize,
    mut read: impl FnMut(&Safetensors, usize, usize) -> T,
) -> Vec<Loaded<T>> {
    let Some(src) = src else {
        return Vec::new();
    };
    draws
        .iter()
        .map(|d| d.load(hidden, |l, e| read(src, l, e)))
        .collect()
}

/// The Mini shard, or `None` when it is absent and `RIVOLI_INKLING_REQUIRED` is unset — the
/// Inkling suites' skip policy (`inkling_pins.rs`). Absent while REQUIRED is an error, so a gate
/// that was demanded cannot pass by not running.
pub fn open_mini_shard() -> Result<Option<Safetensors>> {
    open_source(MINI_SHARD, Safetensors::open_file)
}

/// The Small shards holding [`SMALL_NVFP4_DRAWS`]' expert tensors (layers 0 and 39), resolved
/// through the checkpoint index so the other 22 shards are never opened. Same skip policy.
pub fn open_small_shard() -> Result<Option<Safetensors>> {
    open_source(SMALL_SRC, |dir| {
        Safetensors::open_indexed(dir, |name| {
            SMALL_NVFP4_DRAWS
                .iter()
                .any(|d| name.starts_with(&mxfp8_expert_prefix(d.layer)))
        })
    })
}

/// The skip policy in one place: absent is a skip unless `RIVOLI_INKLING_REQUIRED` demands the
/// gate, in which case absence is a failure (a demanded gate cannot pass by not running).
fn open_source(
    path: &str,
    open: impl FnOnce(&str) -> Result<Safetensors>,
) -> Result<Option<Safetensors>> {
    if std::fs::metadata(path).is_err() {
        ensure!(
            std::env::var_os("RIVOLI_INKLING_REQUIRED").is_none(),
            "Inkling gate REQUIRED but did not run: {path} absent"
        );
        eprintln!("skip: {path} absent (set RIVOLI_INKLING_REQUIRED=1)");
        return Ok(None);
    }
    open(path).map(Some)
}
