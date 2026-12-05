//! The two real-byte weight draws `NVFP4_EXPERT_REL_TOL` was measured on
//! (`docs/investigations/inkling-nvfp4.md`, N0), written ONCE so the oracle gate that measures the
//! tolerance and the device suite that is scored at it run on the same experts, the same routing
//! weights and the same activations. A tolerance measured on one draw and applied to another is a
//! number without provenance.

use crate::format::Safetensors;
use anyhow::{Result, ensure};

/// The Inkling 2 Mini source shard (NFS; read through its mmap, so only touched pages travel).
pub const MINI_SHARD: &str =
    "/swarm/storage/ai/rivoli/inkling-2-mini-src/model-00001-of-00001.safetensors";

/// Inkling 2 Mini's NVFP4 expert geometry: `hidden_size` 2304, `intermediate_size` 1152.
pub const MINI_NVFP4: crate::quant::Nvfp4Layout = crate::quant::Nvfp4Layout {
    hidden: 2304,
    inter: 1152,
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
    mut read: impl FnMut(&Safetensors, usize, usize) -> T,
) -> Result<Vec<Loaded<T>>> {
    let Some(src) = open_mini_shard()? else {
        return Ok(Vec::new());
    };
    Ok(MINI_NVFP4_DRAWS
        .iter()
        .map(|d| d.load(hidden, |l, e| read(&src, l, e)))
        .collect())
}

/// The Mini shard, or `None` when it is absent and `RIVOLI_INKLING_REQUIRED` is unset — the
/// Inkling suites' skip policy (`inkling_pins.rs`). Absent while REQUIRED is an error, so a gate
/// that was demanded cannot pass by not running.
pub fn open_mini_shard() -> Result<Option<Safetensors>> {
    if std::fs::metadata(MINI_SHARD).is_err() {
        ensure!(
            std::env::var_os("RIVOLI_INKLING_REQUIRED").is_none(),
            "Inkling gate REQUIRED but did not run: {MINI_SHARD} absent"
        );
        eprintln!("skip: {MINI_SHARD} absent (set RIVOLI_INKLING_REQUIRED=1)");
        return Ok(None);
    }
    Safetensors::open_file(MINI_SHARD).map(Some)
}
