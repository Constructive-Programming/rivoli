//! DeepSeek-V4.1-Flash 3-layer DSpark speculative drafter (`mtp.0..2`), resident on the
//! secondary GPU (RX 5700 `gfx1010`, 7.98 GiB GDDR6 at 436 GB/s).
//!
//! Architecture (`inference/model.py::DSparkBlock`, `DSparkAttention`, `DSparkMarkovHead`):
//! - Captures `h.mean(dim=2)` at target layers `[37, 38, 39]` (`[1, 15360]` f32).
//! - `main_x = main_norm(main_proj(main_hidden))` (`[1, 5120]`).
//! - Prefill (`start_pos == 0`): seeds each DSpark layer's 128-row window KV cache from `main_x`.
//! - Draft (`start_pos > 0`): embeds `[seed_tok, noise, noise, noise, noise]` (`block_size = 5`),
//!   runs 3 DSpark layers (window KV + 5 draft KV rows, 128 MXFP4 experts top-3 + shared expert,
//!   shift-by-one HC `pre_mix`), then `norm(hc_pre(h, pre_mix))` -> `head` + `markov_head` to
//!   propose 5 draft tokens.

pub mod pin;

pub use pin::{DsparkLayerPin, DsparkPin};

use crate::secondary::SecondaryBuf;
use anyhow::Result;
use rivoli_artifact::v41_config::V41TextConfig;
use rivoli_backend::{DeviceGuard, DeviceId};

/// Per-layer window KV cache for one DSpark stage on `dev`.
struct DsparkLayerState {
    /// `[window_size, head_dim]` f32 ring buffer on `dev`.
    window_kv: SecondaryBuf,
}

/// Live 3-layer DSpark drafter state on `pin.dev` (RX 5700).
pub struct DsparkDrafter {
    pub pin: DsparkPin,
    layers: Vec<DsparkLayerState>,
    window: usize,
    head_dim: usize,
    block_size: usize,
    noise_token_id: u32,
}

impl DsparkDrafter {
    /// Allocate the 3-layer DSpark drafter over `pin` on `pin.dev`.
    pub fn new(pin: DsparkPin, cfg: &V41TextConfig) -> Result<Self> {
        let dev = pin.dev;
        let _guard = DeviceGuard::enter(dev)?;
        let (window, head_dim) = (cfg.sliding_window, cfg.head_dim);
        let mut layers = Vec::with_capacity(pin.layers.len());
        for _ in 0..pin.layers.len() {
            layers.push(DsparkLayerState {
                window_kv: SecondaryBuf::new(dev, window * head_dim * size_of::<f32>())?,
            });
        }
        Ok(Self {
            pin,
            layers,
            window,
            head_dim,
            block_size: cfg.dspark_block_size,
            noise_token_id: cfg.dspark_noise_token_id,
        })
    }

    pub fn device(&self) -> DeviceId {
        self.pin.dev
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn noise_token_id(&self) -> u32 {
        self.noise_token_id
    }

    /// Zero all 3 window KV rings between sequences.
    pub fn reset(&mut self) -> Result<()> {
        let _guard = DeviceGuard::enter(self.pin.dev)?;
        let bytes = self.window * self.head_dim * size_of::<f32>();
        for l in &mut self.layers {
            // SAFETY: `window_kv` is `bytes` long on `self.pin.dev`; nothing in flight.
            unsafe {
                rivoli_backend::fill_u32(l.window_kv.ptr_mut(), 0, bytes)?;
            }
        }
        Ok(())
    }
}
