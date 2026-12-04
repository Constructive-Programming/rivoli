//! Qwen Sparse Attention (QSA) sublayer: 24 Q heads, 2 KV heads (GQA 12:1), head dim 256,
//! partial split-half RoPE over the first 64 dims, per-head sigmoid output gate from `q_proj`
//! (`[24, 512]` chunked per head into `[q(256) | gate(256)]`, trap T4), and 1M context sizing
//! (YaRN 262,144 → 1,048,576).
//!
//! # Key invariants (`docs/reference/qwen-architecture.md` §3, §7; MOD:793-830)
//!
//! 1. **Per-head Q/gate split (trap T4)**: head `h` owns `[512h .. 512h+256)` for query and
//!    `[512h+256 .. 512h+512)` for gate.
//! 2. **Norm → RoPE order**: zero-centred RMSNorm (`(1 + w)`) over `head_dim = 256` BEFORE
//!    partial split-half RoPE over `[0..64)`.
//! 3. **No silent dense fallback (trap T19)**: above `dense_token_ceiling` (2051 tokens),
//!    attention attends only the indexer's selected blocks plus the unscored tail.
//! 4. **Device-resident KV + D2D gather**: each QSA layer keeps its KV cache on device (`f32`,
//!    matching `launch_gqa_attend`'s native input) and gathers selected rows via stream-ordered
//!    `memcpy_dtod_async` (zero per-token K/V H2D traffic).
//!
//! # Module layout
//!
//! This file derives every width and the exact byte budget once ([`QsaGeom`], [`QsaSizing`]) and
//! owns the per-head Q/gate split, because both execution paths must use the same trap-T4
//! layout. `host` is the deviceless reference path; `device` is the device-resident path under
//! `rocm`.

use anyhow::{Result, ensure};
use rivoli_artifact::qwen_config::QwenTextConfig;

use super::indexer::{IndexerGeom, RopeSchedule};

/// Maximum tile height `QsaDeviceState::step_tile` accepts. The engine's `PREFILL_ROWS` is 8;
/// the tile scratch in `QsaDeviceState::new` is sized for exactly this many rows, and
/// [`QsaSizing`] counts it in both feature arms.
pub const QSA_TILE_ROWS_MAX: usize = 512;

/// Validated QSA layer geometry derived once from [`QwenTextConfig`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsaGeom {
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub gqa_group: usize,
    pub head_dim: usize,
    pub attn_scale: f32,
    pub norm_eps: f32,
    pub indexer: IndexerGeom,
}

impl QsaGeom {
    /// Derive and validate QSA geometry for `max_ctx` (up to 1M with YaRN).
    pub fn from_config(cfg: &QwenTextConfig, max_ctx: usize) -> Result<Self> {
        ensure!(cfg.hidden > 0, "QSA: hidden_size must be positive");
        ensure!(
            cfg.n_heads > 0
                && cfg.num_key_value_heads > 0
                && cfg.n_heads.is_multiple_of(cfg.num_key_value_heads),
            "QSA: n_heads ({}) must be a positive multiple of num_key_value_heads ({})",
            cfg.n_heads,
            cfg.num_key_value_heads
        );
        ensure!(
            cfg.head_dim > 0 && cfg.head_dim <= 1024,
            "QSA: head_dim {} outside 1..=1024",
            cfg.head_dim
        );
        ensure!(
            cfg.output_gate_type == "sigmoid",
            "QSA: output_gate_type must be \"sigmoid\", got {:?}",
            cfg.output_gate_type
        );
        let norm_eps = cfg.rms_norm_eps as f32;
        ensure!(
            norm_eps.is_finite() && norm_eps > 0.0,
            "QSA: rms_norm_eps {} narrowed to non-positive/non-finite {norm_eps}",
            cfg.rms_norm_eps
        );
        let indexer = IndexerGeom::from_config(cfg, max_ctx)?;
        Ok(Self {
            hidden: cfg.hidden,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.num_key_value_heads,
            gqa_group: cfg.n_heads / cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            attn_scale: (1.0 / (cfg.head_dim as f64).sqrt()) as f32,
            norm_eps,
            indexer,
        })
    }

    pub const fn rope(self) -> RopeSchedule {
        self.indexer.rope
    }
    pub const fn q_proj_width(self) -> usize {
        2 * self.n_heads * self.head_dim
    }
    pub const fn out_width(self) -> usize {
        self.n_heads * self.head_dim
    }
    pub const fn kv_width(self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    /// Bundled projection widths `(q_proj, kv, out, idx_q, idx_k, idx_qk)` derived once.
    const fn step_widths(self) -> QsaStepWidths {
        QsaStepWidths {
            q_w: self.q_proj_width(),
            kv_w: self.kv_width(),
            out_w: self.out_width(),
            idx_q_w: self.indexer.q_width(),
            idx_k_w: self.indexer.k_width(),
            idx_qk_w: self.indexer.qk_width(),
        }
    }

    /// Exact byte budget for `n_qsa_layers` QSA layers (see [`QsaSizing::new`]).
    pub fn sizing(self, n_qsa_layers: usize) -> Result<QsaSizing> {
        QsaSizing::new(self, n_qsa_layers)
    }

    /// Split `q_proj`'s fused output `[n_heads * 2 * head_dim]` into `(q, gate)`, each
    /// `[n_heads * head_dim]`, using Qwen's **per-head** layout (trap T4, MOD:805-807).
    pub fn split_q_and_gate_per_head(
        self,
        q_proj_row: &[f32],
        q_out: &mut [f32],
        gate_out: &mut [f32],
    ) -> Result<()> {
        let (n_heads, head_dim) = (self.n_heads, self.head_dim);
        let half_w = self.out_width();
        ensure!(
            q_proj_row.len() == 2 * half_w && q_out.len() == half_w && gate_out.len() == half_w,
            "split_q_and_gate_per_head: len mismatch q_proj={} q={} gate={} expected {half_w}",
            q_proj_row.len(),
            q_out.len(),
            gate_out.len()
        );
        for h in 0..n_heads {
            let src_q = h * 2 * head_dim;
            let dst = h * head_dim;
            q_out[dst..dst + head_dim].copy_from_slice(&q_proj_row[src_q..src_q + head_dim]);
            gate_out[dst..dst + head_dim]
                .copy_from_slice(&q_proj_row[src_q + head_dim..src_q + 2 * head_dim]);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct QsaStepWidths {
    q_w: usize,
    kv_w: usize,
    out_w: usize,
    idx_q_w: usize,
    idx_k_w: usize,
    idx_qk_w: usize,
}

/// Exact byte budget summary for QSA per-layer caches and per-layer scratch — consumed by the pin
/// floor calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaSizing {
    pub n_qsa_layers: usize,
    pub kv_per_layer_bytes: usize,
    pub indexer_per_layer_bytes: usize,
    pub per_layer_scratch_bytes: usize,
    pub total_kv_and_indexer_bytes: usize,
    pub total_scratch_bytes: usize,
}

impl QsaSizing {
    /// Compute exact per-layer KV, indexer, and per-layer scratch byte footprints for
    /// `n_qsa_layers` QSA layers, matching `QsaDeviceState::new` and `DeviceIndexerLayer::new`.
    pub fn new(geom: QsaGeom, n_qsa_layers: usize) -> Result<Self> {
        ensure!(n_qsa_layers > 0, "QsaSizing: n_qsa_layers must be positive");
        let g = geom;
        let max_ctx = g.rope().max_ctx();
        let f32_b = size_of::<f32>();
        // Device-resident f32 K and V caches (`k_cache_dev`, `v_cache_dev`).
        let kv_per_layer = 2 * max_ctx * g.kv_width() * f32_b;
        let indexer_per_layer = g.indexer.layer_cache_bytes();
        // Exact per-layer scratch allocations in `QsaDeviceState::new`. Decode scratch:
        // `k_sel_dev` + `v_sel_dev` (2 * max_sel * kv_w), `q_proj_dev`, `q_dev`, `gate_dev`,
        // `k_step_dev`, `v_step_dev`, `attn_out_dev`, `idx_qk_dev`.
        let decode_scratch = 2 * g.indexer.max_selected_tokens() * g.kv_width()
            + g.q_proj_width()
            + 3 * g.out_width()
            + 2 * g.kv_width()
            + g.indexer.qk_width();
        // Tile scratch, `QSA_TILE_ROWS_MAX` rows of: `q_proj_tile`; `q_tile`, `gate_tile`,
        // `attn_tile` (3 out_w) and the replicated `q_norm` (out_w); `k_tile`, `v_tile`
        // (2 kv_w) and the replicated `k_norm` (kv_w); `idx_q_tile` and its replicated norm
        // (2 idx_q_w); `idx_k_tile`; and the selected-block id slab (block_topk u32, one f32
        // slot each). The replicas hold a `width` vector repeated per flat row, so their size
        // is exactly `out_w`/`kv_w`/`idx_q_w` per tile row.
        let tile_scratch = QSA_TILE_ROWS_MAX
            * (g.q_proj_width()
                + 4 * g.out_width()
                + 3 * g.kv_width()
                + 2 * g.indexer.q_width()
                + g.indexer.k_width()
                + g.indexer.block_topk);
        let per_layer_scratch = (decode_scratch + tile_scratch) * f32_b;
        Ok(Self {
            n_qsa_layers,
            kv_per_layer_bytes: kv_per_layer,
            indexer_per_layer_bytes: indexer_per_layer,
            per_layer_scratch_bytes: per_layer_scratch,
            total_kv_and_indexer_bytes: n_qsa_layers * (kv_per_layer + indexer_per_layer),
            total_scratch_bytes: n_qsa_layers * per_layer_scratch,
        })
    }

    pub const fn total_bytes(self) -> usize {
        self.total_kv_and_indexer_bytes + self.total_scratch_bytes
    }
}

#[cfg(feature = "rocm")]
mod device;
mod host;

#[cfg(feature = "rocm")]
pub use device::{QsaDeviceState, QsaDeviceWeights, QsaTileCall, QsaTileIo, QsaTokenIo};
pub use host::{
    Bf16KvRows, QsaLayerState, QsaStepInputs, QsaStepOutput, SparseQuery,
    apply_sigmoid_output_gate_in_place, qsa_prefill_chunked_host, qsa_step_host,
    sparse_gqa_attend_query,
};
