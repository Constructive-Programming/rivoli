//! What a GLM-5.3-Flash layer is shaped like, and the bytes its state takes.
//!
//! Arithmetic over [`Glm53TextConfig`]: no device, no feature gate. The config type pins the
//! shipped values; these are the relations the launchers assume on top of them, checked here so a
//! violation names its field instead of a kernel's guard code.

use crate::block_index::{BlockIndexShape, BlockRule};
use crate::kda::KdaGeom;
use anyhow::{Result, ensure};
use rivoli_artifact::glm53_config::Glm53TextConfig;

/// The fp8 block of every quantised weight, and the block its activation is quantised on.
pub const FP8_BLOCK: usize = 128;

/// The most f32 one tile's block scores take: a long context scores fewer rows per launch.
const SCORE_FLOATS: usize = 1 << 26;

/// Sparse attention: latent q and kv projections with no rotary, over the blocks the index picks.
#[derive(Clone, Copy, Debug)]
pub struct SparseGeom {
    pub heads: usize,
    /// Width of one head's q, k and v.
    pub head_dim: usize,
    pub q_rank: usize,
    /// Width of the one cached row a token leaves; a head's k and v are linear in it.
    pub kv_rank: usize,
    /// The index: `raw_width` is a token's `[key | gate]` pair.
    pub index: BlockIndexShape,
}

impl SparseGeom {
    pub const fn channels(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Bytes of one layer's bf16 latent cache.
    pub const fn latent_bytes(&self) -> usize {
        self.index.rule.max_ctx * self.kv_rank * size_of::<u16>()
    }

    /// The attention logits' scale.
    pub fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }
}

/// The routed mixture.
#[derive(Clone, Copy, Debug)]
pub struct MoeGeom {
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub route_scale: f32,
}

/// Everything the arm's modules size a buffer or a launch from.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    /// Layers `0..dense` run one MLP of `dense_inter`; the rest route experts.
    pub dense: usize,
    pub dense_inter: usize,
    /// SwiGLU's clamp.
    pub swiglu_limit: f32,
    pub norm_eps: f32,
    /// Residual streams, and the Sinkhorn passes and epsilon that mix them.
    pub streams: usize,
    pub sinkhorn_iters: usize,
    pub sinkhorn_eps: f32,
    pub linear: KdaGeom,
    pub sparse: SparseGeom,
    pub moe: MoeGeom,
    /// The most rows one pass carries.
    pub rows: usize,
}

impl Dims {
    /// Derive from the config for a context of `max_ctx` and passes of at most `rows` rows.
    pub fn new(cfg: &Glm53TextConfig, max_ctx: usize, rows: usize) -> Result<Self> {
        let d = Self {
            hidden: cfg.hidden_size,
            vocab: cfg.vocab_size,
            layers: cfg.num_hidden_layers,
            dense: cfg.first_k_dense_replace,
            dense_inter: cfg.intermediate_size,
            swiglu_limit: cfg.swiglu_limit as f32,
            norm_eps: cfg.rms_norm_eps as f32,
            streams: cfg.hc_mult,
            sinkhorn_iters: cfg.hc_sinkhorn_iters,
            sinkhorn_eps: cfg.hc_eps as f32,
            linear: linear(cfg),
            sparse: sparse(cfg, max_ctx, rows),
            moe: MoeGeom {
                experts: cfg.n_routed_experts,
                top_k: cfg.num_experts_per_tok,
                inter: cfg.moe_intermediate_size,
                route_scale: cfg.routed_scaling_factor as f32,
            },
            rows,
        };
        d.validate(cfg)?;
        Ok(d)
    }

    fn validate(&self, cfg: &Glm53TextConfig) -> Result<()> {
        ensure!(self.rows > 0, "a pass of no rows");
        let max_ctx = self.sparse.index.rule.max_ctx;
        ensure!(
            (1..=cfg.max_position_embeddings).contains(&max_ctx),
            "a context of {max_ctx} tokens outside 1..={}",
            cfg.max_position_embeddings
        );
        ensure!(
            cfg.index_topk.is_multiple_of(cfg.index_kpool),
            "index_topk {} is not whole blocks of {}",
            cfg.index_topk,
            cfg.index_kpool
        );
        ensure!(
            cfg.v_head_dim == cfg.qk_head_dim,
            "a value head of {} beside a key head of {}",
            cfg.v_head_dim,
            cfg.qk_head_dim
        );
        Ok(())
    }

    /// Bytes of recurrent and cached state over the whole stack, which grows with the context
    /// and is charged to the budget before any expert is pinned.
    pub fn state_bytes(&self, cfg: &Glm53TextConfig) -> usize {
        let sparse = (0..self.layers)
            .filter(|&l| cfg.is_sparse_attention(l))
            .count();
        let linear = self.linear.state_bytes() + self.linear.window_bytes();
        let index = self.sparse.index.bytes();
        (self.layers - sparse) * linear + sparse * (self.sparse.latent_bytes() + index)
    }
}

fn linear(cfg: &Glm53TextConfig) -> KdaGeom {
    let l = &cfg.linear_attn_config;
    KdaGeom {
        heads: l.num_heads,
        head_dim: l.head_dim,
        taps: l.short_conv_kernel_size,
        lower_bound: l.gate_lower_bound as f32,
        eps: cfg.rms_norm_eps as f32,
    }
}

fn sparse(cfg: &Glm53TextConfig, max_ctx: usize, rows: usize) -> SparseGeom {
    let index = BlockIndexShape {
        rule: BlockRule {
            group: cfg.index_kpool,
            budget: cfg.index_topk / cfg.index_kpool,
            max_ctx,
        },
        heads: cfg.index_n_heads,
        head_dim: cfg.index_head_dim,
        raw_width: 2 * cfg.index_head_dim,
        // The reference scales a score by `(heads * head_dim)^-1/2`; the factor is positive and
        // common to every block, so it cannot change which blocks win.
        score_scale: 1.0,
        tile_rows: rows
            .min(SCORE_FLOATS * cfg.index_kpool / max_ctx.max(1))
            .max(1),
    };
    SparseGeom {
        heads: cfg.num_attention_heads,
        head_dim: cfg.qk_head_dim,
        q_rank: cfg.q_lora_rank,
        kv_rank: cfg.kv_lora_rank,
        index,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom
mod tests {
    use super::*;
    use rivoli_artifact::glm53_config::Glm53Config;

    fn shipped() -> Glm53TextConfig {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../docs/measurement/glm53-flash-reference"
        );
        Glm53Config::load(dir).unwrap().text
    }

    /// The state term against the extents written out: 34 layers of a 64 x 128 x 128 state and
    /// three 8,192 x 4 windows, and 11 of a 512-wide bf16 latent beside their index.
    #[test]
    fn the_state_grows_with_the_context_and_counts_every_layer() {
        let cfg = shipped();
        let at = |ctx: usize| Dims::new(&cfg, ctx, 1).unwrap();
        let linear = 34 * (64 * 128 * 128 + 3 * 8192 * 4) * 4;
        // Per 4 tokens: 4 latent rows, one key, one score. Fixed: 8 raw rows and 32 weights.
        let sparse = |ctx: usize| 11 * (ctx * 1024 + (ctx / 4 * 129 + 8 * 256 + 32) * 4);
        for ctx in [4096, 262_144] {
            assert_eq!(at(ctx).state_bytes(&cfg), linear + sparse(ctx));
        }
    }

    #[test]
    fn a_long_context_scores_fewer_rows_per_launch() {
        let cfg = shipped();
        let tile = |ctx| Dims::new(&cfg, ctx, 2048).unwrap().sparse.index.tile_rows;
        assert_eq!((tile(4096), tile(1_048_576)), (2048, 256));
        assert!(Dims::new(&cfg, 1_048_577, 1).is_err());
    }
}
