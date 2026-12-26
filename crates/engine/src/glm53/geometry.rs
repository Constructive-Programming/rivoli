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

/// The most rows one sparse-attention launch past the projections takes. Every such launch has a
/// buffer of `rows · heads · kv_rank` f32 or of `rows` block scores; at the longest context this
/// holds the scores to 256 MiB.
const ATTEND_ROWS: usize = 256;

/// The most drafts one step may verify: the head takes four rows in one launch, and a rejected
/// draft's rows must fit in the one block an index can drop.
pub const MAX_DRAFTS: usize = 3;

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

    /// Bytes of one layer's state: the latent cache and the index.
    pub const fn state_bytes(&self) -> usize {
        self.latent_bytes() + self.index.bytes()
    }

    /// The sizes in bytes of the scratch one pass of at most `rows` rows needs, which the layers
    /// share. `sparse::SparseScratch` allocates from this list, so its sum is what it takes.
    pub const fn scratch(&self, hidden: usize, rows: usize) -> SparseSizes {
        const F: usize = size_of::<f32>();
        let tile = self.index.tile_rows * F;
        SparseSizes {
            xq: rows * hidden * F,
            q: rows * self.q_rank * F,
            latent: rows * self.kv_rank * F,
            raw: rows * self.index.raw_width * F,
            blocks: rows * self.index.rule.budget * size_of::<u32>(),
            index_q: tile * self.index.heads * self.index.head_dim,
            weights: self.index.weight_bytes(),
            scores: self.index.score_bytes(),
            heads: tile * self.channels(),
            absorbed: tile * self.heads * self.kv_rank,
            attended: tile * self.heads * self.kv_rank,
        }
    }

    /// The attention logits' scale.
    pub fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }
}

/// Bytes of each of `sparse::SparseScratch`'s buffers, by its field names.
#[derive(Clone, Copy, Debug)]
pub struct SparseSizes {
    pub xq: usize,
    pub q: usize,
    pub latent: usize,
    pub raw: usize,
    pub blocks: usize,
    pub index_q: usize,
    pub weights: usize,
    pub scores: usize,
    pub heads: usize,
    pub absorbed: usize,
    pub attended: usize,
}

impl SparseSizes {
    pub const fn total(&self) -> usize {
        let rows = self.xq + self.q + self.latent + self.raw + self.blocks;
        let index = self.index_q + self.weights + self.scores;
        rows + index + self.heads + self.absorbed + self.attended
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
    /// Drafts a speculative step verifies; 0 in a run that loads no draft layer.
    pub drafts: usize,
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
            drafts: 0,
        };
        d.validate(cfg)?;
        Ok(d)
    }

    /// The same run drafting `drafts` tokens a step with the checkpoint's extra layer.
    pub fn drafting(self, drafts: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_DRAFTS).contains(&drafts),
            "{drafts} drafts a step outside 1..={MAX_DRAFTS}"
        );
        Ok(Self { drafts, ..self })
    }

    /// Layers the run holds: the decoder's, then the draft layer when it drafts.
    pub const fn held_layers(&self) -> usize {
        self.layers + (self.drafts > 0) as usize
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

    /// Bytes of recurrent and cached state over every held layer, which grows with the context
    /// and is charged to the budget before any expert is pinned: a drafting run's linear layers
    /// also hold what a rejected draft is rolled back from. The scratch the layers share is
    /// apart: [`SparseGeom::scratch`].
    pub fn state_bytes(&self, cfg: &Glm53TextConfig) -> usize {
        let sparse = (0..self.held_layers())
            .filter(|&l| cfg.is_sparse_attention(l))
            .count();
        let linear = super::linear::state_bytes(self, self.drafts > 0);
        (self.held_layers() - sparse) * linear + sparse * self.sparse.state_bytes()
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
        tile_rows: rows.min(ATTEND_ROWS),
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
pub(super) mod tests {
    use super::*;
    use crate::glm53::moe::{Held, MoeExtents};
    use rivoli_artifact::glm53_config::Glm53Config;

    pub fn shipped() -> Glm53TextConfig {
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
        // Per 4 tokens: 4 latent rows and one key. Fixed: 8 raw rows.
        let sparse = |ctx: usize| 11 * (ctx * 1024 + (ctx / 4 * 128 + 8 * 256) * 4);
        for ctx in [4096, 262_144] {
            assert_eq!(at(ctx).state_bytes(&cfg), linear + sparse(ctx));
        }
    }

    /// A drafting run holds one sparse layer more, and each linear layer twice, with the inputs of
    /// the two rows a rollback may replay.
    #[test]
    fn drafting_charges_the_extra_layer_and_the_rollback() {
        let cfg = shipped();
        let plain = Dims::new(&cfg, 4096, 1).unwrap();
        let on = plain.drafting(1).unwrap();
        assert_eq!((plain.held_layers(), on.held_layers()), (45, 46));
        let sparse = 4096 * 1024 + (4096 / 4 * 128 + 8 * 256) * 4;
        let saved = (64 * 128 * 128 + 3 * 8192 * 4 + 2 * 4096) * 4;
        let more = on.state_bytes(&cfg) - plain.state_bytes(&cfg);
        assert_eq!(more, sparse + 34 * saved);
        for refused in [0, MAX_DRAFTS + 1] {
            assert!(plain.drafting(refused).is_err());
        }
    }

    /// The shared scratch written out: rows of the pass, then rows of one launch.
    #[test]
    fn the_sparse_scratch_is_bounded_at_the_longest_context() {
        let cfg = shipped();
        let at = |ctx, rows| {
            let d = Dims::new(&cfg, ctx, rows).unwrap();
            d.sparse.scratch(d.hidden, rows)
        };
        let long = at(1_048_576, 2048);
        assert_eq!(long.scores, 256 << 20);
        let pass = 2048 * (4096 + 1536 + 512 + 256 + 512);
        let launch = 256 * (32 * 128 + 32 + 262_144 + 16_384 + 2 * 64 * 512);
        assert_eq!(long.total(), (pass + launch) * 4);
        let decode = (4096 + 1536 + 512 + 256 + 512) + (4096 + 32 + 1024 + 16_384 + 65_536);
        assert_eq!(at(4096, 1).total(), decode * 4);
        assert!(Dims::new(&cfg, 1_048_577, 1).is_err());
    }

    /// The scratch against the shapes written out: a decode step, and the widest tile, over raw slots
    /// and over records.
    #[test]
    fn the_mixtures_scratch_is_its_shapes() -> anyhow::Result<()> {
        let cfg = shipped();
        let held = |rows, h| anyhow::Ok(MoeExtents::new(&Dims::new(&cfg, 4096, rows)?, h).bytes());
        let bytes = |rows| held(rows, Held::Raw);
        let step = 4096 + 288 + 4096 + 8 * 4096 + 4096 + 2 * 12_288 + 16 * 2048 + 8 * 4096;
        assert_eq!(bytes(1)?, step * 4);
        let rows = 2048 * (4096 + 288 + 4096 + 8 * 4096);
        let tile = 256 * (4096 + 2 * 12_288 + 4096);
        assert_eq!(bytes(2048)?, (rows + tile + 64 * 2048) * 4);
        // A pool of records adds the one raw slot a tile unpacks into.
        for rows in [1, 2048] {
            assert_eq!(held(rows, Held::Records)? - bytes(rows)?, 25_174_016);
        }
        Ok(())
    }
}
