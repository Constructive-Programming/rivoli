//! Qwen Sparse Attention (QSA) lightning indexer: geometry, block-key pipeline, block selection,
//! and per-layer cache state. The rotary schedules live in `rope`.
//!
//! Contract (`docs/reference/qwen-architecture.md` §3, §7; MOD:622-717):
//! - MQA indexer: 4 Q heads + 1 shared K head, `head_dim = 128`, `index_qk_proj` `[512 | 128]`.
//! - Query: zero-centred RMSNorm → partial split-half RoPE over `[0..64)` at `pos`.
//! - Block key (4 tokens/block): fp32 mean-pool → zero-centred RMSNorm → partial RoPE at block
//!   START `b * 4` (TR Eq. 13-14, trap T7).
//! - Score: `sum_h ReLU(<q_h, kbar_b>) / sqrt(128)` in fp32 (no learned head weights, trap T6).
//! - Selection: reuses [`crate::v4::select::scored_rows`] (512 blocks / 2048 tokens + unscored
//!   `visible % 4` tail → provably dense at `visible <= 2051`, traps T8/T19).
//! - 1M context: native on one member; on the other factor-4 static YaRN (262,144 → 1,048,576)
//!   with NTK-by-parts ramp and `attention_factor = 0.1 * ln(4) + 1` on `(cos, sin)`.

use anyhow::{Result, ensure};
use rivoli_artifact::qwen_config::QwenTextConfig;

use crate::v4::geometry::LayerKind;
use crate::v4::select::{Extent, SelRule, scored_rows};

mod rope;
#[cfg(feature = "rocm")]
pub(crate) use rope::DeviceRopeSpan;
pub use rope::{
    NATIVE_MAX_CTX, RopeSchedule, YARN_1M_MAX_CTX, YARN_BETA_FAST, YARN_BETA_SLOW, YarnRampCfg,
    yarn_ramp_bounds,
};

/// Append range validated against a sequence cache's current length and `max_ctx`.
#[derive(Clone, Copy)]
pub(crate) struct AppendSpan {
    pub start_pos: usize,
    pub n_tokens: usize,
    pub len: usize,
    pub max_ctx: usize,
}

impl AppendSpan {
    /// `start_pos .. start_pos + n_tokens` against a cache of `len`, with the ceiling read from
    /// `rope` — the one place an append's `max_ctx` is derived, so host and device paths cannot
    /// validate against different ceilings.
    pub(crate) fn at(rope: RopeSchedule, start_pos: usize, n_tokens: usize, len: usize) -> Self {
        Self {
            start_pos,
            n_tokens,
            len,
            max_ctx: rope.max_ctx(),
        }
    }
}

/// Per-head RMSNorm + partial RoPE parameters for host-side head buffers.
#[derive(Clone, Copy)]
pub(crate) struct HeadNormRope<'a> {
    pub rope: RopeSchedule,
    pub heads: usize,
    pub hd: usize,
    pub w: &'a [f32],
    pub eps: f32,
    pub pos: usize,
}

/// Validated QSA indexer geometry derived once from [`QwenTextConfig`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexerGeom {
    pub n_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub compress_ratio: usize,
    pub token_budget: usize,
    pub block_topk: usize,
    pub norm_eps: f32,
    pub rope: RopeSchedule,
}

impl IndexerGeom {
    /// Derive and validate indexer geometry from `cfg` at `max_ctx`.
    pub fn from_config(cfg: &QwenTextConfig, max_ctx: usize) -> Result<Self> {
        ensure!(
            cfg.indexer_n_heads > 0,
            "QSA indexer: indexer_n_heads must be positive"
        );
        ensure!(
            cfg.indexer_kv_heads == 1,
            "QSA indexer: expected MQA indexer_kv_heads == 1, got {}",
            cfg.indexer_kv_heads
        );
        ensure!(
            cfg.indexer_head_dim > 0 && cfg.indexer_head_dim <= 1024,
            "QSA indexer: indexer_head_dim {} outside 1..=1024",
            cfg.indexer_head_dim
        );
        ensure!(
            cfg.indexer_compress_ratio == 4,
            "QSA indexer: indexer_compress_ratio {} is unsupported; the shared block selector \
             implements ratio 4 (trap T8)",
            cfg.indexer_compress_ratio
        );
        ensure!(
            cfg.indexer_budget > 0
                && cfg
                    .indexer_budget
                    .is_multiple_of(cfg.indexer_compress_ratio),
            "QSA indexer: indexer_budget {} must be a positive multiple of compress_ratio {}",
            cfg.indexer_budget,
            cfg.indexer_compress_ratio
        );
        let norm_eps = cfg.rms_norm_eps as f32;
        ensure!(
            norm_eps.is_finite() && norm_eps > 0.0,
            "QSA indexer: rms_norm_eps {} narrowed to non-positive/non-finite {norm_eps}",
            cfg.rms_norm_eps
        );
        let rope = RopeSchedule::from_config(cfg, max_ctx)?;
        Ok(Self {
            n_heads: cfg.indexer_n_heads,
            kv_heads: cfg.indexer_kv_heads,
            head_dim: cfg.indexer_head_dim,
            compress_ratio: cfg.indexer_compress_ratio,
            token_budget: cfg.indexer_budget,
            block_topk: cfg.indexer_budget / cfg.indexer_compress_ratio,
            norm_eps,
            rope,
        })
    }

    pub const fn q_width(self) -> usize {
        self.n_heads * self.head_dim
    }
    pub const fn k_width(self) -> usize {
        self.kv_heads * self.head_dim
    }
    pub const fn qk_width(self) -> usize {
        self.q_width() + self.k_width()
    }
    /// Provably-dense ceiling: `token_budget + compress_ratio - 1` (2051 for budget 2048, ratio 4).
    pub const fn dense_token_ceiling(self) -> usize {
        self.token_budget + self.compress_ratio - 1
    }
    pub const fn max_selected_tokens(self) -> usize {
        self.dense_token_ceiling()
    }
    pub const fn complete_blocks(self, visible: usize) -> usize {
        visible / self.compress_ratio
    }
    pub const fn is_dense(self, visible: usize) -> bool {
        self.complete_blocks(visible) <= self.block_topk
    }
    pub const fn max_blocks(self) -> usize {
        self.rope.max_ctx() / self.compress_ratio
    }
    pub fn score_scale(self) -> f32 {
        (1.0 / (self.head_dim as f64).sqrt()) as f32
    }

    /// Persistent per-QSA-layer indexer cache bytes: `pending_raw` (`compress_ratio * hd`),
    /// `block_keys` (`max_blocks * hd`), the tile-sized `uniform_w`
    /// (`QSA_TILE_ROWS_MAX * n_heads`) and `scores_dev` (`QSA_TILE_ROWS_MAX * max_blocks`),
    /// and the host `scores_host` (`max_blocks`), all f32. Matches
    /// [`DeviceIndexerLayer::new`].
    pub const fn layer_cache_bytes(self) -> usize {
        let max_blocks = self.max_blocks();
        let blocks = if max_blocks == 0 { 1 } else { max_blocks };
        let tile = crate::qwen::qsa::QSA_TILE_ROWS_MAX;
        ((2 * self.compress_ratio + blocks) * self.head_dim
            + tile * self.n_heads
            + tile * blocks
            + blocks)
            * size_of::<f32>()
    }
}

/// Selected token indices for one query row, strictly ascending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenSelection {
    /// Absolute token positions attended by this query, strictly ascending.
    pub tokens: Vec<usize>,
    /// True if every causally visible token `0..visible` was selected (dense regime).
    pub is_dense: bool,
}

/// Expand ascending selected block ids into the attended token set for query `pos`: every token
/// of every selected block, then the unscored tail `n_complete * ratio .. visible`.
///
/// This is the ONE expansion both selection paths share — [`select_tokens_for_query`] from a host
/// score row, and [`DeviceIndexerLayer::select_blocks_for_query`] from the device top-k — so the
/// tile path cannot drift from the sequential oracle's token order. Ids must be strictly
/// ascending (both producers emit them that way); a duplicate or reversed list is refused rather
/// than silently reordered.
pub fn selection_from_blocks(
    geom: IndexerGeom,
    pos: usize,
    blocks: &[u32],
) -> Result<TokenSelection> {
    expand_blocks(geom, pos, blocks.iter().copied())
}

/// Validate `pos` and return `(visible, complete_blocks)` — the shared prologue of both
/// selection paths.
fn query_extent(geom: IndexerGeom, pos: usize) -> Result<(usize, usize)> {
    ensure!(
        pos < geom.rope.max_ctx(),
        "QSA select: pos {pos} >= max_ctx {}",
        geom.rope.max_ctx()
    );
    let visible = pos + 1;
    Ok((visible, geom.complete_blocks(visible)))
}

/// [`selection_from_blocks`]' body over any ascending block-id iterator, so the host path can
/// hand its `-1`-padded row straight in without an intermediate `Vec`.
fn expand_blocks(
    geom: IndexerGeom,
    pos: usize,
    blocks: impl Iterator<Item = u32>,
) -> Result<TokenSelection> {
    let (visible, n_complete) = query_extent(geom, pos)?;
    let ratio = geom.compress_ratio;
    let mut tokens = Vec::with_capacity(geom.max_selected_tokens());
    let mut prev: Option<usize> = None;
    for b in blocks {
        let b = b as usize;
        ensure!(
            b < n_complete,
            "QSA select: block {b} is not complete at pos {pos} ({n_complete} complete)"
        );
        ensure!(
            prev.is_none_or(|p| p < b),
            "QSA select: block ids must be strictly ascending at pos {pos}, got {prev:?} then {b}"
        );
        prev = Some(b);
        let base = b * ratio;
        tokens.extend(base..base + ratio);
    }
    tokens.extend(n_complete * ratio..visible);
    Ok(TokenSelection {
        tokens,
        is_dense: geom.is_dense(visible),
    })
}

/// Select the attended token indices for query at absolute position `pos` (`visible = pos + 1`)
/// given its per-block scores `scores[0..n_complete]`.
///
/// Reuses [`crate::v4::select::scored_rows`] for the top-k block ranking so QSA and V4 share
/// ONE sparse-selection convention (descending `total_cmp`, tie-break toward lower block index,
/// ascending block output).
pub fn select_tokens_for_query(
    geom: IndexerGeom,
    pos: usize,
    scores: &[f32],
) -> Result<TokenSelection> {
    let (visible, n_complete) = query_extent(geom, pos)?;
    let dense = geom.is_dense(visible);

    if !dense || !scores.is_empty() {
        ensure!(
            scores.len() >= n_complete,
            "QSA select: got {} scores for {n_complete} complete blocks at pos {pos}",
            scores.len()
        );
    }
    if dense {
        return Ok(TokenSelection {
            tokens: (0..visible).collect(),
            is_dense: true,
        });
    }

    let kind = LayerKind::from_ratio(geom.compress_ratio);
    ensure!(
        kind.compressor_ratio() == Some(geom.compress_ratio),
        "QSA select: compress_ratio {} not supported by shared V4 block selector",
        geom.compress_ratio
    );
    let rule = SelRule {
        kind,
        index_topk: geom.block_topk,
        at: Extent {
            seqlen: 1,
            start_pos: pos,
        },
        offset: 0,
    };
    let rows = scored_rows(&scores[..n_complete], n_complete, rule)?;
    let block_row = rows
        .first()
        .ok_or_else(|| anyhow::anyhow!("QSA select: scored_rows returned no rows"))?;
    expand_blocks(
        geom,
        pos,
        block_row
            .iter()
            .copied()
            .take_while(|&b| b >= 0)
            .map(|b| b as u32),
    )
}

/// Zero-centred RMSNorm in f64 (reference) / f32 output: `x * rsqrt(mean(x^2) + eps) * (1 + w)`.
///
/// Used by `q_norm`, `k_norm`, `q_layernorm`, and `k_layernorm` (`Qwen4ExpTextRMSNorm`,
/// MOD:161-177; `qwen-architecture.md` T1).
pub fn rmsnorm_zero_centred(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    ensure!(
        x.len() == w.len() && x.len() == out.len() && !x.is_empty(),
        "rmsnorm_zero_centred: invalid lens x={} w={} out={}",
        x.len(),
        w.len(),
        out.len()
    );
    ensure!(
        eps.is_finite() && eps >= 0.0,
        "rmsnorm_zero_centred: invalid eps {eps}"
    );
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    for i in 0..x.len() {
        out[i] = (f64::from(x[i]) * inv * (1.0 + f64::from(w[i]))) as f32;
    }
    Ok(())
}

/// Shared contiguous-append range guard across host and device QSA/indexer states.
pub(crate) fn check_contiguous_append(who: &str, span: AppendSpan) -> Result<()> {
    ensure!(
        span.start_pos == span.len && span.start_pos + span.n_tokens <= span.max_ctx,
        "{who}: range {}..+{} invalid for len {} / max_ctx {}",
        span.start_pos,
        span.n_tokens,
        span.len,
        span.max_ctx,
    );
    Ok(())
}

/// Shared host helper: zero-centred RMSNorm per head followed by partial split-half RoPE at `pos`.
pub(crate) fn norm_and_rope_heads(
    spec: HeadNormRope<'_>,
    buf: &mut [f32],
    tmp: &mut [f32],
) -> Result<()> {
    ensure!(
        buf.len() == spec.heads * spec.hd,
        "norm_and_rope_heads: buf len mismatch"
    );
    ensure!(
        tmp.len() == spec.hd,
        "norm_and_rope_heads: tmp len mismatch"
    );
    for h in 0..spec.heads {
        let row = &mut buf[h * spec.hd..(h + 1) * spec.hd];
        rmsnorm_zero_centred(row, spec.w, spec.eps, tmp)?;
        row.copy_from_slice(tmp);
    }
    spec.rope.apply_heads_in_place(buf, spec.hd, spec.pos)
}

/// Pure-host indexer state for one QSA layer: stores raw un-normed keys and finished
/// (pooled → RMSNorm → partial-RoPE at block start) block keys, supporting both decode and
/// chunked prefill.
pub struct HostIndexerState {
    geom: IndexerGeom,
    raw_keys: Vec<f32>,
    block_keys: Vec<f32>,
    len: usize,
}

/// Inputs for [`HostIndexerState::step_chunk`] (one contiguous sequence chunk).
pub struct IndexerChunk<'a> {
    pub start_pos: usize,
    pub k_raw: &'a [f32],
    pub q_norm_weight: &'a [f32],
    pub k_norm_weight: &'a [f32],
}

impl HostIndexerState {
    pub fn new(geom: IndexerGeom) -> Self {
        Self {
            geom,
            raw_keys: Vec::new(),
            block_keys: Vec::new(),
            len: 0,
        }
    }

    pub const fn n_blocks(&self) -> usize {
        self.len / self.geom.compress_ratio
    }
    pub fn block_keys(&self) -> &[f32] {
        &self.block_keys
    }
    pub fn reset(&mut self) {
        self.raw_keys.clear();
        self.block_keys.clear();
        self.len = 0;
    }

    /// Append `n_tokens` raw key rows (`[n_tokens][head_dim]`) starting at `start_pos`,
    /// materializing any newly completed blocks via mean-pool → zero-centred RMSNorm →
    /// partial split-half RoPE at the block's first token position.
    pub fn append_keys(
        &mut self,
        start_pos: usize,
        raw_k: &[f32],
        k_norm_weight: &[f32],
    ) -> Result<usize> {
        let hd = self.geom.head_dim;
        ensure!(
            raw_k.len().is_multiple_of(hd),
            "QSA indexer append: raw_k len {} not a multiple of head_dim {hd}",
            raw_k.len()
        );
        let n_tokens = raw_k.len() / hd;
        check_contiguous_append(
            "QSA indexer append",
            AppendSpan::at(self.geom.rope, start_pos, n_tokens, self.len),
        )?;
        ensure!(
            k_norm_weight.len() == hd,
            "QSA indexer append: k_norm_weight len {} != head_dim {hd}",
            k_norm_weight.len()
        );

        let old_blocks = self.n_blocks();
        self.raw_keys.extend_from_slice(raw_k);
        self.len += n_tokens;
        let new_blocks = self.n_blocks();

        let ratio = self.geom.compress_ratio;
        let mut pooled = vec![0.0f32; hd];
        let mut normed = vec![0.0f32; hd];
        for blk in old_blocks..new_blocks {
            let start_tok = blk * ratio;
            for (j, pooled_j) in pooled.iter_mut().enumerate() {
                let sum: f64 = (0..ratio)
                    .map(|r| f64::from(self.raw_keys[(start_tok + r) * hd + j]))
                    .sum();
                *pooled_j = (sum / ratio as f64) as f32;
            }
            rmsnorm_zero_centred(&pooled, k_norm_weight, self.geom.norm_eps, &mut normed)?;
            self.geom
                .rope
                .apply_split_half_in_place(&mut normed, start_tok)?;
            self.block_keys.extend_from_slice(&normed);
        }
        Ok(new_blocks - old_blocks)
    }

    /// Score one query (already normed and RoPE'd at `pos`, shape `[n_heads][head_dim]`) against
    /// all causally complete blocks `0..(pos + 1) / compress_ratio`.
    pub fn score_query(&self, pos: usize, q_roped: &[f32]) -> Result<Vec<f32>> {
        let (nh, hd) = (self.geom.n_heads, self.geom.head_dim);
        ensure!(
            pos < self.len,
            "QSA indexer score: pos {pos} >= cached len {}",
            self.len
        );
        ensure!(
            q_roped.len() == nh * hd,
            "QSA indexer score: q len {} != n_heads({nh}) * head_dim({hd})",
            q_roped.len()
        );
        let n_complete = self.geom.complete_blocks(pos + 1);
        let scale = self.geom.score_scale();
        let mut scores = Vec::with_capacity(n_complete);
        for b in 0..n_complete {
            let kbar = &self.block_keys[b * hd..(b + 1) * hd];
            let mut acc = 0.0f32;
            for h in 0..nh {
                let qh = &q_roped[h * hd..(h + 1) * hd];
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot += qh[i] * kbar[i];
                }
                acc += dot.max(0.0) * scale;
            }
            scores.push(acc);
        }
        Ok(scores)
    }

    /// Prepare `q_raw` (`[n_heads][head_dim]`) in place: zero-centred RMSNorm per head followed
    /// by partial split-half RoPE at `pos`.
    pub fn prepare_query_in_place(
        &self,
        pos: usize,
        q_buf: &mut [f32],
        q_norm_weight: &[f32],
    ) -> Result<()> {
        let (nh, hd) = (self.geom.n_heads, self.geom.head_dim);
        let mut tmp = vec![0.0f32; hd];
        norm_and_rope_heads(
            HeadNormRope {
                rope: self.geom.rope,
                heads: nh,
                hd,
                w: q_norm_weight,
                eps: self.geom.norm_eps,
                pos,
            },
            q_buf,
            &mut tmp,
        )
    }

    /// Run the full indexer step for a batch of `seqlen` queries at `start_pos..start_pos+seqlen`.
    pub fn step_chunk(
        &mut self,
        q_raw: &mut [f32],
        chunk: IndexerChunk<'_>,
    ) -> Result<Vec<TokenSelection>> {
        let (nh, hd) = (self.geom.n_heads, self.geom.head_dim);
        ensure!(
            chunk.k_raw.len().is_multiple_of(hd),
            "QSA indexer chunk: k_raw len {} not a multiple of {hd}",
            chunk.k_raw.len()
        );
        let seqlen = chunk.k_raw.len() / hd;
        ensure!(
            q_raw.len() == seqlen * nh * hd,
            "QSA indexer chunk: q_raw len {} != {seqlen} * {nh} * {hd}",
            q_raw.len()
        );

        self.append_keys(chunk.start_pos, chunk.k_raw, chunk.k_norm_weight)?;

        let mut selections = Vec::with_capacity(seqlen);
        for t in 0..seqlen {
            let pos = chunk.start_pos + t;
            let q_slice = &mut q_raw[t * nh * hd..(t + 1) * nh * hd];
            self.prepare_query_in_place(pos, q_slice, chunk.q_norm_weight)?;
            let scores = if self.geom.is_dense(pos + 1) {
                Vec::new()
            } else {
                self.score_query(pos, q_slice)?
            };
            selections.push(select_tokens_for_query(self.geom, pos, &scores)?);
        }
        Ok(selections)
    }
}

#[cfg(feature = "rocm")]
mod device;
#[cfg(feature = "rocm")]
pub use device::{BlockSelect, DeviceIndexerLayer, IndexKeyRows, TileSelect};
