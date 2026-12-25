//! The device-resident QSA indexer half: block-key ingest, block scoring, and the device
//! block selection, under `rocm`.
//!
//! Split out of `indexer.rs` 2026-12-01 under the 1200-line cap — the same cohesion split
//! `qsa.rs` made for its device path (`qsa/device.rs`) — when the tile scorer's one-launch
//! selection took the parent over the ceiling. The public path is unchanged: the parent
//! declares this module and re-exports its four types, so
//! `crate::qwen::indexer::DeviceIndexerLayer` and `crate::qwen::indexer::TileSelect` resolve
//! exactly as before. The host oracle and the rotary schedules stay in the parent.

use super::{
    AppendSpan, DeviceRopeSpan, IndexerGeom, RopeSchedule, TokenSelection, check_contiguous_append,
    select_tokens_for_query,
};
use crate::block_index::device::{
    BlockIndex, BlockSelect, ClosedBlock, RawRows, Scoring, TileSelect,
};
use crate::device::{DeviceBuf, as_le_bytes};
use anyhow::{Result, ensure};
use rivoli_artifact::quant::read_f32;
use rivoli_backend::hip::{
    device_sync, launch_index_pool_norm_f32, launch_index_topk, launch_rope_split_half,
};

/// Device-resident QSA indexer state for one QSA layer (under `rocm`): a
/// [`crate::block_index`] whose block key is the mean-pooled, zero-centred-RMSNormed and
/// rotated key of its tokens.
pub struct DeviceIndexerLayer {
    geom: IndexerGeom,
    pub(crate) index: BlockIndex,
    /// `tile_rows` copies of the one weight every head has: the scorer indexes it by
    /// `query · heads + head`, so replicating it once keeps a tile's scoring to one launch.
    weights: DeviceBuf,
    scores: DeviceBuf,
    scores_host: Vec<u8>,
    yarn_stage: Vec<u8>,
}

/// The operands of one batch indexer-key ingest.
pub struct IndexKeyRows {
    pub pos0: usize,
    pub rows: usize,
    pub k_rows: *const f32,
    pub k_row_stride: usize,
    pub k_norm_one_plus_w: *const f32,
    pub stream: *mut std::ffi::c_void,
}

/// Mean-pool + zero-centred RMSNorm a closed block's raw keys into its key.
///
/// # Safety
/// `k_norm_one_plus_w` is a live device pointer to `head_dim` f32 holding `1 + w_k`, and the
/// block's raw rows are already copied on `stream`.
unsafe fn pool_block(
    geom: IndexerGeom,
    b: ClosedBlock,
    k_norm_one_plus_w: *const f32,
    stream: *mut std::ffi::c_void,
) -> Result<()> {
    let (ratio, hd, eps) = (geom.compress_ratio, geom.head_dim, geom.norm_eps);
    unsafe {
        launch_index_pool_norm_f32(b.raw, k_norm_one_plus_w, 1, ratio, hd, eps, b.key, stream)
    }
}

impl DeviceIndexerLayer {
    /// Allocate per-layer device buffers sized for `geom`.
    pub fn new(geom: IndexerGeom) -> Result<Self> {
        let shape = geom.index_shape();
        let mut weights = DeviceBuf::new(shape.weight_bytes())?;
        let head_weights = vec![geom.score_scale(); shape.tile_rows * shape.heads];
        weights.copy_in_at(0, as_le_bytes(&head_weights))?;
        Ok(Self {
            geom,
            index: BlockIndex::new(shape)?,
            weights,
            scores: DeviceBuf::new(shape.score_bytes())?,
            scores_host: Vec::new(),
            yarn_stage: Vec::new(),
        })
    }

    fn scoring(&mut self) -> Scoring {
        Scoring {
            weights: self.weights.ptr().cast(),
            scores: self.scores.ptr_mut().cast(),
        }
    }

    /// Ingest one raw indexer key row (`head_dim * 4` bytes) at `pos == self.len`. When the
    /// token completes a `compress_ratio`-token block, runs `launch_index_pool_norm_f32` and
    /// partial split-half RoPE at the block's first token position into `block_keys[blk]`.
    ///
    /// # Safety
    /// `k_norm_one_plus_w` must be a live device pointer to `head_dim` f32 holding `1 + w_k`.
    /// `stream` is null or a live HIP stream.
    pub unsafe fn ingest_key_row(
        &mut self,
        pos: usize,
        raw_key_bytes: &[u8],
        k_norm_and_stream: (*const f32, *mut std::ffi::c_void),
    ) -> Result<bool> {
        let (k_norm_one_plus_w, stream) = k_norm_and_stream;
        let (ratio, hd) = (self.geom.compress_ratio, self.geom.head_dim);
        check_contiguous_append(
            "QSA device indexer",
            AppendSpan::at(self.geom.rope, pos, 1, self.index.len()),
        )?;
        let Some(block) = self.index.append_host_row(raw_key_bytes)? else {
            return Ok(false);
        };
        let blk = block.id;
        unsafe { pool_block(self.geom, block, k_norm_one_plus_w, stream)? };
        device_sync()?;
        unsafe {
            self.geom.rope.apply_device_heads_at(
                &mut self.index.keys,
                DeviceRopeSpan {
                    base_off_bytes: blk * hd * size_of::<f32>(),
                    heads: 1,
                    head_dim: hd,
                    pos: blk * ratio,
                },
                &mut self.yarn_stage,
            )?;
        }
        Ok(true)
    }

    /// Append `rows` raw indexer key rows that already live on device, in position order.
    ///
    /// `k_rows` points at `rows` consecutive device rows of `k_row_stride` f32 each; the first
    /// `head_dim` floats of each row are the raw key. Rows are copied into the pending block
    /// buffer in order and every block the tile completes is pooled and RoPE'd at its start
    /// position — the same work `rows` sequential [`Self::ingest_key_row`] calls do, with the
    /// per-row D2H and the per-block join removed.
    ///
    /// Returns the half-open range of block ids this tile completed, `None` when none closed.
    ///
    /// # Safety
    /// `k_rows` is `rows * k_row_stride` live f32 on the device; `k_norm_one_plus_w` is a live
    /// device pointer to `head_dim` f32 holding `1 + w_k`; `stream` must be `NULL_STREAM`, because
    /// the block-key RoPE launcher runs on the null stream and this function orders the pool
    /// launches against it by stream order rather than by a join.
    pub unsafe fn ingest_key_rows(
        &mut self,
        args: IndexKeyRows,
    ) -> Result<Option<core::ops::Range<usize>>> {
        let IndexKeyRows {
            pos0,
            rows,
            k_rows,
            k_row_stride,
            k_norm_one_plus_w,
            stream,
        } = args;
        ensure!(
            stream.is_null(),
            "QSA device indexer: block-key RoPE launches on the null stream; pass NULL_STREAM"
        );
        check_contiguous_append(
            "QSA device indexer",
            AppendSpan::at(self.geom.rope, pos0, rows, self.index.len()),
        )?;
        let geom = self.geom;
        let raw = RawRows {
            src: k_rows,
            stride: k_row_stride,
            rows,
            stream,
        };
        // SAFETY: the caller's contract; `append_rows` orders each block's rows before its pool.
        let closed = unsafe {
            self.index
                .append_rows(raw, |b| pool_block(geom, b, k_norm_one_plus_w, stream))?
        };
        if let Some(blocks) = &closed {
            self.rope_completed_blocks(blocks.start, blocks.end)?;
        }
        Ok(closed)
    }

    /// Apply the block-key RoPE to blocks `first..end` after their pool launches.
    ///
    /// `Default` rotates each block on device asynchronously. `Yarn` is a host transform: one
    /// join and ONE round trip for the whole range, instead of `end - first` round trips. The
    /// arithmetic per block is [`RopeSchedule::apply_heads_in_place`]'s, unchanged.
    fn rope_completed_blocks(&mut self, first: usize, end: usize) -> Result<()> {
        let (ratio, hd) = (self.geom.compress_ratio, self.geom.head_dim);
        let row_bytes = hd * size_of::<f32>();
        match self.geom.rope {
            RopeSchedule::Default {
                rotary_dim, theta, ..
            } => {
                for blk in first..end {
                    let at = blk * hd;
                    let pos = blk * ratio;
                    let ptr = unsafe { self.index.keys.ptr_mut().cast::<f32>().add(at) };
                    unsafe { launch_rope_split_half(ptr, 1, hd, rotary_dim, pos, theta)? };
                }
                Ok(())
            }
            RopeSchedule::Yarn { .. } => {
                device_sync()?;
                let base = first * row_bytes;
                let bytes = (end - first) * row_bytes;
                unsafe {
                    DeviceBuf::copy_out_raw(
                        self.index.keys.ptr().add(base),
                        bytes,
                        &mut self.yarn_stage,
                    )?;
                }
                let mut rows = read_f32(&self.yarn_stage);
                for blk in first..end {
                    let at = (blk - first) * hd;
                    self.geom
                        .rope
                        .apply_heads_in_place(&mut rows[at..at + hd], hd, blk * ratio)?;
                }
                self.index.keys.copy_in_at(base, as_le_bytes(&rows))
            }
        }
    }

    /// Shared cached-length guard for the single-query device selection entry points.
    fn check_cached(&self, pos: usize) -> Result<()> {
        ensure!(
            pos < self.index.len(),
            "QSA device select: pos {pos} >= cached len {}",
            self.index.len()
        );
        Ok(())
    }

    /// Rank one score row into `blocks` with the DEVICE top-k: `min(block_topk, n_complete)`
    /// ascending block ids, [`crate::v4::select::scored_rows`]' set. Returns the count; a row
    /// with no complete block writes nothing.
    ///
    /// # Safety
    /// `scores` is `n_complete` live f32 ordered on the null stream; `blocks` is writable for
    /// `min(block_topk, n_complete)` u32.
    unsafe fn topk_row(
        &self,
        scores: *const f32,
        n_complete: usize,
        blocks: *mut u32,
    ) -> Result<usize> {
        let k = self.geom.block_topk.min(n_complete);
        if k == 0 {
            return Ok(0);
        }
        unsafe { launch_index_topk(scores, n_complete, k, blocks)? };
        Ok(k)
    }

    /// Score one RoPE'd query and select its blocks with the DEVICE top-k, writing the ascending
    /// block ids into `blocks` (at least `min(block_topk, n_complete)` u32) and returning that
    /// count. No D2H and no join: the caller batches the copies.
    ///
    /// The selection is [`crate::v4::select::scored_rows`]' set: top `block_topk` by score with
    /// ties toward the lower block id, emitted ascending. `launch_index_topk` implements exactly
    /// that (its canonical zero maps `-0.0` to the same key as `+0.0`); indexer scores are
    /// `sum(ReLU(dot) * w)` with `w > 0`, so a `-0.0` score cannot arise and the two orders
    /// agree on every reachable input.
    ///
    /// # Safety
    /// `args.q` is `n_heads * head_dim` live f32 normed and rotated at `pos`, ordered on
    /// `stream`; `blocks` is writable for `min(block_topk, n_complete)` u32.
    pub unsafe fn select_blocks_for_query(&mut self, args: BlockSelect) -> Result<usize> {
        let BlockSelect {
            pos,
            q,
            blocks,
            stream,
        } = args;
        BlockIndex::null_stream(stream)?;
        self.check_cached(pos)?;
        let n_complete = self.geom.complete_blocks(pos + 1);
        if n_complete == 0 {
            return Ok(0);
        }
        let on = self.scoring();
        unsafe { self.index.score((q, on), (1, n_complete), stream)? };
        let scores = on.scores.cast_const();
        unsafe { self.topk_row(scores, n_complete, blocks) }
    }

    /// [`BlockIndex::select_tile`] over `rows` RoPE'd queries: each row's selection is exactly
    /// [`Self::select_blocks_for_query`]'s, ties included.
    ///
    /// # Safety
    /// [`BlockIndex::select_tile`]'s, with each query normed and rotated at its own position.
    pub unsafe fn select_blocks_for_tile(&mut self, args: TileSelect) -> Result<Vec<usize>> {
        let on = self.scoring();
        unsafe { self.index.select_tile(args, on) }
    }

    /// Score one RoPE'd query `[n_heads][head_dim]` at `pos` on device via
    /// `launch_index_score_blocks_f32`, then rank blocks with [`select_tokens_for_query`].
    ///
    /// # Safety
    /// `q_roped` must be a live device pointer to `n_heads * head_dim` f32 already normed and
    /// rotated at `pos`, ordered on `stream`.
    pub unsafe fn select_for_query(
        &mut self,
        pos: usize,
        q_roped: *const f32,
        stream: *mut std::ffi::c_void,
    ) -> Result<TokenSelection> {
        self.check_cached(pos)?;
        let visible = pos + 1;
        if self.geom.is_dense(visible) {
            return select_tokens_for_query(self.geom, pos, &[]);
        }
        let n_complete = self.geom.complete_blocks(visible);
        let on = self.scoring();
        unsafe { self.index.score((q_roped, on), (1, n_complete), stream)? };
        device_sync()?;
        self.scores
            .copy_out_prefix(&mut self.scores_host, n_complete * size_of::<f32>())?;
        let scores = read_f32(&self.scores_host);
        select_tokens_for_query(self.geom, pos, &scores)
    }
}
