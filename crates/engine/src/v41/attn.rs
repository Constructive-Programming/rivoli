//! The V4.1 attention sublayer: shared-K=V MQA over the layer's own sliding window plus the
//! KV source's compressed positions, with the two-level scored selection that decides which
//! compressed positions those are.
//!
//! Ported from `inference/model.py`'s `Attention`, `Compressor` (driven by
//! [`super::compress`]) and `Indexer`. Three facts from that source are load-bearing here:
//!
//! * **Every layer computes its own window KV** (`_window_kv`), and only the four KV sources
//!   own a compressed cache. So a layer's attend buffer is `[own ring ‖ source compressed]`
//!   and the producer's blocks are replicated into every consumer's cache — see
//!   [`super::engine`]'s header.
//! * **The indexer's query is the attention's `qr`, quantized**, and its keys are derived from
//!   the compressed latent. This tree's compressor kernel emits the rotated latent, so the
//!   key is `k_norm(wk(block))` rotated at the block's position — a documented deviation
//!   from deriving it from the pre-RoPE latent, which the kernel does not expose.
//! * **The candidate mask is a second level**: layer 20 scores 8-position blocks by their
//!   best position, pins its own newest block, and publishes a mask the later index sources
//!   apply before their top-k.
//!
//! The selection's window/compressed coordinate split is `crate::v4::select`'s, reused
//! verbatim: `Extent` is the phase discriminant and `Sel::gather_scored` is the one place the
//! rectangle is assembled and checked.

use super::compress::CompCall;
use super::engine::V41Engine;
use super::geometry::{FP8_BLOCK, KV_QUANT_BLOCK};
use super::pin::{IndexerWeights, V41LayerPin};
use crate::device::as_le_bytes;
use crate::v4::engine::Fp8Bf16Gemv;
use crate::v4::geometry::LayerKind;
use crate::v4::select::{Extent, Sel, SelRule, compress_offset, scored_rows};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::quant::read_f32;
use rivoli_backend::abi::ScoreDims;
use rivoli_backend::hip::ScoreBufs;
use rivoli_backend::{
    NULL_STREAM, launch_act_quant_f4_rotated, launch_act_quant_f8_prefix,
    launch_bf16_scale_inplace_f32, launch_gather_attn_shared_kv, launch_gemm_bf16,
    launch_gemv_fp8_bf16, launch_index_score_blocks, launch_rmsnorm_batch, launch_rope_adjacent,
    memcpy_dtod_async,
};
use rivoli_core::v41_schedule::{INDEX_SOURCES, KV_SOURCES};

impl V41Engine<'_> {
    /// The whole attention sublayer for `layer` over the rows `at` names.
    ///
    /// A decode block (`m > 1` rows at `start_pos > 0`) goes through
    /// [`Self::attention_rows`]: the ring holds exactly `window` rows, so each row is
    /// written and attended before the next one lands — a batch written ahead would
    /// overwrite the oldest slots an earlier row's own window still reads.
    pub(super) fn attention_block(&mut self, layer: usize, at: Extent) -> Result<()> {
        self.geom.validate()?;
        self.qkv_project(layer, at)?;
        self.compress_and_place(layer, at)?;
        if row_batch(at) {
            self.attention_rows(layer, at)?;
        } else {
            let cols = self.select(layer, at)?;
            self.attend(layer, at, cols)?;
        }
        self.output_project(layer, at)
    }

    /// The q chain, the layer's own window KV, and its finish.
    fn qkv_project(&mut self, layer: usize, at: Extent) -> Result<()> {
        let g = self.geom;
        let (nh, hd, dim) = (g.n_heads, g.head_dim, g.dim);
        let (q_lora, eps) = (g.q_lora_rank, g.norm_eps);
        let m = at.seqlen;
        let (freqs, lp) = self.layer_rope(layer)?;
        let (wq_a, wq_b, wkv) = (lp.wq_a, lp.wq_b, lp.wkv);
        let (q_norm, kv_norm) = (lp.q_norm, lp.kv_norm);
        let (x, xq) = (self.xw.ptr().cast::<f32>(), self.xq.ptr_mut().cast::<f32>());
        let (qr, qrq) = (
            self.a_qr.ptr_mut().cast::<f32>(),
            self.a_qrq.ptr_mut().cast::<f32>(),
        );
        let q = self.a_q.ptr_mut().cast::<f32>();
        let kv = self.a_kv.ptr_mut().cast::<f32>();
        // SAFETY: every destination is a scratch buffer sized for `m` rows at its own width;
        // every weight is a pin placement; all launches are on the null stream, so each input
        // is produced by the launch before it.
        unsafe {
            launch_act_quant_f8_prefix(x, xq, m, dim, dim, FP8_BLOCK, NULL_STREAM)?;
            let from_x = Fp8Bf16Gemv {
                block: FP8_BLOCK,
                stream: NULL_STREAM,
                x: xq,
                m,
                k: dim,
            };
            from_x.proj(wq_a, q_lora, qr)?;
            launch_rmsnorm_batch(qr, q_norm, m, q_lora, eps, NULL_STREAM)?;
            launch_act_quant_f8_prefix(qr, qrq, m, q_lora, q_lora, FP8_BLOCK, NULL_STREAM)?;
            Fp8Bf16Gemv {
                x: qrq,
                k: q_lora,
                ..from_x
            }
            .proj(wq_b, nh * hd, q)?;
            self.rope(q, freqs, RopeShape::Attn { at, inverse: false })?;
            from_x.proj(wkv, hd, kv)?;
            launch_rmsnorm_batch(kv, kv_norm, m, hd, eps, NULL_STREAM)?;
            self.rope(kv, freqs, RopeShape::Kv { at })?;
            // The WHOLE post-RoPE entry at block 32 — not V4's partial `d - rd` at 64.
            launch_act_quant_f8_prefix(kv, kv, m, hd, hd, KV_QUANT_BLOCK, NULL_STREAM)?;
        }
        // A decode block writes each row immediately before that row attends (see
        // `attention_rows`); every other call seeds the whole window here.
        match row_batch(at) {
            true => Ok(()),
            false => self.write_window(layer, at),
        }
    }

    /// Seed this layer's window ring: the prompt rows at prefill (into the shared prefill
    /// buffer and the ring), one ring slot per decode row.
    fn write_window(&mut self, layer: usize, at: Extent) -> Result<()> {
        match at.is_prefill() {
            true => self.write_prompt_window(layer, at),
            false => {
                (0..at.seqlen).try_for_each(|t| self.write_window_row(layer, t, at.start_pos + t))
            }
        }
    }

    /// Copy `a_kv`'s row `row` into the ring slot that holds position `pos`.
    fn write_window_row(&mut self, layer: usize, row: usize, pos: usize) -> Result<()> {
        let (win, hd) = (self.geom.window, self.geom.head_dim);
        let cache = self.layers[layer - self.range.start]
            .cache
            .ptr_mut()
            .cast::<f32>();
        let kv = self.a_kv.ptr().cast::<f32>();
        let bytes = hd * size_of::<f32>();
        // SAFETY: `a_kv` holds every row of this step; `(pos % win) * hd + hd` is inside the
        // ring by construction, and `cache` and `a_kv` are distinct allocations.
        unsafe {
            memcpy_dtod_async(
                cache.add((pos % win) * hd).cast(),
                kv.add(row * hd).cast(),
                bytes,
                NULL_STREAM,
            )
        }
    }

    /// The prefill seed: the prompt rows into the shared prefill buffer, and its last
    /// `window` rows into the ring in position order.
    fn write_prompt_window(&mut self, layer: usize, at: Extent) -> Result<()> {
        let (win, hd) = (self.geom.window, self.geom.head_dim);
        let li = layer - self.range.start;
        let m = at.seqlen;
        let row = hd * size_of::<f32>();
        let kv = self.a_kv.ptr().cast::<f32>();
        let cache = self.layers[li].cache.ptr_mut().cast::<f32>();
        let pf = self.pf.ptr_mut().cast::<f32>();
        // SAFETY: `a_kv` holds `m` rows; `pf` holds `max_m` prompt rows; every ring offset is
        // inside `cache`'s `window` prefix by the arithmetic below. `memcpy_dtod_async`
        // requires non-overlap, and these are three distinct allocations.
        unsafe {
            memcpy_dtod_async(pf.cast(), kv.cast(), m * row, NULL_STREAM)?;
            if m <= win {
                memcpy_dtod_async(cache.cast(), kv.cast(), m * row, NULL_STREAM)?;
                return Ok(());
            }
            // The ring is filled from `cut` to its end and then from its start, so the last
            // `win` prompt rows land in position order; a zero-width segment is skipped.
            let cut = m % win;
            for (dst_row, src_row, rows) in [(cut, m - win, win - cut), (0, m - cut, cut)] {
                if rows > 0 {
                    memcpy_dtod_async(
                        cache.add(dst_row * hd).cast(),
                        kv.add(src_row * hd).cast(),
                        rows * row,
                        NULL_STREAM,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Run this layer's compressor, place its latents in every consumer's cache, and ingest
    /// the index keys when the layer owns them.
    fn compress_and_place(&mut self, layer: usize, at: Extent) -> Result<()> {
        let li = layer - self.range.start;
        let ratio = self.layers[li].ratio;
        let Some(cw) = self.pin.layer(layer)?.compressor else {
            return Ok(());
        };
        let kind = self.layers[li].kind;
        let freqs = self.rope.for_layer(kind)?;
        let x = self.xw.ptr().cast::<f32>();
        let snap_rows = self.resume.snap_rows;
        let Some(comp) = self.layers[li].comp.as_mut() else {
            return Ok(());
        };
        let call = CompCall {
            x,
            norm: cw.norm,
            freqs,
        };
        // SAFETY: `x` is this step's collapsed activation; the compressor's buffers are its
        // own and the null stream orders them against the q chain above.
        let emitted = unsafe { comp.run(call, at, snap_rows) }?;
        if emitted == 0 {
            return Ok(());
        }
        let d = self.geom.head_dim;
        let bytes = emitted * d * size_of::<f32>();
        let src = comp.blocks.ptr();
        let base = at.start_pos / ratio;
        let win = self.geom.window;
        let range = self.range.clone();
        let next = KV_SOURCES
            .iter()
            .copied()
            .find(|&s| s > layer)
            .unwrap_or(range.end);
        for member in layer..next {
            let idx = member - range.start;
            let dst = self.layers[idx].cache.ptr_mut().cast::<f32>();
            // SAFETY: the compressed region of every member's cache is `max_ctx/ratio` rows,
            // and `base + emitted` is bounded by the call's own position arithmetic.
            unsafe { place_latents(dst.add((win + base) * d), src, bytes)? };
        }
        if at.is_prefill() {
            ensure!(
                at.seqlen + emitted <= self.pf_rows,
                "layer {layer}: {emitted} block(s) at row {} overrun the {}-row prefill buffer",
                at.seqlen,
                self.pf_rows
            );
            let tail = self.pf.ptr_mut().cast::<f32>();
            // SAFETY: the prefill tail starts at `seqlen` and is sized for the prompt's own
            // complete blocks; `a_kv`'s prompt rows occupy `[0, seqlen)`.
            unsafe { place_latents(tail.add(at.seqlen * d), src, bytes)? };
        }
        if self.layers[li]
            .indexer
            .as_ref()
            .is_some_and(|i| i.wk.is_some())
        {
            self.index_ingest(
                layer,
                Emit {
                    count: emitted,
                    at,
                    freqs,
                },
            )?;
        }
        Ok(())
    }

    /// Turn the compressor's emitted latents into index keys: one GEMM plus one RoPE per row.
    fn index_ingest(&mut self, layer: usize, emit: Emit) -> Result<()> {
        let li = layer - self.range.start;
        let ratio = self.layers[li].ratio;
        let ihd = self.geom.index_head_dim;
        let Some(ix) = self.layers[li].indexer.as_ref() else {
            return Ok(());
        };
        let (Some(wk), Some(k_cache)) = (ix.wk.as_ref(), ix.k_cache.as_ref()) else {
            return Ok(());
        };
        let base = emit.at.start_pos / ratio;
        ensure!(
            base + emit.count <= ix.k_rows,
            "layer {layer}: {} index key(s) at row {base} overrun the {}-row cache",
            emit.count,
            ix.k_rows
        );
        let blocks = self.layers[li]
            .comp
            .as_ref()
            .context("an index owner without a compressor")?
            .blocks
            .ptr();
        let keys = self.ix_keys.ptr_mut().cast::<f32>();
        let eps = self.geom.norm_eps;
        let k_norm = self
            .index_pin(layer)?
            .key
            .as_ref()
            .map(|k| k.k_norm)
            .context("an index owner without k_norm")?;
        // SAFETY: `blocks` holds `emitted * head_dim`; `ix_keys` is `max_ctx * ihd`; the
        // destination range was bounded above; all outlive the null stream.
        unsafe {
            launch_gemm_bf16(
                blocks.cast(),
                wk.ptr().cast(),
                keys,
                emit.count,
                ihd,
                self.geom.head_dim,
                NULL_STREAM,
            )?;
            launch_rmsnorm_batch(keys, k_norm, emit.count, ihd, eps, NULL_STREAM)?;
            for j in 0..emit.count {
                let shape = RopeShape::Index {
                    rows: 1,
                    groups: 1,
                    pos: (base + j) * ratio,
                };
                self.rope(keys.add(j * ihd), emit.freqs, shape)?;
            }
            launch_act_quant_f4_rotated(keys, emit.count, ihd, NULL_STREAM)?;
            memcpy_dtod_async(
                k_cache.ptr().add(base * ihd * size_of::<f32>()) as *mut u8,
                keys.cast(),
                emit.count * ihd * size_of::<f32>(),
                NULL_STREAM,
            )?;
        }
        Ok(())
    }

    /// Build this step's attend indices and upload them; returns the column count.
    fn select(&mut self, layer: usize, at: Extent) -> Result<usize> {
        let kind = self.layers[layer - self.range.start].kind;
        let sel = self.sel_at(kind, at);
        self.idx_host.clear();
        let shape = if kind.compressor_ratio().is_none() {
            sel.gather(&mut self.idx_host)?
        } else {
            let rows = at.query_rows();
            let comp = match INDEX_SOURCES.contains(&layer) {
                true => {
                    let rows_sel = self.index_selection(layer, at, 0)?;
                    self.topk_width = rows_sel.first().map_or(0, Vec::len);
                    self.topk_host.clear();
                    self.topk_host.extend(rows_sel.iter().flatten());
                    self.topk_valid = true;
                    rows_sel
                }
                false => {
                    ensure!(
                        self.topk_valid,
                        "layer {layer} reads a selection no index source published"
                    );
                    let w = self.topk_width;
                    match w {
                        0 => vec![Vec::new(); rows],
                        _ => self
                            .topk_host
                            .chunks(w)
                            .take(rows)
                            .map(|c| c.to_vec())
                            .collect(),
                    }
                }
            };
            sel.gather_scored(&comp, &mut self.idx_host)?
        };
        self.idx_dev.copy_in_at(0, as_le_bytes(&self.idx_host))?;
        Ok(shape.1)
    }

    /// One row of a decode block's attend indices, at `row.pos`; returns the width.
    fn select_row(&mut self, layer: usize, row: RowSel) -> Result<usize> {
        let kind = self.layers[layer - self.range.start].kind;
        let at = Extent {
            seqlen: 1,
            start_pos: row.pos,
        };
        let sel = self.sel_at(kind, at);
        self.idx_host.clear();
        let cols = match kind.compressor_ratio() {
            None => sel.gather(&mut self.idx_host)?.1,
            Some(_) => {
                let comp = self.row_comp(layer, row)?;
                sel.gather_scored(&[comp], &mut self.idx_host)?.1
            }
        };
        self.idx_dev.copy_in_at(0, as_le_bytes(&self.idx_host))?;
        Ok(cols)
    }

    /// One row's compressed-block selection from the published rectangle.
    fn row_comp(&mut self, layer: usize, row: RowSel) -> Result<Vec<i32>> {
        let w = self.topk_width;
        let start = row.slot * w;
        ensure!(
            self.topk_valid,
            "layer {layer} reads a selection no index source published"
        );
        Ok(self.topk_host[start..start + w].to_vec())
    }

    /// The selection rectangle for `at` on a layer of class `kind`.
    fn sel_at(&self, kind: LayerKind, at: Extent) -> Sel {
        Sel {
            win: self.geom.window,
            kind,
            index_topk: self.geom.index_topk,
            at,
        }
    }

    /// A decode block: batch `index_scores` (one GPU query + score + D2H) across all `m` rows
    /// on index-source layers, then run per-row candidate/top-k selection, window write, and attend.
    fn attention_rows(&mut self, layer: usize, at: Extent) -> Result<()> {
        if INDEX_SOURCES.contains(&layer) {
            self.batch_index_selection(layer, at)?;
        }
        for t in 0..at.seqlen {
            let pos = at.start_pos + t;
            self.write_window_row(layer, t, pos)?;
            let cols = self.select_row(layer, RowSel { pos, slot: t })?;
            self.attend_row(layer, t, cols)?;
        }
        Ok(())
    }

    /// Run `index_scores` ONCE across all `at.seqlen` rows (1 GPU D2H instead of `m`), then
    /// apply per-row candidate masks and `scored_rows` on host into `topk_host`.
    fn batch_index_selection(&mut self, layer: usize, at: Extent) -> Result<()> {
        let ratio = self.layers[layer - self.range.start].ratio;
        let w = ((at.start_pos + at.seqlen) / ratio).min(self.geom.index_topk);
        self.topk_width = w;
        self.topk_host.clear();
        self.topk_host.resize(at.seqlen * w, -1);
        self.topk_valid = true;
        // `at.end_pos()` is the FIRST row's end at decode (`query_rows() == 1`); the block
        // spans `seqlen` rows, so the last row's horizon bounds the scored width.
        let n_comp_all = (at.start_pos + at.seqlen) / ratio;
        if n_comp_all == 0 {
            return Ok(());
        }
        let scores_all = self.index_scores(layer, at, at.seqlen)?;
        for slot in 0..at.seqlen {
            let row_at = Extent {
                seqlen: 1,
                start_pos: at.start_pos + slot,
            };
            let n_comp = row_at.end_pos() / ratio;
            if n_comp == 0 {
                continue;
            }
            let base = slot * n_comp_all;
            let mut row_scores = scores_all[base..base + n_comp].to_vec();
            let sel = self
                .score_to_selection((layer, (row_at, slot, n_comp)), &mut row_scores)?
                .into_iter()
                .next()
                .unwrap_or_default();
            self.topk_host[slot * w..slot * w + sel.len()].copy_from_slice(&sel);
        }
        Ok(())
    }

    /// Apply candidate masking (if applicable) and top-k selection to raw indexer scores.
    fn score_to_selection(
        &mut self,
        (layer, (at, slot, n_comp)): (usize, (Extent, usize, usize)),
        scores: &mut [f32],
    ) -> Result<Vec<Vec<i32>>> {
        let li = layer - self.range.start;
        let (kind, ratio) = (self.layers[li].kind, self.layers[li].ratio);
        let spec = CandSpec {
            rows: at.query_rows(),
            n_comp,
            at,
            ratio,
            slot,
        };
        if layer == self.cfg.candidate_source_layer_id {
            self.publish_candidates(scores, spec)?;
        } else if layer > self.cfg.candidate_source_layer_id {
            self.apply_candidates(scores, spec)?;
        }
        let rule = SelRule {
            kind,
            index_topk: self.geom.index_topk,
            at,
            offset: compress_offset(self.geom.window, at),
        };
        scored_rows(scores, n_comp, rule)
    }

    /// The indexer's q/weights/scores and the host top-k — the layer's own selection.
    ///
    /// `slot` is the row of the published selection and candidate mask this call fills; it
    /// is 0 for a whole-prompt call and the row index inside a decode block.
    fn index_selection(&mut self, layer: usize, at: Extent, slot: usize) -> Result<Vec<Vec<i32>>> {
        let ratio = self.layers[layer - self.range.start].ratio;
        let n_comp = at.end_pos() / ratio;
        if n_comp == 0 {
            return Ok(vec![Vec::new(); at.query_rows()]);
        }
        let mut scores = self.index_scores(layer, at, at.query_rows())?;
        self.score_to_selection((layer, (at, slot, n_comp)), &mut scores)
    }

    /// The indexer's q rows, its scaled per-head weights, and the raw `[rows, n_comp]` score
    /// matrix copied back to the host.
    ///
    /// `rows` is passed rather than read off `at`: a decode block scores all `seqlen` rows
    /// against the last row's horizon while `at.query_rows()` is 1 there.
    fn index_scores(&mut self, layer: usize, at: Extent, rows: usize) -> Result<Vec<f32>> {
        let n_comp = (at.start_pos + rows) / self.layers[layer - self.range.start].ratio;
        self.index_query(layer, at, rows)?;
        let bufs = ScoreBufs {
            q: self.ix_q.ptr_mut().cast(),
            kv: self.k_cache_ptr(layer)?,
            w: self.ix_w.ptr().cast(),
            score: self.ix_score.ptr_mut().cast(),
        };
        let dims = ScoreDims {
            s: rows,
            n_comp,
            heads: self.geom.index_n_heads,
            hd: self.geom.index_head_dim,
        };
        // SAFETY: sized in the launcher's own terms immediately above; all distinct.
        unsafe { launch_index_score_blocks(bufs, dims, NULL_STREAM)? };
        self.ix_score
            .copy_out_prefix(&mut self.ix_score_host, rows * n_comp * size_of::<f32>())?;
        Ok(read_f32(&self.ix_score_host))
    }

    /// The indexer's q chain and its `weights_proj(x)` row, both finished for the score
    /// kernel: `iq` quantized fp4, `ix_w` scaled and bf16-rounded.
    fn index_query(&mut self, layer: usize, at: Extent, rows: usize) -> Result<()> {
        let li = layer - self.range.start;
        let kind = self.layers[li].kind;
        let g = self.geom;
        let (h, ihd) = (g.index_n_heads, g.index_head_dim);
        let (q_lora, dim) = (g.q_lora_rank, g.dim);
        let freqs = self.rope.for_layer(kind)?;
        let wq_b = self.index_pin(layer)?.wq_b;
        let wproj = self.layers[li]
            .indexer
            .as_ref()
            .context("an index source without state")?
            .wproj
            .ptr();
        let iq = self.ix_q.ptr_mut().cast::<f32>();
        let wp = self.ix_w.ptr_mut().cast::<f32>();
        let qrq = self.a_qrq.ptr().cast::<f32>();
        let x = self.xw.ptr().cast::<f32>();
        // SAFETY: `qrq` holds this step's quantized `qr`, `iq` is `rows · h · ihd`, `wp` is
        // `rows · h`, and every weight is a pin placement.
        unsafe {
            Fp8Bf16Gemv {
                x: qrq,
                m: rows,
                k: q_lora,
                block: FP8_BLOCK,
                stream: NULL_STREAM,
            }
            .proj(wq_b, h * ihd, iq)?;
            let shape = RopeShape::Index {
                rows: rows * h,
                groups: h,
                pos: at.start_pos,
            };
            self.rope(iq, freqs, shape)?;
            launch_act_quant_f4_rotated(iq, rows * h, ihd, NULL_STREAM)?;
            launch_gemm_bf16(x, wproj.cast(), wp, rows, h, dim, NULL_STREAM)?;
        }
        self.fold_weight_scale(rows * h)
    }

    /// `weights_proj(x) · (ihd^-1/2 · h^-1/2)`, both stores bf16-rounded, on device.
    fn fold_weight_scale(&mut self, n: usize) -> Result<()> {
        let scale = (self.geom.index_head_dim as f32).powf(-0.5)
            * (self.geom.index_n_heads as f32).powf(-0.5);
        // SAFETY: `ix_w` holds `n` f32 on primary; `NULL_STREAM` orders after `gemm_bf16`.
        unsafe { launch_bf16_scale_inplace_f32(self.ix_w.ptr_mut().cast(), n, scale, NULL_STREAM) }
    }

    /// The layer-20 level-one mask: block score is the best position's, the newest block is
    /// pinned, and the top blocks are kept.
    fn publish_candidates(&mut self, scores: &[f32], spec: CandSpec) -> Result<()> {
        let block = self.cfg.candidate_block_size.max(1);
        let blocks = spec.n_comp.div_ceil(block);
        let stride = self.cand_stride();
        ensure!(
            (spec.slot + spec.rows) * stride <= self.cand_host.len(),
            "candidate mask rows {}..{} overrun its {} rows",
            spec.slot,
            spec.slot + spec.rows,
            self.cand_host.len() / stride
        );
        for t in 0..spec.rows {
            let visible = match spec.at.is_prefill() {
                true => (t + 1) / spec.ratio,
                false => spec.n_comp,
            };
            let mask = candidate_blocks(
                &scores[t * spec.n_comp..(t + 1) * spec.n_comp],
                visible,
                block,
                self.cfg.candidate_topk_blocks,
            );
            let row = (spec.slot + t) * stride;
            self.cand_host[row..row + blocks].copy_from_slice(&mask);
        }
        Ok(())
    }

    /// Mask the level-two scores to the source's candidate blocks.
    fn apply_candidates(&mut self, scores: &mut [f32], spec: CandSpec) -> Result<()> {
        let block = self.cfg.candidate_block_size.max(1);
        let stride = self.cand_stride();
        ensure!(
            (spec.slot + spec.rows) * stride <= self.cand_host.len(),
            "the candidate mask is narrower than this forward's {} positions",
            spec.n_comp
        );
        for (t, row) in scores.chunks_mut(spec.n_comp).enumerate() {
            let base = (spec.slot + t) * stride;
            for (c, score) in row.iter_mut().enumerate() {
                if !self.cand_host[base + c / block] {
                    *score = f32::NEG_INFINITY;
                }
            }
        }
        Ok(())
    }

    /// The candidate mask's row stride — one row per query row, `max_blocks` wide.
    fn cand_stride(&self) -> usize {
        let block = self.cfg.candidate_block_size.max(1);
        self.ceil.max_ctx().div_ceil(block)
    }

    /// The pointer this layer scores against: its own cache on an owner, the owner's otherwise.
    fn k_cache_ptr(&self, layer: usize) -> Result<*const f32> {
        let ix = self.layers[layer - self.range.start]
            .indexer
            .as_ref()
            .context("an index source without state")?;
        let owner = self.layers[ix.k_owner - self.range.start]
            .indexer
            .as_ref()
            .and_then(|i| i.k_cache.as_ref())
            .context("the index key owner has no cache")?;
        Ok(owner.ptr().cast())
    }

    /// The attend call: one contiguous `[window ‖ compressed]` buffer, one index row set.
    fn attend(&mut self, layer: usize, at: Extent, cols: usize) -> Result<()> {
        let kv = match at.is_prefill() {
            true => self.pf.ptr().cast(),
            false => self.layers[layer - self.range.start].cache.ptr().cast(),
        };
        let call = AttnCall {
            kv,
            row0: 0,
            rows: at.seqlen,
            cols,
        };
        self.attend_launch(layer, call)
    }

    /// One row of a decode block: its own `q`/`o` slice against the ring it just landed in.
    fn attend_row(&mut self, layer: usize, row: usize, cols: usize) -> Result<()> {
        let kv = self.layers[layer - self.range.start].cache.ptr().cast();
        let call = AttnCall {
            kv,
            row0: row,
            rows: 1,
            cols,
        };
        self.attend_launch(layer, call)
    }

    /// One `launch_gather_attn_shared_kv`: `call.rows` rows of `q` from `call.row0`.
    fn attend_launch(&mut self, layer: usize, call: AttnCall) -> Result<()> {
        let (nh, hd) = (self.geom.n_heads, self.geom.head_dim);
        let sink = self.pin.layer(layer)?.attn_sink;
        let q = self.a_q.ptr().cast::<f32>();
        let o = self.a_o.ptr_mut().cast::<f32>();
        // SAFETY: `q` and `o` are `max_m · nh · hd` and `row0 + rows` is inside this step;
        // `kv` covers every row the selection names, `sink` is `nh` resident f32, `idxs` is
        // the buffer just uploaded.
        unsafe {
            launch_gather_attn_shared_kv(
                q.add(call.row0 * nh * hd),
                call.kv,
                sink,
                self.idx_dev.ptr().cast(),
                call.rows,
                nh,
                hd,
                call.cols,
                (hd as f32).powf(-0.5),
                o.add(call.row0 * nh * hd),
                NULL_STREAM,
            )
        }
    }

    /// De-rotate the attention output, then the grouped `wo_a` and `wo_b`.
    fn output_project(&mut self, layer: usize, at: Extent) -> Result<()> {
        let g = self.geom;
        let (nh, hd, dim) = (g.n_heads, g.head_dim, g.dim);
        let (groups, olora) = (g.o_groups, g.o_lora_rank);
        let m = at.seqlen;
        let (freqs, lp) = self.layer_rope(layer)?;
        let (wo_a, wo_b) = (lp.wo_a, lp.wo_b);
        let o = self.a_o.ptr_mut().cast::<f32>();
        let y = self.a_y.ptr_mut().cast::<f32>();
        let out = self.sub.ptr_mut().cast::<f32>();
        let gr = groups * olora;
        // SAFETY: `o` is `m · nh · hd`; `y` is `m · groups · o_lora`; `out` is `m · dim`;
        // each weight is a pin placement at its own shape; one null stream orders them.
        unsafe {
            self.rope(o, freqs, RopeShape::Attn { at, inverse: true })?;
            launch_act_quant_f8_prefix(o, o, m, nh * hd, nh * hd, FP8_BLOCK, NULL_STREAM)?;
            launch_gemv_fp8_bf16(
                o,
                wo_a.packed,
                wo_a.scale,
                m,
                gr,
                self.geom.group_width(),
                FP8_BLOCK,
                groups,
                y,
                NULL_STREAM,
            )?;
            launch_act_quant_f8_prefix(y, y, m, gr, gr, FP8_BLOCK, NULL_STREAM)?;
            launch_gemv_fp8_bf16(
                y,
                wo_b.packed,
                wo_b.scale,
                m,
                dim,
                gr,
                FP8_BLOCK,
                1,
                out,
                NULL_STREAM,
            )?;
        }
        Ok(())
    }

    /// `layer`'s rotary table and the pin placement the q and output chains read.
    fn layer_rope(&mut self, layer: usize) -> Result<(*const f32, &V41LayerPin)> {
        let kind = self.layers[layer - self.range.start].kind;
        let freqs = self.rope.for_layer(kind)?;
        Ok((freqs, self.pin.layer(layer)?))
    }

    /// The pin's indexer placement, on the eight layers that publish or score.
    fn index_pin(&self, layer: usize) -> Result<&IndexerWeights> {
        let lp = self.pin.layer(layer)?;
        lp.indexer
            .as_ref()
            .context("an index source without indexer weights")
    }

    /// The one `launch_rope_adjacent` call this sublayer makes: `shape` picks the row count,
    /// width and group stride; `rope_head_dim` is always the layer's rotary width.
    fn rope(&self, x: *mut f32, freqs: *const f32, shape: RopeShape) -> Result<()> {
        let g = self.geom;
        let (rows, width, groups, pos, inverse) = match shape {
            RopeShape::Attn { at, inverse } => (
                at.seqlen * g.n_heads,
                g.head_dim,
                g.n_heads,
                at.start_pos,
                inverse,
            ),
            RopeShape::Kv { at } => (at.seqlen, g.head_dim, 1, at.start_pos, false),
            RopeShape::Index { rows, groups, pos } => (rows, g.index_head_dim, groups, pos, false),
        };
        // SAFETY: `x` is `rows · width` live f32, `freqs` is this layer's table and
        // `rope_head_dim` its rotary width; nothing aliases and all outlive the null stream.
        unsafe {
            launch_rope_adjacent(
                x,
                freqs,
                rows,
                width,
                g.rope_head_dim,
                pos,
                groups,
                inverse,
                NULL_STREAM,
            )
        }
    }
}

/// The three rope shapes the attention sublayer uses, bundled for the arity gate.
#[derive(Clone, Copy)]
enum RopeShape {
    /// `m · n_heads` rows of `head_dim`, `n_heads` per position; `inverse` undoes the
    /// rotation on the attended output.
    Attn { at: Extent, inverse: bool },
    /// `m` KV rows of `head_dim`, one per position.
    Kv { at: Extent },
    /// Index rows of `index_head_dim`: `rows` rows at `pos`, `groups` sharing it.
    Index {
        rows: usize,
        groups: usize,
        pos: usize,
    },
}

/// One compressor emit handed to the index owner: how many latents, the call's extents, and
/// the layer's rotary table.
#[derive(Clone, Copy)]
struct Emit {
    count: usize,
    at: Extent,
    freqs: *const f32,
}

/// Place `bytes` of the compressor's latents at `dst`.
///
/// # Safety
/// `dst` and `src` are distinct allocations of at least `bytes`, and neither is read or
/// written by an earlier launch still in flight on the null stream.
unsafe fn place_latents(dst: *mut f32, src: *const u8, bytes: usize) -> Result<()> {
    // SAFETY: forwarded from this function's contract.
    unsafe { memcpy_dtod_async(dst.cast(), src.cast(), bytes, NULL_STREAM) }
}

/// The per-forward extents the candidate mask is computed over, bundled for the arity gate.
#[derive(Clone, Copy)]
struct CandSpec {
    rows: usize,
    n_comp: usize,
    at: Extent,
    ratio: usize,
    /// The first row of the published mask this call fills — nonzero only inside a decode
    /// block, where each row is selected on its own.
    slot: usize,
}

/// One query row of a decode block: where it sits, and the row of the published selection
/// and candidate mask it owns.
#[derive(Clone, Copy)]
struct RowSel {
    pos: usize,
    slot: usize,
}

/// One gather-attend launch: the row range of `q`/`o`, the column count, and the KV base.
#[derive(Clone, Copy)]
struct AttnCall {
    kv: *const f32,
    row0: usize,
    rows: usize,
    cols: usize,
}

/// Is this call a decode block — several rows at a nonzero position?
fn row_batch(at: Extent) -> bool {
    !at.is_prefill() && at.seqlen > 1
}

/// The level-one block mask for one query row: `topk_blocks` blocks by their best position,
/// with the query's newest (partly filled) block pinned so recency cannot be outscored.
fn candidate_blocks(scores: &[f32], visible: usize, block: usize, topk_blocks: usize) -> Vec<bool> {
    let blocks = scores.len().div_ceil(block);
    let mut block_scores = vec![f32::NEG_INFINITY; blocks];
    for (c, &s) in scores.iter().enumerate() {
        if c < visible {
            let b = c / block;
            block_scores[b] = block_scores[b].max(s);
        }
    }
    if visible == 0 {
        return vec![false; blocks];
    }
    let last = (visible - 1) / block;
    block_scores[last] = f32::INFINITY;
    let mut order: Vec<usize> = (0..blocks).collect();
    order.sort_by(|&a, &b| block_scores[b].total_cmp(&block_scores[a]).then(a.cmp(&b)));
    order.truncate(topk_blocks.min(blocks));
    let mut keep = vec![false; blocks];
    for b in order {
        keep[b] = block_scores[b] > f32::NEG_INFINITY;
    }
    keep
}
