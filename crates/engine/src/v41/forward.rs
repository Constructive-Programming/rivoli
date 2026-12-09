//! The V4.1 forward pass: embedding into the `hc_mult` residual stream, the Engram blocks,
//! the hyper-connection sandwich around each sublayer, the layer loop, and the head tail.
//!
//! Ported from `inference/model.py`'s `Transformer.forward` / `Block.forward` / `Engram`.
//! The residual discipline is [`crate::v4::forward`]'s — `hc_pre` collapses the copies for a
//! sublayer, `hc_post` expands it back and mixes the residual in, and the residual stream
//! flips buffers because `hc_post`'s output must not alias its input. The loop, the embed and
//! the head's norm-and-projection are the SAME code, instantiated for this arm by
//! [`hc_scratch!`]; what is below is only what V4.1 does differently.
//!
//! **Two orderings are this arm's own.** The Engram block runs at the START of its layer,
//! before attention (layers 1 and 14). And the head collapses the final stream with the LAST
//! layer's `hc_ffn` tables: V4.1 has no model-level `hc_head` tensor, and the reference's
//! head reuses the last block's `ffn_pre`; this engine recomputes an `hc_ffn` collapse over
//! the stream that is still resident, which is the same tables at the nearest residual the
//! kernel can see.
//!
//! **The Engram hash is over the compressed token map, which this tree does not have yet.**
//! `engram_compressed_vocab_size` and the 129,280-entry map are S5's deliverable; until it
//! lands the hash is fed raw token ids. The arithmetic (rolling XOR, per-(size, head) prime
//! reduction, offsets) is `rivoli_artifact::engram`'s and is exact; only the ids differ, and
//! the parity gate is where that shows. The alternative — refusing the arm — would make the
//! whole model unopenable for a table this engine can already fetch rows from.

use super::engine::V41Engine;
use crate::device::{DeviceBuf, as_le_bytes};
use crate::v4::forward::{HcOut, hc_pre, hc_scratch, join_layer, sub_norm};
use crate::v4::select::Extent;
use anyhow::{Context, Result};
use rivoli_artifact::engram::{HASH_COLS, HEAD_DIM, MAX_NGRAM_SIZE};
use rivoli_artifact::quant::read_f32;
use rivoli_backend::{
    NULL_STREAM, launch_act_quant_f8_prefix, launch_argmax, launch_engram_gate_f32,
    launch_gemv_bf16_r4, launch_gemv_fp8_bf16, launch_hc_head_collapse, launch_rmsnorm_batch,
};
use rivoli_core::v41_schedule::{LayerId, engram_slot};

hc_scratch!(
    V41Engine<'_>,
    this,
    vocab_size,
    this.geom.dim,
    this.geom.hc,
    this.geom.norm_eps
);

impl V41Engine<'_> {
    /// One block: attention, then the FFN, each between its hyper-connection halves.
    fn layer(&mut self, layer: usize, at: Extent) -> Result<()> {
        if layer == self.range.start {
            self.init_pre_mix(at.seqlen)?;
        }
        self.sublayer(layer, at, false)?;
        self.sublayer(layer, at, true)?;
        // ONE join per layer, so layer `L+1`'s first atomic into the accumulator cannot race
        // `L`'s drain.
        join_layer(&mut self.prof)
    }

    /// `make_identity_pre_mix`: `[1.0, 0.0, ..., 0.0]` per token for layer 0's attention.
    fn init_pre_mix(&mut self, m: usize) -> Result<()> {
        let hc = self.geom.hc;
        let mut init = vec![0.0f32; m * hc];
        for t in 0..m {
            init[t * hc] = 1.0;
        }
        self.hc_pre_mix.copy_in_at(0, as_le_bytes(&init))
    }

    /// Shift-by-one `pre_mix` discipline from `inference/model.py::Block.forward`:
    /// 1. `hc_pre` computes `(post, comb)` on `h[cur]` with this sublayer's `hc_{attn,ffn}`
    ///    weights (its `y` is ignored because it used *this* sublayer's `pre`).
    /// 2. `hc_head_collapse_gate` computes *this* sublayer's `next_pre` into `head_pre`.
    /// 3. Collapse `h[cur]` with the *incoming* `hc_pre_mix` into `xw`, then `RMSNorm`.
    /// 4. Run sublayer, `hc_post` expand, and swap `hc_pre_mix <-> head_pre` for the next.
    fn sublayer(&mut self, layer: usize, at: Extent, ffn: bool) -> Result<()> {
        let t = std::time::Instant::now();
        let m = at.seqlen;
        let lp = self.pin.layer(layer)?;
        let sn = sub_norm((lp.hc_attn, lp.attn_norm), (lp.hc_ffn, lp.ffn_norm), ffn);
        let g = self.hc_geom();
        let out = HcOut::of(
            self.xw.ptr_mut().cast(),
            self.post.ptr_mut().cast(),
            self.comb.ptr_mut().cast(),
        );
        // SAFETY: `h[cur]` is `m * hc * dim`; `xw`/`post`/`comb`/`head_pre` are distinct scratch.
        unsafe {
            hc_pre(g.mix(self.h[self.cur].ptr().cast(), sn.w, (m, out)))?;
            let (h_ptr, pre_ptr, y_ptr) = (
                self.h[self.cur].ptr().cast(),
                self.head_pre.ptr_mut().cast(),
                self.xw.ptr_mut().cast(),
            );
            let (hc, dim, eps, hc_eps) = (g.hc, g.dim, g.eps, g.hc_eps);
            launch_hc_head_collapse(
                h_ptr,
                sn.w.func,
                sn.w.base,
                sn.w.scale,
                pre_ptr,
                y_ptr,
                m,
                hc,
                dim,
                eps,
                hc_eps,
                NULL_STREAM,
            )?;
        }
        self.collapse_with_pre_mix(m, sn.norm)?;
        match ffn {
            true => self.moe_sublayer(layer, m)?,
            false => self.attention_block(layer, at)?,
        }
        self.cur = self.hc().expand(&mut self.h, self.cur, m)?;
        std::mem::swap(&mut self.hc_pre_mix, &mut self.head_pre);
        self.prof.lap_sublayer(ffn, t);
        self.prof.shift_to_fetch_wait(&mut self.moe.fetch_wait);
        Ok(())
    }

    /// Collapse `h[cur]` (`[m, hc, dim]`) with `hc_pre_mix` (`[m, hc]`) into `xw` (`[m, dim]`),
    /// bf16-rounded, then apply `RMSNorm(xw, norm)`.
    fn hc_blend(&self, row0: usize, rows: usize, dst: *mut f32) -> Result<()> {
        let (hc, dim) = (self.geom.hc, self.geom.dim);
        // SAFETY: `h[cur]` is `(row0+rows) * hc * dim`, `hc_pre_mix` is `(row0+rows) * hc`,
        // `dst` is `rows * dim`, all distinct device buffers on `NULL_STREAM`.
        unsafe {
            let h = self.h[self.cur]
                .ptr()
                .cast::<f32>()
                .wrapping_add(row0 * hc * dim);
            let pre = self.hc_pre_mix.ptr().cast::<f32>().wrapping_add(row0 * hc);
            let rc =
                rivoli_backend::rivoli_hc_blend_only((h, pre, dst), (rows, hc, dim), NULL_STREAM);
            anyhow::ensure!(rc == 0, "hc_blend_only failed with status {rc}");
        }
        Ok(())
    }

    fn collapse_with_pre_mix(&mut self, m: usize, norm: *const f32) -> Result<()> {
        let dst = self.xw.ptr_mut().cast();
        self.hc_blend(0, m, dst)?;
        unsafe {
            launch_rmsnorm_batch(
                self.xw.ptr_mut().cast(),
                norm,
                m,
                self.geom.dim,
                self.geom.norm_eps,
                NULL_STREAM,
            )
        }
    }

    /// V4.1's Engram block runs at the START of its layer, before attention (layers 1 and 14).
    /// Layer 0 kicks off an async background prefetch of layer 14's Engram rows so all 24 disk
    /// reads overlap with layers 0..13. When DSpark hidden capture is enabled, captures
    /// `h.mean(dim=2)` at `cfg.dspark_target_layer_ids` (`[37, 38, 39]`) in ONE contiguous D2H.
    fn pre_layer(&mut self, layer: usize, at: Extent) -> Result<()> {
        if layer == self.range.start {
            self.start_engram_prefetch(at, 0)?;
            self.start_engram_prefetch(at, 1)?;
        }
        if let Some(slot) = LayerId::new(layer).and_then(engram_slot) {
            self.apply_engram(layer, at, slot as usize)?;
        }
        if self.dspark_capture
            && let Some(idx) = self
                .cfg
                .dspark_target_layer_ids
                .iter()
                .position(|&l| l == layer)
        {
            self.capture_dspark_hiddens(idx, at.seqlen)?;
        }
        Ok(())
    }

    /// Compute the `at.seqlen` Engram hash id arrays for `slot`.
    fn engram_hash_ids(&self, at: Extent, slot: usize) -> Vec<[u64; HASH_COLS]> {
        (0..at.seqlen)
            .map(|t| {
                let pos = at.start_pos + t;
                let mut toks = [self.engram.compressed_pad_id(); MAX_NGRAM_SIZE];
                for (back, slot_tok) in toks.iter_mut().enumerate() {
                    if pos >= back {
                        *slot_tok = self.engram.compress_id(self.history[pos - back]);
                    }
                }
                self.engram.layout().hash_position(slot, &toks)
            })
            .collect()
    }

    /// Launch background prefetch of `slot`'s Engram rows (`0` = layer 1, `1` = layer 14) at layer 0.
    fn start_engram_prefetch(&mut self, at: Extent, slot: usize) -> Result<()> {
        let ids = self.engram_hash_ids(at, slot);
        self.eng_prefetch[slot] = Some(self.engram.prefetch_batch(slot, ids)?);
        Ok(())
    }

    /// Copy `rows` contiguous rows of `h[cur]` (`[rows, hc, dim]` f32) into `eng_h_host`.
    fn read_hc_rows(&mut self, rows: usize) -> Result<()> {
        let width = self.geom.hc * self.geom.dim;
        // SAFETY: `rows <= m`; `h[cur]` holds `m * hc * dim` f32 on primary.
        unsafe {
            DeviceBuf::copy_out_raw(
                self.h[self.cur].ptr().cast(),
                rows * width * size_of::<f32>(),
                &mut self.eng_h_host,
            )
        }
    }

    /// Capture `h[cur][0..rows].mean(dim=hc)` into slot `idx` of `dspark_hidden` (`[rows, 3, dim]`)
    /// using ONE contiguous D2H instead of `rows` per-row synchronous copies.
    fn capture_dspark_hiddens(&mut self, idx: usize, rows: usize) -> Result<()> {
        let (hc, dim) = (self.geom.hc, self.geom.dim);
        let width = hc * dim;
        let n_slots = self.cfg.dspark_target_layer_ids.len();
        let row_stride = n_slots * dim;
        self.dspark_hidden.resize(rows * row_stride, 0.0);
        self.read_hc_rows(rows)?;
        let h_all = read_f32(&self.eng_h_host);
        let inv = (hc as f32).recip();
        for row in 0..rows {
            let h = &h_all[row * width..(row + 1) * width];
            let base = row * row_stride + idx * dim;
            for (d, out) in self.dspark_hidden[base..base + dim].iter_mut().enumerate() {
                *out = (0..hc).map(|c| h[c * dim + d]).sum::<f32>() * inv;
            }
        }
        Ok(())
    }

    /// Gather `m` Engram rows for `slot`, reusing the layer-0 background prefetch for both slots.
    fn take_engram_rows(&mut self, at: Extent, slot: usize) -> Result<Vec<f32>> {
        if let Some(handle) = self.eng_prefetch.get_mut(slot).and_then(Option::take) {
            return handle
                .join()
                .map_err(|_| anyhow::anyhow!("Engram prefetch thread panicked"))?;
        }
        let stride = HASH_COLS * HEAD_DIM;
        let ids = self.engram_hash_ids(at, slot);
        for (t, row_ids) in ids.iter().enumerate() {
            self.engram.fetch_rows(
                slot,
                row_ids,
                &mut self.eng_rows_host[t * stride..(t + 1) * stride],
            )?;
        }
        Ok(self.eng_rows_host[..at.seqlen * stride].to_vec())
    }
    /// The final collapse (`layer.hc_pre(h, pre_mix)` using the last layer's `ffn_pre`),
    /// the model norm, and the head projection.
    fn head_tail(&mut self, m: usize) -> Result<()> {
        let t = std::time::Instant::now();
        let dst = self.head_x.ptr_mut().cast();
        self.hc_blend(m - 1, 1, dst)?;
        self.head_finish(t)
    }

    /// A decode block: the full stack over `ids.len()` rows, returning each row's greedy
    /// token. [`Self::forward`] is the one-row form; this is the DSpark verify form.
    ///
    /// Every row goes through the same layer loop, with `at.seqlen` naming the row count —
    /// the attention block is what serialises the ring writes per row, so row `t` sees
    /// exactly the cache a single-row pass at `start_pos + t` would have seen.
    /// Verify `[cur, draft...]`: run all layers once over `1 + draft.len()` rows, invoking
    /// `on_hiddens` as soon as the final target layer (`last_dspark_layer`) has been captured so
    /// the secondary GPU can start `commit_window` while primary finishes layer 39 + target heads.
    ///
    /// Projects target `lm_head` row-by-row stopping immediately at the first rejection
    /// (`target != draft[t]`), skipping `lm_head` GEMVs on rejected suffix rows.
    pub fn forward_verify_greedy<F>(
        &mut self,
        (cur, start_pos): (u32, usize),
        draft: &[u32],
        on_hiddens: F,
    ) -> Result<(usize, u32)>
    where
        F: FnMut(&[f32]) -> Result<()>,
    {
        let mut ids = Vec::with_capacity(draft.len() + 1);
        ids.push(cur);
        ids.extend_from_slice(draft);
        let m = self.begin_step(&ids, start_pos)?;
        self.stash_ring(start_pos + 1, draft.len())?;
        self.cur = 0;
        self.embed_step(&ids)?;
        self.resume.snap_rows = true;
        let at = Extent {
            seqlen: m,
            start_pos,
        };
        let ran = self.run_layers_with_hook(at, on_hiddens);
        self.resume.snap_rows = false;
        ran?;
        self.match_draft_heads(draft)
    }

    /// Run every layer over `at`, invoking `on_hiddens` immediately after the final DSpark
    /// target layer has been captured so RX 5700 overlaps `commit_window` with layer 39 + head.
    fn run_layers_with_hook<F>(&mut self, at: Extent, mut on_hiddens: F) -> Result<()>
    where
        F: FnMut(&[f32]) -> Result<()>,
    {
        let last_capture = self.cfg.dspark_target_layer_ids.iter().copied().max();
        for l in self.range.clone() {
            self.pre_layer(l, at)?;
            if self.dspark_capture && last_capture == Some(l) {
                on_hiddens(&self.dspark_hidden)?;
            }
            self.layer(l, at)?;
        }
        Ok(())
    }

    /// Project target `lm_head` in batched `r = 4` chunks (`launch_gemv_bf16_r4`) when on the
    /// primary GPU — one 1.32 GB weight read for 2..=4 verify rows instead of `m` separate reads.
    fn match_draft_heads(&mut self, draft: &[u32]) -> Result<(usize, u32)> {
        let t0 = std::time::Instant::now();
        let res = if draft.is_empty() || self.pin.secondary_head.is_some() {
            self.match_draft_heads_serial(draft)
        } else {
            self.match_draft_heads_batched(draft)
        };
        self.prof.lap(crate::telemetry::Phase::Head, t0);
        res
    }

    fn match_draft_heads_serial(&mut self, draft: &[u32]) -> Result<(usize, u32)> {
        for (t, &d) in draft.iter().enumerate() {
            let tok = self.head_row(t)?;
            if tok != d {
                return Ok((t, tok));
            }
        }
        Ok((draft.len(), self.head_row(draft.len())?))
    }

    fn match_draft_heads_batched(&mut self, draft: &[u32]) -> Result<(usize, u32)> {
        let m = draft.len() + 1;
        let mut base = 0usize;
        while base < m {
            let chunk = (m - base).min(4);
            if let Some(hit) = self.match_head_chunk(draft, base, chunk)? {
                return Ok(hit);
            }
            base += chunk;
        }
        unreachable!("loop returns at idx == draft.len()")
    }

    /// Verify `chunk` (`1..=4`) rows starting at `base`; returns `Some((hit, tok))` on mismatch
    /// or once the final bonus row (`draft.len()`) is scored.
    fn match_head_chunk(
        &mut self,
        draft: &[u32],
        base: usize,
        chunk: usize,
    ) -> Result<Option<(usize, u32)>> {
        if chunk == 1 {
            let tok = self.head_row(base)?;
            let hit = if base < draft.len() && tok != draft[base] {
                base
            } else {
                draft.len()
            };
            return Ok(Some((hit, tok)));
        }
        let (dim, vocab, eps) = (self.geom.dim, self.cfg.vocab_size, self.geom.norm_eps);
        let hx = self.verify_head_x.ptr_mut().cast::<f32>();
        let lg = self.verify_logits.ptr_mut().cast::<f32>();
        self.hc_blend(base, chunk, hx)?;
        // SAFETY: `verify_head_x` holds `4 * dim` f32, `verify_logits` holds `4 * vocab` f32,
        // and `chunk <= 4`; padding rows `chunk..4` are unused outputs of `r4`.
        unsafe {
            launch_rmsnorm_batch(hx, self.pin.final_norm, chunk, dim, eps, NULL_STREAM)?;
            launch_gemv_bf16_r4(hx, self.pin.head.packed, vocab, dim, lg, NULL_STREAM)?;
        }
        for j in 0..chunk {
            let row_ptr = unsafe { lg.add(j * vocab) };
            let tok = self.argmax_ptr(row_ptr, vocab)?;
            let idx = base + j;
            if idx < draft.len() && tok != draft[idx] {
                return Ok(Some((idx, tok)));
            }
            if idx == draft.len() {
                return Ok(Some((draft.len(), tok)));
            }
        }
        Ok(None)
    }

    /// Argmax of one `vocab`-f32 device row at `row_ptr`.
    fn argmax_ptr(&mut self, row_ptr: *const f32, vocab: usize) -> Result<u32> {
        // SAFETY: `row_ptr` holds `vocab` f32; `argmax_dev` holds `ARGMAX_BYTES`.
        unsafe {
            let out_idx = self.argmax_dev.ptr_mut().cast::<i32>();
            let out_val = out_idx.add(1).cast::<f32>();
            launch_argmax(row_ptr, vocab, out_idx, out_val)?;
        }
        rivoli_backend::device_sync()?;
        self.argmax_dev
            .copy_out_prefix(&mut self.argmax_host, crate::v4::engine::ARGMAX_BYTES)?;
        let idx = i32::from_le_bytes(self.argmax_host[0..4].try_into()?);
        let val = f32::from_le_bytes(self.argmax_host[4..8].try_into()?);
        crate::seam::finite_top(val)?;
        anyhow::ensure!(idx >= 0, "argmax returned negative index {idx}");
        Ok(idx as u32)
    }

    /// One row's head tail: collapse, norm, project, argmax.
    fn head_row(&mut self, t: usize) -> Result<u32> {
        let dst = self.head_x.ptr_mut().cast();
        self.hc_blend(t, 1, dst)?;
        self.head_finish(std::time::Instant::now())?;
        self.row_argmax()
    }
    fn row_argmax(&mut self) -> Result<u32> {
        if let Some(head) = self.pin.secondary_head.as_mut() {
            let (idx, val) = head.argmax()?;
            crate::seam::finite_top(val)?;
            return Ok(idx);
        }
        let vocab = self.cfg.vocab_size;
        crate::v4::decode::argmax_primary(
            &self.logits,
            vocab,
            &mut self.argmax_dev,
            &mut self.argmax_host,
        )
    }

    /// Apply one Engram block to every row of this step.
    ///
    /// The 24 row reads are host `pread`s (the tables are 189 GiB and cannot be resident);
    /// the projection and the gate's arithmetic run here because the gate is a per-(token,
    /// hc-copy) normalised dot product with no kernel in this tree. The hc row round-trips
    /// are 80 KB per layer per token — the cost of that absence, stated rather than hidden.
    fn apply_engram(&mut self, layer: usize, at: Extent, slot: usize) -> Result<()> {
        let (dim, hc, eps) = (self.geom.dim, self.geom.hc, self.geom.norm_eps);
        let (m, width) = (at.seqlen, hc * dim);
        let out_len = width + dim;
        let wkv = self
            .pin
            .layer(layer)?
            .engram
            .as_ref()
            .context("an Engram layer without its resident block")?
            .wkv;
        anyhow::ensure!(
            slot < self.eng_weight.len(),
            "an Engram slot without its gate weight"
        );
        let stride = HASH_COLS * HEAD_DIM;
        let rows_f32 = self.take_engram_rows(at, slot)?;
        self.eng_rows.copy_in_at(0, as_le_bytes(&rows_f32))?;
        // SAFETY: `eng_rows` is `m · stride` f32; `eng_kv` is `m · out_len` f32; batched
        // `launch_gemv_fp8_bf16` runs R=4 chunks over all `m` rows in one weight pass.
        unsafe {
            launch_act_quant_f8_prefix(
                self.eng_rows.ptr_mut().cast(),
                self.eng_rows.ptr_mut().cast(),
                m,
                stride,
                stride,
                crate::v41::geometry::FP8_BLOCK,
                NULL_STREAM,
            )?;
            launch_gemv_fp8_bf16(
                self.eng_rows.ptr().cast(),
                wkv.packed,
                wkv.scale,
                m,
                out_len,
                stride,
                crate::v41::geometry::FP8_BLOCK,
                1,
                self.eng_kv.ptr_mut().cast(),
                NULL_STREAM,
            )?;
            launch_engram_gate_f32(
                self.h[self.cur].ptr_mut().cast(),
                self.eng_kv.ptr().cast(),
                self.eng_weight[slot].ptr().cast(),
                m,
                hc,
                dim,
                eps,
                NULL_STREAM,
            )?;
        }
        Ok(())
    }
}
