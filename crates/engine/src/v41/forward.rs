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
    NULL_STREAM, launch_act_quant_f8_prefix, launch_gemv_fp8_bf16, launch_hc_head_collapse,
    launch_rmsnorm_batch,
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
    /// When DSpark hidden capture is enabled, also captures `h.mean(dim=2)` of the last token
    /// at `cfg.dspark_target_layer_ids` (`[37, 38, 39]`) before attention runs.
    fn pre_layer(&mut self, layer: usize, at: Extent) -> Result<()> {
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

    /// Copy row `row` of `h[cur]` (`[hc, dim]` f32) into `eng_h_host`.
    fn read_hc_row(&mut self, row: usize) -> Result<()> {
        let width = self.geom.hc * self.geom.dim;
        // SAFETY: `row` is within `m`; `h[cur]` holds `m * hc * dim` f32 on primary.
        unsafe {
            DeviceBuf::copy_out_raw(
                self.h[self.cur].ptr().cast::<f32>().add(row * width).cast(),
                width * size_of::<f32>(),
                &mut self.eng_h_host,
            )
        }
    }

    /// Capture `h[cur][0..rows].mean(dim=hc)` into slot `idx` of `dspark_hidden` (`[rows, 3, dim]`).
    fn capture_dspark_hiddens(&mut self, idx: usize, rows: usize) -> Result<()> {
        let (hc, dim) = (self.geom.hc, self.geom.dim);
        let n_slots = self.cfg.dspark_target_layer_ids.len();
        let row_stride = n_slots * dim;
        self.dspark_hidden.resize(rows * row_stride, 0.0);
        let inv = (hc as f32).recip();
        for row in 0..rows {
            self.read_hc_row(row)?;
            let h = read_f32(&self.eng_h_host);
            let base = row * row_stride + idx * dim;
            for (d, out) in self.dspark_hidden[base..base + dim].iter_mut().enumerate() {
                *out = (0..hc).map(|c| h[c * dim + d]).sum::<f32>() * inv;
            }
        }
        Ok(())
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
        self.cur = 0;
        self.embed_step(&ids)?;
        self.run_layers_with_hook(
            Extent {
                seqlen: m,
                start_pos,
            },
            on_hiddens,
        )?;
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

    /// Project target `lm_head` row-by-row, stopping at the first mismatch against `draft`.
    fn match_draft_heads(&mut self, draft: &[u32]) -> Result<(usize, u32)> {
        for (t, &d) in draft.iter().enumerate() {
            let tok = self.head_row(t)?;
            if tok != d {
                return Ok((t, tok));
            }
        }
        Ok((draft.len(), self.head_row(draft.len())?))
    }

    /// One row's head tail: collapse, norm, project, argmax.
    fn head_row(&mut self, t: usize) -> Result<u32> {
        let dst = self.head_x.ptr_mut().cast();
        self.hc_blend(t, 1, dst)?;
        self.head_finish(std::time::Instant::now())?;
        self.row_argmax()
    }
    /// This row's greedy token — the decode loop's own argmax over the same buffers.
    fn row_argmax(&mut self) -> Result<u32> {
        if let Some(head) = self.pin.secondary_head.as_mut() {
            let (idx, val) = head.argmax()?;
            crate::v4::decode::finite_top(val)?;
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
        let width = hc * dim;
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
        for t in 0..at.seqlen {
            let pos = at.start_pos + t;
            let mut toks = [self.engram.compressed_pad_id(); MAX_NGRAM_SIZE];
            for (back, slot_tok) in toks.iter_mut().enumerate() {
                if pos >= back {
                    *slot_tok = self.engram.compress_id(self.history[pos - back]);
                }
            }
            let ids = self.engram.layout().hash_position(slot, &toks);
            self.engram
                .fetch_rows(slot, &ids, &mut self.eng_rows_host)?;
            self.eng_rows
                .copy_in_at(0, as_le_bytes(&self.eng_rows_host))?;
            // SAFETY: `eng_rows` is `HASH_COLS * HEAD_DIM` f32; `eng_kv` is `out_len`; the
            // weight is a pin placement; one null stream orders the quantization and the
            // projection. The quantization is the reference's `linear()`: an fp8 weight takes
            // an fp8-quantized activation at the same block.
            unsafe {
                launch_act_quant_f8_prefix(
                    self.eng_rows.ptr_mut().cast(),
                    self.eng_rows.ptr_mut().cast(),
                    1,
                    HASH_COLS * HEAD_DIM,
                    HASH_COLS * HEAD_DIM,
                    crate::v41::geometry::FP8_BLOCK,
                    NULL_STREAM,
                )?;
                launch_gemv_fp8_bf16(
                    self.eng_rows.ptr().cast(),
                    wkv.packed,
                    wkv.scale,
                    1,
                    out_len,
                    HASH_COLS * HEAD_DIM,
                    crate::v41::geometry::FP8_BLOCK,
                    1,
                    self.eng_kv.ptr_mut().cast(),
                    NULL_STREAM,
                )?;
            }
            self.eng_kv
                .copy_out_prefix(&mut self.eng_kv_host, out_len * size_of::<f32>())?;
            let kv = read_f32(&self.eng_kv_host);
            self.read_hc_row(t)?;
            let mut h = read_f32(&self.eng_h_host);
            eng_gate(&mut h, &kv, &self.eng_weight[slot], (hc, dim, eps));
            self.h[self.cur].copy_in_at(t * width * size_of::<f32>(), as_le_bytes(&h))?;
        }
        Ok(())
    }
}

/// The Engram gate, per `(token, hc copy)`: a normalised dot of the stream against the key,
/// a signed square root, and a sigmoid — then `h += gate · value`.
fn eng_gate(h: &mut [f32], kv: &[f32], weight: &[f32], (hc, dim, eps): (usize, usize, f32)) {
    let value = &kv[hc * dim..];
    for c in 0..hc {
        // The gate is computed from immutable views and only then applied: `row` borrows `h`,
        // and the update below needs it mutably.
        let gate = {
            let row = &h[c * dim..(c + 1) * dim];
            let key = &kv[c * dim..(c + 1) * dim];
            let mean = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>() / dim as f32;
            let rstd = (mean(row) + eps).sqrt().recip() * (mean(key) + eps).sqrt().recip();
            let dot: f32 = row
                .iter()
                .zip(key)
                .zip(&weight[c * dim..(c + 1) * dim])
                .map(|((h, k), w)| h * k * w)
                .sum::<f32>()
                * rstd
                * (dim as f32).powf(-0.5);
            sigmoid(dot.abs().max(1e-6).sqrt().copysign(dot))
        };
        for (dst, v) in h[c * dim..(c + 1) * dim].iter_mut().zip(value) {
            *dst += gate * v;
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
