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
use rivoli_artifact::engram::{HASH_COLS, HEAD_DIM, MAX_NGRAM_SIZE, PAD_TOKEN_ID};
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
            self.init_pre_mix(at.query_rows())?;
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
        let m = at.query_rows();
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
    fn collapse_with_pre_mix(&mut self, m: usize, norm: *const f32) -> Result<()> {
        self.blend_rows(0..m)?;
        self.xw.copy_in_at(0, as_le_bytes(&self.hc_y_host))?;
        // SAFETY: `xw` is `m * dim` live f32; `norm` is `[dim]` resident f32.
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

    /// Blend `h[cur]` rows in `rows` with `hc_pre_mix` into `hc_y_host` (bf16-rounded).
    fn blend_rows(&mut self, rows: std::ops::Range<usize>) -> Result<()> {
        let (hc, dim, n) = (self.geom.hc, self.geom.dim, rows.end);
        self.h[self.cur].copy_out_prefix(&mut self.hc_h_host, n * hc * dim * size_of::<f32>())?;
        self.hc_pre_mix
            .copy_out_prefix(&mut self.hc_pre_host, n * hc * size_of::<f32>())?;
        let (h, pre) = (read_f32(&self.hc_h_host), read_f32(&self.hc_pre_host));
        self.hc_y_host.resize(rows.len() * dim, 0.0);
        for (out_t, t) in rows.enumerate() {
            for d in 0..dim {
                let acc = (0..hc)
                    .map(|c| pre[t * hc + c] * h[(t * hc + c) * dim + d])
                    .sum();
                self.hc_y_host[out_t * dim + d] =
                    rivoli_core::num::bf16_to_f32(rivoli_core::num::f32_to_bf16(acc));
            }
        }
        Ok(())
    }

    /// V4.1's Engram block runs at the START of its layer, before attention (layers 1 and 14).
    fn pre_layer(&mut self, layer: usize, at: Extent) -> Result<()> {
        match LayerId::new(layer).and_then(engram_slot) {
            Some(slot) => self.apply_engram(layer, at, slot as usize),
            None => Ok(()),
        }
    }

    /// The final collapse (`layer.hc_pre(h, pre_mix)` using the last layer's `ffn_pre`),
    /// the model norm, and the head projection.
    fn head_tail(&mut self, m: usize) -> Result<()> {
        let t = std::time::Instant::now();
        self.blend_rows(m - 1..m)?;
        self.head_x.copy_in_at(0, as_le_bytes(&self.hc_y_host))?;
        self.head_finish(t)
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
        let weight = self
            .eng_weight
            .get(slot)
            .context("an Engram slot without its gate weight")?;
        for t in 0..at.query_rows() {
            let pos = at.start_pos + t;
            let mut toks = [PAD_TOKEN_ID as u64; MAX_NGRAM_SIZE];
            for (back, slot_tok) in toks.iter_mut().enumerate() {
                if pos >= back {
                    *slot_tok = self.history[pos - back] as u64;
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
            // SAFETY: row `t` of `h[cur]` is `hc * dim` inside an `m * hc * dim` allocation;
            // no kernel is in flight after the blocking D2H above.
            unsafe {
                DeviceBuf::copy_out_raw(
                    self.h[self.cur].ptr().cast::<f32>().add(t * width).cast(),
                    width * size_of::<f32>(),
                    &mut self.eng_h_host,
                )?;
            }
            let mut h = read_f32(&self.eng_h_host);
            eng_gate(&mut h, &kv, weight, (hc, dim, eps));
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
