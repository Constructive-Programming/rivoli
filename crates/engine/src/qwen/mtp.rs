//! `--mtp` on the Qwen members: the checkpoint's multi-token-prediction layer drafts the next
//! tokens, one multi-row step of the model verifies them, and only the model's own picks are kept.
//!
//! The layer reads the trunk's 4-wide residual BEFORE the final mixer at position `p` with the
//! token at `p + 1`, and predicts the token at `p + 2`. It is one more sparse-attention + MoE layer
//! with a K/V cache of its own, a mixer of its own, and the model's `lm_head`. A further draft reads
//! the layer's own residual where the first read the trunk's.
//!
//! **Lossless.** Row `r` of a verify step is computed by the launches of a one-token step and has
//! its bits, so a draft equal to the model's pick at the same position IS the token a run without
//! `--mtp` emits; [`QwenEngine::keep_rows`] takes a wrong draft out of every history.

use super::engine::QwenEngine;
use super::forward::{CycleNorm, CycleRows, CycleShape, PrefillCall};
use super::geometry::STEP_ROWS;
use super::ngram::NgramHasher;
use super::pin::{FinalMixerWeights, MtpWeights};
use super::step::Span;
use crate::resident::bproj_rows;
use crate::speculative::{Drafts, Speculator, Unread, chain};
use anyhow::{Context as _, Result};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    fill_u32, launch_embed_bf16_row_bcast, launch_gated_residual_write_rows, memcpy_dtod_async,
};

/// The ids a draft is picked among while the text stays inside them: English prose and code nearly
/// always do, and a draft outside them only costs the draft. Of a Chinese reply 199 ids of 256 are
/// above (Qwen3.8-Flash-Next), so there the whole vocabulary is worth its 4 ms a token.
const DRAFT_IDS: usize = 65536;

/// Which of the model's last eight tokens were outside [`DRAFT_IDS`], the newest in bit 0.
#[derive(Clone, Copy, Default)]
pub(super) struct RareIds(u8);

impl RareIds {
    fn see(self, tok: u32) -> Self {
        Self(self.0 << 1 | u8::from(tok as usize >= DRAFT_IDS))
    }

    /// The head's rows a draft is picked from. Code has a lone id above now and then, hence two.
    fn draft_width(self, vocab: usize) -> usize {
        match self.0.count_ones() {
            0 | 1 => DRAFT_IDS.min(vocab),
            _ => vocab,
        }
    }
}

/// Where [`QwenEngine::fuse`] works: the decode step's buffers or a prefill chunk's.
struct FuseBufs {
    /// `[rows][hc_count][hidden]`: the residual rows in, the layer's input out.
    stream: *mut f32,
    /// As wide as `stream`.
    rhat: *mut f32,
    /// `[rows][hidden]` each.
    embed: *mut f32,
    sub: *mut f32,
    /// `[rows][hc_count]`.
    scale: *mut f32,
}

impl QwenEngine<'_> {
    fn mtp_weights(&self) -> Result<MtpWeights> {
        self.pin.mtp.context("the draft layer is not loaded")
    }

    /// Residual row `r` and `next[r]`, the token after its position, into the draft layer's input:
    /// `fc_hidden` over each normed stream plus one `fc_embedding` of the normed embedding.
    fn fuse(&self, b: FuseBufs, next: &[u32]) -> Result<()> {
        let w = self.mtp_weights()?;
        let (hid, hc, rows) = (self.d.hidden, self.d.hc_count, next.len());
        let eps = self.cfg.rms_norm_eps as f32;
        let norm = |x: *const f32, w: *const f32, y: *mut f32, n: usize| {
            let shape = CycleShape {
                rows,
                n,
                n_r: 1,
                eps,
            };
            CycleNorm::new(
                CycleRows {
                    x,
                    w,
                    y,
                    stream: NULL_STREAM,
                },
                shape,
            )
            .run()
        };
        // SAFETY: `b` holds `rows` rows of the widths its fields name, and every token is one the
        // model emitted or the prompt's walk checked against the vocabulary.
        unsafe {
            for (r, &tok) in next.iter().enumerate() {
                let (table, row) = (self.pin.embed.packed, b.embed.add(r * hid));
                launch_embed_bf16_row_bcast(table, tok as usize, hid, 1, row, NULL_STREAM)?;
            }
            norm(b.stream, w.norm_hidden, b.rhat, hc * hid)?;
            bproj_rows(b.rhat.cast(), w.fc_hidden, b.stream.cast(), rows * hc)?;
            norm(b.embed, w.norm_embedding, b.embed, hid)?;
            bproj_rows(b.embed.cast(), w.fc_embedding, b.sub.cast(), rows)?;
            fill_u32(
                b.scale.cast(),
                1.0f32.to_bits(),
                rows * hc * size_of::<f32>(),
            )?;
            launch_gated_residual_write_rows(b.stream, b.sub, b.scale, rows, hc, hid, NULL_STREAM)
        }
    }

    /// Run the draft layer over the residual rows in `hc_stream` and the tokens after them, at
    /// `pos..`, and pick the token after the last one. The last row's residual is left in row 0.
    fn draft_one(&mut self, next: &[u32], pos: usize, ahead: &mut NgramHasher) -> Result<u32> {
        let (l, rows) = (self.d.n_layers, next.len());
        let bufs = FuseBufs {
            stream: self.hc_stream.ptr_mut().cast(),
            rhat: self.hc_rhat.ptr_mut().cast(),
            embed: self.x_in.ptr_mut().cast(),
            sub: self.sub.ptr_mut().cast(),
            scale: self.hc_scale.ptr_mut().cast(),
        };
        self.fuse(bufs, next)?;
        self.layer(l, Span { pos, rows })?;
        if rows > 1 {
            let len = self.d.hc_stream * size_of::<f32>();
            let first = self.hc_stream.ptr_mut();
            // SAFETY: rows 0 and `rows - 1` of one buffer, disjoint because `rows > 1`.
            unsafe { memcpy_dtod_async(first, first.add((rows - 1) * len), len, NULL_STREAM)? };
        }
        let mixer: FinalMixerWeights = self.mtp_weights()?.mixer;
        let width = self.rare_ids.draft_width(self.cfg.vocab);
        self.head_rows(mixer, 1, width)?;
        // While the device drafts: the verify step will read this token's rows.
        self.prefetch_ngrams(ahead, next[rows - 1])?;
        Ok(self.head.picks(&mut self.prof, (1, width))?[0])
    }

    /// Feed the draft layer, `call.l`, the chunk the model has just walked: `rows` residual rows
    /// from `call.base` and `call.tokens`, the tokens AFTER them. The prompt's last row has no next
    /// token yet, so it waits in the decode step's row 0 for the first [`Self::draft`].
    pub(super) fn mtp_prefill_chunk(
        &mut self,
        rows: usize,
        mut call: PrefillCall<'_>,
    ) -> Result<()> {
        let next = call.tokens;
        if next.len() < rows {
            let len = self.d.hc_stream * size_of::<f32>();
            // SAFETY: the chunk's last row, copied behind the launches that wrote it.
            unsafe {
                let last = self.chunk.stream.ptr().add((rows - 1) * len);
                memcpy_dtod_async(self.hc_stream.ptr_mut(), last, len, NULL_STREAM)?;
            }
        }
        if next.is_empty() {
            return Ok(());
        }
        let bufs = FuseBufs {
            stream: self.chunk.stream.ptr_mut().cast(),
            rhat: self.chunk.rhat.ptr_mut().cast(),
            embed: self.chunk.x_in.ptr_mut().cast(),
            sub: self.chunk.sub.ptr_mut().cast(),
            scale: self.chunk.scale.ptr_mut().cast(),
        };
        self.fuse(bufs, next)?;
        self.prefill_layer(&mut call)
    }
}

impl Drafts for QwenEngine<'_> {
    const DRAFTS: usize = STEP_ROWS - 1;

    fn speculator(&mut self) -> Result<&mut Speculator> {
        self.mtp.as_mut().context("no draft state")
    }

    fn forget_drafts(&mut self, at: usize) -> Result<()> {
        self.truncate_attention(self.d.n_layers, at)
    }

    fn draft(&mut self, unread: Unread, depth: usize) -> Result<Vec<u32>> {
        let cur = unread.0.last().copied();
        self.rare_ids = unread.0.iter().fold(self.rare_ids, |r, &t| r.see(t));
        let mut ahead = self.ngram_hasher.clone();
        let drafts = chain(depth, unread, |next, at| {
            self.draft_one(next, at, &mut ahead)
        })?;
        // The last draft, or `cur` when there is no room for one.
        if let Some(last) = drafts.last().copied().or(cur) {
            self.prefetch_ngrams(&mut ahead, last)?;
        }
        Ok(drafts)
    }

    fn verify(&mut self, toks: &[u32], pos: usize) -> Result<Vec<u32>> {
        self.forward_rows(toks, pos)?;
        self.head
            .picks(&mut self.prof, (toks.len(), self.cfg.vocab))
    }

    fn keep(&mut self, kept: usize, pos: usize, rows: usize) -> Result<()> {
        self.keep_rows(kept, Span { pos, rows })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_whole_vocabulary_is_drafted_from_while_two_of_eight_ids_are_rare() {
        let width = |toks: &[u32]| {
            let seen = toks.iter().fold(RareIds::default(), |r, &t| r.see(t));
            seen.draft_width(151_936)
        };
        assert_eq!(width(&[]), DRAFT_IDS);
        assert_eq!(width(&[65_535, 65_536, 7]), DRAFT_IDS);
        assert_eq!(width(&[65_536, 7, 113_234]), 151_936);
        assert_eq!(width(&[65_536, 65_536, 1, 2, 3, 4, 5, 6, 7]), DRAFT_IDS);
        assert_eq!(RareIds(0xff).draft_width(1000), 1000);
        assert_eq!(RareIds(0).draft_width(1000), 1000);
    }
}
