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
use crate::greedy::{Advanced, Offer};
use crate::resident::bproj_rows;
use anyhow::{Context as _, Result};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    fill_u32, launch_embed_bf16_row_bcast, launch_gated_residual_write_rows, memcpy_dtod_async,
};

/// The ids a draft is picked among: the tokenizer numbers its merges by how often they occur, so
/// the first ones carry nearly all text, and a draft outside them only costs the draft.
const DRAFT_IDS: usize = 65536;

/// The loop state between two speculative steps, and what the run accepted.
#[derive(Default)]
pub(super) struct Speculator {
    /// The drafts the last step accepted: the tokens after all but the last residual row it kept.
    accepted: Vec<u32>,
    steps: u64,
    n_accepted: u64,
    n_drafted: u64,
}

impl Speculator {
    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    pub(super) fn report(&self) {
        let (steps, ok, all) = (self.steps, self.n_accepted, self.n_drafted);
        if all > 0 {
            let pct = 100.0 * ok as f64 / all as f64;
            tracing::info!(
                "SPECULATIVE (MTP): {steps} steps, {ok} of {all} drafts accepted ({pct:.1} %)"
            );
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
        let width = DRAFT_IDS.min(self.cfg.vocab);
        self.head_rows(mixer, 1, width)?;
        // While the device drafts: the verify step will read this token's rows.
        self.prefetch_ngrams(ahead, next[rows - 1])?;
        let t = std::time::Instant::now();
        let tok = self.head.picks(1, width)?[0];
        self.prof.lap(crate::telemetry::Phase::Head, t);
        Ok(tok)
    }

    /// Draft `depth` tokens after `cur`, the token at `pos`.
    fn draft(&mut self, cur: u32, pos: usize, depth: usize) -> Result<Vec<u32>> {
        let spec = self.mtp.as_mut().context("no draft state")?;
        let mut next = std::mem::take(&mut spec.accepted);
        next.push(cur);
        let mut at = pos - next.len();
        // Whatever the last step drafted past here was speculation.
        self.truncate_attention(self.d.n_layers, at)?;
        let mut ahead = self.ngram_hasher.clone();
        let mut drafts = Vec::with_capacity(depth);
        for _ in 0..depth {
            let tok = self.draft_one(&next, at, &mut ahead)?;
            at += next.len();
            drafts.push(tok);
            next = vec![tok];
        }
        // The last draft, or `cur` when there is no room for one.
        self.prefetch_ngrams(&mut ahead, next[next.len() - 1])?;
        Ok(drafts)
    }

    /// One speculative step from `cur` at `pos`: draft, verify in one pass, keep the longest prefix
    /// of drafts the model itself picks, and return its pick after them.
    pub(super) fn spec_step(&mut self, cur: u32, pos: usize, out: Offer<'_, '_>) -> Advanced {
        let room = (self.max_ctx - pos - 1).min(out.emit.remaining().saturating_sub(1));
        let depth = (STEP_ROWS - 1).min(room);
        let drafts = self.draft(cur, pos, depth)?;
        let mut toks = vec![cur];
        toks.extend_from_slice(&drafts);
        self.forward_rows(&toks, pos)?;
        let t = std::time::Instant::now();
        // Every row is judged, so a non-finite one ends the request even behind a wrong draft.
        let picks = self.head.picks(toks.len(), self.cfg.vocab)?;
        self.prof.lap(crate::telemetry::Phase::Head, t);
        let kept = drafts
            .iter()
            .zip(&picks)
            .take_while(|(d, p)| d == p)
            .count();
        self.keep_rows(
            kept + 1,
            Span {
                pos,
                rows: toks.len(),
            },
        )?;
        let spec = self.mtp.as_mut().context("no draft state")?;
        spec.steps += 1;
        spec.n_accepted += kept as u64;
        spec.n_drafted += depth as u64;
        spec.accepted = drafts[..kept].to_vec();
        for &tok in &drafts[..kept] {
            if !out.emit.offer(tok, out.sink) {
                return Ok(None);
            }
        }
        Ok(Some((pos + kept + 1, picks[kept])))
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
