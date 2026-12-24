//! The decode step: up to [`STEP_ROWS`] consecutive tokens through every layer in one pass, and the
//! rollback that drops the rows a verified draft got wrong.
//!
//! One token and several run the SAME launches: each projection reads its weights once for all
//! rows, and each row's bits are the ones a step of its own would compute. That is what makes a
//! draft that matches the model's own pick a token the model would have produced.

use super::engine::{LayerState, QwenEngine};
use super::forward::{RowsIo, mixer_of};
use super::gdn::{self, GdnStep};
use super::geometry::STEP_ROWS;
use super::ngram::NgramHasher;
use super::pin::{AttnWeights, FinalMixerWeights};
use super::ple::push_row;
use super::qsa::{QsaTileCall, QsaTileIo};
use crate::resident::{Bf16Weight, bproj_rows};
use anyhow::{Context as _, Result, bail, ensure};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    launch_embed_bf16_row_bcast, launch_gated_residual_collapse_rows_f32,
    launch_gated_residual_write_rows, launch_silu_scaled_f32,
};

/// The consecutive positions one pass feeds.
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub pos: usize,
    pub rows: usize,
}

/// The host-side history before a multi-row step, and the tokens it fed.
pub(super) struct StepUndo {
    hasher: NgramHasher,
    conv_hist: Vec<f32>,
    toks: Vec<u32>,
}

/// The step's GDN operands. A macro because the caller also borrows the layer's state and scratch.
macro_rules! gdn_step {
    ($e:ident, $w:expr, $rows:expr) => {
        GdnStep {
            d: &$e.d,
            eps: $e.cfg.rms_norm_eps as f32,
            w: $w,
            x_dev: $e.x_in.ptr().cast(),
            out_dev: $e.sub.ptr_mut().cast(),
            rows: $rows,
        }
    };
}

impl QwenEngine<'_> {
    /// Run one token at `pos` through every layer, leaving `logits` populated.
    pub fn forward(&mut self, tok: u32, pos: usize) -> Result<()> {
        self.prefetch_ngrams(&mut self.ngram_hasher.clone(), tok)?;
        self.forward_rows(&[tok], pos)
    }

    /// Run `toks` at `pos..` through every layer, leaving one logit row per token.
    pub fn forward_rows(&mut self, toks: &[u32], pos: usize) -> Result<()> {
        let (vocab, ceiling, rows) = (self.cfg.vocab, self.max_ctx, toks.len());
        ensure!((1..=STEP_ROWS).contains(&rows), "{rows} rows in one step");
        ensure!(
            pos + rows <= ceiling,
            "positions {pos}..{} are past --ctx {ceiling} sizing",
            pos + rows
        );
        for &tok in toks {
            ensure!(
                (tok as usize) < vocab,
                "token id {tok} is past vocab {vocab}"
            );
        }

        self.undo = (rows > 1).then(|| StepUndo {
            hasher: self.ngram_hasher.clone(),
            conv_hist: self.ple_conv_hist.clone(),
            toks: toks.to_vec(),
        });

        // Seed the 4-wide hyper-connection stream by repeating `embed[tok]` 4x (MOD:1417).
        let (hid, hc) = (self.d.hidden, self.d.hc_count);
        for (r, &tok) in toks.iter().enumerate() {
            let table = self.pin.embed.packed;
            // SAFETY: row `r < STEP_ROWS` of the stream, and `tok < vocab`.
            unsafe {
                let row = self.hc_stream.ptr_mut().cast::<f32>().add(r * hc * hid);
                launch_embed_bf16_row_bcast(table, tok as usize, hid, hc, row, NULL_STREAM)?;
            }
        }
        for l in 0..self.d.n_layers {
            if l == self.d.ple_host {
                let stream = self.hc_stream.ptr_mut().cast();
                self.ple_tile(stream, toks)?;
            }
            self.layer(l, Span { pos, rows })?;
        }
        self.head_rows(self.pin.final_mixer, rows, vocab)
    }

    /// `tok`'s n-gram rows are known before a layer reads them: let the kernel fetch them meanwhile.
    /// `ahead` is the token history up to `tok`.
    pub(super) fn prefetch_ngrams(&mut self, ahead: &mut NgramHasher, tok: u32) -> Result<()> {
        ahead.step(tok, &mut self.ngram_rows);
        self.pin.ngram.prefetch(&self.ngram_rows)
    }

    /// Keep the first `kept` rows of the last step and drop the rest from every history.
    pub(super) fn keep_rows(&mut self, kept: usize, span: Span) -> Result<()> {
        if kept == span.rows {
            return Ok(());
        }
        let undo = self
            .undo
            .take()
            .context("a rollback without a multi-row step")?;
        self.ngram_hasher = undo.hasher;
        for &tok in &undo.toks[..kept] {
            self.ngram_hasher.step(tok, &mut self.ngram_rows);
        }
        self.ple_conv_hist = undo.conv_hist;
        // The step's PLE pass left its conv inputs in the chunk's staging rows.
        for row in self
            .chunk_host
            .ple_vnorm
            .chunks_exact(self.d.hc_stream)
            .take(kept)
        {
            push_row(&mut self.ple_conv_hist, row);
        }
        for l in 0..self.d.n_layers {
            match (self.pin.layers[l].attn, &mut self.layers[l]) {
                (AttnWeights::Gdn(w), LayerState::Gdn(st)) => {
                    let step = gdn_step!(self, w, span.rows);
                    // SAFETY: the last step's own operands.
                    unsafe { st.keep(kept, step, &mut self.gdn_sc)? };
                }
                _ => self.truncate_attention(l, span.pos + kept)?,
            }
        }
        Ok(())
    }

    /// Drop sparse-attention layer `l`'s cached rows from position `len` on.
    pub(super) fn truncate_attention(&mut self, l: usize, len: usize) -> Result<()> {
        match &mut self.layers[l] {
            LayerState::Qsa(st) => st.truncate(len),
            LayerState::Gdn(_) => bail!("layer {l} has no attention cache"),
        }
    }

    /// One layer over the rows in `hc_stream`: the attention sublayer, then the MoE one.
    pub(super) fn layer(&mut self, l: usize, span: Span) -> Result<()> {
        let rows = span.rows;
        let t = std::time::Instant::now();
        let attn_hc = self.pin.layers[l].attn_hc;
        self.hc_collapse(mixer_of(attn_hc), Some(attn_hc.down_inject), rows)?;
        match (self.pin.layers[l].attn, &mut self.layers[l]) {
            (AttnWeights::Gdn(w), LayerState::Gdn(st)) => {
                let step = gdn_step!(self, w, rows);
                // SAFETY: `x_in` and `sub` are distinct buffers of `STEP_ROWS` `hidden`-f32 rows.
                unsafe { gdn::step_rows(step, st, &mut self.gdn_sc)? };
            }
            (AttnWeights::Qsa(w), LayerState::Qsa(st)) => {
                let io = QsaTileIo {
                    x_dev: self.x_in.ptr().cast(),
                    out_dev: self.sub.ptr_mut().cast(),
                    stream: NULL_STREAM,
                };
                // SAFETY: `x_in` and `sub` are distinct buffers of `STEP_ROWS` `hidden`-f32 rows.
                unsafe { st.step_rows(span.pos, rows, QsaTileCall { weights: w, io })? };
            }
            _ => bail!("layer {l}: mismatched attention weights and LayerState"),
        }
        self.hc_write(rows)?;
        let t = self.prof.lap(crate::telemetry::Phase::Attend, t);

        let mlp_hc = self.pin.layers[l].mlp_hc;
        self.hc_collapse(mixer_of(mlp_hc), Some(mlp_hc.down_inject), rows)?;
        self.moe_sublayer(l, rows)?;
        self.hc_write(rows)?;
        self.prof.lap(crate::telemetry::Phase::Ffn, t);
        Ok(())
    }

    /// Shared Gated Residual collapse stage over `rows` tokens: group zero-centred RMSNorm ->
    /// `(1/n_r) W_d` -> SiLU -> `W_u` -> `gated_residual_collapse_f32`. Used by both per-sublayer
    /// wrappers (`down_inject = Some(...)`) and a model-level mixer (`None`), which has no
    /// injection branch.
    fn hc_collapse(
        &mut self,
        mixer: FinalMixerWeights,
        down_inject: Option<Bf16Weight>,
        rows: usize,
    ) -> Result<()> {
        let (n_r, dim, low) = (self.d.hc_count, self.d.hidden, self.d.hc_lowrank);
        let down = down_inject.unwrap_or(mixer.mix_down);
        let io = RowsIo {
            src: self.hc_stream.ptr(),
            dst: self.hc_rhat.ptr_mut(),
        };
        self.branch_norm(mixer.hc_norm, io, rows)?;
        // SAFETY: every buffer holds `STEP_ROWS` rows of the width named; `hc_down`'s rows are
        // `down.o_dim` apart, `[low | inject]` when there is an injection branch.
        unsafe {
            bproj_rows(self.hc_rhat.ptr(), down, self.hc_down.ptr_mut(), rows)?;
            let raw = self.hc_down.ptr().cast::<f32>();
            let packed = self.hc_low.ptr_mut().cast();
            let scale = 1.0 / n_r as f32;
            launch_silu_scaled_f32(raw, packed, scale, low, rows, down.o_dim, NULL_STREAM)?;
            bproj_rows(self.hc_low.ptr(), mixer.mix_up, self.hc_mix.ptr_mut(), rows)?;
            let (inject, stride) = match down_inject {
                Some(_) => (raw.add(low), down.o_dim),
                None => (self.hc_none.ptr().cast(), 0),
            };
            launch_gated_residual_collapse_rows_f32(
                self.hc_rhat.ptr().cast(),
                self.hc_mix.ptr().cast(),
                inject,
                stride,
                rows,
                n_r,
                dim,
                self.x_in.ptr_mut().cast(),
                self.hc_scale.ptr_mut().cast(),
                NULL_STREAM,
            )
        }
    }

    /// Gated Residual write stage (TR Eq. 34): `R'_i = R_i + s_i * sub` on the pre-norm stream,
    /// with the scales [`Self::hc_collapse`] left on the device.
    fn hc_write(&mut self, rows: usize) -> Result<()> {
        // SAFETY: `rows` tokens: `hc_stream` holds `hc_count · hidden` f32 each, `sub` `hidden` and
        // `hc_scale` `hc_count`, and the null stream runs this after the collapse that wrote them.
        unsafe {
            launch_gated_residual_write_rows(
                self.hc_stream.ptr_mut().cast(),
                self.sub.ptr().cast(),
                self.hc_scale.ptr().cast(),
                rows,
                self.d.hc_count,
                self.d.hidden,
                NULL_STREAM,
            )
        }
    }

    /// Final 4→1 `mixer` collapse (no `model.norm`) of the rows in `hc_stream`, then `lm_head`.
    /// Each logit row covers the first `width` ids. `hc_stream` is left as the layers wrote it.
    pub(super) fn head_rows(
        &mut self,
        mixer: FinalMixerWeights,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let t = std::time::Instant::now();
        self.hc_collapse(mixer, None, rows)?;
        let mut head = self.pin.lm_head;
        head.o_dim = width;
        // SAFETY: `x_in` and `logits` hold `STEP_ROWS` rows.
        unsafe {
            bproj_rows(self.x_in.ptr(), head, self.head.logits.ptr_mut(), rows)?;
        }
        self.head_done(t);
        Ok(())
    }
}
