//! Qwen3.8-Flash-Next decode loop, layer-major chunked prefill, and `teacher-forcing` scoring
//! (`QwenEngine::decode`, `QwenEngine::prefill_chunked`, `QwenEngine::score`), backed by the
//! shared greedy loop, [`crate::greedy::decode`].
//!
//! **Prefill is layer-major and the decode step is not.** A prompt walks
//! [`PREFILL_CHUNK`]-row chunks; inside a chunk every row walks layer 0, then every row walks
//! layer 1, and so on, so each routed expert a layer's router selects is streamed and used by
//! all of its rows before the next layer rotates the pool's protection set. Decode keeps the
//! per-token walk (`forward`), which is what the recorded ids and every single-row kernel were
//! pinned against; the two paths share the same arithmetic row for row, and
//! `tests/qwen_prefill.rs` scores that on the real artifact.

use super::engine::QwenEngine;
use super::forward::{PrefillCall, PrefillTimes};
use super::geometry::{PREFILL_CHUNK, PREFILL_ROWS};
use crate::greedy::{Advanced, Offer};
use anyhow::{Result, ensure};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::launch_embed_bf16_row_bcast;
use std::mem::size_of;

impl QwenEngine<'_> {
    /// Run `prompt` through the model in layer-major `chunk`-row chunks, leaving `logits`
    /// holding the LAST prompt row's distribution (what `decode` samples before its first step).
    ///
    /// `chunk` is bounded by [`PREFILL_CHUNK`] because the chunk scratch is sized for it: a
    /// larger chunk is REFUSED rather than run into a short buffer, and the budget that cannot
    /// hold the full chunk was already refused at the P6 door (`plan_partition`).
    ///
    /// Refusals are the sequential path's: an empty prompt, and a prompt that leaves no room to
    /// generate under `--ctx`.
    pub fn prefill_chunked(&mut self, prompt: &[u32], chunk: usize, progress: bool) -> Result<()> {
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(
            prompt.len() < self.max_ctx,
            "a {}-token prompt leaves no room to generate under --ctx {}",
            prompt.len(),
            self.max_ctx,
        );
        ensure!(
            chunk > 0 && chunk <= PREFILL_CHUNK,
            "prefill chunk {chunk} outside 1..={PREFILL_CHUNK} — the chunk scratch is sized for \
             {PREFILL_CHUNK} rows",
        );
        let misses0 = self.fetched().misses;
        let wall = std::time::Instant::now();
        let mut times = PrefillTimes::default();
        let progress = crate::seam::PrefillProgress::new("qwen", prompt.len(), chunk, progress);
        let mut base = 0;
        while base < prompt.len() {
            let n = chunk.min(prompt.len() - base);
            self.prefill_chunk(base, &prompt[base..base + n], &mut times)?;
            let end = base + n;
            if end == prompt.len() {
                // The head runs for the last prompt row only: every earlier row's logits are dead,
                // and `lm_head` is `[vocab, hidden]` — 2.5 GB of weights per row not computed.
                self.head_tail_chunk(n - 1)?;
            }
            if self.mtp.is_some() {
                let call = PrefillCall {
                    l: self.d.n_layers,
                    base,
                    tokens: &prompt[base + 1..prompt.len().min(end + 1)],
                    times: &mut times,
                };
                self.mtp_prefill_chunk(n, call)?;
            }
            base = end;
            progress.done(base);
        }
        times.report();
        tracing::info!(
            "PREFILL (qwen): {} tokens in {:.1} s (layer-major, C={chunk}, R={PREFILL_ROWS}) \
             | {} expert reads",
            prompt.len(),
            wall.elapsed().as_secs_f64(),
            self.fetched().misses - misses0,
        );
        Ok(())
    }

    /// One chunk: seed every row's 4-wide stream from the embedding table, then walk the layers.
    fn prefill_chunk(
        &mut self,
        base: usize,
        tokens: &[u32],
        times: &mut PrefillTimes,
    ) -> Result<()> {
        let (vocab, hid, hc) = (self.cfg.vocab, self.d.hidden, self.d.hc_count);
        let stream_row = self.d.hc_stream * size_of::<f32>();
        for (t, &tok) in tokens.iter().enumerate() {
            ensure!(
                (tok as usize) < vocab,
                "token id {tok} is past vocab {vocab}"
            );
            // SAFETY: row `t` of the chunk's stream is inside its `chunk · hc_stream` floats.
            let row = unsafe { self.chunk.stream.ptr_mut().add(t * stream_row) };
            let (table, id) = (self.pin.embed.packed, tok as usize);
            // SAFETY: `row` is this token's `hc · hidden` writable floats, and `table` is
            // `[vocab, hidden]` bf16 with `id < vocab` just checked.
            unsafe {
                launch_embed_bf16_row_bcast(table, id, hid, hc, row.cast(), NULL_STREAM)?;
            }
        }
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::Layer)?;
        for l in 0..self.d.n_layers {
            self.prefill_layer(&mut PrefillCall {
                l,
                base,
                tokens,
                times: &mut *times,
            })?;
            #[cfg(feature = "pred-probe")]
            self.capture(base, tokens, super::probe::ProbeStage::Layer)?;
        }
        Ok(())
    }
}

impl QwenEngine<'_> {
    /// Greedy argmax over the logit buffer — [`crate::greedy::HeadOut::argmax`]; this arm has
    /// no offloaded head.
    pub(super) fn argmax(&mut self) -> Result<u32> {
        self.head.argmax(&mut self.prof, None)
    }
}

crate::greedy::greedy_arm!(QwenEngine<'_> {
    fn prefill(&mut self, prompt: &[u32], progress: bool) -> Result<u32> {
        self.reset()?;
        self.prefill_chunked(prompt, PREFILL_CHUNK, progress)?;
        self.argmax()
    }
    /// The chunked prefill's own `PREFILL (qwen)` line carries its expert reads and shape.
    fn prefill_note(&self, _f0: crate::seam::Fetched, _tokens: usize) -> String {
        format!(" (layer-major, C={PREFILL_CHUNK})")
    }
    fn step(&mut self, cur: u32, pos: usize) -> Result<u32> {
        self.forward(cur, pos)?;
        self.argmax()
    }
    /// `--mtp` replaces the one-token step: a speculative step emits at least as much.
    fn speculate(&mut self, cur: u32, pos: usize, out: Offer<'_, '_>) -> Option<Advanced> {
        self.mtp
            .is_some()
            .then(|| crate::speculative::step(self, cur, pos, out))
    }
    fn decode_done(&self) {
        if let Some(spec) = &self.mtp {
            spec.report();
        }
    }
    /// The same single-token forward the decode loop steps, reached by name so the scoring arm
    /// and the chunked prefill arm cannot diverge.
    #[cfg(feature = "teacher-forcing")]
    fn score_first(&mut self, tok: u32) -> Result<u32> {
        self.reset()?;
        self.step(tok, 0)
    }
});
