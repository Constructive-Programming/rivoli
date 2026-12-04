//! The V4 decode loop: whole-prompt prefill, device argmax, greedy generation, and
//! teacher-forced scoring, backed by the shared [`impl_sync_arm!`] driver in `crate::seam`.

use super::engine::V4Engine;
use crate::seam::impl_sync_arm;

impl_sync_arm!(
    V4Engine<'_>,
    max_ctx: |s| s.max_ctx(),
    prefill: |s, prompt, progress| {
        let wall = std::time::Instant::now();
        s.prefill(prompt, progress)?;
        let f0 = s.fetched();
        tracing::info!(
            "PREFILL: {} tokens in {:.1} s (one whole-prompt pass) | {} expert reads, {:.2}/token",
            prompt.len(),
            wall.elapsed().as_secs_f64(),
            f0.misses - s.misses0,
            (f0.misses - s.misses0) as f64 / prompt.len() as f64,
        );
        Ok(())
    },
    step: |s, tok, pos| {
        s.forward(&[tok], pos)?;
        s.pin.routed.flush_trace()
    },
    argmax_dev: argmax_dev,
    argmax_host: argmax_host,
    first_score: |s, tok| s.forward(&[tok], 0),
    logits: |s| {
        use anyhow::Context as _;
        let raw = s.logits.copy_out()?;
        rivoli_core::num::f32s_le(&raw).context("ragged V4 logit row")
    },
);
