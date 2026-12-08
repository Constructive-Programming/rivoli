//! Shared device prefill, argmax, and FFN phase-sync helpers for synchronous engine arms.

#![cfg(feature = "rocm")]

use anyhow::{Context as _, Result, ensure};

/// Scratch buffers and phase recorder for reading back a device argmax result.
pub(crate) struct ArgmaxScratch<'a> {
    pub(crate) out_dev: &'a mut crate::device::DeviceBuf,
    pub(crate) out_host: &'a mut Vec<u8>,
    pub(crate) prof: &'a mut crate::telemetry::Phases,
    /// The offloaded `lm_head`, when the arm placed one on the secondary GPU: its logits live
    /// there, so the argmax runs there and its own blocking D2H is the join.
    pub(crate) head: Option<&'a mut crate::secondary::SecondaryHead>,
}

/// Context and reporting parameters for token-sequential prefill.
pub(crate) struct SeqPrefill<'a> {
    pub(crate) prompt: &'a [u32],
    pub(crate) max_ctx: usize,
    pub(crate) label: &'a str,
    pub(crate) misses_before: u64,
    pub(crate) progress: bool,
}

fn reporting_step(total: usize, step: usize) -> usize {
    if step != 1 {
        return step;
    }
    if total <= 256 {
        return step;
    }
    total.div_ceil(256)
}

/// One architecture-independent prefill clock. `total` and `done` are the arm's natural work
/// units: tokens for sequential/chunked prefill, token-layer rows for GLM's layer-major schedule,
/// and layers for V4's whole-prompt forward. The ETA is cumulative, never a one-chunk guess.
pub(crate) struct PrefillProgress<'a> {
    label: &'a str,
    total: usize,
    step: usize,
    next: std::cell::Cell<usize>,
    started: std::time::Instant,
    enabled: bool,
}

impl<'a> PrefillProgress<'a> {
    pub(crate) fn new(label: &'a str, total: usize, step: usize, enabled: bool) -> Self {
        // Token-sequential arms call `done` per token. Cap their output at roughly 256 lines;
        // chunked and per-layer arms already call at their natural, much coarser cadence.
        let step = reporting_step(total, step);
        Self {
            label,
            total,
            step,
            next: std::cell::Cell::new(step.min(total)),
            started: std::time::Instant::now(),
            enabled,
        }
    }

    fn should_report(&self, done: usize) -> bool {
        if done == self.total {
            return true;
        }
        done >= self.next.get()
    }

    pub(crate) fn done(&self, done: usize) {
        if !self.enabled {
            return;
        }
        if !self.should_report(done) {
            return;
        }
        self.next.set(done.saturating_add(self.step));
        let _current = done.div_ceil(self.step);
        let _steps = self.total.div_ceil(self.step);
        let _elapsed_s = self.started.elapsed().as_secs_f64();
        let _eta_s = _elapsed_s * self.total.saturating_sub(done) as f64 / done as f64;
        let _ = self.label;
        #[cfg(feature = "trace")]
        tracing::info!(
            "PREFILL_PROGRESS model={} step={_current}/{_steps} done={done}/{} \
             elapsed_s={_elapsed_s:.1} eta_s={_eta_s:.0}",
            self.label,
            self.total,
        );
    }
}

/// Shared device argmax + finiteness check for synchronous decode arms (`k3`, `v4`, `qwen`).
pub(crate) fn sync_and_read_argmax(
    out_dev: &crate::device::DeviceBuf,
    vocab: usize,
    out_host: &mut Vec<u8>,
    head_phase: (&mut crate::telemetry::Phases, std::time::Instant),
) -> Result<u32> {
    let (prof, t) = head_phase;
    rivoli_backend::device_sync()?;
    prof.lap(crate::telemetry::Phase::Head, t);
    out_dev.copy_out_prefix(out_host, 8)?;
    ensure!(
        out_host.len() == 8,
        "argmax read {} bytes, expected 8",
        out_host.len()
    );
    let idx = i32::from_le_bytes([out_host[0], out_host[1], out_host[2], out_host[3]]);
    let val = f32::from_le_bytes([out_host[4], out_host[5], out_host[6], out_host[7]]);
    finite_top(val)?;
    let tok = u32::try_from(idx).context("device argmax returned a negative index")?;
    ensure!(
        (tok as usize) < vocab,
        "argmax returned {tok}, past vocabulary {vocab}"
    );
    Ok(tok)
}

/// The refusal for a NaN/inf top logit — one authority, so the offloaded path and the primary
/// path cannot drift apart: a NaN blow-up must become a message, not a plausible token.
pub(crate) fn finite_top(val: f32) -> Result<()> {
    ensure!(
        val.is_finite(),
        "top logit is {val} — NaN/inf left the forward pass"
    );
    Ok(())
}

/// Launch device argmax over `logits` (`vocab` f32s) into `scratch.out_dev` and read back the
/// winning id — or, with `scratch.head` set, take the offloaded head's argmax instead (the arm's
/// head tail launched its norm and projection on the secondary device).
pub(crate) fn device_argmax(
    logits: &crate::device::DeviceBuf,
    vocab: usize,
    scratch: ArgmaxScratch<'_>,
) -> Result<u32> {
    let t = std::time::Instant::now();
    if let Some(head) = scratch.head {
        let (idx, val) = head.argmax()?;
        scratch.prof.lap(crate::telemetry::Phase::Head, t);
        finite_top(val)?;
        return Ok(idx);
    }
    // SAFETY: `logits` holds `vocab` f32; `out_dev` holds one i32 followed by one f32.
    unsafe {
        let out = scratch.out_dev.ptr_mut();
        rivoli_backend::launch_argmax(
            logits.ptr().cast(),
            vocab,
            out.cast(),
            out.add(size_of::<i32>()).cast(),
        )?;
    }
    sync_and_read_argmax(scratch.out_dev, vocab, scratch.out_host, (scratch.prof, t))
}

/// Shared token-sequential prefill helper for recurrent arms (`k3`, `qwen`).
pub(crate) fn prefill_sequential<E>(
    arm: &mut E,
    spec: SeqPrefill<'_>,
    mut step: impl FnMut(&mut E, u32, usize) -> Result<()>,
    misses_after: impl FnOnce(&mut E) -> u64,
) -> Result<()> {
    ensure!(
        spec.prompt.len() < spec.max_ctx,
        "a {}-token prompt leaves no room to generate under --ctx {}",
        spec.prompt.len(),
        spec.max_ctx,
    );
    let wall = std::time::Instant::now();
    let progress = PrefillProgress::new(spec.label, spec.prompt.len(), 1, spec.progress);
    for (p, &t) in spec.prompt.iter().enumerate() {
        step(arm, t, p)?;
        progress.done(p + 1);
    }
    let after = misses_after(arm);
    tracing::info!(
        "PREFILL ({}): {} tokens in {:.1} s | {} expert reads",
        spec.label,
        spec.prompt.len(),
        wall.elapsed().as_secs_f64(),
        after - spec.misses_before,
    );
    Ok(())
}

/// Join the current layer's FFN device work and record its phase span (`v4`, `qwen`).
pub(crate) fn sync_ffn_phase(
    prof: &mut crate::telemetry::Phases,
    t: std::time::Instant,
) -> Result<()> {
    rivoli_backend::device_sync()?;
    prof.lap(crate::telemetry::Phase::Ffn, t);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::PrefillProgress;

    #[test]
    fn sequential_progress_throttles_and_tracks_crossed_thresholds() {
        let p = PrefillProgress::new("test", 1_000, 1, true);
        assert_eq!(p.next.get(), 4);
        p.done(1);
        assert_eq!(p.next.get(), 4, "below the first report threshold");
        p.done(4);
        assert_eq!(p.next.get(), 8, "first threshold reported");
        p.done(999);
        assert_eq!(p.next.get(), 1_003, "a crossed threshold reports once");
    }
}
