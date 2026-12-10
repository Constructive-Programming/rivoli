//! The prefill progress clock and the FFN phase join, shared by the engine arms.

#![cfg(feature = "rocm")]

use anyhow::Result;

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

/// A token-sequential prefill: `step` at every prompt position in order, each one reported
/// through the prefill clock — the K3 recurrence's and Inkling's per-position prefill.
pub(crate) fn prefill_tokens(
    label: &str,
    prompt: &[u32],
    enabled: bool,
    mut step: impl FnMut(u32, usize) -> Result<()>,
) -> Result<()> {
    let progress = PrefillProgress::new(label, prompt.len(), 1, enabled);
    prompt.iter().enumerate().try_for_each(|(pos, &tok)| {
        step(tok, pos)?;
        progress.done(pos + 1);
        Ok(())
    })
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
