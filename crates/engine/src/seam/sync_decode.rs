//! Shared synchronous greedy decode driver, token-emission protocol, and `SyncArm` contract.

#![cfg(feature = "rocm")]

use anyhow::Result;

use super::{DecodeStats, Decoded, Fetched, GenSpec, TokenSink};

/// The token-emission protocol every decode loop shares — **one author for "is this token
/// output?", "may the run continue?" and "what did the run measure?".**
///
/// The arms' LOOPS are deliberately separate and stay so: GLM's is one async flow wrapped
/// around a streamed expert pool, Glimmer's is synchronous because its fill is a host memcpy
/// with nothing to await. What is not an architectural fact is the protocol around them, and
/// it must not be reimplemented per arm.
///
/// **`old:` has the receipt.** Its Glimmer driver pushed the stop token and then tested for
/// it, so an EOS-terminated run rendered the marker into the printed completion and reported
/// one token more than it produced — two decode drivers in one binary disagreeing about
/// whether the terminator is output, which a golden comparison inherits silently. That is a
/// second-authority bug, and the fix is one authority rather than a second careful copy.
/// `build.rs`'s duplication gate reported the second copy the moment this arm landed, which
/// is the gate arriving at the same conclusion.
///
/// `#[cfg(feature = "rocm")]` because its only consumers are the arms, which are — exactly
/// like `budget::OS_RESERVE`. A backendless build has no loop to run this protocol for.
pub(crate) struct Emit<'a> {
    eos: &'a [u32],
    ngen: usize,
    ids: Vec<u32>,
}

impl<'a> Emit<'a> {
    pub(crate) fn new(spec: &GenSpec<'a>) -> Self {
        Self {
            eos: spec.eos,
            ngen: spec.ngen,
            ids: Vec::with_capacity(spec.ngen),
        }
    }

    /// Offer the token decided at the current position. **False means stop.**
    ///
    /// A stop token ends the run WITHOUT being pushed or handed to `sink` — it is not part of
    /// the output. `sink` sees every emitted token before the next forward starts: `serve`
    /// streams from it and returns false when the client hangs up, otherwise a closed
    /// connection would keep the sole-tenant GPU busy for the rest of the budget.
    pub(crate) fn offer(&mut self, tok: u32, sink: &mut dyn FnMut(u32) -> bool) -> bool {
        // The zero-budget check lives HERE, at the protocol's one author, because the
        // push-then-check shape below emits one token at ngen 0 (review 2026-08-16). Both
        // CLI doors already refuse zero; this is for the library caller that computes
        // `budget - prompt.len()` and lands on it.
        if self.ngen == 0 || self.eos.contains(&tok) {
            return false;
        }
        self.ids.push(tok);
        // `sink` is called before the budget is consulted, exactly as the two hand-written
        // loops did: the caller is told about the token it just got even when it is the last.
        sink(tok) && self.ids.len() < self.ngen
    }

    /// The budget a speculative step clamps its verify block against.
    pub(crate) fn remaining(&self) -> usize {
        self.ngen.saturating_sub(self.ids.len())
    }

    /// Close the run: the ids, the stats over `decode`, and the phase profile — built and
    /// REPORTED here, at the protocol's one author, so no arm can ship a decode whose
    /// buckets were silently never printed.
    ///
    /// The elapsed time is the ARM's, not a clock this owns, and that is deliberate: stats
    /// describe steady-state decode and must EXCLUDE the cold prefill, so the instant they
    /// start from is a point inside the arm's own flow (GLM's is inside its `block_on`).
    /// `phases` is rebased by the arm for the same reason, with `Phases::since`, exactly
    /// as `hits`/`misses` arrive as deltas.
    pub(crate) fn finish(
        self,
        decode: std::time::Duration,
        fetched: Fetched,
        phases: &crate::telemetry::Phases,
    ) -> Decoded {
        let Fetched { hits, misses } = fetched;
        let decode_s = decode.as_secs_f64();
        let stats = DecodeStats {
            decode_s,
            tok_s: self.ids.len() as f64 / decode_s.max(1e-9),
            hits,
            misses,
        };
        tracing::info!(
            "DECODE: {} tokens in {:.1} s = {:.2} tok/s | {} hits / {} misses",
            self.ids.len(),
            stats.decode_s,
            stats.tok_s,
            stats.hits,
            stats.misses,
        );
        let hit_pct = 100.0 * hits as f64 / (hits + misses).max(1) as f64;
        let profile =
            crate::telemetry::ProfileSummary::from_decode(phases, decode, self.ids.len(), hit_pct);
        profile.report();
        Decoded {
            ids: self.ids,
            stats,
            profile,
        }
    }
}

/// Synchronous decode/scoring arm contract shared by `K3Engine`, `V4Engine`, and `QwenEngine`.
pub(crate) trait SyncArm {
    // Only `score_sync` (teacher-forcing) calls this; prefill carries its own ceiling check.
    #[cfg_attr(not(feature = "teacher-forcing"), allow(dead_code))]
    fn arm_max_ctx(&self) -> usize;
    fn arm_reset(&mut self) -> Result<()>;
    fn arm_prefill(&mut self, prompt: &[u32], progress: bool) -> Result<()>;
    fn arm_step(&mut self, tok: u32, pos: usize) -> Result<()>;
    fn arm_sample(&mut self) -> Result<u32>;
    fn arm_fetched(&self) -> Fetched;
    fn arm_phases(&self) -> crate::telemetry::Phases;
    #[cfg(feature = "teacher-forcing")]
    fn arm_first_score(&mut self, tok: u32) -> Result<()>;
    #[cfg(feature = "teacher-forcing")]
    fn arm_logits(&self) -> Result<Vec<f32>>;
}

/// Shared synchronous greedy decode driver over any [`SyncArm`].
pub(crate) fn decode_sync<E: SyncArm>(
    arm: &mut E,
    spec: GenSpec<'_>,
    sink: TokenSink<'_>,
) -> Result<Decoded> {
    anyhow::ensure!(!spec.prompt.is_empty(), "empty prompt");
    arm.arm_reset()?;
    let mut emit = Emit::new(&spec);
    arm.arm_prefill(spec.prompt, spec.progress)?;
    let f0 = arm.arm_fetched();
    let decode_wall = std::time::Instant::now();
    let prof0 = arm.arm_phases();
    let mut pos = spec.prompt.len();
    let mut cur = arm.arm_sample()?;
    while emit.offer(cur, sink) {
        arm.arm_step(cur, pos)?;
        pos += 1;
        cur = arm.arm_sample()?;
    }
    let ph = arm.arm_phases().since(&prof0);
    Ok(emit.finish(decode_wall.elapsed(), arm.arm_fetched().since(f0), &ph))
}

/// Emit `SyncArm` + `decode`/`score` forwarding for a synchronous decode arm without repeating
/// the identical method skeletons across `k3`, `v4`, and `qwen`.
macro_rules! impl_sync_arm {
    (
        $ty:ty,
        max_ctx: |$s_ctx:ident| $max_ctx:expr,
        prefill: |$s_pre:ident, $prompt:ident, $progress:ident| $prefill:expr,
        step: |$s_step:ident, $tok:ident, $pos:ident| $step:expr,
        argmax_dev: $adev:ident,
        argmax_host: $ahost:ident,
        head: |$s_h:ident| $head:expr,
        first_score: |$s_fs:ident, $ftok:ident| $first_score:expr,
        logits: |$s_log:ident| $logits:expr $(,)?
    ) => {
        impl crate::seam::SyncArm for $ty {
            fn arm_max_ctx(&self) -> usize {
                let $s_ctx = self;
                $max_ctx
            }
            fn arm_reset(&mut self) -> anyhow::Result<()> {
                self.reset()
            }
            fn arm_prefill(&mut self, $prompt: &[u32], $progress: bool) -> anyhow::Result<()> {
                let $s_pre = self;
                $prefill
            }
            fn arm_step(&mut self, $tok: u32, $pos: usize) -> anyhow::Result<()> {
                let $s_step = self;
                $step
            }
            fn arm_sample(&mut self) -> anyhow::Result<u32> {
                let $s_h = self;
                crate::seam::device_argmax(
                    &$s_h.logits,
                    $s_h.cfg.vocab,
                    crate::seam::ArgmaxScratch {
                        out_dev: &mut $s_h.$adev,
                        out_host: &mut $s_h.$ahost,
                        prof: &mut $s_h.prof,
                        head: $head,
                    },
                )
            }
            fn arm_fetched(&self) -> crate::seam::Fetched {
                self.fetched()
            }
            fn arm_phases(&self) -> crate::telemetry::Phases {
                self.prof
            }
            #[cfg(feature = "teacher-forcing")]
            fn arm_first_score(&mut self, $ftok: u32) -> anyhow::Result<()> {
                let $s_fs = self;
                $first_score
            }
            #[cfg(feature = "teacher-forcing")]
            fn arm_logits(&self) -> anyhow::Result<Vec<f32>> {
                let $s_log = self;
                $logits
            }
        }

        crate::seam::impl_decode_score!($ty, crate::seam::decode_sync, crate::seam::score_sync);
    };
}
pub(crate) use impl_sync_arm;

/// The public `decode`/`score` pair every synchronous arm exposes, forwarding to its driver —
/// [`decode_sync`]/`score_sync` for a [`SyncArm`], V4's `greedy_decode`/`score_pass` for a
/// `GreedyArm`. One spelling of the two signatures: the duplication gate reported the two
/// drivers' macros carrying identical copies when V4.1's branch met the seam split
/// (merge, 2026-12-08).
macro_rules! impl_decode_score {
    ($ty:ty, $decode:path, $score:path) => {
        impl $ty {
            pub fn decode(
                &mut self,
                spec: crate::seam::GenSpec<'_>,
                sink: crate::seam::TokenSink<'_>,
            ) -> anyhow::Result<crate::seam::Decoded> {
                $decode(self, spec, sink)
            }

            #[cfg(feature = "teacher-forcing")]
            pub fn score(&mut self, ids: &[u32]) -> anyhow::Result<crate::seam::Scored> {
                $score(self, ids)
            }
        }
    };
}
pub(crate) use impl_decode_score;

/// Emit `SyncArm` + `decode`/`score` for a token-sequential recurrent arm (`k3`, `qwen`).
macro_rules! impl_seq_sync_arm {
    (
        $ty:ty,
        label: $label:literal,
        misses0: |$s_m0:ident| $m0:expr,
        head: |$s_h:ident| $head:expr,
        step: |$s_step:ident, $tok:ident, $pos:ident| $step:expr $(,)?
    ) => {
        crate::seam::impl_sync_arm!(
            $ty,
            max_ctx: |s| s.max_ctx,
            prefill: |s, prompt, progress| {
                let max_ctx = s.max_ctx;
                let $s_m0 = &*s;
                let m0 = $m0;
                crate::seam::prefill_sequential(
                    s,
                    crate::seam::SeqPrefill {
                        prompt,
                        max_ctx,
                        label: $label,
                        misses_before: m0,
                        progress,
                    },
                    |s, t, p| s.forward(t, p),
                    |s| s.fetched().misses,
                )
            },
            step: |$s_step, $tok, $pos| $step,
            argmax_dev: argmax_out,
            argmax_host: argmax_bytes,
            head: |$s_h| $head,
            first_score: |s, tok| s.forward(tok, 0),
            logits: |s| s.logits(),
        );
    };
}
pub(crate) use impl_seq_sync_arm;
