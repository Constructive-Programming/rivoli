//! The V4 decode loop: device argmax and greedy generation.
//!
//! Ported from `old:src/f4gpu.rs`'s `argmax` / `generate`, minus the four instrument blocks
//! that made that function 180 lines: the per-phase PROFILE line, the route split, the attn
//! split and the moe split. Each printed a decomposition of a wall this tree has not measured
//! once, and a bucket that reads zero because nothing filled it is this repo's named telemetry
//! trap. What remains is the loop, and the one stat line every arm prints.
//!
//! **The loop is the arms' ONE copy.** V4.1 decodes the same way over different buffers, so
//! the pass, the token choice and the stat line live in [`greedy_decode`] /
//! [`score_pass`] here and each arm supplies a [`GreedyArm`] — the duplication gate refused
//! the second spelling (2026-12-05).
//!
//! **Speculative decode is not available on this path and cannot be.**
//! `crates/kernels/src/moe_f4.rs` instantiates the FP4 expert range at `R = 1` only, so there is no
//! `--mtp` argument here to switch off; `rivoli_core::legality` says so once, at startup, and says
//! it as a missing KERNEL rather than a missing head — because that is which of the two would have
//! to arrive first.

use super::engine::{ARGMAX_BYTES, V4Engine};
use crate::device::DeviceBuf;
#[cfg(feature = "teacher-forcing")]
use crate::seam::Scored;
use crate::seam::{Decoded, Emit, Fetched, GenSpec, TokenSink};
use crate::secondary::SecondaryHead;
use crate::telemetry::{Phase, Phases};
use anyhow::{Context, Result, ensure};
use rivoli_backend::{device_sync, launch_argmax};

/// What a greedy decode needs from its arm: the logits, the pass, and the counters.
///
/// The three provided methods are the algorithm; an arm supplies accessors only, so a fix to
/// the loop (an EOS rule, the stat line) cannot land in one arm and not the other.
pub(crate) trait GreedyArm {
    #[cfg(feature = "teacher-forcing")]
    fn logits(&self) -> &DeviceBuf;
    fn vocab(&self) -> usize;
    fn argmax_buffers(&mut self) -> (&DeviceBuf, &mut DeviceBuf, &mut Vec<u8>);
    fn head(&mut self) -> Option<&mut SecondaryHead>;
    fn prof(&mut self) -> &mut Phases;
    fn reset(&mut self) -> Result<()>;
    fn forward(&mut self, ids: &[u32], pos: usize) -> Result<()>;
    fn fetched(&self) -> Fetched;
    fn misses0(&self) -> u64;
    #[cfg(feature = "teacher-forcing")]
    fn max_ctx(&self) -> usize;
    fn flush_trace(&mut self) -> Result<()>;
    fn phases(&self) -> Phases;

    /// Greedy argmax over this arm's logit buffer, with the finiteness check that turns a
    /// NaN blow-up into a message instead of a plausible token.
    ///
    /// The `device_sync` inside [`argmax_primary`] is the join that drains the head chain.
    fn argmax(&mut self) -> Result<u32> {
        let t = std::time::Instant::now();
        let vocab = self.vocab();
        if let Some(head) = self.head() {
            // The offloaded head's own blocking D2H is the join; the projection it reduced
            // was launched by `head_tail` on the secondary device.
            let (idx, val) = head.argmax()?;
            finite_top(val)?;
            self.prof().lap(Phase::Head, t);
            return Ok(idx);
        }
        let (logits, dev, host) = self.argmax_buffers();
        let idx = argmax_primary(logits, vocab, dev, host)?;
        self.prof().lap(Phase::Head, t);
        Ok(idx)
    }

    /// One read-only D2H of the logit row — the offloaded head's own buffer, or the primary's
    /// `vocab`-f32 tail.
    #[cfg(feature = "teacher-forcing")]
    fn logit_row(&mut self) -> Result<Vec<f32>> {
        if let Some(head) = self.head() {
            return head.logits();
        }
        let raw = self.logits().copy_out()?;
        rivoli_core::num::f32s_le(&raw).context("ragged logit row")
    }
}

/// Prefill, then greedy-decode up to `spec.ngen` tokens, stopping on any `spec.eos`.
///
/// `sink` is called with each token the moment it lands, BEFORE the next forward; return
/// false from it to stop early — server mode streams from it and returns false when the
/// client hangs up, otherwise a closed connection would keep the sole-tenant GPU busy for
/// the rest of the budget. [`Emit`] owns that protocol, shared with every other arm.
///
/// **The prefill is ONE call over the whole prompt**, and not a choice: the attention
/// block's prefill arm seeds the ring from the prompt's last `window` positions and the
/// compressor's prefill arm pools every complete block in one go. Both are whole-prompt by
/// construction.
///
/// **Prefill and decode index different SPACES**, and nothing in the types says so:
/// `start_pos == 0` means the selection's window columns are absolute positions over the
/// prompt's own KV, and `start_pos > 0` means they are ring slots. What this loop
/// contributes is that `pos` is never 0 after the prefill consumed position 0 — so the
/// decode arm is unreachable with a prefill's index space and vice versa.
pub(crate) fn greedy_decode<A: GreedyArm + ?Sized>(
    arm: &mut A,
    spec: GenSpec<'_>,
    sink: TokenSink<'_>,
) -> Result<Decoded> {
    ensure!(!spec.prompt.is_empty(), "empty prompt");
    arm.reset()?;
    let mut emit = Emit::new(&spec);
    let wall = std::time::Instant::now();
    arm.forward(spec.prompt, 0)?;
    let f0 = arm.fetched();
    let misses = f0.misses - arm.misses0();
    tracing::info!(
        "PREFILL: {} tokens in {:.1} s (one whole-prompt pass) | {} expert reads, {:.2}/token",
        spec.prompt.len(),
        wall.elapsed().as_secs_f64(),
        misses,
        misses as f64 / spec.prompt.len() as f64,
    );
    // Stats describe steady-state DECODE, not the cold prefill — which is why the counters
    // (phases included) are re-read here rather than at `reset`.
    let decode_wall = std::time::Instant::now();
    let prof0 = arm.phases();
    // `cur` is the token AT `pos`, decided but not yet fed through the model.
    let mut pos = spec.prompt.len();
    let mut cur = arm.argmax()?;
    while emit.offer(cur, sink) {
        arm.forward(&[cur], pos)?;
        arm.flush_trace()?;
        pos += 1;
        cur = arm.argmax()?;
    }
    let ph = arm.phases().since(&prof0);
    Ok(emit.finish(decode_wall.elapsed(), arm.fetched().since(f0), &ph))
}

/// Teacher-forced scoring, reusing `reset`/`forward`/`argmax` verbatim (the fidelity
/// argument lives on `score::walk`), plus one read-only D2H of the logit row per position.
#[cfg(feature = "teacher-forcing")]
pub(crate) fn score_pass<A: GreedyArm + ?Sized>(arm: &mut A, ids: &[u32]) -> Result<Scored> {
    crate::score::admit(ids, arm.max_ctx())?;
    arm.reset()?;
    arm.forward(&ids[..1], 0)?;
    let f0 = arm.fetched();
    let mut own = arm.argmax()?;
    let tally = crate::score::walk(ids, |next| {
        let row = arm.logit_row()?;
        let at = own;
        if let Some((t, pos)) = next {
            arm.forward(&[t], pos)?;
            arm.flush_trace()?;
            own = arm.argmax()?;
        }
        Ok((row, at))
    })?;
    tally.into_scored(arm.fetched().since(f0))
}

macro_rules! greedy_arm_impl {
    ($t:ty, $vocab:ident) => {
        impl $t {
            /// Prefill, then greedy-decode — [`greedy_decode`] over this arm's buffers.
            pub fn decode(
                &mut self,
                spec: crate::seam::GenSpec<'_>,
                sink: crate::seam::TokenSink<'_>,
            ) -> anyhow::Result<crate::seam::Decoded> {
                crate::v4::decode::greedy_decode(self, spec, sink)
            }

            /// Teacher-forced scoring — [`score_pass`] over this arm's buffers.
            #[cfg(feature = "teacher-forcing")]
            pub fn score(&mut self, ids: &[u32]) -> anyhow::Result<crate::seam::Scored> {
                crate::v4::decode::score_pass(self, ids)
            }
        }

        impl crate::v4::decode::GreedyArm for $t {
            #[cfg(feature = "teacher-forcing")]
            fn logits(&self) -> &crate::device::DeviceBuf {
                &self.logits
            }
            fn vocab(&self) -> usize {
                self.cfg.$vocab
            }
            fn argmax_buffers(
                &mut self,
            ) -> (
                &crate::device::DeviceBuf,
                &mut crate::device::DeviceBuf,
                &mut Vec<u8>,
            ) {
                (&self.logits, &mut self.argmax_dev, &mut self.argmax_host)
            }
            fn head(&mut self) -> Option<&mut crate::secondary::SecondaryHead> {
                self.pin.secondary_head.as_mut()
            }
            fn prof(&mut self) -> &mut crate::telemetry::Phases {
                &mut self.prof
            }
            fn reset(&mut self) -> anyhow::Result<()> {
                self.reset()
            }
            fn forward(&mut self, ids: &[u32], pos: usize) -> anyhow::Result<()> {
                self.forward(ids, pos)
            }
            fn fetched(&self) -> crate::seam::Fetched {
                self.fetched()
            }
            fn misses0(&self) -> u64 {
                self.misses0
            }
            #[cfg(feature = "teacher-forcing")]
            fn max_ctx(&self) -> usize {
                self.max_ctx()
            }
            fn flush_trace(&mut self) -> anyhow::Result<()> {
                self.pin.routed.flush_trace()
            }
            fn phases(&self) -> crate::telemetry::Phases {
                self.prof
            }
        }
    };
}
pub(crate) use greedy_arm_impl;

greedy_arm_impl!(V4Engine<'_>, vocab);

/// Device argmax over the primary's logit buffer, with the `ARGMAX_BYTES` readback and its
/// finiteness check. Shared with the V4.1 arm, whose head tail ends in the same two kernels.
pub(crate) fn argmax_primary(
    logits: &DeviceBuf,
    vocab: usize,
    dev: &mut DeviceBuf,
    host: &mut Vec<u8>,
) -> Result<u32> {
    // SAFETY: `logits` holds `vocab` f32; `dev` holds an i32 then an f32, and the second
    // pointer is offset by exactly the first's width.
    unsafe {
        launch_argmax(
            logits.ptr().cast(),
            vocab,
            dev.ptr_mut().cast(),
            dev.ptr_mut().add(size_of::<i32>()).cast(),
        )?;
    }
    device_sync()?;
    dev.copy_out_into(host)?;
    // `dev` was allocated at exactly `ARGMAX_BYTES`, so the two slices below are total — but
    // the length is asserted rather than assumed, because a short read would index a stale
    // suffix of the reused host buffer and produce a plausible token.
    ensure!(
        host.len() == ARGMAX_BYTES,
        "argmax read {} bytes, expected {ARGMAX_BYTES}",
        host.len()
    );
    let word = |o: usize| [0, 1, 2, 3].map(|i| host[o + i]);
    let idx = i32::from_le_bytes(word(0));
    let val = f32::from_le_bytes(word(4));
    finite_top(val)?;
    u32::try_from(idx).context("argmax returned a negative index")
}

/// The refusal for a NaN/inf top logit — one authority, so the offloaded path and the
/// primary path cannot drift apart.
pub(crate) fn finite_top(val: f32) -> Result<()> {
    ensure!(
        val.is_finite(),
        "argmax read a non-finite logit ({val}): the forward pass produced NaN or inf"
    );
    Ok(())
}
