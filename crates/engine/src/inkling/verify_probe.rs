//! `--verify-probe K`: the k-row verify scored against serial greedy, on one `--bench` input.
//!
//! 1. A pure serial greedy decode of `n` tokens, recording each fed position's logit fold and
//!    argmax.
//! 2. The same prompt again; then at every decoded position `t`, from the cached state after
//!    `ids[..t]`: snapshot the windows, verify `ids[t .. t+K]` PER ROW and compare every row to
//!    the record, restore, verify the same rows BATCHED and compare, restore, and continue
//!    serially by one token — whose logits must match the record too. That last step runs after
//!    the PRODUCTION sequence (a batched verify, then rollback), so it is the rollback proof: a
//!    stale window or KV slot would show there first. The per-row arm is the localiser.
//!
//! The timer brackets only the measured work: a `device_sync` before it starts (so nothing the
//! probe itself enqueued is billed), and each measured call ends in its own blocking readback.
//! The syncs, the folds and the logit readbacks all live in this file and run only under the
//! flag; the serial step the probe times is the stock `GreedyArm::step`.

use super::engine::InklingEngine;
use super::verify::{Verifier, VerifyPath, WindowSet, WindowSnap};
use super::verify_tally::{Arm, Cmp, Rec, Residency, Tally, VerifyRows, fold_bits, rows_at};
use crate::greedy::{GreedyArm, joined};
use anyhow::{Context, Result, ensure};
use std::time::Instant;

impl InklingEngine<'_> {
    /// Run the probe over `prompt` plus `n` greedy tokens at `k` rows per verify.
    pub fn verify_probe(&mut self, prompt: &[u32], n: usize, k: VerifyRows) -> Result<Tally> {
        ensure!(n > 0, "--verify-probe needs at least one decoded token");
        ensure!(
            prompt
                .len()
                .checked_add(n)
                .is_some_and(|e| e <= self.max_ctx()),
            "prompt + {n} tokens exceed the KV cache"
        );
        joined(self.probe(prompt, n, k))
    }

    /// Phase 1: serial greedy from a reset state — the decoded ids, and per fed position the
    /// fold and argmax of the logits it produced.
    fn serial_record(&mut self, prompt: &[u32], n: usize) -> Result<(Vec<u32>, Vec<Rec>)> {
        self.reset_state()?;
        let mut cur = self.prefill_and_sample(prompt, false)?;
        let (mut ids, mut recs) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for j in 0..n {
            ids.push(cur);
            cur = self.step(cur, prompt.len() + j)?;
            recs.push(Rec {
                fold: fold_bits(&self.logits()?),
                argmax: cur,
            });
        }
        Ok((ids, recs))
    }

    fn probe(&mut self, prompt: &[u32], n: usize, k: VerifyRows) -> Result<Tally> {
        let (ids, recs) = self.serial_record(prompt, n)?;
        let (pinned, streamed) = self.residency();
        let mut tally = Tally::default();
        tally.residency = Some(Residency {
            pinned,
            streamed,
            batch_rows: self.pin.batch_rows(),
        });
        let mut win = Windows {
            set: Some(self.window_set()?),
            snap: None,
        };
        self.reset_state()?;
        let first = self.prefill_and_sample(prompt, false)?;
        ensure!(
            first == ids[0],
            "the second prefill decided {first}, the first {}",
            ids[0]
        );
        let rec = Record {
            ids,
            recs,
            p0: prompt.len(),
            k,
        };
        let mut v = Verifier::new(self)?;
        // `joined` HERE, while the verifier's rows and batch and the window buffers are still
        // owned by this frame: an error from inside the walk is joined before any of them drop.
        joined(rec.walk(&mut v, &mut tally, &mut win))?;
        Ok(tally)
    }
}

/// The window rollback's buffers, owned by the probe's frame so an error inside the walk drops
/// none of them before the device is joined: empty between positions, a snapshot within one.
struct Windows {
    set: Option<WindowSet>,
    snap: Option<WindowSnap>,
}

/// Phase 1's record and the probe's coordinates: the decoded ids, each fed position's [`Rec`],
/// the prompt length, the row count.
struct Record {
    ids: Vec<u32>,
    recs: Vec<Rec>,
    p0: usize,
    k: VerifyRows,
}

impl Record {
    /// Phase 2: per decoded position, snapshot, the per-row then the batched verify each rolled
    /// back, then the serial continuation.
    fn walk(&self, v: &mut Verifier<'_, '_>, tally: &mut Tally, win: &mut Windows) -> Result<()> {
        for t in 0..self.ids.len() {
            let set = win
                .set
                .take()
                .context("the window set is held by a snapshot")?;
            let snap = win.snap.insert(v.engine().snapshot_windows(set)?);
            for path in [VerifyPath::PerRow, VerifyPath::Batched] {
                self.verify_arm(v, tally, (path, t))?;
                v.engine().restore_windows(snap)?;
            }
            win.set = win.snap.take().map(WindowSnap::into_set);
            self.continue_serial(v.engine(), tally, t)?;
        }
        Ok(())
    }

    /// One verify at decoded position `t`, every row compared to the record; the batched arm's
    /// wall is timed with a device join before it and the verify's own readback after.
    fn verify_arm(
        &self,
        v: &mut Verifier<'_, '_>,
        tally: &mut Tally,
        (path, t): (VerifyPath, usize),
    ) -> Result<()> {
        let k = rows_at(self.k, t, self.ids.len());
        let rows = &self.ids[t..t + k.get()];
        rivoli_backend::device_sync()?;
        let t0 = Instant::now();
        let argmax = v.verify(rows, self.p0 + t, path)?;
        let wall = ms(t0);
        if path == VerifyPath::Batched {
            tally.batched(k, wall);
        }
        let got = row_recs(v, &argmax)?;
        let at = Cmp {
            arm: Arm::from(path),
            t,
        };
        tally.compare_rows(at, &got, &self.recs[t..]);
        Ok(())
    }

    /// The serial step after the rollback, timed, its logits compared to the record.
    fn continue_serial(
        &self,
        eng: &mut InklingEngine<'_>,
        tally: &mut Tally,
        t: usize,
    ) -> Result<()> {
        rivoli_backend::device_sync()?;
        let t0 = Instant::now();
        let argmax = eng.step(self.ids[t], self.p0 + t)?;
        tally.serial(ms(t0));
        let got = Rec {
            fold: fold_bits(&eng.logits()?),
            argmax,
        };
        let at = Cmp {
            arm: Arm::Continuation,
            t,
        };
        tally.compare(at, got, self.recs[t]);
        Ok(())
    }
}

/// A verify's rows as the probe compares them: each row's logit fold beside its device argmax.
fn row_recs(v: &mut Verifier<'_, '_>, argmax: &[u32]) -> Result<Vec<Rec>> {
    argmax
        .iter()
        .enumerate()
        .map(|(r, &argmax)| {
            Ok(Rec {
                fold: fold_bits(&v.logits(r)?),
                argmax,
            })
        })
        .collect()
}

fn ms(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1e3
}

impl crate::seam::Engine<'_> {
    /// `--verify-probe`'s seam: the Inkling arm, or the refusal every other arm gives.
    ///
    /// A bare `bail!` rather than a `rivoli_core::legality` row, for `--divergence-log`'s reason
    /// (`seam.rs::glm_for_probe`): the table cannot name a flag only this feature declares.
    pub fn verify_probe(&mut self, prompt: &[u32], n: usize, k: VerifyRows) -> Result<Tally> {
        match self {
            Self::Inkling(e) => e.verify_probe(prompt, n, k),
            _ => anyhow::bail!(
                "--verify-probe is implemented for Inkling 2 only: the k-row verify is that \
                 arm's forward, and no other arm has one"
            ),
        }
    }
}
