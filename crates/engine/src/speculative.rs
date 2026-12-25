//! Lossless speculative decoding with a checkpoint's own draft layer, the part that does not depend
//! on the model: what is drafted next, which drafts stand, and what a run accepted.
//!
//! The model verifies `cur` and the drafts after it in one pass. A draft equal to the model's own
//! pick at the same position IS the token a run without drafts emits, provided row `r` of a
//! verifying pass has the bits of a one-token pass; that is the arm's to keep ([`Drafts::verify`]).

#[cfg(feature = "rocm")]
mod step;
#[cfg(feature = "rocm")]
pub(crate) use step::{Drafts, chain, step};

/// The tokens after the rows the draft layer has not read, and the position of the first such row.
pub type Unread = (Vec<u32>, usize);

/// The loop state between two speculative steps, and what the run accepted.
#[derive(Default)]
pub struct Speculator {
    /// The drafts the last step accepted: the tokens after all but the last row it kept.
    accepted: Vec<u32>,
    steps: u64,
    n_accepted: u64,
    n_drafted: u64,
}

impl Speculator {
    /// Forget the sequence and its counts.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// What the draft layer has to read to draft after `cur`, the token at `pos`: the rows the last
    /// step kept.
    pub fn unread(&mut self, cur: u32, pos: usize) -> Unread {
        let mut next = std::mem::take(&mut self.accepted);
        next.push(cur);
        let at = pos - next.len();
        (next, at)
    }

    /// Count a step whose rows picked `picks`, the last one after every draft, and return how many
    /// `drafts` stand: the longest prefix the model picks itself.
    pub fn judge(&mut self, drafts: &[u32], picks: &[u32]) -> usize {
        let kept = drafts.iter().zip(picks).take_while(|(d, p)| d == p).count();
        self.steps += 1;
        self.n_accepted += kept as u64;
        self.n_drafted += drafts.len() as u64;
        self.accepted = drafts[..kept].to_vec();
        kept
    }

    /// The run's summary, or `None` when it drafted nothing.
    pub fn summary(&self) -> Option<String> {
        let (steps, ok, all) = (self.steps, self.n_accepted, self.n_drafted);
        let pct = 100.0 * ok as f64 / all as f64;
        (all > 0).then(|| {
            format!("SPECULATIVE (MTP): {steps} steps, {ok} of {all} drafts accepted ({pct:.1} %)")
        })
    }

    pub fn report(&self) {
        if let Some(line) = self.summary() {
            tracing::info!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step that keeps some drafts, one that keeps all, one that keeps none: each time the rows
    /// the draft layer has not read are the kept ones, behind the pick that follows them.
    #[test]
    fn the_unread_rows_are_the_kept_ones() {
        let mut spec = Speculator::default();
        // After a prompt of ten tokens the last row waits for the first pick.
        assert_eq!(spec.unread(7, 10), (vec![7], 9));
        // Drafts at 11, 12 and 13; the model disagrees at 12.
        assert_eq!(spec.judge(&[1, 2, 3], &[1, 9, 3, 4]), 1);
        assert_eq!(spec.unread(9, 12), (vec![1, 9], 10));
        assert_eq!(spec.judge(&[5, 6], &[5, 6, 8]), 2);
        assert_eq!(spec.unread(8, 15), (vec![5, 6, 8], 12));
        assert_eq!(spec.judge(&[4], &[3, 4]), 0);
        assert_eq!(spec.unread(3, 16), (vec![3], 15));
        // No room to draft: a step of `cur` alone.
        assert_eq!(spec.judge(&[], &[2]), 0);
        let line = "SPECULATIVE (MTP): 4 steps, 3 of 6 drafts accepted (50.0 %)";
        assert_eq!(spec.summary().as_deref(), Some(line));
        spec.reset();
        assert_eq!((spec.unread(2, 5), spec.summary()), ((vec![2], 4), None));
    }
}
