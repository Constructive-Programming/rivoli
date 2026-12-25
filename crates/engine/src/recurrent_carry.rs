//! What a recurrent layer carries from token to token, over steps of several rows whose tail may be
//! dropped again.
//!
//! A recurrence cannot be cut back like a cache: its state has absorbed every row. So a
//! multi-row step saves the carry after its FIRST row, which is always kept, and a rollback replays
//! the other kept rows from there. The rows' projected inputs are the caller's to hold until then.

#[cfg(feature = "rocm")]
mod device;
#[cfg(feature = "rocm")]
pub use device::Carry;

use anyhow::{Context as _, Result, ensure};
use std::ops::Range;

/// A carry that can be saved into another of its shape.
pub trait Carried {
    /// Overwrite `self` with `from`.
    fn copy_from(&mut self, from: &Self) -> Result<()>;
}

/// A layer's carry `C` and, where a step may be rolled back, its saved copy.
pub struct RowCarry<C> {
    live: C,
    /// The carry after the first row of the last multi-row step.
    first: Option<C>,
    /// Rows of the last step, 0 when no step can be rolled back.
    rows: usize,
}

impl<C: Carried> RowCarry<C> {
    /// Carry `live`; `saved`, of the same shape, is what [`Self::keep`] needs.
    pub fn new(live: C, saved: Option<C>) -> Self {
        Self {
            live,
            first: saved,
            rows: 0,
        }
    }

    /// The carry itself, for a step that will not be rolled back.
    pub fn live_mut(&mut self) -> &mut C {
        self.rows = 0;
        &mut self.live
    }

    /// Advance over `rows` rows: `step` is handed consecutive row ranges that cover them in order,
    /// one range unless the carry must be saved after the first row.
    pub fn run(
        &mut self,
        rows: usize,
        mut step: impl FnMut(&mut C, Range<usize>) -> Result<()>,
    ) -> Result<()> {
        ensure!(rows > 0, "a recurrent step over no rows");
        self.rows = 0;
        match &mut self.first {
            Some(first) if rows > 1 => {
                step(&mut self.live, 0..1)?;
                first.copy_from(&self.live)?;
                step(&mut self.live, 1..rows)?;
            }
            _ => step(&mut self.live, 0..rows)?,
        }
        self.rows = rows;
        Ok(())
    }

    /// Bring the carry back to what the first `kept` rows of the last [`Self::run`] leave,
    /// replaying them through `step`. A step can be cut once.
    pub fn keep(
        &mut self,
        kept: usize,
        step: impl FnOnce(&mut C, Range<usize>) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&kept),
            "cannot keep {kept} of {} rows",
            self.rows
        );
        if kept == self.rows {
            return Ok(());
        }
        let first = self
            .first
            .as_mut()
            .context("a recurrent rollback without a saved carry")?;
        std::mem::swap(&mut self.live, first);
        self.rows = 0;
        if kept > 1 {
            step(&mut self.live, 1..kept)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "recurrent_carry/tests.rs"]
mod tests;
