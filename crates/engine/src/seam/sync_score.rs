//! Shared synchronous teacher-forced scoring driver over any [`SyncArm`].

#![cfg(all(feature = "rocm", feature = "teacher-forcing"))]

use anyhow::Result;

use super::{Scored, SyncArm};

/// Shared synchronous teacher-forced scoring driver over any [`SyncArm`].
pub(crate) fn score_sync<E: SyncArm>(arm: &mut E, ids: &[u32]) -> Result<Scored> {
    crate::score::admit(ids, arm.arm_max_ctx())?;
    arm.arm_reset()?;
    arm.arm_first_score(ids[0])?;
    let f0 = arm.arm_fetched();
    let mut own = arm.arm_sample()?;
    let tally = crate::score::walk(ids, |next| {
        let (row, scored_own) = (arm.arm_logits()?, own);
        if let Some((t, pos)) = next {
            arm.arm_step(t, pos)?;
            own = arm.arm_sample()?;
        }
        Ok((row, scored_own))
    })?;
    tally.into_scored(arm.arm_fetched().since(f0))
}
