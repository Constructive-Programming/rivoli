//! The V4.1 decode loop: device argmax and greedy generation.
//!
//! The protocol is the seam's — `Emit` owns "is this token output?" and the phase profile —
//! and the loop itself is [`crate::v4::decode`]'s, over this arm's buffers: one whole-prompt
//! prefill, then one row per step. The FP4 expert kernel is `R = 1`-only, so there is no
//! verify block to batch and `--mtp` is refused upstream by the legality table.

use super::engine::V41Engine;
use crate::v4::decode::greedy_arm_impl;

greedy_arm_impl!(V41Engine<'_>, vocab_size);
