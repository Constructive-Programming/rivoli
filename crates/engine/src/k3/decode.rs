//! The K3 decode loop: token-sequential prefill, device argmax, greedy generation, and
//! teacher-forced scoring, backed by the shared [`impl_seq_sync_arm!`] driver in `crate::seam`.

use super::engine::K3Engine;

crate::seam::impl_seq_sync_arm!(
    K3Engine<'_>,
    label: "k3 token-sequential",
    misses0: |s| s.misses0,
    // The offloaded head's argmax, when `head_tail` launched the norm and projection on the
    // secondary device — `crate::seam::device_argmax` owns both paths and the finiteness check.
    head: |s| s.pin.secondary_head.as_mut(),
    step: |s, tok, pos| {
        s.pin.routed.flush_trace()?;
        s.forward(tok, pos)
    },
);
