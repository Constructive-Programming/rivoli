//! V4's MoE bridge: resolve this layer's router inputs and hand the shared machinery a
//! [`MoeIo`].
//!
//! The algorithm — host routing, the resident fp8 shared expert, and the `.f4` expert
//! dispatch with its ticket protocol — lives in [`crate::moe_shared`], because V4.1 runs the
//! same sequence with different numbers and the duplication gate refused the second copy.
//! What is V4's own is what this file resolves: its router weight is f32, its first three
//! layers select by a token-id hash rather than by score, and its pin may have a second
//! device's expert tier.

use super::engine::V4Engine;
use super::pin::GateRoute;
use crate::moe_shared::{GateWeight, MoeArm, MoeBufs, MoeIo};
use anyhow::Result;

impl V4Engine<'_> {
    /// `MoE.forward` over `m` rows.
    pub(super) fn moe_sublayer(&mut self, layer: usize, m: usize) -> Result<()> {
        let lp = self.pin.layer(layer)?;
        let gate = GateWeight::F32(lp.gate_w);
        let shared = lp.shared;
        // A hash layer's selection is a token-id table and its scores still come from the
        // bias-free gate, so its routing call reads `zero_bias` rather than the layer's.
        let (bias, hash) = match &lp.route {
            GateRoute::Scored { bias } => (bias.as_ptr(), std::ptr::null()),
            GateRoute::Hash { tid2eid } => (self.moe.zero_bias.as_ptr(), tid2eid.as_ptr()),
        };
        let io = MoeIo::new(
            layer,
            &self.step_ids[..m],
            MoeBufs::of(&self.xw, &mut self.xq, &mut self.sub),
            MoeArm {
                gate,
                bias,
                hash,
                shared,
            },
        );
        self.moe
            .forward(&mut self.pin.routed, &io, self.pin.secondary_moe.as_mut())
    }
}
