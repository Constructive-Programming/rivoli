//! V4.1's MoE bridge: resolve this layer's router inputs and hand the shared machinery a
//! [`MoeIo`].
//!
//! V4.1 has 384 routed experts, `moe_inter` 2304, fp8 at block 32, no hash-routed layers and
//! no secondary expert tier — so its bridge is shorter than V4's, and everything else is
//! [`crate::moe_shared`]'s one copy.

use super::engine::V41Engine;
use crate::moe_shared::{GateWeight, MoeArm, MoeBufs, MoeIo};
use anyhow::Result;

impl V41Engine<'_> {
    /// `MoE.forward` over `m` rows.
    pub(super) fn moe_sublayer(&mut self, layer: usize, m: usize) -> Result<()> {
        let lp = self.pin.layer(layer)?;
        // `convert_v41` emits `ffn.gate.weight` as f32 (matching V4). No layer of this arm is
        // hash-routed, so the hash row is null and the bias is the layer's own.
        let arm = MoeArm {
            gate: GateWeight::F32(lp.gate_w),
            bias: lp.bias.text.as_ptr(),
            hash: std::ptr::null(),
            shared: lp.shared,
        };
        let bufs = MoeBufs::of(&self.xw, &mut self.xq, &mut self.sub);
        let io = MoeIo::new(layer, &self.step_ids[..m], bufs, arm);
        self.moe
            .forward(&mut self.pin.routed, &io, self.pin.secondary_moe.as_mut())
    }
}
