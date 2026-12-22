//! V4.1's MoE bridge: resolve this layer's router inputs and hand the shared machinery a
//! [`MoeIo`].
//!
//! V4.1 has 384 routed experts, `moe_inter` 2304, fp8 at block 32 and no hash-routed layers;
//! everything else is [`crate::moe_shared`]'s.

use super::engine::V41Engine;
use crate::moe_shared::{GateWeight, MoeArm, MoeBufs, MoeIo};
use anyhow::Result;

impl V41Engine<'_> {
    /// `MoE.forward` over `m` rows.
    pub(super) fn moe_sublayer(&mut self, layer: usize, m: usize) -> Result<()> {
        let lp = self.pin.layer(layer)?;
        // `ffn.gate.weight` is placed as f32, widened at load. No layer is hash-routed; the bias
        // is the layer's own.
        let arm = MoeArm {
            gate: GateWeight::F32(lp.gate_w),
            bias: lp.bias.text.as_ptr(),
            shared: lp.shared,
        };
        let bufs = MoeBufs::of(&self.xw, &mut self.xq, &mut self.sub);
        let io = MoeIo::new(layer, m, bufs, arm);
        #[cfg(feature = "corruption-probe")]
        self.probe_fold(super::divergence::Residual::Xn, layer, m)?;
        self.moe
            .forward(&mut self.pin.routed, &io, self.pin.secondary_moe.as_mut())
    }
}
