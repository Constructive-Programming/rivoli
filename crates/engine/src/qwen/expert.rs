//! The routed experts' FP8 block-128 entries of this engine: the quantise of `x_in` that decode
//! and prefill share, and prefill's per-expert group. Their arithmetic is
//! [`crate::moe_table::arith`]'s, under the member's `Dims::expert_arith`.

use super::engine::QwenEngine;
use crate::device::as_le_bytes;
use crate::moe_table::arith::{DeviceRows, expert_quantise};
use crate::moe_table::tile::ExpertTile;
use crate::resident::Shape;
use anyhow::Result;
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_backend::NULL_STREAM;

impl QwenEngine<'_> {
    /// [`expert_quantise`] under this member's arithmetic, over `rows` contiguous `n`-wide rows
    /// of `x_in`.
    ///
    /// # Safety
    /// `buf` holds `rows · n` live readable/writable f32 on device.
    pub(super) unsafe fn expert_quantise(&self, buf: *mut u8, rows: usize, n: usize) -> Result<()> {
        let rows = DeviceRows {
            buf,
            shape: Shape {
                i_dim: n,
                nrow: rows,
            },
            block: FP8_BLOCK,
            stream: NULL_STREAM,
        };
        unsafe { expert_quantise(self.d.expert_arith, rows) }
    }

    /// One expert's selected rows: gather, `gate`/`up` SwiGLU, quantize, `down`, scatter.
    pub(super) fn run_expert_group(
        &mut self,
        l: usize,
        _base: usize,
        group: (usize, &[(u32, u32)]),
    ) -> Result<()> {
        let (e, pairs) = group;
        let n = pairs.len();
        let c = &mut self.chunk;
        c.sel_idx.copy_in_at(0, as_le_bytes(pairs))?;
        let tile = ExpertTile {
            x: c.x_in.ptr().cast(),
            pairs: c.sel_idx.ptr().cast(),
            sel_x: c.sel_x.ptr_mut().cast(),
            gate: c.sel_gate.ptr_mut().cast(),
            up: c.sel_up.ptr_mut().cast(),
            down: c.sel_down.ptr_mut().cast(),
            ranks: c.acc.ptr_mut().cast(),
            hidden: self.d.hidden,
            top_k: self.d.top_k,
        };
        // SAFETY: the chunk's buffers hold a whole chunk's rows, so any group's `n`; `moe_tail`
        // quantized `x_in` once for the chunk, as decode does before its expert batch.
        unsafe { tile.gather(n)? };
        #[cfg(feature = "pred-probe")]
        if let Some(probe) = &mut self.prefill_probe {
            probe.capture_group_input(super::probe::GroupInput {
                layer: l,
                expert: e,
                base: _base,
                pairs,
                sel_x: &self.chunk.sel_x,
                hidden: self.d.hidden,
            })?;
        }
        let slot = self.pin.pool.resolve(l, e)?;
        // SAFETY: as above; the weight grids are the pool's resident slot, held until the next
        // epoch's join.
        unsafe { tile.run(self.d.expert_arith, slot, n) }
    }
}
