//! The routed experts' FP8 block-128 entries of this engine: the quantise of `x_in` that decode
//! and prefill share, and prefill's walk over a chunk's experts. Their arithmetic is
//! [`crate::moe_table::arith`]'s, under the member's `Dims::expert_arith`.

use super::engine::QwenEngine;
use crate::moe_table::arith::{DeviceRows, expert_quantise};
use crate::moe_table::group_by_expert;
use crate::moe_table::stream::{Source, expert_mlp};
use crate::moe_table::tile::ExpertTile;
use crate::routed::ExpertSlot;
use anyhow::{Context as _, Result};

impl QwenEngine<'_> {
    /// [`expert_quantise`] under this member's arithmetic, over `rows` contiguous `n`-wide rows
    /// of `x_in`.
    ///
    /// # Safety
    /// `buf` holds `rows · n` live readable/writable f32 on device.
    pub(super) unsafe fn expert_quantise(&self, buf: *mut u8, rows: usize, n: usize) -> Result<()> {
        let rows = DeviceRows::fp8(buf, [rows, n]);
        unsafe { expert_quantise(self.d.expert_arith, rows) }
    }

    /// Run the routed experts of one chunk's `rows` rows: gather each expert's selected rows, run
    /// the FP8 block-128 SwiGLU over them, and scatter each row's `down_proj` into its rank slot.
    ///
    /// The pool holds one step's picks at least, fewer than the experts a chunk selects, so
    /// [`ExpertStream::walk`](crate::moe_table::stream::ExpertStream::walk) takes them in batches.
    pub(super) fn moe_experts_chunk(&mut self, l: usize, _base: usize, rows: usize) -> Result<()> {
        let (hidden, inter, top_k) = (self.d.hidden, self.d.moe_inter, self.d.top_k);
        let (c, host) = (&mut self.chunk, &mut self.chunk_host);
        let sel = &host.sel_bytes[..rows * top_k * size_of::<i32>()];
        let ids = sel
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        group_by_expert(ids, top_k, &mut host.groups).with_context(|| format!("layer {l}"))?;
        let (experts, pairs) = self.experts.publish_groups(&host.groups);
        let tile = ExpertTile {
            x: c.x_in.ptr().cast(),
            pairs: self.experts.pairs_at(0),
            sel_x: c.sel_x.ptr_mut().cast(),
            gate: c.sel_gate.ptr_mut().cast(),
            up: c.sel_up.ptr_mut().cast(),
            down: c.sel_down.ptr_mut().cast(),
            ranks: c.acc.ptr_mut().cast(),
            hidden,
            top_k,
        };
        let arith = self.d.expert_arith;
        #[cfg(feature = "pred-probe")]
        let probe = &mut self.prefill_probe;
        let mut run = |i: usize, slot: ExpertSlot| {
            let (tile, n) = (tile.group(pairs[i].start), pairs[i].len());
            // SAFETY: the chunk's buffers hold a whole chunk's rows, so any group's `n`; `moe_tail`
            // quantized `x_in` once for the chunk, as decode does before its expert batch.
            unsafe { tile.gather(n)? };
            #[cfg(feature = "pred-probe")]
            if let Some(probe) = probe {
                probe.capture_group_input(super::probe::GroupInput {
                    layer: l,
                    expert: experts[i],
                    base: _base,
                    pairs: &host.groups[experts[i]],
                    sel_x: &c.sel_x,
                    hidden,
                })?;
            }
            // SAFETY: as above; `walk` keeps the slot until the null stream has run this.
            unsafe { tile.run(arith, expert_mlp(slot, hidden, inter), n) }
        };
        let src = Source::untraced(&mut self.pin.pool, l);
        // SAFETY: `run` launches on the null stream alone; `route_chunk` joined the device after
        // the previous pass, so no launch reads a slot the first submit evicts.
        unsafe { self.experts.walk(src, &experts, &mut run) }
    }
}
