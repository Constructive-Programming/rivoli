//! The loop's own machinery between the layers: the block-residual attend every query reads
//! (MOD:833–858), the MessageGates (MOD:172–190), and the [`Visit`]s a position's schedule walks —
//! the pre-loop snapshot, an extra pass's restart (T8), and a looped layer's messages (T13).
//!
//! Split from `decode.rs` and `forward.rs` when the k-row verify's seams pushed both past the
//! 800-line soft cap. The cut is by cohesion: `decode.rs` owns a layer's two halves and the seam's
//! entry points, `forward.rs` one attention block's launch composition, and this file everything
//! that moves block-residual state between them.

use super::decode::LayerStep;
use super::decode::LoopCtx;
use super::engine::InklingEngine;
use super::forward::{BlockRes, copy_dev, p, pc, proj_rows};
use super::geometry::{ScratchSizes, Slot, Visit, is_block_end};
use crate::resident::Shape;
use anyhow::{Result, ensure};
use rivoli_backend::{
    NULL_STREAM, launch_message_gate, launch_rmsnorm_weightless_batch, launch_sink_attend,
};

impl InklingEngine<'_> {
    /// The block-residual attend: `softmax(q·kᵀ/√H)·v` over the normed `[bank ‖ partial]` stack,
    /// zero bias and a `−∞` sink (no mask, `is_causal = False`, one KV group, MOD:833–858).
    pub(super) fn block_res_attend(&mut self, br: &BlockRes, out: *mut f32) -> Result<()> {
        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps as f32;
        let n_src = br.n_bank + 1;
        ensure!(br.nq <= 4, "a block-residual bank has at most 4 queries");
        // `stacked` is `bank_slots·hidden` f32 and `res_bias` is `4·bank_slots` f32 — so a bank
        // past the slot count is an OOB write, not a short read. The count comes from its ONE
        // author (`ScratchSizes`) rather than a second `⌈layers/block⌉ + 1` here; `DeviceBuf`
        // exposes no length, so this is the only reading of what was allocated.
        let max_slots = ScratchSizes::of(self.cfg, self.n_ctx).bank_slots;
        ensure!(
            n_src <= max_slots,
            "block-residual bank wants {n_src} slots (n_bank {} plus the partial), past the \
             scratch's {max_slots}",
            br.n_bank
        );
        let stacked = p(&self.sc.stacked);
        // SAFETY: `stacked` and `res_bias` are sized for the whole bank (the slot count), and the
        // bank/partial rows are `hidden` f32; all outlive the null-stream launches.
        unsafe {
            if br.n_bank > 0 {
                copy_dev(stacked, br.bank, br.n_bank * hidden)?;
            }
            copy_dev(stacked.add(br.n_bank * hidden), br.partial, hidden)?;
            launch_rmsnorm_weightless_batch(stacked, n_src, hidden, eps, 1.0, NULL_STREAM)?;
            launch_sink_attend(
                br.query,
                stacked,
                stacked,
                pc(&self.sc.res_bias),
                pc(&self.sc.res_sink),
                (hidden as f32).sqrt().recip(),
                n_src,
                hidden,
                br.nq,
                1,
                n_src,
                out,
                NULL_STREAM,
            )
        }
    }

    /// The serial step's MessageGate scratch — one row of each.
    pub(super) fn gate_bufs(&self) -> GateBufs {
        GateBufs {
            cat: p(&self.sc.gate_cat),
            low: p(&self.sc.gate_low),
            f: p(&self.sc.gate_f),
            g: p(&self.sc.gate_g),
        }
    }

    /// One MessageGate (MOD:172–190) over `rows.len()` rows: per row
    /// `(1−tanh(forget))·hidden + tanh(gain)·message`, fed by `cat[norm(hidden), norm(message)]`
    /// through the rank-width down projection. The three projections read their weights ONCE for
    /// all rows (`gemv_bf16` at `nrow`, each row bit-identical to its one-row launch when every
    /// row keeps the 16-byte alignment — checked here); the norm and the gate run per row.
    pub(super) fn message_gate_rows(
        &mut self,
        gate: Gate,
        rows: &[GateRow],
        b: GateBufs,
    ) -> Result<()> {
        let Gate { layer, which } = gate;
        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps as f32;
        let gates = self.pin.layers[layer]
            .message_gates
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("layer {layer} carries no MessageGates"))?;
        let g = &gates[which.index()];
        let msg_off = which.index() * hidden;
        let (rank, nrow) = (g.forget.i_dim, rows.len());
        ensure!(
            g.down.o_dim == rank
                && (nrow == 1 || (rank.is_multiple_of(4) && hidden.is_multiple_of(4))),
            "MessageGate rows: down {} → rank {rank}, hidden {hidden} at {nrow} rows",
            g.down.o_dim
        );
        let sh = |i_dim| Shape { i_dim, nrow };
        // SAFETY: `cat` is `nrow·2·hidden`, `low` `nrow·rank`, `f`/`g` `nrow·hidden` f32, each
        // row's vectors are `hidden` f32, and the gate's weights are live bf16 in the pin.
        unsafe {
            for (r, row) in rows.iter().enumerate() {
                let cat = b.cat.add(r * 2 * hidden);
                copy_dev(cat, row.hidden, hidden)?;
                copy_dev(cat.add(hidden), row.messages.add(msg_off), hidden)?;
                launch_rmsnorm_weightless_batch(cat, 2, hidden, eps, 1.0, NULL_STREAM)?;
            }
            proj_rows(b.cat, &g.down, b.low, sh(2 * hidden))?;
            proj_rows(b.low, &g.forget, b.f, sh(rank))?;
            proj_rows(b.low, &g.gain, b.g, sh(rank))?;
            for (r, row) in rows.iter().enumerate() {
                let (f, gg) = (b.f.add(r * hidden), b.g.add(r * hidden));
                let m = row.messages.add(msg_off);
                launch_message_gate(f, gg, row.hidden, m, hidden, row.out, NULL_STREAM)?;
            }
        }
        Ok(())
    }
}

/// Which of a looped layer's four MessageGates, in T13's order: the bank's message rows are
/// `(q, k, v, mlp)`, and the gate reads row [`Self::index`].
#[derive(Clone, Copy)]
pub(super) enum GateWhich {
    Q,
    K,
    V,
    Mlp,
}

impl GateWhich {
    /// The attention's three, in order.
    pub const QKV: [Self; 3] = [Self::Q, Self::K, Self::V];

    pub fn index(self) -> usize {
        match self {
            Self::Q => 0,
            Self::K => 1,
            Self::V => 2,
            Self::Mlp => 3,
        }
    }
}

/// One MessageGate: the stored layer and which of its four.
#[derive(Clone, Copy)]
pub(super) struct Gate {
    pub layer: usize,
    pub which: GateWhich,
}

/// One MessageGate row's vectors: the hidden it gates, its row's four-message bank (T13 — the gate
/// reads its own message row), where its output lands.
#[derive(Clone, Copy)]
pub(super) struct GateRow {
    pub hidden: *const f32,
    pub messages: *const f32,
    pub out: *mut f32,
}

/// The MessageGate scratch rows: `cat` `[n][2·hidden]`, `low` `[n][rank]`, and the forget/gain
/// logits `f`/`g` `[n][hidden]`.
#[derive(Clone, Copy)]
pub(super) struct GateBufs {
    pub cat: *mut f32,
    pub low: *mut f32,
    pub f: *mut f32,
    pub g: *mut f32,
}

/// A position's schedule, one visit at a time.
impl InklingEngine<'_> {
    /// One [`Visit`] of a position's schedule: a layer, or the loop's bookkeeping between them.
    pub(super) fn visit(&mut self, v: Visit, c: &mut LoopCtx) -> Result<()> {
        let msg = match v {
            Visit::SavePreLoop => return self.save_pre_loop(c),
            Visit::PassStart { loop_idx } => return self.pass_start(c, loop_idx),
            Visit::Plain { .. } => None,
            Visit::Looped { i, .. } => Some(self.messages(i, c)?),
        };
        match v.layer() {
            Some(slot) => self.layer(self.step_at(slot, c.pos), c, msg),
            None => Ok(()),
        }
    }

    /// One stored layer's application at `pos`, at its own cache layer (T16).
    pub(super) fn step_at(&self, slot: Slot, pos: usize) -> LayerStep {
        LayerStep {
            layer: slot.layer,
            cache_layer: slot.cache_layer,
            pos,
            full: is_block_end(slot.layer, self.cfg.n_layers_per_attn_res_block),
        }
    }

    /// Snapshot the pre-loop residual and bank — every extra pass restarts from these (T8).
    fn save_pre_loop(&mut self, c: &LoopCtx) -> Result<()> {
        let hidden = self.cfg.hidden_size;
        // SAFETY: `pre_loop_x` is `hidden` f32; `pre_loop_bank` holds `n_bank` rows (the bank's own
        // length bounds it).
        unsafe {
            copy_dev(p(&self.sc.pre_loop_x), pc(&self.sc.x), hidden)?;
            copy_dev(
                p(&self.sc.pre_loop_bank),
                pc(&self.sc.block_bank),
                c.n_bank * hidden,
            )
        }
    }

    /// The `pre_blocks` of `num_pre_loop_blocks` (LOOP:516).
    fn pre_blocks(&self, c: &LoopCtx) -> usize {
        let start = self.cfg.loop_config.as_ref().map_or(0, |lc| lc.core_start);
        start / c.block.max(1)
    }

    /// An extra loop pass's restart (LOOP:537–585): snapshot the previous pass's outputs and
    /// restart from the pre-loop states.
    ///
    /// **T8 is the `pre_blocks + 1` below**: the previous pass's bank minus the layer-`core_start`
    /// boundary state is what the messages attend — pass 2 sees only the layer-12 state.
    fn pass_start(&mut self, c: &mut LoopCtx, loop_idx: usize) -> Result<()> {
        let hidden = self.cfg.hidden_size;
        let pre_blocks = self.pre_blocks(c);
        // SATURATING here hid a real defect class: a pass whose bank never grew past the pre-loop
        // boundary has NO previous-pass states to snapshot, and `prev_len = 0` would silently
        // hand the MessageGates an empty bank instead of saying the schedule is wrong.
        ensure!(
            c.n_bank > pre_blocks + 1,
            "loop pass {loop_idx}: no previous-pass block states beyond pre-loop boundary \
             (n_bank={}, pre_blocks={pre_blocks})",
            c.n_bank
        );
        let prev_len = c.n_bank - (pre_blocks + 1);
        // SAFETY: each destination is sized for its source: `hidden` for the residual, `prev_len`
        // rows for the snapshot, `pre_blocks` rows back out of the pre-loop copy.
        unsafe {
            copy_dev(p(&self.sc.prev_pass_x), pc(&self.sc.x), hidden)?;
            copy_dev(
                p(&self.sc.prev_pass_bank),
                pc(&self.sc.block_bank).add((pre_blocks + 1) * hidden),
                prev_len * hidden,
            )?;
            copy_dev(p(&self.sc.x), pc(&self.sc.pre_loop_x), hidden)?;
            copy_dev(
                p(&self.sc.block_bank),
                pc(&self.sc.pre_loop_bank),
                pre_blocks * hidden,
            )?;
        }
        c.n_bank = pre_blocks;
        c.prev_len = prev_len;
        Ok(())
    }

    /// Core layer `i`'s four messages (T13) into `msg_buf`: the previous pass's bank attended by
    /// this loop layer's query row block.
    pub(super) fn messages(&mut self, i: usize, c: &LoopCtx) -> Result<*const f32> {
        let hidden = self.cfg.hidden_size;
        let message_query = self.pin.globals.message_query;
        ensure!(
            !message_query.is_null(),
            "a looped member must carry model.message_input.query"
        );
        let br = BlockRes {
            bank: pc(&self.sc.prev_pass_bank),
            n_bank: c.prev_len,
            partial: pc(&self.sc.prev_pass_x),
            // T13: the four messages are the row block of this loop layer.
            // SAFETY: `message_query` is `[core_len · 4, hidden]` f32 in the pin and `i` is a core
            // index from the schedule, so the row block is in bounds.
            query: unsafe { message_query.add(i * 4 * hidden) },
            nq: 4,
        };
        let msg = p(&self.sc.msg_buf);
        self.block_res_attend(&br, msg)?;
        Ok(msg)
    }
}
