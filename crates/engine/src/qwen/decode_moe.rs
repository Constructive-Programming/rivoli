//! The decode step's MoE sublayer, for the step's one to [`STEP_ROWS`] token rows: every projection
//! that reads the sublayer input in one launch, the router read back while the device runs the
//! shared expert, then the selected experts: the resident ones at once, the missing ones as they
//! land. Each stage's arithmetic is the per-expert chain's, bit for bit.

use super::engine::{QwenEngine, check_router_sum, f32_from_le, normalized_weight};
use super::geometry::{Dims, STEP_ROWS};
use crate::moe_table::decode::{RankFold, RouterTap, TapShape};
use crate::moe_table::stream::{Source, TableIo, expert_mlp};
use crate::resident::bproj_rows;
use anyhow::Result;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{launch_sigmoid_scale_f32, launch_swiglu};
use rivoli_core::routing::{extend_union, softmax, topk_into};

/// Width of the stacked projection of a sublayer input row: gate, up, router, expert gate.
fn inputs_width(d: &Dims) -> usize {
    2 * d.shared_inter + d.n_experts + 1
}

/// The step's router tap; the layer past the decoder's is the draft layer's.
pub(super) fn router_tap(d: &Dims) -> Result<RouterTap> {
    RouterTap::new(TapShape {
        logits: STEP_ROWS * inputs_width(d),
        layers: d.n_layers + 1,
        weights: STEP_ROWS * d.top_k,
    })
}

/// A step's routed experts: `[rows][top_k]` ids in rank order and their fold weights.
struct Routed {
    experts: Vec<usize>,
    weights: Vec<f32>,
}

impl QwenEngine<'_> {
    /// MoE sublayer: sigmoid-gated shared expert + softmax top-k renormalised FP8 routed experts.
    pub(super) fn moe_sublayer(&mut self, l: usize, rows: usize) -> Result<()> {
        self.moe_shared_and_router(l, rows)?;
        let routed = self.moe_route(l, rows)?;
        self.moe_routed_experts(l, rows, &routed)
    }

    /// The four bf16 projections of `x_in`, the router's copy to the host, then the shared expert
    /// scaled by `sigmoid(shared_expert_gate(x_in))` into `tmp_h`.
    fn moe_shared_and_router(&mut self, l: usize, rows: usize) -> Result<()> {
        let moe = self.pin.layers[l].moe;
        let (hid, inter, width) = (self.d.hidden, self.d.shared_inter, inputs_width(&self.d));
        // SAFETY: `ffn_in` is rows of `[inter | inter | n_experts | 1]`, the stacked weight's;
        // every buffer holds `STEP_ROWS` rows.
        unsafe {
            bproj_rows(self.x_in.ptr(), moe.inputs, self.ffn_in.ptr_mut(), rows)?;
            let projected = self.ffn_in.ptr();
            self.router
                .fetch(projected, rows * width * size_of::<f32>())?;
            let row = |r: usize| projected.cast::<f32>().add(r * width);
            for r in 0..rows {
                let mid = self.shared_mid.ptr_mut().cast::<f32>().add(r * inter);
                launch_swiglu(row(r), row(r).add(inter), inter, mid, NULL_STREAM)?;
            }
            bproj_rows(
                self.shared_mid.ptr(),
                moe.shared_down,
                self.tmp_h.ptr_mut(),
                rows,
            )?;
            let (out, gate) = (self.tmp_h.ptr_mut().cast(), row(0).add(width - 1));
            launch_sigmoid_scale_f32(out, gate, hid, rows, width, NULL_STREAM)?;
            // After the projections above, which read `x_in` unquantised.
            let x_in = self.x_in.ptr_mut();
            self.expert_quantise(x_in, rows, hid)
        }
    }

    /// Host softmax router (no bias) -> top-k -> renormalised weights (trap T15/T25), per row.
    fn moe_route(&mut self, l: usize, rows: usize) -> Result<Routed> {
        let (n_exp, top_k, f) = (self.d.n_experts, self.d.top_k, size_of::<f32>());
        let (width, at) = (inputs_width(&self.d) * f, 2 * self.d.shared_inter * f);
        let mut out = Routed {
            experts: Vec::with_capacity(rows * top_k),
            weights: Vec::with_capacity(rows * top_k),
        };
        let (mut scores, mut sel) = (vec![0.0f32; n_exp], Vec::with_capacity(top_k));
        for row in self.router.wait()?.chunks_exact(width).take(rows) {
            f32_from_le(&row[at..at + n_exp * f], &mut scores)?;
            softmax(&mut scores);
            topk_into(&scores, top_k, &mut sel);
            let sum: f32 = sel.iter().map(|&e| scores[e]).sum();
            check_router_sum(l, top_k, sum)?;
            out.weights
                .extend(sel.iter().map(|&e| normalized_weight(scores[e], sum)));
            out.experts.append(&mut sel);
        }
        Ok(out)
    }

    /// The selected FP8 block-128 experts of every row as one batch, then each row's rank fold
    /// onto its shared expert's.
    fn moe_routed_experts(&mut self, l: usize, rows: usize, routed: &Routed) -> Result<()> {
        let (hid, top_k) = (self.d.hidden, self.d.top_k);
        let mut union = Vec::with_capacity(routed.experts.len());
        extend_union(&mut union, routed.experts.iter().copied());
        let weights = self.router.publish(l, &routed.weights);
        let io = TableIo {
            x: self.x_in.ptr().cast(),
            inner: self.exp_gate_up.ptr_mut(),
            down: self.exp_out.ptr_mut(),
            // The prefill's: no chunk is in flight during a step.
            ranks: self.chunk.acc.ptr_mut().cast(),
            dims: (hid, self.d.moe_inter),
            top_k,
            arith: self.d.expert_arith,
        };
        let src = Source::untraced(&mut self.pin.pool, l);
        let picks = (&routed.experts[..], &union[..]);
        // SAFETY: `exp_gate_up` is two rows of `moe_inter` per pick, `exp_out` one of `hidden`,
        // `acc` more rows than a step's. The tap has landed, so every launch of the previous layer
        // has retired and its experts may be evicted.
        unsafe {
            let ranks = self.experts.table(src, picks, (io, expert_mlp))?;
            let fold = RankFold {
                shared: self.tmp_h.ptr().cast(),
                ranks,
                weights,
                out: self.sub.ptr_mut().cast(),
            };
            fold.launch(rows, (hid, top_k))
        }
    }
}
