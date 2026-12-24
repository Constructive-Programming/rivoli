//! The decode step's MoE sublayer, for the step's one to [`STEP_ROWS`] token rows: every projection
//! that reads the sublayer input in one launch, the router read back while the device runs the
//! shared expert, then the selected experts as one batch. Each stage's arithmetic is the per-expert chain's, bit for bit.

use super::engine::{QwenEngine, check_router_sum, f32_from_le, normalized_weight};
use super::expert::expert_activation;
use super::geometry::{Dims, STEP_ROWS};
use crate::resident::{Fp8Weight, bproj_rows};
use anyhow::{Result, ensure};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::gpustream::Timeline;
use rivoli_backend::hip::{
    CopyEnds, FP8_TABLE_MAX, Fp8Table, PinnedHostBuf, device_sync, launch_gemv_fp8_bf16_table,
    launch_moe_combine_rows, launch_sigmoid_scale_f32, launch_swiglu, memcpy_d2h_async,
};
use rivoli_core::routing::{softmax, topk_into};

/// How long the router wait spins before it asks the device what went wrong; a layer takes about a
/// millisecond.
const ROUTER_PATIENCE: std::time::Duration = std::time::Duration::from_secs(10);

/// The router's host side: its logits arrive without draining the stream, so the work queued
/// after them runs while the host picks experts.
pub(super) struct RouterTap {
    logits: PinnedHostBuf,
    /// `[n_layers + 1][STEP_ROWS · top_k]` f32 the device reads: a layer's row is rewritten one step
    /// later, when the launch that read it has retired. The last is the draft layer's.
    weights: PinnedHostBuf,
    done: Timeline,
    ticket: u64,
}

impl RouterTap {
    pub(super) fn new(d: &Dims) -> Result<Self> {
        let f = size_of::<f32>();
        Ok(Self {
            logits: PinnedHostBuf::new(STEP_ROWS * inputs_width(d) * f)?,
            weights: PinnedHostBuf::new((d.n_layers + 1) * STEP_ROWS * d.top_k * f)?,
            done: Timeline::new()?,
            ticket: 0,
        })
    }

    /// Queue the copy of `src`, `len` bytes of projected rows, behind the launch that writes them.
    ///
    /// # Safety
    /// `src` holds `len` live device bytes until [`Self::wait`] returns.
    unsafe fn fetch(&mut self, src: *const u8, len: usize) -> Result<()> {
        ensure!(len <= self.logits.len(), "{len} router bytes in one step");
        let dst = self.logits.ptr_mut();
        unsafe { memcpy_d2h_async(CopyEnds { dst, src }, len, NULL_STREAM)? };
        self.ticket += 1;
        self.done.signal(NULL_STREAM, self.ticket)
    }

    /// Spin until the logits have landed: the wait is a few microseconds, shorter than a sleep. A
    /// device that failed never signals, so the wait ends in the join that reports it.
    fn wait(&self) -> Result<&[u8]> {
        let start = std::time::Instant::now();
        while self.done.completed() < self.ticket {
            if start.elapsed() > ROUTER_PATIENCE {
                device_sync()?;
                ensure!(
                    self.done.completed() >= self.ticket,
                    "the router copy never landed"
                );
            }
            std::hint::spin_loop();
        }
        Ok(self.logits.as_slice())
    }

    /// Publish layer `l`'s rank weights and return where the device reads them.
    fn publish(&mut self, l: usize, weights: &[f32], top_k: usize) -> *const f32 {
        let at = l * STEP_ROWS * top_k * size_of::<f32>();
        let bytes = crate::device::as_le_bytes(weights);
        self.weights.as_mut_slice()[at..at + bytes.len()].copy_from_slice(bytes);
        self.weights.ptr().wrapping_add(at).cast()
    }
}

/// Width of the stacked projection of a sublayer input row: gate, up, router, expert gate.
fn inputs_width(d: &Dims) -> usize {
    2 * d.shared_inter + d.n_experts + 1
}

/// The matrices of one table launch, each with the activation row it reads.
fn table(entries: &[(Fp8Weight, *const f32)], out: *mut u8) -> Result<Fp8Table> {
    let n = entries.len();
    ensure!(
        (1..=FP8_TABLE_MAX).contains(&n),
        "{n} fp8 matrices in one launch"
    );
    let first = entries[0].0;
    let mut t = Fp8Table {
        w: [std::ptr::null(); FP8_TABLE_MAX],
        scale: [std::ptr::null(); FP8_TABLE_MAX],
        x: [std::ptr::null(); FP8_TABLE_MAX],
        out: out.cast(),
        count: n as i32,
        n_out: first.o_dim as i32,
        k: first.i_dim as i32,
        block: first.block as i32,
    };
    for (i, &(w, x)) in entries.iter().enumerate() {
        ensure!(
            (w.o_dim, w.i_dim) == (first.o_dim, first.i_dim),
            "mixed shapes in one fp8 table"
        );
        (t.w[i], t.scale[i], t.x[i]) = (w.packed, w.scale, x);
    }
    Ok(t)
}

/// A step's routed experts: `[rows][top_k]` ids in rank order and their fold weights.
struct Routed {
    experts: Vec<usize>,
    weights: Vec<f32>,
}

/// The operands of the rank fold that ends a MoE sublayer.
pub(super) struct RankFold {
    /// `[rows][hidden]`: the scaled shared expert, the fold's start.
    pub shared: *const f32,
    /// `[rows][top_k][hidden]` in rank order.
    pub ranks: *const f32,
    /// `[rows][top_k]`.
    pub weights: *const f32,
    /// `[rows][hidden]`.
    pub out: *mut f32,
}

impl RankFold {
    /// # Safety
    /// Every pointer is live at the shape its field names, `out` apart from the others.
    pub(super) unsafe fn launch(self, rows: usize, d: &Dims) -> Result<()> {
        let Self {
            shared,
            ranks,
            weights,
            out,
        } = self;
        // SAFETY: the caller's contract.
        unsafe {
            launch_moe_combine_rows(
                shared,
                ranks,
                weights,
                out,
                rows,
                d.hidden,
                d.top_k,
                NULL_STREAM,
            )
        }
    }
}

impl QwenEngine<'_> {
    /// MoE sublayer: sigmoid-gated shared expert + softmax top-k renormalised FP8 routed experts.
    pub(super) fn moe_sublayer(&mut self, l: usize, rows: usize) -> Result<()> {
        self.moe_shared_and_router(l, rows)?;
        let routed = self.moe_route(l, rows)?;
        // One protection epoch per layer. The tap has landed, so every launch of the previous
        // layer has retired and its experts may be evicted; this layer's stay until the next tap.
        self.pin.pool.begin_batch();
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

    /// The selected FP8 block-128 experts of every row as one batch: `[gates | ups]`, SwiGLU, the
    /// activation quantiser, the downs, then each row's rank fold onto its shared expert's.
    fn moe_routed_experts(&mut self, l: usize, rows: usize, routed: &Routed) -> Result<()> {
        let (hid, inter, arith) = (self.d.hidden, self.d.moe_inter, self.d.expert_arith);
        let (top_k, n) = (self.d.top_k, routed.experts.len());
        let mut slots = Vec::with_capacity(n);
        for &e in &routed.experts {
            slots.push(self.pin.pool.resolve(l, e)?);
        }
        let weights = self.router.publish(l, &routed.weights, top_k);
        let gates = self.exp_gate_up.ptr_mut();
        let x_of = |i: usize| self.x_in.ptr().cast::<f32>().wrapping_add(i / top_k * hid);
        let gate = slots.iter().enumerate().map(|(i, s)| (s.gate, x_of(i)));
        let up = slots.iter().enumerate().map(|(i, s)| (s.up, x_of(i)));
        let mid = |i: usize| gates.cast_const().cast::<f32>().wrapping_add(i * inter);
        let down: Vec<_> = slots
            .iter()
            .enumerate()
            .map(|(i, s)| (s.down, mid(i)))
            .collect();
        let gate_up: Vec<_> = gate.chain(up).collect();
        // SAFETY: `exp_gate_up` is `2 · n` rows of `inter`, `exp_out` `n` of `hidden`; the slots
        // stay resident until the next layer's `begin_batch`.
        unsafe {
            let ups = gates.add(n * inter * size_of::<f32>());
            launch_gemv_fp8_bf16_table(table(&gate_up, gates)?, NULL_STREAM)?;
            expert_activation(arith, gates, ups, (n, inter))?;
            let out = self.exp_out.ptr_mut();
            launch_gemv_fp8_bf16_table(table(&down, out)?, NULL_STREAM)?;
            let fold = RankFold {
                shared: self.tmp_h.ptr().cast(),
                ranks: out.cast_const().cast(),
                weights,
                out: self.sub.ptr_mut().cast(),
            };
            fold.launch(rows, &self.d)
        }
    }
}
