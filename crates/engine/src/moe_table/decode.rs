//! A decode step's routed experts as one table launch per projection side, the router read back
//! while the device runs on, and the rank fold that ends the sublayer.

use super::arith::{DeviceRows, expert_activation};
use crate::resident::{Fp8Mlp, Fp8Weight, Shape};
use anyhow::{Result, ensure};
use rivoli_artifact::quant::ExpertArith;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::gpustream::Timeline;
use rivoli_backend::hip::{
    CopyEnds, FP8_TABLE_MAX, Fp8Table, PinnedHostBuf, device_sync, launch_gemv_fp8_bf16_table,
    launch_moe_combine_rows, memcpy_d2h_async,
};
use std::ffi::c_void;

/// How long the router wait spins before it asks the device what went wrong; a layer takes about a
/// millisecond.
const ROUTER_PATIENCE: std::time::Duration = std::time::Duration::from_secs(10);

/// What one [`RouterTap`] holds, in f32.
pub(crate) struct TapShape {
    /// The projected bytes one step reads back.
    pub logits: usize,
    /// Layers with rank weights of their own.
    pub layers: usize,
    /// One layer's rank weights at the step's most rows.
    pub weights: usize,
}

/// The router's host side: its logits arrive without draining the stream, so the work queued
/// after them runs while the host picks experts.
pub(crate) struct RouterTap {
    logits: PinnedHostBuf,
    /// `[layers][stride bytes]` the device reads: a layer's row is rewritten one step later, when
    /// the launch that read it has retired.
    weights: PinnedHostBuf,
    stride: usize,
    done: Timeline,
    ticket: u64,
}

impl RouterTap {
    pub(crate) fn new(shape: TapShape) -> Result<Self> {
        let stride = shape.weights * size_of::<f32>();
        Ok(Self {
            logits: PinnedHostBuf::new(shape.logits * size_of::<f32>())?,
            weights: PinnedHostBuf::new(shape.layers * stride)?,
            stride,
            done: Timeline::new()?,
            ticket: 0,
        })
    }

    /// Queue the copy of `src`, `len` bytes of projected rows, behind the launch that writes them.
    ///
    /// # Safety
    /// `src` holds `len` live device bytes until [`Self::wait`] returns.
    pub(crate) unsafe fn fetch(&mut self, src: *const u8, len: usize) -> Result<()> {
        ensure!(len <= self.logits.len(), "{len} router bytes in one step");
        let dst = self.logits.ptr_mut();
        unsafe { memcpy_d2h_async(CopyEnds { dst, src }, len, NULL_STREAM)? };
        self.ticket += 1;
        self.done.signal(NULL_STREAM, self.ticket)
    }

    /// Spin until the logits have landed: the wait is a few microseconds, shorter than a sleep. A
    /// device that failed never signals, so the wait ends in the join that reports it.
    pub(crate) fn wait(&self) -> Result<&[u8]> {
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
    pub(crate) fn publish(&mut self, l: usize, weights: &[f32]) -> *const f32 {
        let at = l * self.stride;
        let bytes = crate::device::as_le_bytes(weights);
        self.weights.as_mut_slice()[at..at + self.stride][..bytes.len()].copy_from_slice(bytes);
        self.weights.ptr().wrapping_add(at).cast()
    }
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

/// One launch over a batch of experts: `out` takes the rows in the experts' order.
pub(crate) struct Projection<'a, E> {
    /// Each expert and the activation row its projection reads; one shape for all.
    pub experts: &'a [(E, *const f32)],
    pub out: *mut u8,
    pub stream: *mut c_void,
}

/// How a table launch reads its experts: from raw matrices, or straight from compressed records.
pub(crate) trait TableExpert: Copy {
    /// The inner width, and the fp8 block of the down projection's input.
    fn inner(self) -> (usize, usize);

    /// Every gate, then every up, `[2 · experts][inter]`, over `[hidden]` rows.
    ///
    /// # Safety
    /// The experts and their rows are live, and `p.out` holds the output apart from them, until
    /// `p.stream` has run this.
    unsafe fn gate_up(p: Projection<'_, Self>) -> Result<()>;

    /// Every down, `[experts][hidden]`, over `[inter]` rows.
    ///
    /// # Safety
    /// [`Self::gate_up`]'s.
    unsafe fn down(p: Projection<'_, Self>) -> Result<()>;
}

impl TableExpert for Fp8Mlp {
    fn inner(self) -> (usize, usize) {
        (self.gate.o_dim, self.gate.block)
    }

    unsafe fn gate_up(p: Projection<'_, Self>) -> Result<()> {
        let gate = p.experts.iter().map(|&(w, x)| (w.gate, x));
        let up = p.experts.iter().map(|&(w, x)| (w.up, x));
        let sides: Vec<_> = gate.chain(up).collect();
        // SAFETY: the caller's contract.
        unsafe { launch_gemv_fp8_bf16_table(table(&sides, p.out)?, p.stream) }
    }

    unsafe fn down(p: Projection<'_, Self>) -> Result<()> {
        let downs: Vec<_> = p.experts.iter().map(|&(w, x)| (w.down, x)).collect();
        // SAFETY: the caller's contract.
        unsafe { launch_gemv_fp8_bf16_table(table(&downs, p.out)?, p.stream) }
    }
}

/// One batch of routed experts: `[gates | ups]`, the activation, then the downs, every expert
/// reading the activation row it is paired with.
pub(crate) struct TableRun<'a, E> {
    /// Each expert and the quantised `[hidden]` row it reads; one shape for all.
    pub experts: &'a [(E, *const f32)],
    /// `[2 · experts][inter]`: the gates, then the ups.
    pub gate_up: *mut u8,
    /// `[experts][hidden]`, in the order of `experts`.
    pub down: *mut u8,
    pub stream: *mut c_void,
}

impl<E: TableExpert> TableRun<'_, E> {
    /// # Safety
    /// Every pointer is live at the shape its field names until `stream` has run the batch, and
    /// neither output overlaps the other or an input.
    pub(crate) unsafe fn launch(self, arith: ExpertArith) -> Result<()> {
        let Self {
            experts,
            gate_up,
            down,
            stream,
        } = self;
        let n = experts.len();
        ensure!(n > 0, "no routed expert in the batch");
        let (inter, block) = experts[0].0.inner();
        let mid = |i: usize| gate_up.cast_const().cast::<f32>().wrapping_add(i * inter);
        let downs = experts.iter().enumerate();
        let downs: Vec<_> = downs.map(|(i, &(e, _))| (e, mid(i))).collect();
        let shape = Shape {
            i_dim: inter,
            nrow: n,
        };
        let gates = DeviceRows {
            buf: gate_up,
            shape,
            block,
            stream,
        };
        // SAFETY: `gate_up` is `2 · n` rows of `inter`; the rest is the caller's contract.
        unsafe {
            let ups = gate_up.add(n * inter * size_of::<f32>());
            E::gate_up(Projection {
                experts,
                out: gate_up,
                stream,
            })?;
            expert_activation(arith, gates, ups)?;
            E::down(Projection {
                experts: &downs,
                out: down,
                stream,
            })
        }
    }
}

/// The operands of the rank fold that ends a MoE sublayer.
pub(crate) struct RankFold {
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
    pub(crate) unsafe fn launch(self, rows: usize, (hidden, top_k): (usize, usize)) -> Result<()> {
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
                hidden,
                top_k,
                NULL_STREAM,
            )
        }
    }
}
