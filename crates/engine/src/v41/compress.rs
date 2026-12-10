//! The four shared-KV producers: `Compressor.forward` on device.
//!
//! V4.1's compressor is the same pooling arithmetic V4's is — per-feature softmax over the
//! group's `ratio` scores, the bf16 store, `RMSNorm`, RoPE at the group's first position —
//! with `coff = 1` (no overlap) and a zero positional table, because this checkpoint has no
//! `ape` tensor. The launchers are therefore the ones [`crate::v4::kvcompress`] drives, and
//! the geometry that makes them describe THIS compressor is built here rather than copied:
//! `cd = head_dim`, `ents = ratio`, `rd = qk_rope_head_dim`.
//!
//! **Ratio 1 is the plain projection.** The reference runs `norm(wkv(x))` with no gate and no
//! fp32 promotion; a softmax over one entry is exactly `1.0`, so the same launch sequence
//! computes the same values and `wgate` is simply absent from the pin. The score buffer is
//! zeroed once at construction so the kernel reads finite values even on that arm.
//!
//! **The finish is the one place this arm is short of the reference.** V4.1 quantizes the
//! rotated latent to fp4 at block 16 with E4M3 scales; the kernels in this tree implement
//! fp8-e4m3 block 32 (and the indexer's fp4 block 32 with E8M0). The compressed cache is
//! runtime-only — its bytes are never compared with the checkpoint's — so the loop stays
//! self-consistent, but the cache's precision is this arm's deviation and the parity gate is
//! where it will show. The alternative was a second quantization ABI with no scored twin.

use crate::device::DeviceBuf;
use crate::v4::kvcompress::narrow_to_bf16;
use crate::v4::select::Extent;
use anyhow::{Result, ensure};
use rivoli_artifact::v41_config::V41TextConfig;
use rivoli_backend::abi::{CompFinish, CompGeom};
use rivoli_backend::{
    NULL_STREAM, launch_act_quant_f8_prefix, launch_gemm_bf16, launch_kv_compress_decode,
    launch_kv_compress_deposit, launch_kv_compress_prefill, launch_rmsnorm_batch,
    launch_rope_adjacent,
};

use super::geometry::KV_QUANT_BLOCK;

/// One compressor call's operands: the activation rows, the RMSNorm weight and the rotary
/// table. Bundled because the finish kernels take them as a set and the arity gate counts
/// every one.
#[derive(Clone, Copy)]
pub(super) struct CompCall {
    pub x: *const f32,
    pub norm: *const f32,
    pub freqs: *const f32,
}

/// The finish operands every emit hands the kernel.
fn comp_finish(call: CompCall, out: *mut f32) -> CompFinish {
    CompFinish {
        norm: call.norm,
        freqs: call.freqs,
        out,
    }
}

/// One KV-source layer's pooling state and narrowed weights.
pub(super) struct Compressor {
    geom: CompGeom,
    /// `[d, dim]` bf16 — the pin's f32 `wkv` narrowed to what `launch_gemm_bf16` indexes.
    w_kv: DeviceBuf,
    /// `[d, dim]` bf16 on the ratio > 1 sources, absent at ratio 1.
    w_gate: Option<DeviceBuf>,
    /// The two buffers of one feature are adjacent: `state_*` is the carry the deposit
    /// updates across calls, `proj_*` this call's rows out of the GEMM.
    state_kv: DeviceBuf,
    proj_kv: DeviceBuf,
    state_score: DeviceBuf,
    proj_score: DeviceBuf,
    /// `[max_blocks, d]` — where the emitted latents land before the caller places them.
    pub(super) blocks: DeviceBuf,
    /// `[ratio · d]` zeros: this checkpoint's `ape` was deleted, and the kernel's positional
    /// add must be the identity rather than a second table the artifact does not hold.
    ape: DeviceBuf,
    /// Per-row carry snapshots captured during a multi-row decode block (`rows > 1`): entry `t`
    /// holds `(state_kv, state_score)` immediately AFTER row `t` was deposited so a partial
    /// speculative acceptance (`hit < draft.len()`) rolls back to `t == hit` instead of losing
    /// the accepted prefix's deposits.
    row_snaps: Vec<CompSnapshot>,
    rows: usize,
    dim: usize,
}

/// A compressor's pooling carry, copied off the device: the state a rejected verify block
/// must roll back to.
pub struct CompSnapshot {
    kv: Vec<u8>,
    score: Vec<u8>,
}

impl CompSnapshot {
    /// The carry's two buffers, for a state that outlives the process.
    pub(super) fn parts(&self) -> [&[u8]; 2] {
        [&self.kv, &self.score]
    }

    /// A carry read back from [`Self::parts`]; [`Compressor::restore`] checks the sizes.
    pub(super) fn from_parts(kv: &[u8], score: &[u8]) -> Self {
        Self {
            kv: kv.to_vec(),
            score: score.to_vec(),
        }
    }
}
impl Compressor {
    pub(super) fn new(
        cfg: &V41TextConfig,
        w: &super::pin::CompressorWeights,
        ratio: usize,
        max_m: usize,
    ) -> Result<Self> {
        ensure!(ratio >= 1, "a compressor needs a ratio >= 1, got {ratio}");
        let d = cfg.head_dim;
        let rd = cfg.qk_rope_head_dim;
        let eps = cfg.rms_norm_eps as f32;
        let geom = CompGeom {
            ratio: ratio as i32,
            coff: 1,
            d: d as i32,
            cd: d as i32,
            ents: ratio as i32,
            rd: rd as i32,
            eps,
        };
        let f32s = |n: usize| DeviceBuf::new(n * size_of::<f32>());
        let mut c = Self {
            geom,
            w_kv: narrow_to_bf16(w.wkv, d * cfg.hidden_size)?,
            w_gate: w
                .wgate
                .map(|p| narrow_to_bf16(p, d * cfg.hidden_size))
                .transpose()?,
            state_kv: f32s(ratio * d)?,
            state_score: f32s(ratio * d)?,
            proj_kv: f32s(max_m * d)?,
            proj_score: f32s(max_m * d)?,
            blocks: f32s(max_m.div_ceil(ratio) * d)?,
            ape: f32s(ratio * d)?,
            row_snaps: Vec::new(),
            rows: max_m,
            dim: cfg.hidden_size,
        };
        c.reset()?;
        // The ratio-1 arm never writes `proj_score`; zero it once so the softmax over a
        // one-entry window reads finite values rather than `hipMalloc`'s contents.
        if c.w_gate.is_none() {
            // SAFETY: `proj_score` is `max_m * d` f32, allocated above, nothing in flight.
            unsafe {
                rivoli_backend::fill_u32(c.proj_score.ptr_mut(), 0, max_m * d * size_of::<f32>())?;
            }
        }
        Ok(c)
    }

    /// `kv_state` zeroed, `score_state` `-inf`; both state buffers and the positional table.
    pub(super) fn reset(&mut self) -> Result<()> {
        let bytes = self.geom.ents as usize * self.geom.cd as usize * size_of::<f32>();
        // SAFETY: both buffers are exactly that size; nothing is in flight.
        unsafe {
            rivoli_backend::fill_u32(self.state_kv.ptr_mut(), 0, bytes)?;
            rivoli_backend::fill_u32(
                self.state_score.ptr_mut(),
                f32::NEG_INFINITY.to_bits(),
                bytes,
            )?;
            rivoli_backend::fill_u32(self.ape.ptr_mut(), 0, self.ape_bytes())?;
        }
        Ok(())
    }

    fn ape_bytes(&self) -> usize {
        self.geom.ents as usize * self.geom.cd as usize * size_of::<f32>()
    }

    /// `Compressor.forward` for one call; returns the number of latents emitted.
    ///
    /// A zero return is the reference's own control flow and the state writes still happened:
    /// a group that has not closed yet deposits its rows and emits nothing.
    ///
    /// `snap_rows` keeps a carry snapshot after every row of a multi-row decode block. Only a
    /// verify block needs it (a rejection rolls back to an accepted row); a resumed prompt's
    /// suffix is many rows and nothing rolls it back, so per-row D2H there is pure cost.
    ///
    /// # Safety
    /// `call.x` is `at.seqlen · dim` live f32; `call.norm` is the compressor's `[d]` RMSNorm
    /// weight; `call.freqs` is this layer's rotary table; all outlive the null stream.
    pub(super) unsafe fn run(
        &mut self,
        call: CompCall,
        at: Extent,
        snap_rows: bool,
    ) -> Result<usize> {
        let rows = at.seqlen;
        ensure!(
            rows <= self.rows,
            "v4.1 compressor: {rows} rows into scratch sized for {}",
            self.rows
        );
        if self.geom.ratio == 1 {
            // SAFETY: forwarded from this function's contract.
            return unsafe { self.run_ratio_one(call, rows, at.start_pos) };
        }
        let ratio = self.geom.ratio as usize;
        if at.is_prefill() {
            // SAFETY: forwarded from this function's contract.
            unsafe { self.deposit(call.x, rows, at)? };
            let emitted = rows / ratio;
            if emitted > 0 {
                // SAFETY: `deposit` left the rows the emit reads in place.
                unsafe { self.finish_prefill(call, emitted)? };
            }
            return Ok(emitted);
        }
        // A decode block deposits and emits ONE ROW AT A TIME: the emit reads the carry
        // state that the next row's deposit overwrites, so batching the deposits would emit
        // every block from the last row's carry. For multi-row verify blocks, capture the
        // carry after each row so partial acceptance can restore to the exact accepted row.
        let mut emitted = 0;
        self.row_snaps.clear();
        for t in 0..rows {
            let pos = at.start_pos + t;
            let row = Extent {
                seqlen: 1,
                start_pos: pos,
            };
            // SAFETY: `call.x` is `rows · dim` live f32; row `t` starts at `t · dim`.
            let x = unsafe { call.x.add(t * self.dim) };
            // SAFETY: forwarded from this function's contract; one row at a time.
            unsafe { self.deposit(x, 1, row)? };
            if snap_rows && rows > 1 {
                self.row_snaps.push(self.snapshot()?);
            }
            if (pos + 1).is_multiple_of(ratio) {
                // SAFETY: the deposit above left this row's completed group in the carry.
                unsafe { self.finish_row(call, row, emitted)? };
                emitted += 1;
            }
        }
        Ok(emitted)
    }

    /// Ratio-1 plain projection: `quant(rope(norm(wkv(x))))` directly into `blocks`.
    ///
    /// `kv_compress_deposit` rejects `ratio <= 1` (`compress_guard` code 1001) because at
    /// ratio 1 there is no pooling window to carry; every input row emits one compressed row.
    ///
    /// # Safety
    /// `call` is as in [`Self::run`]; `rows <= self.rows`.
    unsafe fn run_ratio_one(&mut self, call: CompCall, rows: usize, pos0: usize) -> Result<usize> {
        let (d, rd) = (self.geom.d as usize, self.geom.rd as usize);
        let out = self.blocks.ptr_mut().cast::<f32>();
        // SAFETY: `blocks` is sized `max_m.div_ceil(1) * d = max_m * d`; `call` pointers
        // are the caller's contract; all launches serialize on `NULL_STREAM`.
        unsafe {
            launch_gemm_bf16(
                call.x,
                self.w_kv.ptr().cast(),
                out,
                rows,
                d,
                self.dim,
                NULL_STREAM,
            )?;
            launch_rmsnorm_batch(out, call.norm, rows, d, self.geom.eps, NULL_STREAM)?;
            launch_rope_adjacent(out, call.freqs, rows, d, rd, pos0, 1, false, NULL_STREAM)?;
            launch_act_quant_f8_prefix(out, out, rows, d, d, KV_QUANT_BLOCK, NULL_STREAM)?;
        }
        Ok(rows)
    }

    /// Both projections and the pooling deposit — everything before the emit decision.
    ///
    /// # Safety
    /// `x` is `rows · dim` live f32 and outlives the null stream; `rows <= self.rows`.
    unsafe fn deposit(&mut self, x: *const f32, rows: usize, at: Extent) -> Result<()> {
        let cd = self.geom.cd as usize;
        let ratio = self.geom.ratio as usize;
        let kv = self.proj_kv.ptr_mut().cast::<f32>();
        let score = self.proj_score.ptr_mut().cast::<f32>();
        // SAFETY: forwarded from this function's contract; `proj_*` are `rows * cd` and the
        // two state buffers are `ratio * cd` by construction.
        unsafe {
            launch_gemm_bf16(
                x,
                self.w_kv.ptr().cast(),
                kv,
                rows,
                cd,
                self.dim,
                NULL_STREAM,
            )?;
            if let Some(g) = &self.w_gate {
                launch_gemm_bf16(x, g.ptr().cast(), score, rows, cd, self.dim, NULL_STREAM)?;
            }
            launch_kv_compress_deposit(
                kv,
                score,
                self.ape.ptr().cast(),
                self.state_kv.ptr_mut().cast(),
                self.state_score.ptr_mut().cast(),
                &self.geom,
                rows,
                at.start_pos % ratio,
                NULL_STREAM,
            )
        }
    }

    /// The prefill emit: `emitted` latents out of the row scratch, then the fp8 finish.
    ///
    /// # Safety
    /// `call` is as in [`Self::run`]; `emitted > 0` and the rows it reads are deposited.
    unsafe fn finish_prefill(&mut self, call: CompCall, emitted: usize) -> Result<()> {
        let d = self.geom.d as usize;
        let out = self.blocks.ptr_mut().cast::<f32>();
        let fin = comp_finish(call, out);
        // SAFETY: `out` is `emitted * d` f32 (`blocks`' own sizing), and the finish's
        // pointers are the caller's contract.
        unsafe {
            launch_kv_compress_prefill(
                self.proj_kv.ptr().cast(),
                self.proj_score.ptr().cast(),
                self.ape.ptr().cast(),
                &fin,
                &self.geom,
                emitted,
                NULL_STREAM,
            )?;
            launch_act_quant_f8_prefix(out, out, emitted, d, d, KV_QUANT_BLOCK, NULL_STREAM)
        }
    }

    /// One decode row's emit: the carry state out to row `slot` of `blocks`, then its finish.
    ///
    /// # Safety
    /// `call` is as in [`Self::run`]; the row's deposit is complete and `slot` is inside
    /// `blocks`.
    unsafe fn finish_row(&mut self, call: CompCall, at: Extent, slot: usize) -> Result<()> {
        let d = self.geom.d as usize;
        // SAFETY: `blocks` holds `max_m · d` f32 and `slot < emitted <= max_m`.
        let out = unsafe { self.blocks.ptr_mut().cast::<f32>().add(slot * d) };
        let fin = comp_finish(call, out);
        let (kv, score) = (
            self.state_kv.ptr_mut().cast::<f32>(),
            self.state_score.ptr_mut().cast::<f32>(),
        );
        // SAFETY: the finish reads the carry `deposit` just wrote; `out` is one row.
        unsafe {
            launch_kv_compress_decode(kv, score, &fin, &self.geom, at.start_pos, NULL_STREAM)?;
            launch_act_quant_f8_prefix(out, out, 1, d, d, KV_QUANT_BLOCK, NULL_STREAM)
        }
    }

    /// Copy the pooling carry off the device, so a rejected verify block can roll back.
    ///
    /// The two state buffers are the only thing `run` mutates across calls. A ratio-1
    /// compressor carries nothing (its emit is a plain projection), so its snapshot is empty.
    pub(super) fn snapshot(&self) -> Result<CompSnapshot> {
        match self.geom.ratio {
            1 => Ok(CompSnapshot {
                kv: Vec::new(),
                score: Vec::new(),
            }),
            _ => Ok(CompSnapshot {
                kv: self.state_kv.copy_out()?,
                score: self.state_score.copy_out()?,
            }),
        }
    }

    /// Put the carry back to the state immediately after row `row` of the last multi-row
    /// decode block, so rejected suffix rows are discarded while accepted rows stay deposited.
    pub(super) fn restore_after_row(&mut self, row: usize) -> Result<()> {
        if self.geom.ratio == 1 {
            return Ok(());
        }
        let snap = self.row_snaps.get(row).ok_or_else(|| {
            anyhow::anyhow!(
                "compressor has {} row snapshots, cannot restore row {row}",
                self.row_snaps.len()
            )
        })?;
        self.state_kv.copy_in_at(0, &snap.kv)?;
        self.state_score.copy_in_at(0, &snap.score)
    }

    /// Put the carry back to `snap` (a ratio-1 compressor's empty snapshot is a no-op).
    /// Sizes are checked exactly: a stored state from another geometry must be refused, not
    /// written as a prefix of the carry.
    pub(super) fn restore(&mut self, snap: &CompSnapshot) -> Result<()> {
        let want = match self.geom.ratio {
            1 => [0, 0],
            _ => [self.state_kv.len(), self.state_score.len()],
        };
        ensure!(
            [snap.kv.len(), snap.score.len()] == want,
            "compressor carry of {:?} bytes, this compressor holds {want:?}",
            [snap.kv.len(), snap.score.len()]
        );
        if self.geom.ratio == 1 {
            return Ok(());
        }
        self.state_kv.copy_in_at(0, &snap.kv)?;
        self.state_score.copy_in_at(0, &snap.score)
    }
}
