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
    rows: usize,
    dim: usize,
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
    /// # Safety
    /// `call.x` is `at.query_rows() · dim` live f32; `call.norm` is the compressor's `[d]`
    /// RMSNorm weight; `call.freqs` is this layer's rotary table; all outlive the null stream.
    pub(super) unsafe fn run(&mut self, call: CompCall, at: Extent) -> Result<usize> {
        let rows = at.query_rows();
        ensure!(
            rows <= self.rows,
            "v4.1 compressor: {rows} rows into scratch sized for {}",
            self.rows
        );
        if self.geom.ratio == 1 {
            // SAFETY: forwarded from this function's contract.
            return unsafe { self.run_ratio_one(call, rows, at.start_pos) };
        }
        // SAFETY: forwarded from this function's contract.
        unsafe { self.deposit(call.x, rows, at)? };
        let ratio = self.geom.ratio as usize;
        let emitted = match at.is_prefill() {
            true => at.seqlen / ratio,
            false => usize::from((at.start_pos + 1).is_multiple_of(ratio)),
        };
        if emitted == 0 {
            return Ok(0);
        }
        // SAFETY: forwarded from this function's contract; `deposit` left the rows the emit
        // reads in place.
        unsafe { self.finish(call, at, emitted)? };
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

    /// The block emit: `emitted` latents out of the row scratch (prefill) or the carry state
    /// (decode), then the fp8 finish every cache holds.
    ///
    /// # Safety
    /// `call` is as in [`Self::run`]; `emitted > 0` and the rows it reads are deposited.
    unsafe fn finish(&mut self, call: CompCall, at: Extent, emitted: usize) -> Result<()> {
        let d = self.geom.d as usize;
        let out = self.blocks.ptr_mut().cast::<f32>();
        let fin = CompFinish {
            norm: call.norm,
            freqs: call.freqs,
            out,
        };
        // SAFETY: `out` is `emitted * d` f32 (`blocks`' own sizing), and the finish's
        // pointers are the caller's contract.
        unsafe {
            if at.is_prefill() {
                launch_kv_compress_prefill(
                    self.proj_kv.ptr().cast(),
                    self.proj_score.ptr().cast(),
                    self.ape.ptr().cast(),
                    &fin,
                    &self.geom,
                    emitted,
                    NULL_STREAM,
                )?;
            } else {
                let (kv, score) = (
                    self.state_kv.ptr_mut().cast::<f32>(),
                    self.state_score.ptr_mut().cast::<f32>(),
                );
                launch_kv_compress_decode(kv, score, &fin, &self.geom, at.start_pos, NULL_STREAM)?;
            }
            launch_act_quant_f8_prefix(out, out, emitted, d, d, KV_QUANT_BLOCK, NULL_STREAM)?;
        }
        Ok(())
    }
}
