//! Device-resident QSA execution (`QsaDeviceState`, `QsaDeviceWeights`) under `rocm`.
//!
//! Keeps K/V caches device-resident (`f32`, matching `launch_gqa_attend`), appends post-RoPE K
//! and raw V via stream-ordered D2D copy, attends directly in the dense regime, and gathers
//! contiguous runs of selected blocks + tail on device via `memcpy_dtod_async` in the sparse
//! regime (zero per-token K/V H2D traffic).

use super::super::forward::{CycleNorm, CycleRows, CycleShape, cycle_norm};
use super::super::indexer::{
    AppendSpan, BlockSelect, DeviceIndexerLayer, DeviceRopeSpan, IndexKeyRows, RopeSchedule,
    TileSelect, TokenSelection, check_contiguous_append, selection_from_blocks,
};
use super::{QSA_TILE_ROWS_MAX, QsaGeom};
use crate::device::{DeviceBuf, as_le_bytes};
use anyhow::{Result, ensure};
use rivoli_artifact::quant::read_f32;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    device_sync, launch_gemm_bf16, launch_gqa_attend, launch_gqa_selected_attend,
    launch_rmsnorm_centered_single, launch_rope_split_half_tile, launch_sigmoid_gate,
    launch_split_q_gate_rows, memcpy_dtod_async,
};

/// Resident device weight pointers for one QSA layer (`#[cfg(feature = "rocm")]`).
#[derive(Clone, Copy)]
pub struct QsaDeviceWeights {
    pub q_proj: *const u16,
    pub k_proj: *const u16,
    pub v_proj: *const u16,
    pub o_proj: *const u16,
    pub q_norm: *const f32,
    pub k_norm: *const f32,
    pub index_qk_proj: *const u16,
    pub idx_q_norm: *const f32,
    pub idx_k_norm_one_plus_w: *const f32,
}

/// Shared device helper: launch zero-centred RMSNorm in place over `heads` rows of `hd`.
unsafe fn rmsnorm_device_heads(
    buf: &mut DeviceBuf,
    w: *const f32,
    shape: (usize, usize, f32),
    stream: *mut std::ffi::c_void,
) -> Result<()> {
    let (heads, hd, eps) = shape;
    let base = buf.ptr_mut().cast::<f32>();
    for h in 0..heads {
        unsafe {
            let row = base.add(h * hd);
            launch_rmsnorm_centered_single(row, w, hd, eps, row, stream)?;
        }
    }
    Ok(())
}

/// Device I/O for one [`QsaDeviceState::step_token`] call: activations in, `o_proj` row out, and
/// the HIP stream they cross on.
///
/// # Safety
/// `x_dev` holds `hidden` readable f32, `out_dev` holds `hidden` writable f32 (non-aliasing),
/// and `stream` is null or a live HIP stream.
#[derive(Clone, Copy)]
pub struct QsaTokenIo {
    pub x_dev: *const f32,
    pub out_dev: *mut f32,
    pub stream: *mut std::ffi::c_void,
}

/// Device I/O for one [`QsaDeviceState::step_tile`] call. The pointer triple is [`QsaTokenIo`]'s;
/// the alias exists because the tile contract is stricter: `x_dev` is
/// `[rows][hidden]` and `out_dev` is `[rows][hidden]`, both row-major and contiguous (the
/// engine's chunk buffers are), and `stream` MUST be `NULL_STREAM` — the indexer's device top-k
/// and the split-half RoPE launcher both run on the null stream, so a non-null stream here would
/// race them against the tile's other launches.
///
/// # Safety
/// `x_dev` holds `rows * hidden` readable f32, `out_dev` holds `rows * hidden` writable f32
/// (non-aliasing), and `stream` is null.
pub type QsaTileIo = QsaTokenIo;

/// Resident weights and HIP stream for one internal device QSA stage: what every stage of a
/// token step shares once the activations have been chosen.
#[derive(Clone, Copy)]
struct QsaStageCtx {
    w: QsaDeviceWeights,
    stream: *mut std::ffi::c_void,
}

/// One tile's absolute start, height and stage context, threaded through every tile stage.
#[derive(Clone, Copy)]
struct TileStep {
    pos0: usize,
    rows: usize,
    ctx: QsaStageCtx,
}

impl TileStep {
    fn new(pos0: usize, rows: usize, call: &QsaTileCall) -> Self {
        let ctx = QsaStageCtx {
            w: call.weights,
            stream: call.io.stream,
        };
        Self { pos0, rows, ctx }
    }
}

/// Which per-head tile buffer a batched norm or RoPE stage targets.
#[derive(Clone, Copy)]
enum TileBuf {
    Q,
    K,
    IdxQ,
}

/// One query row's K/V source: the visible length, one row's bytes and the stream.
struct KvQuery {
    visible: usize,
    row_bytes: usize,
    stream: *mut std::ffi::c_void,
}

/// One query row's K/V source: the live cache or a gathered selection, plus its attended length.
struct KvSource {
    k: *const u8,
    v: *const u8,
    len: usize,
}

/// One GQA launch's operands. `tq = 1` is a decode row; `tq = rows` a dense tile.
struct AttendCall {
    q: *const f32,
    k: *const u8,
    v: *const u8,
    tq: usize,
    start_pos: usize,
    out: *mut f32,
    stream: *mut std::ffi::c_void,
}

impl AttendCall {
    /// A single-row launch over `source`: `tq = 1`, causal bound `source.len - 1`. The dense tile
    /// builds its own literal because its bound is the tile start, not one row's source length.
    fn row(q: *const f32, source: KvSource, out: *mut f32, stream: *mut std::ffi::c_void) -> Self {
        Self {
            q,
            k: source.k,
            v: source.v,
            tq: 1,
            start_pos: source.len - 1,
            out,
            stream,
        }
    }
}

/// One row-batched zero-centred RMSNorm's operands: the tile buffer, the layer's ONE shared
/// weight row and the flat-row shape.
struct NormTile<'a> {
    buf: &'a mut DeviceBuf,
    src: *const f32,
    rows: usize,
    heads: usize,
    width: usize,
    eps: f32,
    stream: *mut std::ffi::c_void,
}

/// One tile's RoPE operands.
struct RopeTile<'a> {
    buf: &'a mut DeviceBuf,
    rope: RopeSchedule,
    pos0: usize,
    rows: usize,
    heads: usize,
    hd: usize,
    stage: &'a mut Vec<u8>,
}

/// The per-call operands of [`QsaDeviceState::step_tile`]: resident weights and the tile's I/O.
///
/// Bundled so the method stays within the code-health gate's four-argument ceiling (which counts
/// `self`). Call sites build the literal directly; a constructor here would be an orphan in the
/// file's cohesion graph.
pub struct QsaTileCall {
    pub weights: QsaDeviceWeights,
    pub io: QsaTileIo,
}

/// One device buffer's RMSNorm/RoPE shape, constructed once instead of repeating tuple literals.
struct DeviceHeadNorm<'a> {
    buf: &'a mut DeviceBuf,
    weight: *const f32,
    shape: (usize, usize, f32),
}

impl<'a> DeviceHeadNorm<'a> {
    fn new(buf: &'a mut DeviceBuf, weight: *const f32, shape: (usize, usize, f32)) -> Self {
        Self { buf, weight, shape }
    }
}

/// Device-resident QSA state for one QSA layer (`LayerState::Qsa` under `rocm`).
pub struct QsaDeviceState {
    geom: QsaGeom,
    /// Device-resident K cache: `[max_ctx][n_kv_heads * head_dim]` f32 (post-norm, post-RoPE).
    k_cache_dev: DeviceBuf,
    /// Device-resident V cache: `[max_ctx][n_kv_heads * head_dim]` f32.
    v_cache_dev: DeviceBuf,
    /// Number of cached token rows in `k_cache_dev` / `v_cache_dev`.
    cached_len: usize,
    /// Gathered selected K/V rows for sparse `launch_gqa_attend`: `[max_sel][kv_w]` f32 each.
    k_sel_dev: DeviceBuf,
    v_sel_dev: DeviceBuf,
    q_proj_dev: DeviceBuf,
    q_dev: DeviceBuf,
    gate_dev: DeviceBuf,
    k_step_dev: DeviceBuf,
    v_step_dev: DeviceBuf,
    attn_out_dev: DeviceBuf,
    idx_qk_dev: DeviceBuf,
    indexer: DeviceIndexerLayer,
    host_stage: Vec<u8>,
    q_host: Vec<f32>,
    gate_host: Vec<f32>,
    // Tile-path scratch (`rows <= QSA_TILE_ROWS_MAX`), allocated once and never touched by
    // `step_token`. `q_proj_tile`/`q_tile`/`gate_tile`/`k_tile`/`v_tile`/`idx_q_tile`/
    // `idx_k_tile`/`attn_tile` are `[rows][width]`; `sel_blocks_dev` is `[rows][block_topk]`
    // u32. The tile norms read the layer's own weight row through
    // `rmsnorm_centered_cycle_rows`, so no replicated norm table is allocated.
    q_proj_tile: DeviceBuf,
    q_tile: DeviceBuf,
    gate_tile: DeviceBuf,
    k_tile: DeviceBuf,
    v_tile: DeviceBuf,
    attn_tile: DeviceBuf,
    idx_q_tile: DeviceBuf,
    idx_k_tile: DeviceBuf,
    sel_blocks_dev: DeviceBuf,
    sel_blocks_host: Vec<u8>,
}

impl QsaDeviceState {
    /// Allocate device buffers and persistent caches for one QSA layer.
    pub fn new(geom: QsaGeom) -> Result<Self> {
        let f32_b = size_of::<f32>();
        let max_ctx = geom.rope().max_ctx();
        let max_sel = geom.indexer.max_selected_tokens();
        let kv_w = geom.kv_width();
        let out_w = geom.out_width();
        let tile = QSA_TILE_ROWS_MAX;
        Ok(Self {
            geom,
            k_cache_dev: DeviceBuf::new(max_ctx * kv_w * f32_b)?,
            v_cache_dev: DeviceBuf::new(max_ctx * kv_w * f32_b)?,
            cached_len: 0,
            k_sel_dev: DeviceBuf::new(max_sel * kv_w * f32_b)?,
            v_sel_dev: DeviceBuf::new(max_sel * kv_w * f32_b)?,
            q_proj_dev: DeviceBuf::new(geom.q_proj_width() * f32_b)?,
            q_dev: DeviceBuf::new(out_w * f32_b)?,
            gate_dev: DeviceBuf::new(out_w * f32_b)?,
            k_step_dev: DeviceBuf::new(kv_w * f32_b)?,
            v_step_dev: DeviceBuf::new(kv_w * f32_b)?,
            attn_out_dev: DeviceBuf::new(out_w * f32_b)?,
            idx_qk_dev: DeviceBuf::new(geom.indexer.qk_width() * f32_b)?,
            indexer: DeviceIndexerLayer::new(geom.indexer)?,
            host_stage: Vec::new(),
            q_host: vec![0.0f32; out_w],
            gate_host: vec![0.0f32; out_w],
            q_proj_tile: DeviceBuf::new(tile * geom.q_proj_width() * f32_b)?,
            q_tile: DeviceBuf::new(tile * out_w * f32_b)?,
            gate_tile: DeviceBuf::new(tile * out_w * f32_b)?,
            k_tile: DeviceBuf::new(tile * kv_w * f32_b)?,
            v_tile: DeviceBuf::new(tile * kv_w * f32_b)?,
            attn_tile: DeviceBuf::new(tile * out_w * f32_b)?,
            idx_q_tile: DeviceBuf::new(tile * geom.indexer.q_width() * f32_b)?,
            idx_k_tile: DeviceBuf::new(tile * geom.indexer.k_width() * f32_b)?,
            sel_blocks_dev: DeviceBuf::new(tile * geom.indexer.block_topk * size_of::<u32>())?,
            sel_blocks_host: Vec::new(),
        })
    }

    /// Reset sequence state without reallocating device buffers.
    pub fn reset(&mut self) {
        self.indexer.index.reset();
        self.cached_len = 0;
    }

    /// Drop the cached rows from `len` on: the next append overwrites them.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        self.indexer.index.truncate(len)?;
        self.cached_len = len;
        Ok(())
    }

    /// Number of token rows appended to the device K/V caches.
    pub fn cached_len(&self) -> usize {
        self.cached_len
    }

    /// DIAGNOSTIC: copy the `cached_len` cached K and V rows back as little-endian bytes.
    ///
    /// Not on any hot path — the tile differential gate reads the caches through it. The copy is
    /// a blocking D2H, so it joins the stream like [`DeviceBuf::copy_out_prefix`].
    pub fn copy_cached_kv(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        let len = self.cached_len * self.geom.kv_width() * size_of::<f32>();
        let mut k = Vec::new();
        let mut v = Vec::new();
        self.k_cache_dev.copy_out_prefix(&mut k, len)?;
        self.v_cache_dev.copy_out_prefix(&mut v, len)?;
        Ok((k, v))
    }

    /// DIAGNOSTIC: the last [`Self::step_tile`]'s gated attention rows, `[rows][out_width]` as
    /// little-endian bytes. Blocking D2H, as [`Self::copy_cached_kv`].
    pub fn copy_last_tile_attn(&self, rows: usize) -> Result<Vec<u8>> {
        ensure!(
            rows <= QSA_TILE_ROWS_MAX,
            "QSA diagnostic: {rows} rows exceeds the {QSA_TILE_ROWS_MAX}-row tile"
        );
        let mut out = Vec::new();
        self.attn_tile
            .copy_out_prefix(&mut out, rows * self.geom.out_width() * size_of::<f32>())?;
        Ok(out)
    }

    /// DIAGNOSTIC: the last [`Self::step_token`]'s gated attention row, `[out_width]` as
    /// little-endian bytes. Blocking D2H, as [`Self::copy_cached_kv`].
    pub fn copy_last_token_attn(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.attn_out_dev
            .copy_out_prefix(&mut out, self.geom.out_width() * size_of::<f32>())?;
        Ok(out)
    }

    /// Contiguous-append guard shared by the token and tile paths.
    fn check_append(&self, who: &str, pos: usize, rows: usize) -> Result<()> {
        check_contiguous_append(
            who,
            AppendSpan::at(self.geom.rope(), pos, rows, self.cached_len),
        )
    }

    /// The K/V source and attended length for one query row: the live cache up to `visible` when
    /// the row is dense, else the gathered selection.
    fn kv_source_for(&mut self, sel: &TokenSelection, query: KvQuery) -> Result<KvSource> {
        if sel.is_dense {
            return Ok(KvSource {
                k: self.k_cache_dev.ptr(),
                v: self.v_cache_dev.ptr(),
                len: query.visible,
            });
        }
        self.gather_selected_kv_dtod(&sel.tokens, query.row_bytes, query.stream)?;
        Ok(KvSource {
            k: self.k_sel_dev.ptr(),
            v: self.v_sel_dev.ptr(),
            len: sel.tokens.len(),
        })
    }

    /// The one GQA launch both attend paths use: `tq = 1` is a decode row, `tq = rows` a dense
    /// tile (the kernel derives each row's causal bound from `start_pos + row`).
    unsafe fn attend_launch(&self, call: AttendCall) -> Result<()> {
        let g = self.geom;
        unsafe {
            launch_gqa_attend(
                call.q,
                call.k.cast(),
                call.v.cast(),
                g.n_heads,
                g.n_kv_heads,
                g.head_dim,
                call.tq,
                call.start_pos,
                0,
                0,
                g.attn_scale,
                call.out,
                call.stream,
            )
        }
    }

    /// Execute one token on device, writing the `o_proj` output (`hidden` f32) into `io.out_dev`.
    ///
    /// # Safety
    /// `io` is live as documented on [`QsaTokenIo`] and all pointers in `w` are live device
    /// weights at their documented shapes.
    pub unsafe fn step_token(
        &mut self,
        pos: usize,
        w: QsaDeviceWeights,
        io: QsaTokenIo,
    ) -> Result<TokenSelection> {
        let ctx = QsaStageCtx {
            w,
            stream: io.stream,
        };
        self.check_append("QsaDeviceState::step_token", pos, 1)?;

        unsafe { self.project_and_split_qkv(io.x_dev, ctx)? };
        unsafe { self.norm_rope_and_append_kv(pos, ctx)? };
        let sel = unsafe { self.ingest_and_select(pos, ctx)? };
        unsafe { self.attend_and_project_out(&sel, io.out_dev, ctx)? };
        Ok(sel)
    }

    /// Execute a tile of `rows` consecutive positions on device, writing `rows` `o_proj` rows into
    /// `io.out_dev` and returning each row's selection.
    ///
    /// This is the prefill form of [`Self::step_token`]: `rows` sequential `step_token` calls with
    /// the projections, the split, the norms, the `o_proj` and the sigmoid gate batched over the
    /// tile, and the KV append and indexer ingest stream-ordered per row. Every per-row result —
    /// KV bytes, block completion, selection, attention and `o_proj` — is the sequential one bit
    /// for bit; the differential gate `tests/qwen_qsa_tile.rs` scores that claim.
    ///
    /// Every tile attends in ONE `launch_gqa_selected_attend` launch: each row expands its own
    /// selected complete blocks and causal tail, so a row never reads a later row's KV even though
    /// the whole tile is already appended. No per-row KV gather or attention launch is needed;
    /// the only joins are the indexer's one id readback and the YaRN block-key round trip.
    ///
    /// # Safety
    /// `io` is live as documented on [`QsaTileIo`] and all pointers in `w` are live device
    /// weights at their documented shapes.
    pub unsafe fn step_tile(
        &mut self,
        pos0: usize,
        rows: usize,
        call: QsaTileCall,
    ) -> Result<Vec<TokenSelection>> {
        ensure!(
            (1..=QSA_TILE_ROWS_MAX).contains(&rows),
            "QsaDeviceState::step_tile: rows {rows} outside 1..={QSA_TILE_ROWS_MAX}"
        );
        ensure!(
            call.io.stream.is_null(),
            "QsaDeviceState::step_tile: the indexer top-k and split-half RoPE launchers run on \
             the null stream; pass NULL_STREAM"
        );
        let step = TileStep::new(pos0, rows, &call);
        // SAFETY: the caller's contract, with `rows` and the stream checked above.
        unsafe {
            let counts = self.run_tile(step, call.io)?;
            self.read_selections(step, &counts)
        }
    }

    /// [`Self::step_tile`] without reading the selections back: the decode step, which has no use
    /// for them and would stall the device to get them.
    ///
    /// # Safety
    /// [`Self::step_tile`]'s, with `io.stream` null.
    pub unsafe fn step_rows(&mut self, pos: usize, rows: usize, call: QsaTileCall) -> Result<()> {
        // SAFETY: forwarded.
        unsafe {
            self.run_tile(TileStep::new(pos, rows, &call), call.io)
                .map(drop)
        }
    }

    /// The tile's launches, returning each row's selected-block count.
    unsafe fn run_tile(&mut self, step: TileStep, io: QsaTileIo) -> Result<Vec<usize>> {
        self.check_append("QsaDeviceState::step_tile", step.pos0, step.rows)?;
        unsafe { self.project_tile(io.x_dev, step)? };
        unsafe { self.split_norm_tile(step)? };
        self.rope_tile(step)?;
        unsafe { self.append_tile_kv(step)? };
        let counts = unsafe { self.select_tile(step)? };
        unsafe { self.attend_tile(step, io.out_dev)? };
        Ok(counts)
    }

    /// The tile's five projections, one row-batched GEMM each.
    ///
    /// The fused indexer weight is `[idx_q rows | idx_k rows]`, so its two halves are two GEMMs
    /// over the same activation: `launch_gemm_bf16` computes each output row independently,
    /// so splitting `n` cannot move a bit. Keeping them apart is what lets the q half be normed
    /// and rotated in place while the k half is ingested raw.
    unsafe fn project_tile(&mut self, x_dev: *const f32, step: TileStep) -> Result<()> {
        let (sw, hid) = (self.geom.step_widths(), self.geom.hidden);
        let q_dst = self.q_proj_tile.ptr_mut().cast();
        let k_dst = self.k_tile.ptr_mut().cast();
        let v_dst = self.v_tile.ptr_mut().cast();
        let iq_dst = self.idx_q_tile.ptr_mut().cast();
        let ik_dst = self.idx_k_tile.ptr_mut().cast();
        let ik_weight = unsafe { step.ctx.w.index_qk_proj.add(sw.idx_q_w * hid) };
        let projs: [(*const u16, *mut f32, usize); 5] = [
            (step.ctx.w.q_proj, q_dst, sw.q_w),
            (step.ctx.w.k_proj, k_dst, sw.kv_w),
            (step.ctx.w.v_proj, v_dst, sw.kv_w),
            (step.ctx.w.index_qk_proj, iq_dst, sw.idx_q_w),
            (ik_weight, ik_dst, sw.idx_k_w),
        ];
        for (weight, dst, out_dim) in projs {
            unsafe {
                launch_gemm_bf16(x_dev, weight, dst, step.rows, out_dim, hid, step.ctx.stream)?;
            }
        }
        Ok(())
    }

    /// Per-head Q/gate split and the three norms for the whole tile.
    unsafe fn split_norm_tile(&mut self, step: TileStep) -> Result<()> {
        let (g, stream) = (self.geom, step.ctx.stream);
        let q_proj = self.q_proj_tile.ptr();
        let q_out = self.q_tile.ptr_mut();
        let gate_out = self.gate_tile.ptr_mut();
        unsafe {
            launch_split_q_gate_rows(
                q_proj.cast(),
                q_out.cast(),
                gate_out.cast(),
                step.rows,
                g.n_heads,
                g.head_dim,
                stream,
            )?;
        }
        for which in [TileBuf::Q, TileBuf::K, TileBuf::IdxQ] {
            self.norm_one(which, step)?;
        }
        Ok(())
    }

    /// One tile buffer's row-batched norm, with the layer's ONE shared weight row.
    fn norm_one(&mut self, which: TileBuf, step: TileStep) -> Result<()> {
        let (g, stream) = (self.geom, step.ctx.stream);
        let (buf, src, rows, heads, width, eps) = match which {
            TileBuf::Q => (
                &mut self.q_tile,
                step.ctx.w.q_norm,
                step.rows,
                g.n_heads,
                g.head_dim,
                g.norm_eps,
            ),
            TileBuf::K => (
                &mut self.k_tile,
                step.ctx.w.k_norm,
                step.rows,
                g.n_kv_heads,
                g.head_dim,
                g.norm_eps,
            ),
            TileBuf::IdxQ => (
                &mut self.idx_q_tile,
                step.ctx.w.idx_q_norm,
                step.rows,
                g.indexer.n_heads,
                g.indexer.head_dim,
                g.indexer.norm_eps,
            ),
        };
        Self::norm_tile_rows(NormTile {
            buf,
            src,
            rows,
            heads,
            width,
            eps,
            stream,
        })
    }

    /// RoPE over the tile's q, k and indexer-q buffers.
    ///
    /// A token's heads share one position, so batching is per head across tokens: the row-wise
    /// kernel's `pos0 + row` is then exactly the sequential token schedule.
    fn rope_tile(&mut self, step: TileStep) -> Result<()> {
        for which in [TileBuf::Q, TileBuf::K, TileBuf::IdxQ] {
            self.rope_one(which, step)?;
        }
        Ok(())
    }

    /// One tile buffer's RoPE, at the tile's per-token positions.
    fn rope_one(&mut self, which: TileBuf, step: TileStep) -> Result<()> {
        let g = self.geom;
        let (buf, heads, hd) = match which {
            TileBuf::Q => (&mut self.q_tile, g.n_heads, g.head_dim),
            TileBuf::K => (&mut self.k_tile, g.n_kv_heads, g.head_dim),
            TileBuf::IdxQ => (&mut self.idx_q_tile, g.indexer.n_heads, g.indexer.head_dim),
        };
        Self::rope_tile_rows(RopeTile {
            buf,
            rope: g.rope(),
            pos0: step.pos0,
            rows: step.rows,
            heads,
            hd,
            stage: &mut self.host_stage,
        })
    }

    /// One row-batched zero-centred RMSNorm over `rows * heads` flat rows, in place.
    ///
    /// The weight is ONE `width` row, cycled for every flat row (`n_r = 1`); the replication
    /// this replaced materialised it `rows * heads` times with a D2H + H2D copy at the start
    /// of every prefill.
    fn norm_tile_rows(tile: NormTile<'_>) -> Result<()> {
        let rows = tile.rows * tile.heads;
        let x = tile.buf.ptr().cast();
        let y = tile.buf.ptr_mut().cast();
        unsafe {
            cycle_norm(CycleNorm::new(
                CycleRows {
                    x,
                    w: tile.src,
                    y,
                    stream: tile.stream,
                },
                CycleShape {
                    rows,
                    n: tile.width,
                    n_r: 1,
                    eps: tile.eps,
                },
            ))
        }
    }

    /// Partial split-half RoPE over `rows` tokens of `heads` rows each.
    ///
    /// `Default` is ONE launch over the whole `[rows][heads][head_dim]` tile:
    /// `rope_split_half_tile` flattens `rows · heads` blocks and derives `(token, head)` from
    /// the flat id, so the position is `pos0 + token` and the head offset is `head · head_dim`
    /// — the per-head loop this replaced needed one dispatch per head, 22 for an 8-row tile.
    /// `Yarn` is a host transform, so the whole tile makes ONE round trip instead of one per
    /// row; each row's arithmetic is [`RopeSchedule::apply_heads_in_place`]'s, unchanged.
    fn rope_tile_rows(tile: RopeTile<'_>) -> Result<()> {
        let row_len = tile.heads * tile.hd;
        match tile.rope {
            RopeSchedule::Yarn { .. } => {
                let bytes = tile.rows * row_len * size_of::<f32>();
                unsafe { DeviceBuf::copy_out_raw(tile.buf.ptr(), bytes, tile.stage)? };
                let mut vals = read_f32(tile.stage);
                for r in 0..tile.rows {
                    let at = r * row_len;
                    tile.rope.apply_heads_in_place(
                        &mut vals[at..at + row_len],
                        tile.hd,
                        tile.pos0 + r,
                    )?;
                }
                tile.buf.copy_in_at(0, as_le_bytes(&vals))
            }
            RopeSchedule::Default {
                rotary_dim, theta, ..
            } => unsafe {
                launch_rope_split_half_tile(
                    tile.buf.ptr_mut().cast(),
                    theta,
                    tile.heads,
                    tile.hd,
                    tile.rows,
                    row_len,
                    tile.pos0,
                    rotary_dim,
                    NULL_STREAM,
                )
            },
        }
    }

    /// Append the tile's post-RoPE K and raw V, then ingest its raw indexer keys.
    unsafe fn append_tile_kv(&mut self, step: TileStep) -> Result<()> {
        let geom = self.geom;
        let row_bytes = geom.kv_width() * size_of::<f32>();
        let bytes = step.rows * row_bytes;
        let off = step.pos0 * row_bytes;
        let k_dst = self.k_cache_dev.ptr_mut();
        let k_src = self.k_tile.ptr();
        unsafe { memcpy_dtod_async(k_dst.add(off), k_src, bytes, step.ctx.stream)? };
        let v_dst = self.v_cache_dev.ptr_mut();
        let v_src = self.v_tile.ptr();
        unsafe { memcpy_dtod_async(v_dst.add(off), v_src, bytes, step.ctx.stream)? };
        let ik = self.idx_k_tile.ptr().cast();
        unsafe {
            self.indexer.ingest_key_rows(IndexKeyRows {
                pos0: step.pos0,
                rows: step.rows,
                k_rows: ik,
                k_row_stride: geom.indexer.k_width(),
                k_norm_one_plus_w: step.ctx.w.idx_k_norm_one_plus_w,
                stream: step.ctx.stream,
            })?;
        }
        self.cached_len += step.rows;
        Ok(())
    }

    /// Score the whole tile in ONE launch, select each row's blocks against its OWN
    /// complete-block count with the device top-k. Returns the counts.
    unsafe fn select_tile(&mut self, step: TileStep) -> Result<Vec<usize>> {
        let first = BlockSelect {
            pos: step.pos0,
            q: self.idx_q_tile.ptr().cast(),
            blocks: self.sel_blocks_dev.ptr_mut().cast(),
            stream: step.ctx.stream,
        };
        unsafe {
            self.indexer.select_blocks_for_tile(TileSelect {
                first,
                rows: step.rows,
            })
        }
    }

    /// Join, then read the tile's ascending block ids back once.
    fn read_selections(&mut self, step: TileStep, counts: &[usize]) -> Result<Vec<TokenSelection>> {
        let (g, k) = (self.geom, self.geom.indexer.block_topk);
        device_sync()?;
        let bytes = step.rows * k * size_of::<u32>();
        self.sel_blocks_dev
            .copy_out_prefix(&mut self.sel_blocks_host, bytes)?;
        let ids: Vec<u32> = self
            .sel_blocks_host
            .chunks_exact(size_of::<u32>())
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut sels = Vec::with_capacity(step.rows);
        for (r, &count) in counts.iter().enumerate() {
            sels.push(selection_from_blocks(
                g.indexer,
                step.pos0 + r,
                &ids[r * k..r * k + count],
            )?);
        }
        Ok(sels)
    }

    /// Attend the tile and project the gated output.
    unsafe fn attend_tile(&mut self, step: TileStep, out_dev: *mut f32) -> Result<()> {
        let (g, sw) = (self.geom, self.geom.step_widths());
        unsafe {
            launch_gqa_selected_attend(
                self.q_tile.ptr().cast(),
                self.k_cache_dev.ptr().cast(),
                self.v_cache_dev.ptr().cast(),
                self.sel_blocks_dev.ptr().cast(),
                g.n_heads,
                g.n_kv_heads,
                g.head_dim,
                step.rows,
                step.pos0,
                g.indexer.compress_ratio,
                g.indexer.block_topk,
                g.attn_scale,
                self.attn_tile.ptr_mut().cast(),
                step.ctx.stream,
            )?;
        }
        let gate = self.gate_tile.ptr();
        let attn = self.attn_tile.ptr_mut();
        unsafe {
            launch_sigmoid_gate(
                attn.cast(),
                gate.cast(),
                step.rows * sw.out_w,
                step.ctx.stream,
            )?;
        }
        let attn = self.attn_tile.ptr();
        unsafe {
            launch_gemm_bf16(
                attn.cast(),
                step.ctx.w.o_proj,
                out_dev,
                step.rows,
                g.hidden,
                sw.out_w,
                step.ctx.stream,
            )
        }
    }

    unsafe fn project_and_split_qkv(&mut self, x_dev: *const f32, ctx: QsaStageCtx) -> Result<()> {
        let g = self.geom;
        let sw = g.step_widths();
        let projs: [(*const u16, *mut f32, usize); 4] = [
            (ctx.w.q_proj, self.q_proj_dev.ptr_mut().cast(), sw.q_w),
            (ctx.w.k_proj, self.k_step_dev.ptr_mut().cast(), sw.kv_w),
            (ctx.w.v_proj, self.v_step_dev.ptr_mut().cast(), sw.kv_w),
            (
                ctx.w.index_qk_proj,
                self.idx_qk_dev.ptr_mut().cast(),
                sw.idx_qk_w,
            ),
        ];
        for (weight, dst, out_dim) in projs {
            unsafe { launch_gemm_bf16(x_dev, weight, dst, 1, out_dim, g.hidden, ctx.stream)? };
        }
        device_sync()?;
        self.q_proj_dev.copy_out_into(&mut self.host_stage)?;
        let qp = read_f32(&self.host_stage);
        g.split_q_and_gate_per_head(&qp, &mut self.q_host, &mut self.gate_host)?;
        self.q_dev.copy_in_at(0, as_le_bytes(&self.q_host))?;
        self.gate_dev.copy_in_at(0, as_le_bytes(&self.gate_host))
    }

    unsafe fn norm_rope_and_append_kv(&mut self, pos: usize, ctx: QsaStageCtx) -> Result<()> {
        let g = self.geom;
        let sw = g.step_widths();
        let rope = g.rope();
        let heads_spec = [
            DeviceHeadNorm::new(
                &mut self.q_dev,
                ctx.w.q_norm,
                (g.n_heads, g.head_dim, g.norm_eps),
            ),
            DeviceHeadNorm::new(
                &mut self.k_step_dev,
                ctx.w.k_norm,
                (g.n_kv_heads, g.head_dim, g.norm_eps),
            ),
            DeviceHeadNorm::new(
                &mut self.idx_qk_dev,
                ctx.w.idx_q_norm,
                (g.indexer.n_heads, g.indexer.head_dim, g.indexer.norm_eps),
            ),
        ];
        for DeviceHeadNorm {
            buf,
            weight,
            shape: (heads, hd, eps),
        } in heads_spec
        {
            unsafe { rmsnorm_device_heads(buf, weight, (heads, hd, eps), ctx.stream)? };
            device_sync()?;
            unsafe {
                rope.apply_device_heads_at(
                    buf,
                    DeviceRopeSpan {
                        base_off_bytes: 0,
                        heads,
                        head_dim: hd,
                        pos,
                    },
                    &mut self.host_stage,
                )?;
            }
        }
        device_sync()?;
        let row_bytes = sw.kv_w * size_of::<f32>();
        let kv_off = pos * row_bytes;
        unsafe {
            memcpy_dtod_async(
                self.k_cache_dev.ptr_mut().add(kv_off),
                self.k_step_dev.ptr(),
                row_bytes,
                ctx.stream,
            )?;
            memcpy_dtod_async(
                self.v_cache_dev.ptr_mut().add(kv_off),
                self.v_step_dev.ptr(),
                row_bytes,
                ctx.stream,
            )?;
        }
        self.cached_len += 1;
        device_sync()
    }

    unsafe fn ingest_and_select(&mut self, pos: usize, ctx: QsaStageCtx) -> Result<TokenSelection> {
        let sw = self.geom.step_widths();
        unsafe {
            let ik_ptr = self.idx_qk_dev.ptr().add(sw.idx_q_w * size_of::<f32>());
            DeviceBuf::copy_out_raw(ik_ptr, sw.idx_k_w * size_of::<f32>(), &mut self.host_stage)?;
            self.indexer.ingest_key_row(
                pos,
                &self.host_stage,
                (ctx.w.idx_k_norm_one_plus_w, ctx.stream),
            )?;
            self.indexer
                .select_for_query(pos, self.idx_qk_dev.ptr().cast(), ctx.stream)
        }
    }

    unsafe fn attend_and_project_out(
        &mut self,
        sel: &TokenSelection,
        out_dev: *mut f32,
        ctx: QsaStageCtx,
    ) -> Result<()> {
        let stream = ctx.stream;
        let g = self.geom;
        let sw = g.step_widths();
        let row_bytes = sw.kv_w * size_of::<f32>();
        // `norm_rope_and_append_kv` has already appended this token, so `cached_len` is `pos + 1`.
        let query = KvQuery {
            visible: self.cached_len,
            row_bytes,
            stream,
        };
        let source = self.kv_source_for(sel, query)?;
        let q = self.q_dev.ptr().cast();
        let out = self.attn_out_dev.ptr_mut().cast();
        let call = AttendCall::row(q, source, out, stream);
        unsafe { self.attend_launch(call)? };
        let attn = self.attn_out_dev.ptr_mut().cast();
        let gate = self.gate_dev.ptr().cast();
        unsafe { launch_sigmoid_gate(attn, gate, sw.out_w, stream)? };
        let attn = self.attn_out_dev.ptr().cast();
        unsafe { launch_gemm_bf16(attn, ctx.w.o_proj, out_dev, 1, g.hidden, sw.out_w, stream) }
    }

    /// Coalesce contiguous token runs in `selected` and gather K/V rows on device via
    /// `memcpy_dtod_async` into `k_sel_dev` / `v_sel_dev`.
    fn gather_selected_kv_dtod(
        &mut self,
        selected: &[usize],
        row_bytes: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        let max_sel = self.geom.indexer.max_selected_tokens();
        ensure!(
            !selected.is_empty() && selected.len() <= max_sel,
            "QsaDeviceState gather: selected len {} outside 1..={max_sel}",
            selected.len()
        );
        let mut dst_row = 0usize;
        let mut i = 0usize;
        while i < selected.len() {
            let start_tok = selected[i];
            let mut run = 1usize;
            while i + run < selected.len() && selected[i + run] == start_tok + run {
                run += 1;
            }
            ensure!(
                start_tok + run <= self.cached_len,
                "QsaDeviceState gather: run {}..{} exceeds cached_len {}",
                start_tok,
                start_tok + run,
                self.cached_len
            );
            let bytes = run * row_bytes;
            let src_off = start_tok * row_bytes;
            let dst_off = dst_row * row_bytes;
            // SAFETY: `start_tok + run <= cached_len <= max_ctx` and `dst_row + run <= max_sel`;
            // `k_cache_dev`/`v_cache_dev` and `k_sel_dev`/`v_sel_dev` are distinct allocations.
            unsafe {
                memcpy_dtod_async(
                    self.k_sel_dev.ptr_mut().add(dst_off),
                    self.k_cache_dev.ptr().add(src_off),
                    bytes,
                    stream,
                )?;
                memcpy_dtod_async(
                    self.v_sel_dev.ptr_mut().add(dst_off),
                    self.v_cache_dev.ptr().add(src_off),
                    bytes,
                    stream,
                )?;
            }
            dst_row += run;
            i += run;
        }
        Ok(())
    }
}
