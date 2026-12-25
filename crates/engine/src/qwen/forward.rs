//! The Qwen3.8-Flash-Next forward pass: 48 layers as `12 × (3 × GatedDeltaNet + 1 × QSA)`,
//! 4-wide Gated Residual hyper-connections, PLE n-gram injection at layer 1, FP8 block-128 MoE
//! on every layer, and the final 4→1 `hyper_connection_mixer` + `lm_head` (no `model.norm`).

use super::engine::{LayerState, PrefillBufs, QwenEngine};
use super::gdn;
use super::gdn::{GdnState, GdnWeights};
use super::geometry::{Dims, PREFILL_ROWS};
use super::pin::{AttnWeights, FinalMixerWeights, GatedResidualWeights};
use super::qsa::{QsaTileCall, QsaTileIo};
use crate::resident::{Bf16Weight, bproj_rows};
use anyhow::{Result, bail};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    HeadCount, HeadDim, fill_u32, launch_gated_residual_collapse_rows_f32,
    launch_gated_residual_write_rows, launch_rmsnorm_centered_cycle_rows,
    launch_rmsnorm_gate_heads_f32, launch_sigmoid_scale_f32, launch_silu_scaled_f32, launch_swiglu,
};

/// One row tile of a chunk: its first row and its row count.
#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub(super) t0: usize,
    pub(super) rows: usize,
}

impl Tile {
    /// The tile starting at `t0` inside an `n`-row chunk, clipped to [`PREFILL_ROWS`].
    pub(super) fn at(t0: usize, n: usize) -> Self {
        Self {
            t0,
            rows: PREFILL_ROWS.min(n - t0),
        }
    }
}

/// A row-wise kernel's input and output device rows (the same buffer for an in-place pass).
#[derive(Clone, Copy)]
pub(super) struct RowsIo {
    pub src: *const u8,
    pub dst: *mut u8,
}

pub(super) struct CycleNorm {
    pub x: *const f32,
    pub w: *const f32,
    pub y: *mut f32,
    pub rows: usize,
    pub n: usize,
    pub n_r: usize,
    pub eps: f32,
    pub stream: *mut std::ffi::c_void,
}

/// The three device buffers and the stream one cycle-norm pass moves between.
pub(super) struct CycleRows {
    pub x: *const f32,
    pub w: *const f32,
    pub y: *mut f32,
    pub stream: *mut std::ffi::c_void,
}

/// A cycle-norm pass's flat row count, row width, weight-cycle period, and epsilon.
pub(super) struct CycleShape {
    pub rows: usize,
    pub n: usize,
    pub n_r: usize,
    pub eps: f32,
}

impl CycleNorm {
    pub fn new(rows: CycleRows, shape: CycleShape) -> Self {
        Self {
            x: rows.x,
            w: rows.w,
            y: rows.y,
            rows: shape.rows,
            n: shape.n,
            n_r: shape.n_r,
            eps: shape.eps,
            stream: rows.stream,
        }
    }

    pub fn run(self) -> Result<()> {
        unsafe { cycle_norm(self) }
    }
}

pub(super) unsafe fn cycle_norm(c: CycleNorm) -> Result<()> {
    unsafe {
        launch_rmsnorm_centered_cycle_rows(c.x, c.w, c.y, c.rows, c.n, c.n_r, c.eps, c.stream)
    }
}

impl QwenEngine<'_> {
    /// One branch norm over a tile: `rows · hc_count` rows of `hidden`, flat row `r·hc + b`
    /// reading branch `b` of the `hc_stream`-wide concatenation through the cycle kernel, so no
    /// per-row weight copy is needed.
    pub(super) fn branch_norm(&self, w: *const f32, io: RowsIo, rows: usize) -> Result<()> {
        let (hc, hid) = (self.d.hc_count, self.d.hidden);
        let eps = self.cfg.rms_norm_eps as f32;
        // SAFETY: `io.src`/`io.dst` hold `rows · hc_count` live `hidden`-wide rows (`dst` may
        // alias `src`), and `w` is the `hc_stream`-wide concatenation the cycle indexes.
        CycleNorm::new(
            CycleRows {
                x: io.src.cast(),
                w,
                y: io.dst.cast(),
                stream: NULL_STREAM,
            },
            CycleShape {
                rows: rows * hc,
                n: hid,
                n_r: hc,
                eps,
            },
        )
        .run()
    }

    /// Close a head pass — a decode step's or the prompt's last row in [`Self::head_tail_chunk`]:
    /// one `Head` lap from `t`, and the logits are now readable.
    pub(super) fn head_done(&mut self, t: std::time::Instant) {
        self.prof.lap(crate::telemetry::Phase::Head, t);
        self.stepped = true;
    }
}

/// One tile of GDN rows: the layer's weights and persistent state plus the chunk scratch the
/// batched projections write. A struct rather than eight arguments, on `GdnBufs`' argument —
/// every pointer here is a device buffer and no two are interchangeable by type.
struct GdnTile<'a> {
    d: &'a Dims,
    eps: f32,
    w: GdnWeights,
    st: &'a mut GdnState,
    bufs: &'a mut PrefillBufs,
    /// `[rows][hidden]` f32 — the tile's activations (the GR read's output).
    x: *const u8,
    /// `[rows][hidden]` f32 — the tile's attention output.
    out: *mut u8,
    rows: usize,
}

/// Run one tile of GDN rows: the four input projections batched over the tile, then the short
/// conv, the recurrence and the gated head norm **per row in order** (they carry the layer's
/// recurrent state), then `out_proj` batched over the tile's head-normed rows.
///
/// # Safety
/// `t.x` and `t.out` are `rows · hidden` f32 in the chunk's activation buffers, non-aliasing,
/// and every weight pointer in `t.w` is live at its documented shape.
impl GdnTile<'_> {
    /// One row's short conv, GDN recurrence and gated output norm: decode's own three
    /// launches at the tile row's offset. The recurrence walks rows in order, so its state
    /// chain is the token order.
    ///
    /// # Safety
    /// The tile's buffers are `rows`-row sized and `r < rows`; this tile's projections have
    /// already written `gdn_qkv`, `gdn_z`, `gdn_a` and `gdn_b`.
    unsafe fn row(&mut self, r: usize) -> Result<()> {
        let (d, f) = (self.d, size_of::<f32>());
        let val_w = d.gdn_val_width;
        let b = &mut *self.bufs;
        // SAFETY: row `r` of each tile buffer.
        unsafe {
            let at = r * d.gdn_qkv_width * f;
            let row = gdn::GdnRow {
                qkv: b.gdn_qkv.ptr().add(at).cast(),
                a: b.gdn_a.ptr().add(r * d.gdn_v_heads * f).cast(),
                b: b.gdn_b.ptr().add(r * d.gdn_v_heads * f).cast(),
                conv: b.gdn_conv.ptr_mut().add(at).cast(),
                o: b.gdn_o.ptr_mut().add(r * val_w * f).cast(),
            };
            gdn::step_carry(d, self.w, row, self.st)?;
            launch_rmsnorm_gate_heads_f32(
                b.gdn_o.ptr().add(r * val_w * f).cast(),
                b.gdn_z.ptr().add(r * val_w * f).cast(),
                self.w.norm,
                HeadCount(d.gdn_v_heads),
                HeadDim(d.gdn_dv),
                self.eps,
                b.gdn_onorm.ptr_mut().add(r * val_w * f).cast(),
                NULL_STREAM,
            )
        }
    }
}

unsafe fn gdn_tile(mut t: GdnTile<'_>) -> Result<()> {
    let rows = t.rows;
    // SAFETY: every buffer below is `rows`-row sized (see `ChunkGeom`), `t.x` holds `rows`
    // readable rows and `t.out` `rows` writable ones.
    unsafe {
        let b = &mut *t.bufs;
        for (w, out) in [
            (t.w.in_proj_qkv, b.gdn_qkv.ptr_mut()),
            (t.w.in_proj_z, b.gdn_z.ptr_mut()),
            (t.w.in_proj_a, b.gdn_a.ptr_mut()),
            (t.w.in_proj_b, b.gdn_b.ptr_mut()),
        ] {
            bproj_rows(t.x, w, out, rows)?;
        }
    }
    for r in 0..rows {
        // SAFETY: `r < rows`, and the projections above wrote this row's inputs.
        unsafe { t.row(r)? };
    }
    // SAFETY: `gdn_onorm` holds `rows` normed rows and `t.out` `rows` writable ones.
    unsafe { bproj_rows(t.bufs.gdn_onorm.ptr(), t.w.out_proj, t.out, rows) }
}

#[derive(Default)]
pub(super) struct PrefillTimes {
    ple: std::time::Duration,
    gr: std::time::Duration,
    gdn: std::time::Duration,
    qsa: std::time::Duration,
    moe: std::time::Duration,
}

impl PrefillTimes {
    pub(super) fn report(&self) {
        tracing::info!(
            "PREFILL BREAKDOWN: ple={:.2}s gr={:.2}s gdn={:.2}s qsa={:.2}s moe={:.2}s",
            self.ple.as_secs_f64(),
            self.gr.as_secs_f64(),
            self.gdn.as_secs_f64(),
            self.qsa.as_secs_f64(),
            self.moe.as_secs_f64()
        );
    }
}

/// One layer's chunked-prefill call: the layer, the chunk's base position, its tokens, and the
/// phase clock the stages charge.
pub(super) struct PrefillCall<'a> {
    pub l: usize,
    pub base: usize,
    pub tokens: &'a [u32],
    pub times: &'a mut PrefillTimes,
}

impl<'a> PrefillCall<'a> {
    /// The layer, the base position and the tokens, free of the clock's borrow.
    fn at(&self) -> (usize, usize, &'a [u32]) {
        (self.l, self.base, self.tokens)
    }
}

impl QwenEngine<'_> {
    /// One chunk's layer-major walk for layer `l`: GR read, attention, GR write, GR read, MoE,
    /// GR write — the chunk's rows in that order, so every routed expert of the layer is
    /// resolved once for all of its rows instead of once per row.
    pub(super) fn prefill_layer(&mut self, call: &mut PrefillCall<'_>) -> Result<()> {
        let (l, tokens) = (call.l, call.tokens);
        let t = std::time::Instant::now();
        if l == self.d.ple_host {
            self.ple_inject_chunk(tokens)?;
        }
        call.times.ple += t.elapsed();
        self.prefill_attention(call)?;
        #[cfg(feature = "pred-probe")]
        self.capture(call.base, tokens, super::probe::ProbeStage::Attention)?;
        self.prefill_moe(call)
    }

    /// A block's Gated Residual read over the whole chunk.
    fn block_read(&mut self, hc: GatedResidualWeights, rows: usize) -> Result<()> {
        self.gr_read(mixer_of(hc), Some(hc.block_inject), Tile { t0: 0, rows })
    }

    /// One chunk's attention stage: the GR read, each [`PREFILL_ROWS`] tile's GDN or QSA plus
    /// that tile's GR write, then the stage's GR write.
    fn prefill_attention(&mut self, call: &mut PrefillCall<'_>) -> Result<()> {
        let (l, base, tokens) = call.at();
        let n = tokens.len();
        timed(&mut call.times.gr, || {
            self.block_read(self.pin.layers[l].attn_hc, n)
        })?;
        let attn_w = self.pin.layers[l].attn;
        for t0 in (0..n).step_by(PREFILL_ROWS) {
            let tile = Tile::at(t0, n);
            let rows = tile.rows;
            let (x_ptr, out_ptr) = (self.chunk.x_in.ptr(), self.chunk.sub_tile.ptr_mut());
            match (attn_w, &mut self.layers[l]) {
                (AttnWeights::Gdn(w), LayerState::Gdn(st)) => {
                    let t = std::time::Instant::now();
                    let tile = GdnTile {
                        d: &self.d,
                        eps: self.cfg.rms_norm_eps as f32,
                        w,
                        st,
                        bufs: &mut self.chunk,
                        x: unsafe { x_ptr.add(t0 * self.d.hidden * size_of::<f32>()) },
                        out: out_ptr,
                        rows,
                    };
                    // SAFETY: the tile's pointers are the chunk's `x_in` and `sub_tile` rows.
                    unsafe { gdn_tile(tile) }?;
                    call.times.gdn += t.elapsed();
                }
                (AttnWeights::Qsa(w), LayerState::Qsa(st)) => {
                    let t = std::time::Instant::now();
                    let row_bytes = self.d.hidden * size_of::<f32>();
                    let io = QsaTileIo {
                        x_dev: unsafe { x_ptr.add(t0 * row_bytes).cast() },
                        out_dev: out_ptr.cast(),
                        stream: NULL_STREAM,
                    };
                    // SAFETY: the tile's input and output are contiguous `rows · hidden` f32
                    // rows in the chunk buffers; KV append and indexer order stay sequential.
                    unsafe { st.step_rows(base + t0, rows, QsaTileCall { weights: w, io })? };
                    call.times.qsa += t.elapsed();
                }
                _ => bail!("layer {l}: mismatched attention weights and LayerState"),
            }
            timed(&mut call.times.gr, || {
                self.gr_write(tile, self.chunk.sub_tile.ptr())
            })?;
        }
        Ok(())
    }

    /// One chunk's MoE stage: the MLP GR read, the shared and routed experts, then the GR write.
    fn prefill_moe(&mut self, call: &mut PrefillCall<'_>) -> Result<()> {
        let (l, base, tokens) = call.at();
        let n = tokens.len();
        timed(&mut call.times.gr, || {
            self.block_read(self.pin.layers[l].mlp_hc, n)
        })?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::MoeInput)?;
        let t = std::time::Instant::now();
        self.moe_shared_tile(l, Tile { t0: 0, rows: n })?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::Shared)?;
        self.moe_tail(l, base, tokens)?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::MoeOutput)?;
        call.times.moe += t.elapsed();
        let tile = Tile { t0: 0, rows: n };
        timed(&mut call.times.gr, || {
            self.gr_write(tile, self.chunk.moe_out.ptr())
        })
    }

    /// The tile's per-branch zero-centred RMSNorm. The collapse norms each branch separately,
    /// so flat row `r·hc + b` must read branch `b`'s weight; `hc_norm` is the `hc`-branch
    /// concatenation, and the cycle kernel's `row mod hc` selects `b` with no per-row copy.
    fn gr_norm(&mut self, mixer: FinalMixerWeights, tile: Tile, out0: usize) -> Result<()> {
        let stream_row = self.d.hc_stream * size_of::<f32>();
        // SAFETY: `stream` holds `t0 + rows` rows of `hc_stream` floats and `rhat` `rows` of them
        // at `out0`.
        let io = unsafe {
            RowsIo {
                src: self.chunk.stream.ptr().add(tile.t0 * stream_row),
                dst: self.chunk.rhat.ptr_mut().add(out0 * stream_row),
            }
        };
        self.branch_norm(mixer.hc_norm, io, tile.rows)
    }

    /// Gated Residual read stage over one tile of any length, its outputs at the tile's own chunk
    /// offset: the norm runs one [`PREFILL_ROWS`] tile per launch; `mix_down` -> (optional)
    /// `block_inject`, the SiLU scale, `mix_up` and the collapse run once for all its rows.
    fn gr_read(
        &mut self,
        mixer: FinalMixerWeights,
        inject: Option<Bf16Weight>,
        tile: Tile,
    ) -> Result<()> {
        let rows = tile.rows;
        for out0 in (0..rows).step_by(PREFILL_ROWS) {
            let mut part = Tile::at(out0, rows);
            part.t0 += tile.t0;
            self.gr_norm(mixer, part, out0)?;
        }
        let (hc, low) = (self.d.hc_count, self.d.hc_lowrank);
        // SAFETY: `rhat` is `rows · hc_stream` wide; `low`/`inject`/`mix` are tile-sized; the
        // GEMMs read `hc · hidden` per row and write `low`, `hc`, and `hc · hidden` per row.
        unsafe {
            let rhat = self.chunk.rhat.ptr();
            bproj_rows(rhat, mixer.mix_down, self.chunk.low.ptr_mut(), rows)?;
            match inject {
                Some(inj) => bproj_rows(rhat, inj, self.chunk.inject.ptr_mut(), rows)?,
                None => fill_u32(
                    self.chunk.inject.ptr_mut().cast(),
                    0,
                    rows * hc * size_of::<f32>(),
                )?,
            }
        }
        // SAFETY: `low` holds `rows · low` floats, activated in place.
        unsafe {
            let raw = self.chunk.low.ptr_mut().cast::<f32>();
            launch_silu_scaled_f32(raw, raw, 1.0 / hc as f32, low, rows, low, NULL_STREAM)?;
            bproj_rows(
                self.chunk.low.ptr(),
                mixer.mix_up,
                self.chunk.mix.ptr_mut(),
                rows,
            )?;
        }
        self.gr_collapse(tile)
    }

    /// The tile's collapse: `rhat`/`mix`/`inject` in, `x_in` and the branch scales out.
    fn gr_collapse(&mut self, tile: Tile) -> Result<()> {
        let (hc, hid) = (self.d.hc_count, self.d.hidden);
        let f = size_of::<f32>();
        // SAFETY: both offsets are inside their chunk buffers (`t0 + rows <= chunk`).
        let (x_dst, scale_dst) = unsafe {
            (
                self.chunk.x_in.ptr_mut().add(tile.t0 * hid * f),
                self.chunk.scale.ptr_mut().add(tile.t0 * hc * f),
            )
        };
        // SAFETY: `rhat`/`mix`/`inject` are tile-sized; `x_dst`/`scale_dst` are the tile's
        // slices of the chunk-sized destinations; none of the four aliases another.
        unsafe {
            launch_gated_residual_collapse_rows_f32(
                self.chunk.rhat.ptr().cast(),
                self.chunk.mix.ptr().cast(),
                self.chunk.inject.ptr().cast(),
                hc,
                tile.rows,
                hc,
                hid,
                x_dst.cast(),
                scale_dst.cast(),
                NULL_STREAM,
            )
        }
    }

    /// Gated Residual write stage over one tile: `stream[r][b] += scale[r][b] · sub[r]`.
    ///
    /// `sub` is the tile's first row in its own buffer. One launch over the tile's `rows · hc`
    /// stream rows; the kernel selects activation row `row / hc`, so the replication the
    /// row-batched `vaxpy` needed is gone and the multiply-add is still the unfused one decode's
    /// `hc` single-row launches perform.
    fn gr_write(&mut self, tile: Tile, sub: *const u8) -> Result<()> {
        let (hc, hid) = (self.d.hc_count, self.d.hidden);
        let f = size_of::<f32>();
        let stream_row = self.d.hc_stream * f;
        // SAFETY: the tile's `rows · hc` stream rows start at `t0`, `sub` holds the tile's
        // `rows` activation rows, and `scale` holds the `rows · hc` scales the collapse wrote.
        unsafe {
            launch_gated_residual_write_rows(
                self.chunk.stream.ptr_mut().add(tile.t0 * stream_row).cast(),
                sub.cast(),
                self.chunk.scale.ptr().add(tile.t0 * hc * f).cast(),
                tile.rows,
                hc,
                hid,
                NULL_STREAM,
            )
        }
    }

    /// The shared expert and the router logits of one tile: the sigmoid gate's SCALAR logit is
    /// left on the device for the chunk-wide sigmoid, so a tile needs no host round-trip.
    fn moe_shared_tile(&mut self, l: usize, tile: Tile) -> Result<()> {
        let moe = self.pin.layers[l].moe;
        let (hid, inter) = (self.d.hidden, self.d.shared_inter);
        let f = size_of::<f32>();
        let x = unsafe { self.chunk.x_in.ptr().add(tile.t0 * hid * f) };
        // SAFETY: the tile's `x_in` rows are readable, and `sel_gate`/`sel_up` hold
        // `tile.rows · shared_inter` floats each — the shared expert's own scratch, distinct from
        // the routed experts' gathered group which runs after every tile.
        unsafe {
            let (gate, up) = (self.chunk.sel_gate.ptr_mut(), self.chunk.sel_up.ptr_mut());
            for (w, dst) in [(moe.shared_gate, gate), (moe.shared_up, up)] {
                bproj_rows(x, w, dst, tile.rows)?;
            }
            launch_swiglu(
                gate.cast(),
                up.cast(),
                tile.rows * inter,
                gate.cast(),
                NULL_STREAM,
            )?;
            let down = self.chunk.tmp_h.ptr_mut().add(tile.t0 * hid * f);
            let sg = self.chunk.sg.ptr_mut().add(tile.t0 * f);
            bproj_rows(gate, moe.shared_down, down, tile.rows)?;
            bproj_rows(x, moe.shared_expert_gate, sg, tile.rows)
        }
    }

    /// The chunk-wide half of the MoE: the shared expert's sigmoid, the router and its top-k,
    /// `x_in`'s one FP8 quantization, the routed experts, and the rank combine.
    fn moe_tail(&mut self, l: usize, base: usize, tokens: &[u32]) -> Result<()> {
        let rows = tokens.len();
        let hid = self.d.hidden;
        self.route_chunk(l, tokens)?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::RouterProbs)?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::RouterWeights)?;
        // SAFETY: `x_in` holds `rows` live `hidden`-wide rows, quantized in place AFTER the
        // shared expert and the router have read them — decode's own order, so each routed
        // expert reads the value decode's single `act_quant` produces for that token.
        let x_in = self.chunk.x_in.ptr_mut();
        unsafe {
            self.expert_quantise(x_in, rows, hid)?;
        }
        self.moe_experts_chunk(l, base, rows)?;
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::ExpertDown)?;
        // SAFETY: `tmp_h` is the shared expert's output, scaled in place, `acc` the per-rank down
        // accumulator, `weights` the rank-ordered fold, `moe_out` a distinct destination.
        unsafe {
            let shared = self.chunk.tmp_h.ptr_mut().cast();
            launch_sigmoid_scale_f32(
                shared,
                self.chunk.sg.ptr().cast(),
                hid,
                rows,
                1,
                NULL_STREAM,
            )?;
            #[cfg(feature = "pred-probe")]
            self.capture(base, tokens, super::probe::ProbeStage::GatedShared)?;
            let fold = crate::moe_table::decode::RankFold {
                shared,
                ranks: self.chunk.acc.ptr().cast(),
                weights: self.chunk.weights.ptr().cast(),
                out: self.chunk.moe_out.ptr_mut().cast(),
            };
            fold.launch(rows, (hid, self.d.top_k))?;
        }
        Ok(())
    }

    /// Final 4→1 `hyper_connection_mixer` collapse and `lm_head` for the LAST prompt row.
    pub(super) fn head_tail_chunk(&mut self, last_row: usize) -> Result<()> {
        let t = std::time::Instant::now();
        let tile = Tile {
            t0: last_row,
            rows: 1,
        };
        self.gr_read(self.pin.final_mixer, None, tile)?;
        self.lm_head_row(last_row)?;
        self.head_done(t);
        Ok(())
    }

    /// `lm_head` over one `x_in` row, through the row-batched launcher at `rows = 1`.
    fn lm_head_row(&mut self, row: usize) -> Result<()> {
        let row_bytes = self.d.hidden * size_of::<f32>();
        // SAFETY: `row` is a row of the chunk's `x_in` buffer.
        let x = unsafe { self.chunk.x_in.ptr().add(row * row_bytes) };
        // SAFETY: `x` is row `row` of `x_in`; `lm_head` is `[vocab, hidden]`.
        unsafe { bproj_rows(x, self.pin.lm_head, self.head.logits.ptr_mut(), 1) }
    }
}

/// Run `f` and add its wall time to `total`.
fn timed(total: &mut std::time::Duration, f: impl FnOnce() -> Result<()>) -> Result<()> {
    let t = std::time::Instant::now();
    f()?;
    *total += t.elapsed();
    Ok(())
}

/// A Gated Residual wrapper's weights as the model-level collapse shape (the block-inject
/// branch travels separately, because the final mixer has none).
pub(super) fn mixer_of(w: GatedResidualWeights) -> FinalMixerWeights {
    FinalMixerWeights {
        hc_norm: w.hc_norm,
        mix_down: w.mix_down,
        mix_up: w.mix_up,
    }
}
