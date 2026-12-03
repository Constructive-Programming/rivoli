//! The Qwen3.8-Flash-Next decode engine: per-layer persistent state (`LayerState::{Gdn, Qsa}`),
//! PLE dilated conv state, n-gram hasher, and per-token device scratch.

use super::gdn::{GdnScratch, GdnState};
use super::geometry::{ChunkGeom, Dims, check_context};
use super::ngram::NgramHasher;
use super::pin::{AttnWeights, QwenPin};
use super::qsa::{QsaDeviceState, QsaGeom};
use crate::device::{DeviceBuf, as_le_bytes};
use crate::seam::Fetched;
use crate::telemetry::Phases;
use anyhow::{Context as _, Result, ensure};
use rivoli_artifact::qwen_config::QwenTextConfig;
use rivoli_core::num::{bf16_to_f32, f32_to_bf16, f32s_le};
use rivoli_core::routing::softmax;
use rivoli_backend::NULL_STREAM;
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_backend::hip::{
    device_sync, launch_act_quant_f8_prefix, launch_gemm_bf16_rows, launch_gemm_fp8_bf16_rows,
    launch_moe_gather_rows, launch_moe_scatter_rows, launch_swiglu, launch_topk_rows_i32,
};

/// One expert's selected rows in a chunk: `(row, rank)` pairs, in the order they were routed.
pub(super) type ExpertRows = Vec<(u32, u32)>;

type MoeMoveLaunch = unsafe fn(
    *const f32,
    *mut f32,
    *const u32,
    usize,
    usize,
    usize,
    *mut std::ffi::c_void,
) -> Result<()>;

/// The dimensions one indexed expert move covers.
struct MoveShape {
    n: usize,
    hid: usize,
    top_k: usize,
}

/// The two indexed buffers and the shape one expert move covers.
struct MoeMove {
    src: *const f32,
    dst: *mut f32,
    pairs: *const u32,
    shape: MoveShape,
}

/// Keep the launcher as the helper's first argument: the liveness census intentionally recognizes
/// this form, and the two call sites stay one line rather than becoming a jscpd clone.
fn moe_move_with(launch: MoeMoveLaunch, m: MoeMove) -> Result<()> {
    // SAFETY: the caller upholds the selected launcher's buffer and pair-list contract.
    unsafe { launch(m.src, m.dst, m.pairs, m.shape.n, m.shape.hid, m.shape.top_k, NULL_STREAM) }
}

/// Device argmax result bytes: one i32 index then one f32 value.
pub(super) const ARGMAX_BYTES: usize = 8;

/// One layer's persistent decode state — mirrors `pin::AttnWeights` so GDN and QSA cannot be
/// cross-paired.
pub enum LayerState {
    Gdn(GdnState),
    Qsa(Box<QsaDeviceState>),
}

/// Chunk-shaped device scratch for layer-major prefill.
///
/// Sized field by field from [`ChunkGeom`] — the same value the P6 floor charges — so the
/// allocation and the budget arithmetic cannot drift. Chunk-indexed buffers (`stream`, `x_in`,
/// `acc`, …) are addressed by the chunk's row; tile-indexed ones (`rhat`, `mix`, `gdn_*`, …) by
/// the row within a [`super::geometry::PREFILL_ROWS`] tile and are reused by every tile.
pub(super) struct PrefillBufs {
    pub(super) stream: DeviceBuf,
    pub(super) scale: DeviceBuf,
    pub(super) rhat: DeviceBuf,
    pub(super) mix: DeviceBuf,
    pub(super) inject: DeviceBuf,
    pub(super) low: DeviceBuf,
    pub(super) x_in: DeviceBuf,
    pub(super) sub_tile: DeviceBuf,
    pub(super) sub: DeviceBuf,
    pub(super) tmp_h: DeviceBuf,
    pub(super) moe_out: DeviceBuf,
    pub(super) router: DeviceBuf,
    pub(super) sg: DeviceBuf,
    pub(super) weights: DeviceBuf,
    pub(super) sel: DeviceBuf,
    pub(super) sel_idx: DeviceBuf,
    pub(super) sel_x: DeviceBuf,
    pub(super) sel_gate: DeviceBuf,
    pub(super) sel_up: DeviceBuf,
    pub(super) sel_down: DeviceBuf,
    pub(super) acc: DeviceBuf,
    pub(super) ple_embed: DeviceBuf,
    pub(super) ple_key: DeviceBuf,
    pub(super) ple_val: DeviceBuf,
    pub(super) ple_v: DeviceBuf,
    pub(super) ple_norm_q: DeviceBuf,
    pub(super) gdn_qkv: DeviceBuf,
    pub(super) gdn_z: DeviceBuf,
    pub(super) gdn_a: DeviceBuf,
    pub(super) gdn_b: DeviceBuf,
    pub(super) gdn_conv: DeviceBuf,
    pub(super) gdn_o: DeviceBuf,
    pub(super) gdn_onorm: DeviceBuf,
}

impl PrefillBufs {
    /// Allocate every chunk buffer at the element counts [`ChunkGeom`] derives.
    fn new(g: &ChunkGeom) -> Result<Self> {
        let f = size_of::<f32>();
        Ok(Self {
            stream: DeviceBuf::new(g.stream * f)?,
            scale: DeviceBuf::new(g.scale * f)?,
            rhat: DeviceBuf::new(g.rhat * f)?,
            mix: DeviceBuf::new(g.mix * f)?,
            inject: DeviceBuf::new(g.inject * f)?,
            low: DeviceBuf::new(g.low * f)?,
            x_in: DeviceBuf::new(g.x_in * f)?,
            sub_tile: DeviceBuf::new(g.sub_tile * f)?,
            sub: DeviceBuf::new(g.sub * f)?,
            tmp_h: DeviceBuf::new(g.tmp_h * f)?,
            moe_out: DeviceBuf::new(g.moe_out * f)?,
            router: DeviceBuf::new(g.router * f)?,
            sg: DeviceBuf::new(g.sg * f)?,
            weights: DeviceBuf::new(g.weights * f)?,
            sel: DeviceBuf::new(g.sel * f)?,
            sel_idx: DeviceBuf::new(g.sel_idx * f)?,
            sel_x: DeviceBuf::new(g.sel_x * f)?,
            sel_gate: DeviceBuf::new(g.sel_gate * f)?,
            sel_up: DeviceBuf::new(g.sel_up * f)?,
            sel_down: DeviceBuf::new(g.sel_down * f)?,
            acc: DeviceBuf::new(g.acc * f)?,
            ple_embed: DeviceBuf::new(g.ple_embed * f)?,
            ple_key: DeviceBuf::new(g.ple_key * f)?,
            ple_val: DeviceBuf::new(g.ple_val * f)?,
            ple_v: DeviceBuf::new(g.ple_v * f)?,
            ple_norm_q: DeviceBuf::new(g.ple_norm_q * f)?,
            gdn_qkv: DeviceBuf::new(g.gdn_qkv * f)?,
            gdn_z: DeviceBuf::new(g.gdn_z * f)?,
            gdn_a: DeviceBuf::new(g.gdn_a * f)?,
            gdn_b: DeviceBuf::new(g.gdn_b * f)?,
            gdn_conv: DeviceBuf::new(g.gdn_conv * f)?,
            gdn_o: DeviceBuf::new(g.gdn_o * f)?,
            gdn_onorm: DeviceBuf::new(g.gdn_onorm * f)?,
        })
    }
}

/// Host staging a chunk prefill allocates once and reuses for every layer and chunk.
///
/// The router, the top-k readback and the PLE gate are the only places a chunk needs the host,
/// and each of them is `chunk`-sized rather than per-token, so these vectors are allocated at
/// construction and never re-grown inside a layer loop.
pub(super) struct ChunkHost {
    /// `[chunk][n_experts]` router logits, then the same rows as softmax probabilities.
    pub(super) probs: Vec<f32>,
    pub(super) router_bytes: Vec<u8>,
    /// `[chunk][top_k]` i32 — the device top-k readback, then the fold weights as f32.
    pub(super) sel_bytes: Vec<u8>,
    pub(super) weights: Vec<f32>,
    /// `[chunk]` shared-expert gate logits and their sigmoid.
    pub(super) sg_bytes: Vec<u8>,
    pub(super) sg: Vec<f32>,
    /// `[chunk][hc_lowrank]` — one GR read's raw and host-SiLU low-rank rows.
    pub(super) low_bytes: Vec<u8>,
    pub(super) low: Vec<f32>,
    /// `(row, rank)` pairs per expert id, rebuilt for every layer.
    pub(super) groups: Vec<ExpertRows>,
    /// `[rows][n_heads]` n-gram rows of one tile, in token order.
    pub(super) ngram_rows: Vec<u64>,
    /// One token's `n_heads` rows — `NgramHasher::step` clears its output, so the tile
    /// accumulator needs one row set at a time.
    pub(super) ngram_one: Vec<u64>,
    /// `[rows][hidden]` the gathered (and dequantized) n-gram embedding.
    pub(super) ngram: Vec<f32>,
    /// `[rows][hc_stream]` PLE norm-key / norm-query staging.
    pub(super) ple_k: Vec<f32>,
    pub(super) ple_q: Vec<f32>,
    /// `[rows][hidden]` `value_proj` output.
    pub(super) ple_val: Vec<f32>,
    /// `[rows][hc_stream]` the branch-gated values, then their conv norm, then the conv output.
    pub(super) ple_v: Vec<f32>,
    pub(super) ple_vnorm: Vec<f32>,
    pub(super) ple_out: Vec<f32>,
    /// D2H staging for the PLE reads.
    pub(super) stage: Vec<u8>,
}

impl ChunkHost {
    fn new(g: &ChunkGeom, d: &Dims, n_experts: usize, n_heads: usize) -> Self {
        let (chunk, rows) = (g.chunk, g.rows);
        let (hc_stream, hid) = (d.hc_stream, d.hidden);
        Self {
            probs: vec![0.0f32; chunk * n_experts],
            router_bytes: vec![0u8; chunk * n_experts * size_of::<f32>()],
            sel_bytes: vec![0u8; g.sel * size_of::<i32>()],
            weights: vec![0.0f32; g.weights],
            sg_bytes: vec![0u8; chunk * size_of::<f32>()],
            sg: vec![0.0f32; chunk],
            low_bytes: vec![0u8; g.low * size_of::<f32>()],
            low: vec![0.0f32; g.low],
            groups: vec![Vec::new(); n_experts],
            ngram_rows: Vec::with_capacity(rows * n_heads),
            ngram_one: Vec::with_capacity(n_heads),
            ngram: vec![0.0f32; rows * hid],
            ple_k: vec![0.0f32; rows * hc_stream],
            ple_q: vec![0.0f32; rows * hc_stream],
            ple_val: vec![0.0f32; rows * hid],
            ple_v: vec![0.0f32; rows * hc_stream],
            ple_vnorm: vec![0.0f32; rows * hc_stream],
            ple_out: vec![0.0f32; rows * hc_stream],
            stage: vec![0u8; rows * hc_stream * size_of::<f32>()],
        }
    }
}

/// Complete Qwen3.8-Flash-Next decode engine.
pub struct QwenEngine<'a> {
    pub(super) pin: QwenPin,
    pub(super) cfg: &'a QwenTextConfig,
    pub(super) d: Dims,
    pub(super) max_ctx: usize,
    pub(super) layers: Vec<LayerState>,
    pub(super) ngram_hasher: NgramHasher,
    pub(super) ngram_rows: Vec<u64>,
    pub(super) ngram_host: Vec<f32>,
    /// PLE dilated conv rolling state on host: `[ple_conv_state_len][hc_stream]` f32.
    pub(super) ple_conv_hist: Vec<f32>,
    pub(super) ple_conv_w_host: Vec<f32>,

    // 4-wide hyper-connection residual stream and GR scratch.
    pub(super) hc_stream: DeviceBuf,
    pub(super) hc_rhat: DeviceBuf,
    pub(super) hc_low: DeviceBuf,
    pub(super) hc_mix: DeviceBuf,
    pub(super) hc_inject: DeviceBuf,
    pub(super) hc_scale: DeviceBuf,
    pub(super) x_in: DeviceBuf,
    pub(super) sub: DeviceBuf,
    pub(super) tmp_h: DeviceBuf,

    // GDN scratch (shared across all 36 GDN layers).
    pub(super) gdn_sc: GdnScratch,

    // PLE scratch.
    pub(super) ple_embed: DeviceBuf,
    pub(super) ple_key: DeviceBuf,
    pub(super) ple_val: DeviceBuf,
    pub(super) ple_norm_k: DeviceBuf,
    pub(super) ple_norm_q: DeviceBuf,
    pub(super) ple_v: DeviceBuf,
    pub(super) ple_v_norm: DeviceBuf,

    // MoE scratch.
    pub(super) router_logits: DeviceBuf,
    pub(super) router_host: Vec<u8>,
    pub(super) scores: Vec<f32>,
    pub(super) sel: Vec<usize>,
    pub(super) sh_gate: DeviceBuf,
    pub(super) sh_up: DeviceBuf,
    pub(super) sh_gate_scalar: DeviceBuf,
    pub(super) exp_gate: DeviceBuf,
    pub(super) exp_up: DeviceBuf,
    pub(super) exp_out: DeviceBuf,

    // Head & argmax.
    pub(super) logits: DeviceBuf,
    pub(super) argmax_out: DeviceBuf,
    pub(super) argmax_bytes: Vec<u8>,
    pub(super) stepped: bool,
    pub(super) prof: Phases,

    /// Layer-major prefill scratch (one chunk's worth, allocated once).
    pub(super) chunk: PrefillBufs,
    pub(super) chunk_host: ChunkHost,
    #[cfg(feature = "pred-probe")]
    pub(super) prefill_probe: Option<super::probe::PrefillProbe>,
}

fn validate_pin(pin: &QwenPin, cfg: &QwenTextConfig) -> Result<()> {
    ensure!(
        pin.layers.len() == cfg.n_layers,
        "qwen pin has {} layers, config declares {}",
        pin.layers.len(),
        cfg.n_layers
    );
    ensure!(
        pin.d == Dims::from_config(cfg)?,
        "qwen pin geometry does not match the config"
    );
    ensure!(
        pin.lm_head.o_dim == cfg.vocab && pin.lm_head.i_dim == cfg.hidden,
        "lm_head shape [{}, {}] != config [{}, {}]",
        pin.lm_head.o_dim,
        pin.lm_head.i_dim,
        cfg.vocab,
        cfg.hidden
    );
    ensure!(
        pin.embed.o_dim == cfg.vocab && pin.embed.i_dim == cfg.hidden,
        "embedding shape [{}, {}] != config [{}, {}]",
        pin.embed.o_dim,
        pin.embed.i_dim,
        cfg.vocab,
        cfg.hidden
    );
    Ok(())
}

/// One `LayerState` per layer, matching the pin's attention family.
fn build_layers(pin: &QwenPin, d: &Dims, qsa_geom: QsaGeom) -> Result<Vec<LayerState>> {
    let mut layers = Vec::with_capacity(pin.layers.len());
    for lp in &pin.layers {
        match lp.attn {
            AttnWeights::Gdn(_) => layers.push(LayerState::Gdn(GdnState::new(d)?)),
            AttnWeights::Qsa(_) => {
                layers.push(LayerState::Qsa(Box::new(QsaDeviceState::new(qsa_geom)?)))
            }
        }
    }
    Ok(layers)
}

/// The PLE dilated-conv weights, copied to the host once (40 KB) for the depthwise conv step.
fn ple_conv_host(w: *const f32, d: &Dims) -> Vec<f32> {
    let len = d.hc_stream * d.ple_conv_taps;
    let mut host = vec![0.0f32; len];
    // SAFETY: `w` is a device-local host-readable VMM pointer of `len` f32.
    unsafe { std::ptr::copy_nonoverlapping(w, host.as_mut_ptr(), len) };
    host
}

struct EpochInput<'a> {
    base: usize,
    experts: &'a [usize],
    groups: &'a [Vec<(u32, u32)>],
}

impl<'a> QwenEngine<'a> {
    /// Construct a `QwenEngine` from a built `QwenPin`, validated config, and `max_ctx`.
    pub fn new(pin: QwenPin, cfg: &'a QwenTextConfig, max_ctx: usize) -> Result<Self> {
        check_context(max_ctx)?;
        validate_pin(&pin, cfg)?;
        let d = pin.d;
        let qsa_geom = QsaGeom::from_config(cfg, max_ctx)?;
        let layers = build_layers(&pin, &d, qsa_geom)?;
        let f = size_of::<f32>();
        let ngram_hasher = NgramHasher::new(cfg)?;
        let n_heads = ngram_hasher.n_heads();
        // The chunk scratch is charged to the P6 floor by `plan_partition` from this same
        // `ChunkGeom`, so a budget that cannot hold it was refused before this allocation.
        let chunk_geom = ChunkGeom::new(&d);

        let ple_conv_w_host = ple_conv_host(pin.ple.conv1d, &d);

        Ok(Self {
            pin,
            cfg,
            d,
            max_ctx,
            layers,
            ngram_hasher,
            ngram_rows: Vec::with_capacity(n_heads),
            ngram_host: vec![0.0f32; cfg.ple_embed_dim],
            ple_conv_hist: vec![0.0f32; d.ple_conv_state_len * d.hc_stream],
            ple_conv_w_host,

            hc_stream: DeviceBuf::new(d.hc_stream * f)?,
            hc_rhat: DeviceBuf::new(d.hc_stream * f)?,
            hc_low: DeviceBuf::new(d.hc_lowrank * f)?,
            hc_mix: DeviceBuf::new(d.hc_stream * f)?,
            hc_inject: DeviceBuf::new(d.hc_count * f)?,
            hc_scale: DeviceBuf::new(d.hc_count * f)?,
            x_in: DeviceBuf::new(d.hidden * f)?,
            sub: DeviceBuf::new(d.hidden * f)?,
            tmp_h: DeviceBuf::new(d.hidden * f)?,

            gdn_sc: GdnScratch::new(&d)?,

            ple_embed: DeviceBuf::new(cfg.ple_embed_dim * f)?,
            ple_key: DeviceBuf::new(d.hc_stream * f)?,
            ple_val: DeviceBuf::new(d.hidden * f)?,
            ple_norm_k: DeviceBuf::new(d.hc_stream * f)?,
            ple_norm_q: DeviceBuf::new(d.hc_stream * f)?,
            ple_v: DeviceBuf::new(d.hc_stream * f)?,
            ple_v_norm: DeviceBuf::new(d.hc_stream * f)?,

            router_logits: DeviceBuf::new(d.n_experts * f)?,
            router_host: vec![0u8; d.n_experts * f],
            scores: vec![0.0f32; d.n_experts],
            sel: Vec::with_capacity(d.top_k),
            sh_gate: DeviceBuf::new(d.shared_inter * f)?,
            sh_up: DeviceBuf::new(d.shared_inter * f)?,
            sh_gate_scalar: DeviceBuf::new(f)?,
            exp_gate: DeviceBuf::new(d.moe_inter * f)?,
            exp_up: DeviceBuf::new(d.moe_inter * f)?,
            exp_out: DeviceBuf::new(d.hidden * f)?,

            logits: DeviceBuf::new(cfg.vocab * f)?,
            argmax_out: DeviceBuf::new(ARGMAX_BYTES)?,
            argmax_bytes: vec![0u8; ARGMAX_BYTES],
            stepped: false,
            prof: Phases::default(),
            chunk: PrefillBufs::new(&chunk_geom)?,
            chunk_host: ChunkHost::new(&chunk_geom, &d, cfg.num_experts, n_heads),
            #[cfg(feature = "pred-probe")]
            prefill_probe: None,
        })
    }

    /// Context ceiling this engine was built with.
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Reset all per-sequence state (GDN states, QSA KV/indexer caches, n-gram history, PLE conv).
    ///
    /// Public because a long-lived caller starts a new sequence this way — and because the
    /// prefill equivalence gate (`tests/qwen_prefill.rs`) runs BOTH prefill arms on one pin,
    /// which is only possible if the second arm can start from a clean sequence.
    pub fn reset(&mut self) -> Result<()> {
        for layer in &mut self.layers {
            match layer {
                LayerState::Gdn(s) => s.reset()?,
                LayerState::Qsa(s) => s.reset(),
            }
        }
        self.pin.pool.begin_batch();
        self.ngram_hasher.reset();
        self.ple_conv_hist.fill(0.0);
        self.stepped = false;
        Ok(())
    }

    /// Cumulative expert pool hit/miss counters.
    pub(super) fn fetched(&self) -> Fetched {
        self.pin.pool.fetched()
    }

    /// Read back the last forward pass's logit row (for `teacher-forcing` scoring).
    pub fn logits(&self) -> Result<Vec<f32>> {
        ensure!(self.stepped, "logits() called before any forward step");
        let bytes = self.logits.copy_out()?;
        f32s_le(&bytes).context("ragged logit readback")
    }

    /// Route one chunk's `rows` rows for layer `l`: the router GEMM over every row at once, the
    /// host softmax, the device top-k, then the renormalised rank weights.
    ///
    /// The weights are the values decode computes — `scores[e] / sum` over the rank-ordered
    /// selection, `sum` folded in that same order — because the rank combiner multiplies by
    /// them, and a different rounding here would move the last bit of every routed row.
    pub(super) fn route_chunk(&mut self, l: usize, tokens: &[u32]) -> Result<()> {
        let rows = tokens.len();
        let (n_exp, top_k, hid) = (self.d.n_experts, self.d.top_k, self.d.hidden);
        let router = self.pin.layers[l].moe.router;
        unsafe {
            launch_gemm_bf16_rows(
                self.chunk.x_in.ptr().cast(),
                router.packed,
                self.chunk.router.ptr_mut().cast(),
                rows,
                n_exp,
                hid,
                NULL_STREAM,
            )?;
        }
        device_sync()?;
        self.chunk
            .router
            .copy_out_prefix(&mut self.chunk_host.router_bytes, rows * n_exp * size_of::<f32>())?;
        let probs = &mut self.chunk_host.probs[..rows * n_exp];
        f32_from_le(&self.chunk_host.router_bytes, probs)?;
        for row in probs.chunks_exact_mut(n_exp) {
            softmax(row);
        }
        self.chunk.router.copy_in_at(0, as_le_bytes(probs))?;
        unsafe {
            launch_topk_rows_i32(
                self.chunk.router.ptr().cast(),
                self.chunk.sel.ptr_mut().cast(),
                rows,
                n_exp,
                top_k,
                NULL_STREAM,
            )?;
        }
        device_sync()?;
        let sel_bytes = rows * top_k * size_of::<i32>();
        self.chunk.sel.copy_out_prefix(&mut self.chunk_host.sel_bytes, sel_bytes)?;

        let sel = &self.chunk_host.sel_bytes;
        let weights = &mut self.chunk_host.weights[..rows * top_k];
        for r in 0..rows {
            let row = &probs[r * n_exp..(r + 1) * n_exp];
            let sum = topk_weight_row(
                row,
                &sel[r * top_k * 4..],
                top_k,
                &mut weights[r * top_k..(r + 1) * top_k],
            )?;
            check_router_sum(l, top_k, sum)?;
        }
        self.chunk.weights.copy_in_at(0, as_le_bytes(weights))?;
        Ok(())
    }

    /// Run the routed experts of one chunk: gather each expert's selected rows, run the FP8
    /// block-128 SwiGLU over them, and scatter each row's `down_proj` into its rank slot.
    ///
    /// **The pool's protection epoch is per expert GROUP, not per layer.** `Fp8ExpertPool` sizes
    /// its slab `top_k + pinned.len()` and admits misses only into the `top_k` slots beyond the
    /// pinned prefix, so an epoch that tried to hold a whole layer's ~512 selected experts would
    /// exhaust the pool (it bails rather than evicting a protected slot). Each epoch therefore
    /// carries at most `top_k` experts and retires their GEMVs with one `device_sync` before the
    /// next `begin_batch` rotates the protection set — the same invariant decode's per-layer
    /// epoch holds, sized to the slots the partition actually grants.
    pub(super) fn moe_experts_chunk(&mut self, l: usize, base: usize, rows: usize) -> Result<()> {
        let (n_exp, top_k) = (self.d.n_experts, self.d.top_k);
        let mut groups = std::mem::take(&mut self.chunk_host.groups);
        for g in &mut groups {
            g.clear();
        }
        let shape = RouteShape { rows, n_exp, top_k };
        group_selections(l, &self.chunk_host.sel_bytes, shape, &mut groups)?;
        let live: Vec<usize> = (0..n_exp).filter(|&e| !groups[e].is_empty()).collect();
        for epoch in live.chunks(top_k) {
            self.run_epoch(l, EpochInput {
                base,
                experts: epoch,
                groups: &groups,
            })?;
        }
        self.chunk_host.groups = groups;
        Ok(())
    }

    /// One protection epoch: retire the previous epoch's GEMVs before the pool may overwrite a
    /// slot they read, open the epoch's protection, then run each of its experts over the rows
    /// that selected it.
    fn run_epoch(&mut self, l: usize, input: EpochInput<'_>) -> Result<()> {
        let EpochInput {
            base,
            experts,
            groups,
        } = input;
        device_sync()?;
        self.pin.pool.begin_batch();
        for &e in experts {
            self.run_expert_group(l, base, (e, &groups[e]))?;
        }
        Ok(())
    }

    /// One expert's selected rows: gather, quantize, `gate`/`up` SwiGLU, quantize, `down`, scatter.
    fn run_expert_group(&mut self, l: usize, _base: usize, group: (usize, &[(u32, u32)])) -> Result<()> {
        let (e, pairs) = group;
        let (hid, inter) = (self.d.hidden, self.d.moe_inter);
        let n = pairs.len();
        self.chunk.sel_idx.copy_in_at(0, as_le_bytes(pairs))?;
        self.moe_move(true, n)?;
        #[cfg(feature = "pred-probe")]
        if let Some(probe) = &mut self.prefill_probe {
            probe.capture_group_input(super::probe::GroupInput {
                layer: l,
                expert: e,
                base: _base,
                pairs,
                sel_x: &self.chunk.sel_x,
                hidden: hid,
            })?;
        }
        let slot = self.pin.pool.resolve(l, e)?;
        let gate_src = self.chunk.sel_gate.ptr();
        let gate_dst = self.chunk.sel_gate.ptr_mut();
        // SAFETY: `sel_x` holds `n` gathered `hidden`-wide rows. `moe_tail` has already
        // quantized the source `x_in` once for the whole chunk, exactly as decode does before
        // its expert loop; this gather must NOT quantize a second time. The weight grids are
        // the pool's resident slot.
        unsafe {
            for (w, out) in [
                (slot.gate, self.chunk.sel_gate.ptr_mut()),
                (slot.up, self.chunk.sel_up.ptr_mut()),
            ] {
                launch_gemm_fp8_bf16_rows(
                    self.chunk.sel_x.ptr().cast(),
                    w.packed,
                    w.scale,
                    out.cast(),
                    n,
                    inter,
                    hid,
                    FP8_BLOCK,
                    NULL_STREAM,
                )?;
            }
            launch_swiglu(
                gate_src.cast(),
                self.chunk.sel_up.ptr().cast(),
                n * inter,
                gate_dst.cast(),
                NULL_STREAM,
            )?;
            launch_act_quant_f8_prefix(
                gate_src.cast(),
                gate_dst.cast(),
                n,
                inter,
                inter,
                FP8_BLOCK,
                NULL_STREAM,
            )?;
            launch_gemm_fp8_bf16_rows(
                gate_src.cast(),
                slot.down.packed,
                slot.down.scale,
                self.chunk.sel_down.ptr_mut().cast(),
                n,
                hid,
                inter,
                FP8_BLOCK,
                NULL_STREAM,
            )?;
        }
        self.moe_move(false, n)
    }

    /// Gather selected activations or scatter one expert's down rows: the same uploaded pairs
    /// drive both indexed copies, so there is no per-pair host launch loop.
    fn moe_move(&mut self, gather: bool, n: usize) -> Result<()> {
        let (src, dst) = if gather {
            (self.chunk.x_in.ptr(), self.chunk.sel_x.ptr_mut())
        } else {
            (self.chunk.sel_down.ptr(), self.chunk.acc.ptr_mut())
        };
        let m = MoeMove {
            src: src.cast(),
            dst: dst.cast(),
            pairs: self.chunk.sel_idx.ptr().cast(),
            shape: MoveShape {
                n,
                hid: self.d.hidden,
                top_k: self.d.top_k,
            },
        };
        if gather {
            moe_move_with(launch_moe_gather_rows, m)
        } else {
            moe_move_with(launch_moe_scatter_rows, m)
        }
    }
}

/// A chunk's routing shape: its rows, its expert count, and the top-k width.
#[derive(Clone, Copy)]
struct RouteShape {
    rows: usize,
    n_exp: usize,
    top_k: usize,
}

/// Group the chunk's `(row, rank)` selections by expert id, refusing an out-of-range id.
fn group_selections(l: usize, sel: &[u8], shape: RouteShape, groups: &mut [Vec<(u32, u32)>]) -> Result<()> {
    for r in 0..shape.rows {
        for k in 0..shape.top_k {
            let b = (r * shape.top_k + k) * size_of::<i32>();
            let e = i32::from_le_bytes([sel[b], sel[b + 1], sel[b + 2], sel[b + 3]]);
            ensure!(
                e >= 0 && (e as usize) < shape.n_exp,
                "layer {l}: top-k index {e} outside 0..{}",
                shape.n_exp
            );
            groups[e as usize].push((r as u32, k as u32));
        }
    }
    Ok(())
}

/// Decode little-endian f32 `bytes` into `dst`, refusing a ragged length.
pub(super) fn f32_from_le(bytes: &[u8], dst: &mut [f32]) -> Result<()> {
    ensure!(
        bytes.len() == std::mem::size_of_val(dst),
        "ragged f32 readback: {} bytes for {} floats",
        bytes.len(),
        dst.len()
    );
    for (dst, b) in dst.iter_mut().zip(bytes.chunks_exact(4)) {
        *dst = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    Ok(())
}

/// The router's renormalisation sum must be positive and finite (trap T15/T25); the message
/// names the layer so a degenerate row is locatable. ONE authority: the token-sequential router
/// (`forward::moe_route`) and the chunk router check the same quantity.
pub(super) fn check_router_sum(l: usize, top_k: usize, sum: f32) -> Result<()> {
    ensure!(
        sum > 0.0 && sum.is_finite(),
        "layer {l}: router top-{top_k} probabilities sum to {sum}"
    );
    Ok(())
}

/// The reference's normalized router weight: division in f32, then narrowing to BF16.
pub(super) fn normalized_weight(prob: f32, sum: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(prob / sum))
}

/// Fold one row's top-k readback into `weights`: `probs[e] / sum`, `sum` in rank order.
///
/// Returns `sum` so the caller can refuse a degenerate router row once, with the layer named.
fn topk_weight_row(
    probs: &[f32],
    sel: &[u8],
    top_k: usize,
    weights: &mut [f32],
) -> Result<f32> {
    let mut sum = 0.0f32;
    for k in 0..top_k {
        let e = topk_index(sel, k)?;
        ensure!(
            e < probs.len(),
            "top-k index {e} outside {} router outputs",
            probs.len()
        );
        sum += probs[e];
    }
    for (k, w) in weights.iter_mut().enumerate().take(top_k) {
        let e = topk_index(sel, k)?;
        *w = normalized_weight(probs[e], sum);
    }
    Ok(sum)
}

/// Read rank `k`'s expert id from the top-k readback bytes.
fn topk_index(sel: &[u8], k: usize) -> Result<usize> {
    let b = k * size_of::<i32>();
    let e = i32::from_le_bytes([sel[b], sel[b + 1], sel[b + 2], sel[b + 3]]);
    ensure!(e >= 0, "top-k returned a negative expert id {e}");
    Ok(e as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_weights_narrow_to_bf16_after_division() {
        let prob = 0.1f32;
        let sum = 0.3f32;
        let got = normalized_weight(prob, sum);
        let want = bf16_to_f32(f32_to_bf16(prob / sum));
        assert_eq!(got, want);
        assert_ne!(got, prob / sum);
    }
}
