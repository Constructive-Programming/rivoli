//! The V4.1 decode engine: every device buffer a token needs, allocated once.
//!
//! **The caches are the architecture, and the reference decides their shape.** Each layer
//! owns a sliding-window ring (`Attention._window_kv` writes it every call); only the four
//! KV-source layers own a compressed cache, and the layers between a source and the next one
//! read that source's compressed region. So a layer's attend buffer is `[own ring ‖ source
//! compressed]`, and a producer's pooled blocks are replicated into every consumer's cache
//! when they are emitted. That replication is what keeps the attend a single contiguous
//! buffer — the alternative, joining two buffers per layer per token, is a device copy on the
//! hot path.
//!
//! **The indexer's K cache is per owner.** Layers 2/8/14/20 derive index keys from their own
//! compressed latent; layers 24/28/32/36 are index sources that do NOT own a key and read
//! layer 20's cache. `IndexState::k_owner` is that fact, resolved once at construction.
//!
//! **Every device buffer is allocated here.** A decode allocates nothing on the hot path;
//! the two host round-trips that remain (the router's logits and the indexer's score matrix)
//! reuse vectors sized at construction, and the Engram gate reuses its own.

use super::ROWS;
use super::compress::Compressor;
use super::engram::EngramTables;
use super::geometry::{FP8_BLOCK, Geom};
use crate::device::DeviceBuf;
use crate::moe_shared::{MoeDims, MoeState};
use crate::v4::engine::{ARGMAX_BYTES, Ceiling, RopeTables, bind_step, reset_tail};
use crate::v4::geometry::LayerKind;
use crate::v4::rope::Params;
use crate::v41::pin::V41Pin;
use anyhow::{Context, Result, ensure};
use rivoli_artifact::quant::read_f32;
use rivoli_artifact::v41_config::V41TextConfig;
use rivoli_backend::fill_u32;
use rivoli_core::v41_schedule::{
    ENGRAM_LAYERS, INDEX_SOURCES, KV_SOURCES, LayerId, compress_ratio,
};

/// One index-source layer's persistent scored-selection state.
///
/// `wproj` and `wk` are the pin's f32 placements narrowed to the bf16 the GEMM indexes — the
/// same reason [`crate::v4::kvcompress::narrow_to_bf16`] exists: handing `launch_gemm_bf16`
/// the f32 pointer is a row-stride error, not a precision loss.
pub(super) struct IndexState {
    pub(super) wproj: DeviceBuf,
    /// Present exactly on the four KV sources (`owns_k`).
    pub(super) wk: Option<DeviceBuf>,
    /// The layer whose `k_cache` this indexer scores against — itself on an owner, the latest
    /// owner at or before it otherwise.
    pub(super) k_owner: usize,
    /// The index-key cache, present exactly on an owner: `[max_ctx/ratio, index_head_dim]`.
    pub(super) k_cache: Option<DeviceBuf>,
    pub(super) k_rows: usize,
}

/// One layer's persistent decode state.
pub(super) struct LayerState {
    pub(super) kind: LayerKind,
    pub(super) ratio: usize,
    /// `[window + max_ctx/ratio, head_dim]` f32 — ring first, then the source's compressed
    /// region. A ratio-0 layer's buffer is the ring alone.
    pub(super) cache: DeviceBuf,
    pub(super) cache_rows: usize,
    /// `[window, head_dim]` f32, slot for slot with the ring: what a multi-row verify block's
    /// draft rows are about to overwrite. The ring holds exactly `window` rows, so a draft row
    /// at `q` evicts position `q - window`, which every surviving row still attends; a
    /// rejection must put it back (see [`V41Engine::stash_ring`]).
    pub(super) ring_stash: DeviceBuf,
    pub(super) comp: Option<Compressor>,
    pub(super) indexer: Option<IndexState>,
}

impl LayerState {
    /// Copy ring slots `[first, first + n)` from the ring to its stash, or back.
    fn copy_ring(
        &mut self,
        span: (usize, usize),
        (win, row): (usize, usize),
        to_stash: bool,
    ) -> Result<()> {
        let (ring, stash) = (self.cache.ptr_mut(), self.ring_stash.ptr_mut());
        let (dst, src) = match to_stash {
            true => (stash, ring.cast_const()),
            false => (ring, stash.cast_const()),
        };
        // SAFETY: the ring prefix of `cache` and `ring_stash` each hold `win` rows of `row`
        // bytes on the primary, distinct allocations that outlive the null stream.
        unsafe { copy_ring_span((dst, src), span, (win, row)) }
    }
}

/// Copy ring slots `[first, first + n)` (mod `win`) of `row` bytes each between two buffers
/// laid out like the ring — a wrap is at most two contiguous copies. Shared by the target's
/// rollback and the DSpark drafter's, which own the same eviction (a rejected row at `q`
/// overwrites position `q - win`).
///
/// # Safety
/// `dst` and `src` each hold `win · row` bytes on the current device, do not overlap, and
/// outlive the null stream, which orders the copies.
pub(crate) unsafe fn copy_ring_span(
    (dst, src): (*mut u8, *const u8),
    (first, n): (usize, usize),
    (win, row): (usize, usize),
) -> Result<()> {
    ensure!(n <= win, "{n} rows overrun the {win}-row window ring");
    let s = first % win;
    let head = n.min(win - s);
    [(s, head), (0, n - head)]
        .into_iter()
        .filter(|&(_, k)| k > 0)
        // SAFETY: each span ends at or before slot `win`; forwarded from this fn's contract.
        .try_for_each(|(at, k)| unsafe {
            rivoli_backend::memcpy_dtod_async(
                dst.add(at * row),
                src.add(at * row),
                k * row,
                rivoli_backend::NULL_STREAM,
            )
        })
}

/// Everything one V4.1 decode needs that does not vary between tokens.
pub struct V41Engine<'a> {
    pub(super) pin: V41Pin,
    pub(super) cfg: &'a V41TextConfig,
    pub(super) geom: Geom,
    pub(super) rope: RopeTables,
    pub(super) layers: Vec<LayerState>,
    pub(super) range: std::ops::Range<usize>,
    /// The KV ceiling and the whole-prompt row bound it implies — [`Ceiling`], the same type
    /// the V4 engine is sized by, so `max_m == max_ctx - 1` has one author on both arms.
    pub(super) ceil: Ceiling,
    /// The token ids of the step in flight. Held because the router's selection bias is
    /// indexed by token on no layer of this arm — but `forward` still validates each id
    /// against the vocabulary, and the vector is the one place that happens once.
    pub(super) step_ids: Vec<u32>,
    /// Every token of the sequence so far, in position order. The Engram hash is an n-gram
    /// over the PREVIOUS tokens, so a decode step cannot compute it from its own id alone.
    pub(super) history: Vec<u32>,

    /// `h` and its double buffer. `hc_post`'s `y` must not alias `residual`, so the residual
    /// stream flips buffers per sublayer.
    pub(super) h: [DeviceBuf; 2],
    pub(super) cur: usize,
    /// `hc_pre`'s collapsed sublayer input, and its fp8-quantized copy for the projections.
    pub(super) xw: DeviceBuf,
    pub(super) xq: DeviceBuf,
    /// `a_qr`'s fp8-quantized copy — the second activation the attention projections read,
    /// quantized once per sublayer rather than at each projection, so it sits with `xq`.
    pub(super) a_qrq: DeviceBuf,
    pub(super) post: DeviceBuf,
    pub(super) comb: DeviceBuf,
    /// The sublayer output `hc_post` consumes.
    pub(super) sub: DeviceBuf,

    /// This step's KV entry, `[max_m, head_dim]` — the window KV every layer computes. ONE
    /// row serving every head (shared-K=V MQA), which is why it leads the per-head scratch
    /// below rather than sitting inside it.
    pub(super) a_kv: DeviceBuf,
    pub(super) a_qr: DeviceBuf,
    pub(super) a_q: DeviceBuf,
    pub(super) a_o: DeviceBuf,
    pub(super) a_y: DeviceBuf,
    /// The shared prefill buffer: `[max_m prompt rows ‖ max_m compressed blocks]`.
    ///
    /// One buffer, not forty, because a layer's prompt KV is needed only while that layer
    /// attends and the source's pooled blocks sit in the tail until the next producer
    /// overwrites them. The decode caches keep their own copies.
    pub(super) pf: DeviceBuf,
    pub(super) pf_rows: usize,

    /// The assembled attend indices, host then device.
    pub(super) idx_host: Vec<i32>,
    pub(super) idx_dev: DeviceBuf,
    /// The selection the latest index source published for this forward, `[rows, index_topk]`.
    /// Layers between sources reuse it by design, not by recomputation.
    pub(super) topk_host: Vec<i32>,
    pub(super) topk_valid: bool,
    /// Columns in [`Self::topk_host`] — `min(index_topk, n_comp)`, which is zero at the very
    /// start of a sequence and therefore cannot be assumed to be `index_topk`.
    pub(super) topk_width: usize,
    /// The candidate-block mask the layer-20 source published, `[rows, max_blocks]`.
    pub(super) cand_host: Vec<bool>,

    /// Indexer q rows, per-head weights, and the raw score matrix.
    pub(super) ix_q: DeviceBuf,
    pub(super) ix_keys: DeviceBuf,
    pub(super) ix_w: DeviceBuf,
    pub(super) ix_score: DeviceBuf,
    pub(super) ix_score_host: Vec<u8>,

    /// The two Engram tables and the device/host staging one apply needs.
    pub(super) engram: EngramTables,
    pub(super) eng_rows: DeviceBuf,
    pub(super) eng_kv: DeviceBuf,
    pub(super) eng_rows_host: Vec<f32>,
    pub(super) eng_h_host: Vec<u8>,
    /// In-flight background prefetch of layers 1 and 14 Engram rows (launched at layer 0).
    pub(super) eng_prefetch: [Option<std::thread::JoinHandle<Result<Vec<f32>>>>; 2],
    /// `q_weight · k_weight` resident on device (`[hc · dim]` f32 per Engram slot).
    pub(super) eng_weight: Vec<DeviceBuf>,
    /// `hc_pre_mix` carries `pre_mix` (`[max_m, hc]`) across sublayers: `make_identity_pre_mix`
    /// at layer 0, then each sublayer's `hc_mixes` produces `pre_mix` for the *next* sublayer.
    pub(super) head_pre: DeviceBuf,
    pub(super) hc_pre_mix: DeviceBuf,
    /// Captured `h.mean(dim=2)` at target layers `[37, 38, 39]` (`[3 * dim]` f32) for DSpark.
    /// Only populated when `dspark_capture` is true (zero overhead on stock decode).
    pub(super) dspark_capture: bool,
    pub(super) dspark_hidden: Vec<f32>,
    /// Verify-row snapshots and the last prompt's resume point ([`super::resume::Resume`]).
    pub(super) resume: super::resume::Resume,
    pub(super) head_x: DeviceBuf,
    pub(super) logits: DeviceBuf,
    /// 4-row batched verify head buffers (`head_x` and `logits` for `launch_gemv_bf16_r4`).
    pub(super) verify_head_x: DeviceBuf,
    pub(super) verify_logits: DeviceBuf,
    /// The routed path's whole state — router scratch, pool result, streams. Shared with
    /// the V4 arm, so a fix to the ticket protocol cannot land in one arm only.
    pub(super) moe: MoeState,
    pub(super) hits0: u64,
    pub(super) misses0: u64,
    pub(super) prof: crate::telemetry::Phases,
    /// The decode loop's argmax result: one i32 index then one f32 value — device, then the
    /// host copy the blocking D2H fills.
    pub(super) argmax_dev: DeviceBuf,
    pub(super) argmax_host: Vec<u8>,
}

const ENGRAM_ROW_F32: usize =
    rivoli_artifact::engram::HASH_COLS * rivoli_artifact::engram::HEAD_DIM;

impl<'a> V41Engine<'a> {
    /// The KV ceiling this engine allocated for, in tokens.
    pub fn max_ctx(&self) -> usize {
        self.ceil.max_ctx()
    }

    /// Build the engine over `pin`, opening the two Engram side files from `dir`.
    ///
    /// Every allocation happens here. `max_ctx` is the run's hard ceiling, and
    /// [`Ceiling::max_m`] is the whole-prompt row bound it implies — one author for
    /// `max_ctx - 1` on both arms.
    pub fn new(dir: &str, pin: V41Pin, cfg: &'a V41TextConfig, max_ctx: usize) -> Result<Self> {
        let range = check_pin_range(&pin, cfg)?;
        let (geom, ceil) = (Geom::from_config(cfg)?, Ceiling::new(max_ctx)?);
        let (max_m, pf_rows, nh, hd) =
            (ceil.max_m(), ceil.max_m() * 2, geom.n_heads, geom.head_dim);
        let f32s = |n: usize| DeviceBuf::new(n * std::mem::size_of::<f32>());
        let mut e = Self {
            rope: RopeTables::from_params(rope_params(cfg), cfg.rope_theta as f32, max_ctx),
            layers: build_layers(&pin, cfg, &range, ceil)?,
            range,
            ceil,
            step_ids: Vec::with_capacity(max_m),
            history: Vec::with_capacity(max_ctx),
            h: [f32s(max_m * geom.hc_dim())?, f32s(max_m * geom.hc_dim())?],
            cur: 0,
            xw: f32s(max_m * geom.dim)?,
            xq: f32s(max_m * geom.dim)?,
            post: f32s(max_m * geom.hc)?,
            comb: f32s(max_m * geom.hc * geom.hc)?,
            sub: f32s(max_m * geom.dim)?,
            head_pre: f32s(max_m * geom.hc)?,
            hc_pre_mix: f32s(max_m * geom.hc)?,
            dspark_capture: false,
            dspark_hidden: Vec::new(),
            resume: Default::default(),
            a_qr: f32s(max_m * geom.q_lora_rank)?,
            a_qrq: f32s(max_m * geom.q_lora_rank)?,
            a_q: f32s(max_m * nh * hd)?,
            a_kv: f32s(max_m * hd)?,
            a_o: f32s(max_m * nh * hd)?,
            a_y: f32s(max_m * geom.o_groups * geom.o_lora_rank)?,
            pf: f32s(pf_rows * hd)?,
            pf_rows,
            idx_host: Vec::with_capacity(max_m * (geom.window + geom.index_topk)),
            idx_dev: DeviceBuf::new(max_m * (geom.window + geom.index_topk) * size_of::<i32>())?,
            topk_host: vec![-1; max_m * geom.index_topk],
            topk_valid: false,
            topk_width: 0,
            cand_host: vec![false; max_m * max_ctx.div_ceil(cfg.candidate_block_size.max(1))],
            ix_q: f32s(max_m * geom.index_n_heads * geom.index_head_dim)?,
            ix_keys: f32s(max_ctx * geom.index_head_dim)?,
            ix_w: f32s(max_m * geom.index_n_heads)?,
            ix_score: f32s(max_m * max_ctx)?,
            ix_score_host: Vec::new(),
            engram: EngramTables::open(dir)?,
            eng_rows: f32s(max_m * ENGRAM_ROW_F32)?,
            eng_kv: f32s(max_m * (geom.hc_dim() + geom.dim))?,
            eng_rows_host: vec![0.0; max_m * ENGRAM_ROW_F32],
            eng_h_host: Vec::new(),
            eng_prefetch: [None, None],
            eng_weight: engram_weights(&pin, geom.hc_dim())?,
            head_x: f32s(geom.dim)?,
            logits: f32s(cfg.vocab_size)?,
            verify_head_x: f32s(4 * geom.dim)?,
            verify_logits: f32s(4 * cfg.vocab_size)?,
            moe: build_moe(cfg, geom.dim, max_m)?,
            // Zeros, not the pool's counters: `reset` below is the one author of the
            // baseline, and a second copy of that read here is a clone of the V4
            // constructor's besides.
            hits0: 0,
            misses0: 0,
            prof: crate::telemetry::Phases::default(),
            argmax_dev: DeviceBuf::new(ARGMAX_BYTES)?,
            argmax_host: Vec::new(),
            pin,
            cfg,
            geom,
        };
        e.reset()?;
        // The constructor's `hits0: 0` is only correct because `reset` rebases onto the pool's
        // counters; a run that reported every resident expert as a miss would look like a
        // residency change, so the invariant is checked where it is created.
        debug_assert_eq!(e.hits0, e.pin.routed.hits());
        Ok(e)
    }
}

fn check_pin_range(pin: &V41Pin, cfg: &V41TextConfig) -> Result<std::ops::Range<usize>> {
    let range = pin.layer_range();
    ensure!(
        range.start == 0,
        "this artifact holds layers [{}, {}) and a decode must start at layer 0",
        range.start,
        range.end
    );
    if range.end < cfg.num_hidden_layers {
        tracing::warn!(
            "PARTIAL ARTIFACT: layers [0, {}) of {} — this is NOT the model",
            range.end,
            cfg.num_hidden_layers
        );
    }
    Ok(range)
}

fn build_moe(cfg: &V41TextConfig, dim: usize, max_m: usize) -> Result<MoeState> {
    MoeState::new(MoeDims {
        inter: cfg.moe_intermediate_size,
        n_experts: cfg.n_routed_experts,
        dim,
        top_k: cfg.num_experts_per_tok,
        route_scale: cfg.routed_scaling_factor as f32,
        limit: cfg.swiglu_limit as f32,
        max_m,
        rows: ROWS,
        fp8_block: FP8_BLOCK,
    })
}

fn rope_params(cfg: &V41TextConfig) -> Params {
    Params::of(
        cfg.qk_rope_head_dim,
        cfg.compress_rope_theta,
        (
            cfg.rope_scaling.original_max_position_embeddings,
            cfg.rope_scaling.factor,
            cfg.rope_scaling.beta_fast as f64,
            cfg.rope_scaling.beta_slow as f64,
        ),
    )
}

impl<'a> V41Engine<'a> {
    /// The pool's fetch counters plus the (unused) secondary tier's — totals; the arm
    /// rebases with [`crate::seam::Fetched::since`].
    pub(super) fn fetched(&self) -> crate::seam::Fetched {
        self.pin.routed.fetched()
    }

    /// The layers whose caches hold KV source `layer`'s compressed region: the source and
    /// every layer up to the next source. The compressor writes each emitted block to all of
    /// them, and a restored state must too.
    pub(super) fn kv_members(&self, layer: usize) -> std::ops::Range<usize> {
        let next = KV_SOURCES
            .iter()
            .copied()
            .find(|&s| s > layer)
            .unwrap_or(self.range.end);
        layer..next
    }

    /// Clear every persistent cache and the MoE accumulator — between sequences, not
    /// between tokens.
    pub(super) fn reset(&mut self) -> Result<()> {
        let hd = self.geom.head_dim;
        for st in &mut self.layers {
            let bytes = st.cache_rows * hd * size_of::<f32>();
            // SAFETY: allocated at exactly this size; nothing is in flight.
            unsafe { fill_u32(st.cache.ptr_mut(), 0, bytes)? };
            if let Some(c) = &mut st.comp {
                c.reset()?;
            }
        }
        self.moe.reset(self.geom.dim)?;
        self.topk_valid = false;
        let f = self.fetched();
        reset_tail(f, &mut self.cur, &mut self.hits0, &mut self.misses0);
        Ok(())
    }

    /// Bind this step's token ids and bound its position; returns the row count.
    pub(super) fn begin_step(&mut self, ids: &[u32], start_pos: usize) -> Result<usize> {
        let m = bind_step(ids, start_pos, (self.ceil.max_m(), self.ceil.max_ctx()))?;
        self.step_ids.clear();
        self.step_ids.extend_from_slice(ids);
        if start_pos == 0 {
            self.history.clear();
        } else {
            ensure!(
                self.history.len() == start_pos,
                "position {start_pos} into a {}-token history",
                self.history.len()
            );
        }
        self.history.extend_from_slice(ids);
        self.topk_valid = false;
        Ok(m)
    }

    /// Save every layer's ring slots for positions `[first, first + n)` before a verify block
    /// writes them: the draft rows of a block at `pos` are `first = pos + 1`, `n = draft.len()`
    /// (row 0 is `cur`, which is always kept). Measured 2026-12-09: without it the first
    /// rejection past position `window` (128) changed the next logit's bits, and the ids left
    /// plain greedy 24 tokens later (`tests/dspark-lossless.sh`).
    pub(super) fn stash_ring(&mut self, first: usize, n: usize) -> Result<()> {
        self.copy_ring_slots((first, n), true)
    }

    /// Roll the last multi-row verify block at `pos` with `m` rows back to the state
    /// immediately after row `row` (`row == hit`, keeping `cur` and the `hit` accepted drafts):
    /// every KV producer's pooling carry, and the ring slots the rejected rows overwrote.
    pub fn rollback_after_row(&mut self, row: usize, (pos, m): (usize, usize)) -> Result<()> {
        for st in &mut self.layers {
            if let Some(c) = st.comp.as_mut() {
                c.restore_after_row(row)?;
            }
        }
        self.copy_ring_slots((pos + row + 1, m - row - 1), false)
    }

    /// Copy ring slots `[first, first + n)` between each layer's ring and its stash.
    fn copy_ring_slots(&mut self, span: (usize, usize), to_stash: bool) -> Result<()> {
        let geom = (self.geom.window, self.geom.head_dim * size_of::<f32>());
        self.layers
            .iter_mut()
            .try_for_each(|st| st.copy_ring(span, geom, to_stash))
    }

    /// Drop the ids past `len` — the history half of rolling a rejected verify block back.
    pub fn truncate_history(&mut self, len: usize) {
        self.history.truncate(len);
    }
}

/// Every layer's persistent state, in artifact order.
fn build_layers(
    pin: &V41Pin,
    cfg: &V41TextConfig,
    range: &std::ops::Range<usize>,
    ceil: Ceiling,
) -> Result<Vec<LayerState>> {
    let geom = Geom::from_config(cfg)?;
    let mut layers = Vec::with_capacity(range.len());
    for l in range.clone() {
        layers.push(build_one_layer(pin, cfg, &geom, (l, ceil))?);
    }
    Ok(layers)
}

fn build_one_layer(
    pin: &V41Pin,
    cfg: &V41TextConfig,
    geom: &Geom,
    (l, ceil): (usize, Ceiling),
) -> Result<LayerState> {
    let id = LayerId::new(l).with_context(|| format!("layer {l} outside the text stack"))?;
    let ratio = compress_ratio(id) as usize;
    let kind = LayerKind::from_ratio(ratio);
    let owns_kv = KV_SOURCES.contains(&l);
    let compressed_rows = if ratio == 0 {
        0
    } else {
        ceil.max_ctx().div_ceil(ratio)
    };
    let cache_rows = geom.window + compressed_rows;
    let lp = pin.layer(l)?;
    let comp = build_compressor(cfg, lp, (l, ratio, owns_kv, ceil.max_m()))?;
    let indexer = build_indexer(geom, lp, (l, ratio, owns_kv, ceil.max_ctx()))?;
    Ok(LayerState {
        kind,
        ratio,
        cache: DeviceBuf::new(cache_rows * geom.head_dim * size_of::<f32>())?,
        cache_rows,
        ring_stash: DeviceBuf::new(geom.window * geom.head_dim * size_of::<f32>())?,
        comp,
        indexer,
    })
}

fn build_compressor(
    cfg: &V41TextConfig,
    lp: &crate::v41::pin::V41LayerPin,
    (l, ratio, owns_kv, max_m): (usize, usize, bool, usize),
) -> Result<Option<Compressor>> {
    if !owns_kv {
        ensure!(
            lp.compressor.is_none(),
            "layer {l} is not a KV source but carries a compressor"
        );
        return Ok(None);
    }
    let cw = lp
        .compressor
        .as_ref()
        .with_context(|| format!("KV source layer {l} has no compressor weights"))?;
    Ok(Some(Compressor::new(cfg, cw, ratio, max_m)?))
}

fn build_indexer(
    geom: &Geom,
    lp: &crate::v41::pin::V41LayerPin,
    (l, ratio, owns_kv, max_ctx): (usize, usize, bool, usize),
) -> Result<Option<IndexState>> {
    if !INDEX_SOURCES.contains(&l) {
        ensure!(
            lp.indexer.is_none(),
            "layer {l} is not an index source but carries an indexer"
        );
        return Ok(None);
    }
    let iw = lp
        .indexer
        .as_ref()
        .with_context(|| format!("index source layer {l} has no indexer weights"))?;
    let k_owner = if owns_kv {
        l
    } else {
        *KV_SOURCES
            .iter()
            .take_while(|&&s| s <= l)
            .last()
            .context("an index source with no KV owner at or before it")?
    };
    let k_rows = max_ctx.div_ceil(ratio);
    let wk = iw
        .key
        .as_ref()
        .map(|k| crate::v4::kvcompress::narrow_to_bf16(k.wk, geom.index_head_dim * geom.head_dim))
        .transpose()?;
    let k_cache = owns_kv
        .then(|| DeviceBuf::new(k_rows * geom.index_head_dim * size_of::<f32>()))
        .transpose()?;
    Ok(Some(IndexState {
        wproj: crate::v4::kvcompress::narrow_to_bf16(
            iw.weights_proj,
            geom.index_n_heads * geom.dim,
        )?,
        wk,
        k_owner,
        k_cache,
        k_rows,
    }))
}

/// `q_weight · k_weight` per Engram slot, computed once at construction and uploaded to device
/// so `launch_engram_gate_f32` runs without host round-trips.
fn engram_weights(pin: &V41Pin, width: usize) -> Result<Vec<DeviceBuf>> {
    let mut out = Vec::with_capacity(ENGRAM_LAYERS.len());
    for &l in ENGRAM_LAYERS.iter() {
        let ew = pin
            .layer(l)?
            .engram
            .as_ref()
            .with_context(|| format!("Engram layer {l} has no block in this artifact"))?;
        let mut q = Vec::new();
        let mut k = Vec::new();
        // SAFETY: `q`/`k` are the pin's `[hc, dim]` f32 placements, outliving this call;
        // no kernel is in flight at construction.
        unsafe {
            DeviceBuf::copy_out_raw(ew.q.cast(), width * size_of::<f32>(), &mut q)?;
            DeviceBuf::copy_out_raw(ew.k.cast(), width * size_of::<f32>(), &mut k)?;
        }
        let prod: Vec<f32> = read_f32(&q)
            .iter()
            .zip(read_f32(&k).iter())
            .map(|(a, b)| a * b)
            .collect();
        let mut dev = DeviceBuf::new(width * size_of::<f32>())?;
        dev.copy_in_at(0, crate::device::as_le_bytes(&prod))?;
        out.push(dev);
    }
    Ok(out)
}
