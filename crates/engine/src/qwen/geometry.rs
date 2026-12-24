//! The Qwen members' derived widths, residency floor sizing, and startup refusals — deviceless
//! arithmetic shared by `pin`, `engine`, `forward`, and `gdn`.
//!
//! QSA geometry, KV/indexer sizing, and YaRN rotary schedules are owned by `super::qsa` and
//! `super::indexer`; this module delegates to `QsaGeom::from_config` / `QsaGeom::sizing` rather
//! than duplicating them.

use super::qsa::QsaGeom;
use anyhow::{Result, ensure};
use rivoli_artifact::qwen_config::QwenTextConfig;
use rivoli_artifact::qwen_config::member::ExpertArith;
use rivoli_core::residency::{Bytes, Floor};

/// Bytes per f32 element (device activations, recurrent states, widened norms).
const F32: usize = 4;

/// The most tokens one decode step carries: the token it owes plus the drafts it verifies. Three
/// drafts beat two on prose, code, chat and Chinese (Qwen4-35B-A3B, 128 tokens each, 2026-12-24),
/// at 49-71 % of them accepted; `gemm_bf16` folds four rows for the weight traffic of one.
pub const STEP_ROWS: usize = 4;

/// Whether the run drafts with the checkpoint's extra sparse-attention + MoE layer (`--mtp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Speculative(pub bool);

impl Speculative {
    /// Layers with routed experts: the decoder's, and the draft layer.
    pub fn moe_layers(self, cfg: &QwenTextConfig) -> usize {
        cfg.n_layers + usize::from(self.0)
    }

    /// The slots one step's routed experts need at once: `top_k` per row it may carry.
    pub fn streaming_slots(self, cfg: &QwenTextConfig) -> usize {
        cfg.top_k * if self.0 { STEP_ROWS } else { 1 }
    }
}

/// Composed widths derived once from `QwenTextConfig` and validated against kernel ceilings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub hidden: usize,
    pub hc_count: usize,
    pub hc_stream: usize,
    pub hc_lowrank: usize,
    pub n_layers: usize,
    pub n_gdn: usize,
    pub n_qsa: usize,
    pub gdn_qk_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_dk: usize,
    pub gdn_dv: usize,
    pub gdn_key_width: usize,
    pub gdn_val_width: usize,
    pub gdn_qkv_width: usize,
    pub gdn_conv_taps: usize,
    pub ple_host: usize,
    pub ple_conv_taps: usize,
    pub ple_conv_dilation: usize,
    pub ple_conv_state_len: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    /// The member's routed-expert arithmetic; part of the pin so a config swap is refused.
    pub expert_arith: ExpertArith,
}

impl Dims {
    /// Derive all composed widths and enforce kernel-level ceilings at the door.
    pub fn from_config(cfg: &QwenTextConfig) -> Result<Self> {
        ensure!(
            cfg.hc_count <= 64,
            "hc_count {} exceeds gated_residual_collapse_f32's 64-branch limit",
            cfg.hc_count
        );
        ensure!(
            cfg.linear_key_head_dim <= 1024 && cfg.linear_value_head_dim <= 1024,
            "GDN head dims ({}, {}) exceed gdn_recurrent_f32's 1024 limit",
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim
        );
        ensure!(
            (2..=16).contains(&cfg.linear_conv_kernel_dim),
            "linear_conv_kernel_dim {} is outside short_conv_silu_f32's 2..=16",
            cfg.linear_conv_kernel_dim
        );
        let n_qsa = cfg.sparse_attention_layers();
        let n_gdn = cfg.n_layers - n_qsa;
        let expert_arith = cfg.expert_arith()?;
        let ple_host = cfg.ple_host_layer()?;
        let ple_conv_dilation = cfg.ngram_size;
        let ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * ple_conv_dilation;
        Ok(Self {
            hidden: cfg.hidden,
            hc_count: cfg.hc_count,
            hc_stream: cfg.hc_stream(),
            hc_lowrank: cfg.hc_lowrank,
            n_layers: cfg.n_layers,
            n_gdn,
            n_qsa,
            gdn_qk_heads: cfg.linear_num_key_heads,
            gdn_v_heads: cfg.linear_num_value_heads,
            gdn_dk: cfg.linear_key_head_dim,
            gdn_dv: cfg.linear_value_head_dim,
            gdn_key_width: cfg.gdn_key_width(),
            gdn_val_width: cfg.gdn_value_width(),
            gdn_qkv_width: cfg.gdn_qkv_width(),
            gdn_conv_taps: cfg.linear_conv_kernel_dim,
            ple_host,
            ple_conv_taps: cfg.ple_conv_kernel_size,
            ple_conv_dilation,
            ple_conv_state_len,
            n_experts: cfg.num_experts,
            top_k: cfg.top_k,
            moe_inter: cfg.moe_inter,
            shared_inter: cfg.shared_expert_intermediate_size,
            expert_arith,
        })
    }

    /// Bytes of GDN recurrent state, conv window and projected step rows across the GDN layers —
    /// the first two twice when a rollback needs a saved carry — plus PLE dilated conv state and
    /// host conv-weight copy (context-independent).
    pub fn gdn_state_bytes(&self, speculative: Speculative) -> usize {
        let carry =
            self.gdn_v_heads * self.gdn_dk * self.gdn_dv + self.gdn_qkv_width * self.gdn_conv_taps;
        let carries = 1 + usize::from(speculative.0);
        let proj = STEP_ROWS * (self.gdn_qkv_width + self.gdn_val_width + 2 * self.gdn_v_heads);
        let ple_conv = self.hc_stream * self.ple_conv_state_len * F32;
        let ple_conv_w_host = self.hc_stream * self.ple_conv_taps * F32;
        self.n_gdn * (carries * carry + proj) * F32 + ple_conv + ple_conv_w_host
    }

    /// Bytes of QSA KV + indexer caches and per-layer scratch at `max_ctx`, delegated to `QsaGeom`.
    /// The draft layer is one more such layer.
    pub fn qsa_bytes(
        &self,
        cfg: &QwenTextConfig,
        (max_ctx, speculative): (usize, Speculative),
    ) -> Result<(usize, usize)> {
        let qsa = QsaGeom::from_config(cfg, max_ctx)?;
        let n_qsa = self.n_qsa + usize::from(speculative.0);
        let sizing = qsa.sizing(n_qsa)?;
        Ok((
            sizing.total_kv_and_indexer_bytes,
            sizing.per_layer_scratch_bytes * n_qsa,
        ))
    }

    /// Bytes of the decode step's non-QSA activation scratch, [`STEP_ROWS`] rows of nearly all of
    /// it (hyper-connections, GDN, MoE, head logits). PLE runs in the prefill's tile buffers.
    pub fn trunk_scratch_bytes(&self, vocab: usize) -> usize {
        let ffn_in = 2 * self.shared_inter + self.n_experts + 1;
        // hc stream, rhat, mix
        let row = self.hc_stream * 3
            // [low | inject], low after its SiLU, scale
            + self.hc_lowrank * 2
            + self.hc_count * 2
            // x_in, sub, tmp_h
            + self.hidden * 3
            // GDN onorm
            + self.gdn_val_width
            // MoE: the stacked projection and its host copy, shared SwiGLU, expert gate/up/out,
            // each layer's rank weights
            + ffn_in * 2
            + self.shared_inter
            + self.top_k * (self.moe_inter * 2 + self.hidden)
            + (self.n_layers + 1) * self.top_k
            // Head: logits + argmax
            + vocab
            + 2;
        // One of each: the zero injection, GDN's convolved QKV and its heads.
        (STEP_ROWS * row + self.hc_count + self.gdn_qkv_width + self.gdn_val_width) * F32
    }
}

/// How many prompt rows one layer-major prefill chunk carries.
///
/// A chunk is the unit of the residency reorder: every row of the chunk walks layer 0, then
/// every row walks layer 1, and so on, so each `(layer, expert)` the router selects is streamed
/// and used by all of its rows before the next layer rotates the pool's batch protection. 4096
/// is the largest power of two whose activation scratch (the 4-wide residual stream plus the
/// per-rank down accumulator) stays under a gigabyte at this checkpoint's widths — see
/// [`ChunkGeom::bytes`], which the P6 floor charges — while a 1M-token prompt is 245 chunks.
pub const PREFILL_CHUNK: usize = 4096;

/// The row tile every batched prefill launch runs over.
///
/// The row-batched projections do `rows` launches' worth of work in ONE dispatch; 512 cuts
/// the QSA/indexer dispatch count 64-fold against the original 8 while keeping tile
/// scratch small relative to the chunk buffers; recurrent state still advances row by row.
pub const PREFILL_ROWS: usize = 512;

/// Element counts of the chunk-shaped scratch a layer-major prefill allocates.
///
/// **ONE authority.** [`crate::qwen::engine::PrefillBufs`] allocates from these fields and
/// [`floor_terms`] charges [`Self::bytes`] into the P6 floor, so a buffer cannot grow without
/// the floor seeing it. Chunk-sized buffers are indexed by the chunk's row; tile-sized ones by
/// the row within a [`PREFILL_ROWS`] tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkGeom {
    pub chunk: usize,
    pub rows: usize,
    /// `[chunk][hc_count][hidden]` — the chunk's 4-wide Gated Residual stream.
    pub stream: usize,
    /// `[chunk][hc_count]` — one sublayer wrapper's write scales per row.
    pub scale: usize,
    /// `[chunk][hc_count][hidden]` — the collapse stage's normed stream.
    pub rhat: usize,
    /// `[chunk][hc_count][hidden]` — `mix_up`'s output.
    pub mix: usize,
    /// `[chunk][hc_count]` — `block_inject`'s output.
    pub inject: usize,
    /// `[chunk][hc_lowrank]` — `mix_down`'s output before the SiLU.
    pub low: usize,
    /// `[chunk][hidden]` — the sublayer activation the GR read collapses into.
    pub x_in: usize,
    /// `[rows][hidden]` — one tile's attention output.
    pub sub_tile: usize,
    /// `[chunk][hidden]` — the shared expert's `down_proj` output, before its sigmoid scale.
    pub tmp_h: usize,
    /// `[chunk][hidden]` — the shared expert's sigmoid-scaled output.
    pub sub: usize,
    /// `[chunk][hidden]` — the rank combine's output (the MoE sublayer's `sub`).
    pub moe_out: usize,
    /// `[chunk][n_experts]` — router logits, then the same rows holding softmax probabilities.
    pub router: usize,
    /// `[chunk]` — shared-expert gate logits, then their sigmoid.
    pub sg: usize,
    /// `[chunk][top_k]` — the renormalised rank weights the combine folds.
    pub weights: usize,
    /// `[chunk][top_k]` i32 — the routed expert per `(row, rank)`.
    pub sel: usize,
    /// `[chunk][2]` u32 — one expert group's `(row, rank)` pairs, counted as f32 words.
    pub sel_idx: usize,
    /// `[chunk][hidden]` — the gathered activation rows of one expert group.
    pub sel_x: usize,
    /// `[chunk][moe_inter]` — the gathered group's `gate_proj` output.
    pub sel_gate: usize,
    /// `[chunk][moe_inter]` — the gathered group's `up_proj` output.
    pub sel_up: usize,
    /// `[chunk][hidden]` — the gathered group's `down_proj` output.
    pub sel_down: usize,
    /// `[chunk][top_k][hidden]` — the per-rank down accumulator the combine folds.
    pub acc: usize,
    /// `[rows][hidden]` — the gathered n-gram embedding.
    pub ple_embed: usize,
    /// `[rows][hc_stream]` — `key_proj`, then its norm in place.
    pub ple_key: usize,
    /// `[rows][hidden]` — `value_proj`.
    pub ple_val: usize,
    /// `[rows][hc_stream]` — the branch-gated values, then their conv norm in place.
    pub ple_v: usize,
    /// `[rows][hc_stream]` — the PLE query norm of the stream tile.
    pub ple_norm_q: usize,
    /// `[rows][gdn_qkv_width]` — the batched `in_proj_qkv`.
    pub gdn_qkv: usize,
    /// `[rows][gdn_val_width]` — the batched `in_proj_z`.
    pub gdn_z: usize,
    /// `[rows][gdn_v_heads]` — the batched `in_proj_a`.
    pub gdn_a: usize,
    /// `[rows][gdn_v_heads]` — the batched `in_proj_b`.
    pub gdn_b: usize,
    /// `[rows][gdn_qkv_width]` — the post-conv, post-SiLU QKV of each row.
    pub gdn_conv: usize,
    /// `[rows][gdn_val_width]` — the recurrence's output.
    pub gdn_o: usize,
    /// `[rows][gdn_val_width]` — the gated head norm.
    pub gdn_onorm: usize,
}

impl ChunkGeom {
    /// Derive every chunk buffer's element count from the composed widths.
    pub fn new(d: &Dims) -> Self {
        let (chunk, rows) = (PREFILL_CHUNK, PREFILL_ROWS);
        let (hid, hc_stream, hc) = (d.hidden, d.hc_stream, d.hc_count);
        Self {
            chunk,
            rows,
            stream: chunk * hc_stream,
            scale: chunk * hc,
            rhat: chunk * hc_stream,
            mix: chunk * hc_stream,
            inject: chunk * hc,
            low: chunk * d.hc_lowrank,
            x_in: chunk * hid,
            sub_tile: rows * hid,
            tmp_h: chunk * hid,
            sub: chunk * hid,
            moe_out: chunk * hid,
            router: chunk * d.n_experts,
            sg: chunk,
            weights: chunk * d.top_k,
            sel: chunk * d.top_k,
            sel_idx: 2 * chunk,
            sel_x: chunk * hid,
            sel_gate: chunk * d.moe_inter,
            sel_up: chunk * d.moe_inter,
            sel_down: chunk * hid,
            acc: chunk * d.top_k * hid,
            ple_embed: rows * hid,
            ple_key: rows * hc_stream,
            ple_val: rows * hid,
            ple_v: rows * hc_stream,
            ple_norm_q: rows * hc_stream,
            gdn_qkv: rows * d.gdn_qkv_width,
            gdn_z: rows * d.gdn_val_width,
            gdn_a: rows * d.gdn_v_heads,
            gdn_b: rows * d.gdn_v_heads,
            gdn_conv: rows * d.gdn_qkv_width,
            gdn_o: rows * d.gdn_val_width,
            gdn_onorm: rows * d.gdn_val_width,
        }
    }

    /// Total bytes of chunk scratch — the term [`floor_terms`] adds to the P6 floor.
    ///
    /// Spelled as a fold over the fields rather than a hand-written sum so a field added to
    /// [`Self`] is charged the moment [`Self::new`] fills it.
    pub fn bytes(&self) -> usize {
        let floats = [
            self.stream,
            self.scale,
            self.rhat,
            self.mix,
            self.inject,
            self.low,
            self.x_in,
            self.sub_tile,
            self.tmp_h,
            self.sub,
            self.moe_out,
            self.router,
            self.sg,
            self.weights,
            self.sel,
            self.sel_idx,
            self.sel_x,
            self.sel_gate,
            self.sel_up,
            self.sel_down,
            self.acc,
            self.ple_embed,
            self.ple_key,
            self.ple_val,
            self.ple_v,
            self.ple_norm_q,
            self.gdn_qkv,
            self.gdn_z,
            self.gdn_a,
            self.gdn_b,
            self.gdn_conv,
            self.gdn_o,
            self.gdn_onorm,
        ];
        floats.iter().sum::<usize>() * F32
    }
}

/// Everything the P6 floor charges before the first expert is pinned, by name.
///
/// `partition` only refuses a budget BELOW the floor, so a lost term lowers the bound silently;
/// the names are what a test can hold each charge to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloorTerms {
    pub resident: Bytes,
    /// QSA K/V and indexer caches at the configured context, plus the GDN and PLE state.
    pub kv_and_state: Bytes,
    pub trunk_scratch: Bytes,
    pub qsa_scratch: Bytes,
    pub chunk_scratch: Bytes,
    /// The streaming slots one step's routed experts need at once.
    pub slots: Bytes,
}

impl FloorTerms {
    /// The terms as the four charges `partition` takes.
    pub fn floor(self) -> Floor {
        Floor {
            always_resident: self.resident,
            kv_at_max_ctx: self.kv_and_state,
            scratch: Bytes(self.trunk_scratch.0 + self.qsa_scratch.0 + self.chunk_scratch.0),
            slot_bytes: self.slots,
        }
    }
}

/// The floor of `cfg` at `max_ctx`, given the two sizes only the artifact and the pool know: the
/// `resident` tier and one expert `slot`.
pub fn floor_terms(
    cfg: &QwenTextConfig,
    (max_ctx, speculative): (usize, Speculative),
    resident: Bytes,
    slot: Bytes,
) -> Result<FloorTerms> {
    let d = Dims::from_config(cfg)?;
    let (qsa_kv, qsa_scratch) = d.qsa_bytes(cfg, (max_ctx, speculative))?;
    Ok(FloorTerms {
        resident,
        kv_and_state: Bytes((qsa_kv + d.gdn_state_bytes(speculative)) as u64),
        trunk_scratch: Bytes(d.trunk_scratch_bytes(cfg.vocab) as u64),
        qsa_scratch: Bytes(qsa_scratch as u64),
        chunk_scratch: Bytes(ChunkGeom::new(&d).bytes() as u64),
        slots: Bytes(speculative.streaming_slots(cfg) as u64 * slot.0),
    })
}

/// Refuse a context length `text`'s member cannot run, at the door before any allocation.
pub fn check_context(text: &QwenTextConfig, max_ctx: usize) -> Result<()> {
    let limit = text.context_limit()?;
    let (member, native) = (limit.member, text.max_position_embeddings);
    let reason = match limit.yarn_factor {
        Some(factor) => format!("{member}'s YaRN ceiling ({factor} x its native {native})"),
        None => format!("{member}'s native ceiling, which no YaRN extends"),
    };
    crate::seam::check_context_bounds(max_ctx, limit.ceiling(native), &reason)
}

#[cfg(test)]
pub(crate) fn shipped_test_config() -> rivoli_artifact::qwen_config::QwenConfig {
    #![allow(clippy::expect_used)]
    const SHIPPED: &str = include_str!("../../../../docs/measurement/qwen-reference/config.json");
    rivoli_artifact::schema::parse_config(SHIPPED).expect("shipped config parses")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use super::*;
    use crate::qwen::indexer::{NATIVE_MAX_CTX, RopeSchedule, YARN_1M_MAX_CTX};

    fn qwen4_moe_text() -> QwenTextConfig {
        rivoli_artifact::schema::parse_config::<rivoli_artifact::qwen_config::Qwen4MoeConfig>(
            include_str!("../../../../docs/measurement/qwen4-35b-a3b-reference/config.json"),
        )
        .expect("qwen4 config parses")
        .text
    }

    #[test]
    fn shipped_config_dims_and_ctx_scaling() {
        let cfg = shipped_test_config();
        let d = Dims::from_config(&cfg.text).expect("dims derive");
        assert_eq!((d.n_gdn, d.n_qsa), (36, 12));
        assert_eq!(d.ple_host, 1, "ple_layer_ids [2] is 1-indexed -> layer 1");
        assert_eq!(d.ple_conv_state_len, 9, "(4-1)*3 = 9");
        // 36 * (48 * 128 * 128 * 4) = 113,246,208 B (~108 MiB) plus conv windows
        assert!(d.gdn_state_bytes(Speculative(false)) > 100 << 20);
        // QSA KV scales 2x; the indexer cache has constant `compress_ratio` pending rows plus
        // tile-sized `uniform_w`/`scores_dev` alongside `max_blocks` block keys and `scores_host`.
        let kv = |ctx, on| {
            let (kv, _) = d
                .qsa_bytes(&cfg.text, (ctx, Speculative(on)))
                .expect("sizing");
            kv
        };
        let kv_1k = kv(1024, false);
        let kv_2k = kv(2048, false);
        let idx_bytes = |ctx: usize| {
            let max_blocks = (ctx / 4).max(1);
            let tile = crate::qwen::qsa::QSA_TILE_ROWS_MAX;
            ((8 + max_blocks) * 128 + tile * 4 + (tile + 1) * max_blocks) * 4
        };
        assert_eq!(kv_1k, 12 * (2 * 1024 * 512 * 4 + idx_bytes(1024)));
        assert_eq!(kv_2k, 12 * (2 * 2048 * 512 * 4 + idx_bytes(2048)));
        // The draft layer keeps one more cache of the same size.
        assert_eq!(kv(2048, true), 13 * kv_2k / 12);
        // 1M context: 12 layers * (4 GiB f32 KV + 0.63 GiB indexer) = 55.5 GiB
        // fits inside the 124 GiB box alongside resident trunk weights.
        let kv_1m = kv(YARN_1M_MAX_CTX, false);
        assert_eq!(
            kv_1m,
            12 * (2 * YARN_1M_MAX_CTX * 512 * 4 + idx_bytes(YARN_1M_MAX_CTX))
        );
    }

    #[test]
    fn expert_arith_follows_the_member() {
        let flash = shipped_test_config();
        let arith = |t| Dims::from_config(t).expect("dims derive").expert_arith;
        assert_eq!(arith(&flash.text), ExpertArith::Pow2Prescaled);
        assert_eq!(arith(&qwen4_moe_text()), ExpertArith::AmaxDivBf16);
    }

    /// Bytes of f32 buffers with these shapes.
    fn f32s(shapes: &[&[usize]]) -> u64 {
        let floats: usize = shapes.iter().map(|s| s.iter().product::<usize>()).sum();
        4 * floats as u64
    }

    /// GDN projection widths `(qkv, value)`: Q and K share the key heads.
    fn gdn_widths(t: &QwenTextConfig) -> (usize, usize) {
        let key = t.linear_num_key_heads * t.linear_key_head_dim;
        let value = t.linear_num_value_heads * t.linear_value_head_dim;
        (key + key + value, value)
    }

    /// `(QSA, GDN)` layer counts from the interval, not from the `layer_types` production counts;
    /// drafting adds one sparse-attention layer.
    fn layer_split(t: &QwenTextConfig, drafts: bool) -> (u64, u64) {
        let qsa = t.n_layers / t.full_attention_interval;
        (
            (qsa + usize::from(drafts)) as u64,
            (t.n_layers - qsa) as u64,
        )
    }

    fn state_by_shape(t: &QwenTextConfig, ctx: usize, drafts: bool) -> u64 {
        let (n_qsa, n_gdn) = layer_split(t, drafts);
        let (qkv, value) = gdn_widths(t);
        let blocks = ctx / 4;
        let qsa = f32s(&[
            &[2, ctx, t.num_key_value_heads, t.head_dim],
            // The finished block keys, then the raw keys of the open block and of the one before it,
            // which a rollback can reopen.
            &[blocks + 8, t.indexer_head_dim],
            // Score weights, device scores, host scores.
            &[512, t.indexer_n_heads],
            &[512, blocks],
            &[blocks],
        ]);
        // The carry, and its copy from before the drafts.
        let carries = 1 + usize::from(drafts);
        let gdn = f32s(&[
            &[
                carries,
                t.linear_num_value_heads,
                t.linear_key_head_dim,
                t.linear_value_head_dim,
            ],
            &[carries, qkv, t.linear_conv_kernel_dim],
            // Four step rows of projections: QKV, the output gate, the decay and write gates.
            &[4, qkv + value + 2 * t.linear_num_value_heads],
        ]);
        // The PLE convolution's dilated history, then its weights.
        let ple_rows = (t.ple_conv_kernel_size - 1) * t.ngram_size + t.ple_conv_kernel_size;
        n_qsa * qsa + n_gdn * gdn + f32s(&[&[ple_rows, t.hc_count, t.hidden]])
    }

    fn trunk_by_shape(t: &QwenTextConfig) -> u64 {
        let (qkv, value) = gdn_widths(t);
        let ffn = 2 * t.shared_expert_intermediate_size + t.num_experts + 1;
        f32s(&[
            // Residual stream, rhat, mix.
            &[4, 3, t.hc_count, t.hidden],
            // Low beside inject, low after its SiLU, scale; then the draft norm's zero injection.
            &[4, 2, t.hc_lowrank + t.hc_count],
            &[t.hc_count],
            // x_in, sub, tmp_h.
            &[4, 3, t.hidden],
            // The normed heads per row, then one row's convolved QKV and its heads.
            &[5, value],
            &[qkv],
            // Shared gate and up, router and shared gate scalar as one projection; its host copy.
            &[4, 2, ffn],
            &[4, t.shared_expert_intermediate_size],
            &[4, t.top_k, 2 * t.moe_inter + t.hidden],
            // Rank weights of every layer and the draft layer.
            &[4, t.n_layers + 1, t.top_k],
            // Logits, then the argmax pick.
            &[4, t.vocab + 2],
        ])
    }

    fn qsa_scratch_by_shape(t: &QwenTextConfig, drafts: bool) -> u64 {
        let (n_qsa, _) = layer_split(t, drafts);
        let kv = t.num_key_value_heads * t.head_dim;
        let idx_q = t.indexer_n_heads * t.indexer_head_dim;
        // One decode row and a 512-row tile hold the same projections.
        let rows = 1 + 512;
        let per_layer = f32s(&[
            // Q fused with its gate, then Q, gate and output apart.
            &[rows, 2 + 3, t.n_heads, t.head_dim],
            &[rows, 2, kv],
            &[rows, idx_q + t.indexer_head_dim],
            // Selected block ids.
            &[512, t.indexer_budget / 4],
            // Gathered K and V: the token budget plus an unfinished block of three.
            &[2, t.indexer_budget + 3, kv],
        ]);
        n_qsa * per_layer
    }

    fn chunk_by_shape(t: &QwenTextConfig) -> u64 {
        let (qkv, value) = gdn_widths(t);
        f32s(&[
            // Per chunk row: stream, rhat, mix; scale, inject; low.
            &[4096, 3, t.hc_count, t.hidden],
            &[4096, 2, t.hc_count],
            &[4096, t.hc_lowrank],
            // x_in, tmp_h, sub, moe_out, sel_x, sel_down.
            &[4096, 6, t.hidden],
            // Router row, shared gate, then the ranks' weights and ids, then a (row, rank) pair.
            &[4096, t.num_experts + 1],
            &[4096, 2, t.top_k],
            &[4096, 2],
            &[4096, 2, t.moe_inter],
            &[4096, t.top_k, t.hidden],
            // Per tile row: sub_tile, PLE embedding and value; PLE key, gated value, query norm.
            &[512, 3, t.hidden],
            &[512, 3, t.hc_count, t.hidden],
            &[512, 2, qkv],
            &[512, 3, value],
            &[512, 2, t.linear_num_value_heads],
        ])
    }

    /// Three FP8 matrices, each followed by its f32 scale per 128x128 block, on 256-byte bounds.
    fn slot_by_shape(t: &QwenTextConfig) -> u64 {
        let weight = (t.moe_inter * t.hidden) as u64;
        let grid = f32s(&[&[t.moe_inter / 128, t.hidden / 128]]);
        3 * (weight.next_multiple_of(256) + grid.next_multiple_of(256))
    }

    /// Hold every named term of `t`'s floor at `ctx` to the buffer shapes, and return the total.
    fn checked_floor(t: &QwenTextConfig, (ctx, drafts): (usize, bool), resident: u64) -> u64 {
        let slot = slot_by_shape(t);
        let f = floor_terms(t, (ctx, Speculative(drafts)), Bytes(resident), Bytes(slot))
            .expect("floor terms");
        let rows = if drafts { 4 } else { 1 };
        let rows = [
            ("resident", f.resident, resident),
            (
                "kv_and_state",
                f.kv_and_state,
                state_by_shape(t, ctx, drafts),
            ),
            ("trunk_scratch", f.trunk_scratch, trunk_by_shape(t)),
            (
                "qsa_scratch",
                f.qsa_scratch,
                qsa_scratch_by_shape(t, drafts),
            ),
            ("chunk_scratch", f.chunk_scratch, chunk_by_shape(t)),
            ("slots", f.slots, (rows * t.top_k) as u64 * slot),
        ];
        for (name, charged, by_shape) in rows {
            assert_ne!(charged.0, 0, "{name} is not charged at ctx {ctx}");
            assert_eq!(charged.0, by_shape, "{name} at ctx {ctx}");
        }
        let total = f.floor().total().0;
        let by_shape: u64 = rows.iter().map(|r| r.2).sum();
        assert_eq!(total, by_shape, "the floor loses a term at ctx {ctx}");
        total
    }

    /// The converted artifacts' `resident.safetensors` lengths plus the pin's 64 MiB of slack.
    const MOE_RESIDENT: u64 = 5_650_830_755 + (64 << 20);
    const FLASH_RESIDENT: u64 = 9_895_548_529 + (64 << 20);

    #[test]
    fn every_floor_term_is_charged_at_the_size_of_its_buffers() {
        let (moe, flash) = (qwen4_moe_text(), shipped_test_config().text);
        for ctx in [4096, 1_048_576] {
            for drafts in [false, true] {
                checked_floor(&moe, (ctx, drafts), MOE_RESIDENT);
                checked_floor(&flash, (ctx, drafts), FLASH_RESIDENT);
            }
        }
    }

    /// The port plan's device need with every expert pinned
    /// (`docs/investigations/qwen4-35b-a3b-port.md` §4).
    #[test]
    fn the_floor_plus_every_expert_is_the_planned_device_need() {
        let t = qwen4_moe_text();
        let experts = (t.n_layers * t.num_experts) as u64 * slot_by_shape(&t);
        for (ctx, planned) in [
            (4096, "37.1"),
            (32_768, "38.3"),
            (262_144, "48.5"),
            (1_048_576, "83.1"),
        ] {
            let need = checked_floor(&t, (ctx, false), MOE_RESIDENT) + experts;
            let gib = need as f64 / (1u64 << 30) as f64;
            assert_eq!(format!("{gib:.1}"), planned, "GiB at ctx {ctx}");
        }
    }

    /// The pool is device-only, so its slot layout is held to the same shapes where it compiles.
    #[cfg(feature = "rocm")]
    #[test]
    fn the_pool_lays_a_slot_out_at_the_size_the_floor_is_tested_with() {
        for t in [qwen4_moe_text(), shipped_test_config().text] {
            let slot = crate::qwen::pool::Fp8ExpertPool::slot_bytes(t.hidden, t.moe_inter);
            assert_eq!(slot as u64, slot_by_shape(&t));
        }
    }

    /// The refusals of the door and of the rotary schedule at `max_ctx`, in that order.
    fn refusals(text: &QwenTextConfig, max_ctx: usize) -> (String, String) {
        let door = check_context(text, max_ctx).expect_err("the door refuses");
        let rope = RopeSchedule::from_config(text, max_ctx).expect_err("no schedule");
        (door.to_string(), rope.to_string())
    }

    #[test]
    fn extended_member_keeps_its_native_and_yarn_boundaries() {
        let text = shipped_test_config().text;
        assert!(check_context(&text, 0).is_err());
        assert!(check_context(&text, 1).is_err());
        for (ctx, yarn) in [
            (2, false),
            (NATIVE_MAX_CTX, false),
            (NATIVE_MAX_CTX + 1, true),
            (YARN_1M_MAX_CTX, true),
        ] {
            check_context(&text, ctx).expect("inside the ceiling");
            let rope = RopeSchedule::from_config(&text, ctx).expect("schedule");
            assert_eq!(rope.is_yarn(), yarn, "schedule at {ctx}");
        }
        let (door, rope) = refusals(&text, YARN_1M_MAX_CTX + 1);
        assert!(
            door.contains("exceeds 1048576: Qwen3.8-Flash-Next's YaRN ceiling"),
            "{door}"
        );
        assert!(rope.contains("outside 1..=1048576"), "{rope}");
    }

    #[test]
    fn native_member_stops_at_its_own_length_on_the_default_schedule() {
        let mut text = qwen4_moe_text();
        assert_eq!(text.max_position_embeddings, 1_048_576);
        // The two members' shipped ceilings are the same number, so only the second length can
        // tell this member's own ceiling from the sibling's.
        for native in [1_048_576, 4096] {
            text.max_position_embeddings = native;
            check_context(&text, native).expect("its own ceiling is admitted");
            assert_eq!(
                RopeSchedule::from_config(&text, native).expect("native schedule"),
                RopeSchedule::Default {
                    rotary_dim: 64,
                    theta: 1e7,
                    max_ctx: native,
                }
            );
            let (door, rope) = refusals(&text, native + 1);
            let want = format!("exceeds {native}: Qwen4-35B-A3B's native ceiling");
            assert!(door.contains(&want), "{door}");
            assert!(
                rope.contains("Qwen4-35B-A3B declares no YaRN extension"),
                "{rope}"
            );
        }
    }

    #[test]
    fn native_member_refuses_a_yarn_rope_type() {
        let mut text = qwen4_moe_text();
        text.rope_parameters.rope_type = "yarn".to_owned();
        let err = RopeSchedule::from_config(&text, 4096).expect_err("no factor to run");
        let msg = err.to_string();
        assert!(msg.contains("declares no YaRN extension"), "{msg}");
    }
}
