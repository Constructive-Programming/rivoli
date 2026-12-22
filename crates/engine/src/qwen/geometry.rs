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

/// Bytes per f32 element (device activations, recurrent states, widened norms).
const F32: usize = 4;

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

    /// Bytes of GDN recurrent state + conv window across all 36 GDN layers plus PLE dilated conv
    /// state and host conv-weight copy (context-independent).
    pub fn gdn_state_bytes(&self) -> usize {
        let per_layer_state = self.gdn_v_heads * self.gdn_dk * self.gdn_dv * F32;
        let per_layer_conv = self.gdn_qkv_width * self.gdn_conv_taps * F32;
        let ple_conv = self.hc_stream * self.ple_conv_state_len * F32;
        let ple_conv_w_host = self.hc_stream * self.ple_conv_taps * F32;
        self.n_gdn * (per_layer_state + per_layer_conv) + ple_conv + ple_conv_w_host
    }

    /// Bytes of QSA KV + indexer caches and per-layer scratch at `max_ctx`, delegated to `QsaGeom`.
    pub fn qsa_bytes(&self, cfg: &QwenTextConfig, max_ctx: usize) -> Result<(usize, usize)> {
        let qsa = QsaGeom::from_config(cfg, max_ctx)?;
        let sizing = qsa.sizing(self.n_qsa)?;
        Ok((
            sizing.total_kv_and_indexer_bytes,
            sizing.per_layer_scratch_bytes * self.n_qsa,
        ))
    }

    /// Bytes of non-QSA activation scratch (hyper-connections, GDN, MoE, PLE, head logits).
    pub fn trunk_scratch_bytes(&self, vocab: usize) -> usize {
        (
            // hc stream, rhat, mix_low, mix_up, inject, scale, sub, x_in, tmp_h
            self.hc_stream * 3
                + self.hc_lowrank
                + self.hc_count * 2
                + self.hidden * 3
                // GDN scratch: qkv, qkv_conv, z, a, b, o, onorm
                + self.gdn_qkv_width * 2
                + self.gdn_val_width * 3
                + self.gdn_v_heads * 2
                // MoE scratch: router_logits, shared gate/up/out, expert gate/up/out/acc
                + self.n_experts
                + self.shared_inter * 2
                + self.moe_inter * 2
                + self.hidden * 2
                // PLE scratch: ple_embed + ple_val (hidden*2), plus all 5 hc_stream device buffers
                // (ple_key, ple_norm_k, ple_norm_q, ple_v, ple_v_norm).
                + self.hidden * 2
                + self.hc_stream * 5
                // Head: logits + argmax
                + vocab
                + 2
        ) * F32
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
/// The row-batched GEMMs (`gemm_bf16_rows`, `gemm_fp8_bf16_rows`) put one wave on each
/// `(row, output)`, so a tile's cost is `rows` launches' worth of waves in ONE dispatch; 512 cuts
/// the QSA/indexer dispatch count 64-fold against the original 8 while keeping tile
/// scratch small relative to the chunk buffers; recurrent state still advances row by row.
pub const PREFILL_ROWS: usize = 512;

/// Element counts of the chunk-shaped scratch a layer-major prefill allocates.
///
/// **ONE authority.** [`crate::qwen::engine::PrefillBufs`] allocates from these fields and
/// `plan_partition` charges [`Self::bytes`] into the P6 floor, so a buffer cannot grow without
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

    /// Total bytes of chunk scratch — the term `plan_partition` adds to the P6 floor.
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
        assert!(d.gdn_state_bytes() > 100 << 20);
        // QSA KV scales 2x; the indexer cache has constant `compress_ratio` pending rows plus
        // tile-sized `uniform_w`/`scores_dev` alongside `max_blocks` block keys and `scores_host`.
        let (kv_1k, _) = d.qsa_bytes(&cfg.text, 1024).expect("1k sizing");
        let (kv_2k, _) = d.qsa_bytes(&cfg.text, 2048).expect("2k sizing");
        let idx_bytes = |ctx: usize| {
            let max_blocks = (ctx / 4).max(1);
            let tile = crate::qwen::qsa::QSA_TILE_ROWS_MAX;
            ((4 + max_blocks) * 128 + tile * 4 + (tile + 1) * max_blocks) * 4
        };
        assert_eq!(kv_1k, 12 * (2 * 1024 * 512 * 4 + idx_bytes(1024)));
        assert_eq!(kv_2k, 12 * (2 * 2048 * 512 * 4 + idx_bytes(2048)));
        // 1M context: 12 layers * (4 GiB f32 KV + 128 MiB+16 B+2 MiB indexer) = 49.52 GiB
        // fits inside the 124 GiB box alongside resident trunk weights.
        let (kv_1m, _) = d.qsa_bytes(&cfg.text, YARN_1M_MAX_CTX).expect("1M sizing");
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
