//! Behavioral oracle and boundary gates for Qwen Sparse Attention (QSA) and its lightning
//! indexer (`crates/engine/src/qwen/{indexer,qsa}.rs`).
//!
//! # First-party expectations and red-proof matrix
//!
//! Every test below scores a behavioral claim against first-party reference values (the vendored
//! S2 goldens in `crates/oracles/tests/qwen-anchor-*.bin`, the vendored `config.json`, or exact
//! mathematical formulas from `docs/reference/qwen-architecture.md` §3 & §7) and names the
//! concrete red proof that turns it red:
//!
//! 1. **Oracle block-key & score parity** (`qsa_indexer_matches_first_party_prefill_oracle`):
//!    reproduces `pooled_keys` (`kbar`) and `scores` from the vendored S2 prefill golden
//!    (`qwen-anchor-prefill-qwen-anchor-1.bin`, layer 3) within the measured `indexer` tolerance
//!    (`1.14e-4`). Red proofs: RoPE at block end instead of block start (trap T7, ~1.77e-1),
//!    dropping ReLU (trap T6, ~6.87e-1), or dropping `1/sqrt(d)` (~3.90e0).
//! 2. **Dense-to-sparse boundary** (`qsa_dense_at_or_below_budget_and_sparse_above`):
//!    at real budget 2048 / ratio 4 (`block_topk = 512`), `visible <= 2051` is provably dense
//!    (`0..visible`), while `visible == 2052` (513 complete blocks) selects strictly 512 blocks
//!    (2048 tokens) and drops the lowest-scoring block; `visible == 2055` (513 blocks + 3 tail)
//!    keeps 512 top blocks + all 3 unscored tail tokens = 2051 tokens (traps T8/T19). Red proof:
//!    a silent dense fallback or `block_topk + 1` fails the token count and dropped-block asserts.
//! 3. **Positional / partial RoPE order & aliasing**
//!    (`qsa_partial_rope_and_in_place_aliasing_match_reference`):
//!    partial split-half RoPE rotates `[0..rotary_dim)` in place while leaving `[rotary_dim..hd)`
//!    bit-identical (trap T16), and `HostIndexerState::prepare_query_in_place` +
//!    `apply_sigmoid_output_gate_in_place` match out-of-place references bit-for-bit. Red proof:
//!    interleaved pairing or tail-dim rotation reddens immediately.
//! 4. **Per-head Q/gate split (trap T4)** (`qsa_per_head_q_gate_split_and_sigmoid_gate`):
//!    verifies head `h` owns `[2*h*hd .. (2*h+1)*hd)` for Q and `[(2*h+1)*hd .. (2*h+2)*hd)` for
//!    gate, and distinguishes it from a naive `[all_Q | all_gate]` block split. Red proof: block
//!    split fails on distinct per-head draws.
//! 5. **First-party selection + output oracle across dense→sparse boundary + red proofs**
//!    (`qsa_first_party_selection_and_output_across_sparse_boundary_with_red_proofs`):
//!    computes independent first-party selections and exact f64 attention outputs on a 24-token
//!    sequence crossing `dense_token_ceiling = 11`, asserts `qsa_step_host` matches both, and
//!    proves three defects redden immediately: wrong dense selection (dropping a visible token),
//!    wrong top-k (picking a dropped block instead of the top-k blocks), and dropped tail
//!    (omitting the unscored `visible % 4` tail tokens).
//! 6. **Device-host parity across dense→sparse boundary (`#[cfg(feature = "rocm")]`)**
//!    (`qsa_device_matches_host_across_dense_to_sparse_boundary`):
//!    drives `QsaDeviceState::step_token` across the same 24-token sequence (positions 0..=10
//!    dense, 11..=23 sparse with D2D KV gather) and asserts exact selection equality plus
//!    numerical parity of `o_proj(gated_attn_out)` against the independent host reference.
//! 7. **1M YaRN schedule, refusal of unsupported configs, and exact pin-floor sizing**
//!    (`qsa_yarn_1m_schedule_and_pin_floor_sizing`, `qsa_refuses_unsupported_rope_and_positions`):
//!    verifies factor-4 YaRN from native 262,144 → 1,048,576 produces NTK-by-parts ramp bounds
//!    `(14, 22)` and `attention_factor = 0.1 * ln(4) + 1 = 1.138629436111989`
//!    (`qwen-architecture.md` §7), verifies exact 1M per-layer KV + indexer (`scores_dev`,
//!    `scores_host`, `uniform_w`) + per-layer scratch totals, and verifies loud refusals.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom
mod kernel_qwen_harness;
use kernel_qwen_harness as h;
#[cfg(feature = "rocm")]
#[allow(clippy::duplicate_mod)]
mod common;
use rivoli_artifact::qwen_config::{QwenConfig, QwenTextConfig};
use rivoli_artifact::schema::parse_config;
use rivoli_engine::qwen::indexer::{
    HostIndexerState, IndexerGeom, NATIVE_MAX_CTX, RopeSchedule, YARN_1M_MAX_CTX, YARN_BETA_FAST,
    YARN_BETA_SLOW, YarnRampCfg, select_tokens_for_query, yarn_ramp_bounds,
};
use rivoli_engine::qwen::qsa::{
    Bf16KvRows, QsaGeom, QsaLayerState, QsaStepInputs, SparseQuery,
    apply_sigmoid_output_gate_in_place, qsa_prefill_chunked_host, qsa_step_host,
    sparse_gqa_attend_query,
};

const REAL_CONFIG_JSON: &str = include_str!("../../../docs/measurement/qwen-reference/config.json");

fn real_text_cfg() -> QwenTextConfig {
    parse_config::<QwenConfig>(REAL_CONFIG_JSON)
        .expect("vendored Qwen config parses")
        .text
}

/// Tiny valid QSA config for fast behavioral tests that cross the dense/sparse boundary:
/// 4 Q heads, 2 KV heads, head_dim 32, rotary_dim 8, indexer 4 heads @ 24, budget 8, ratio 4
/// (block_topk = 2, dense ceiling = 11 tokens).
fn tiny_text_cfg() -> QwenTextConfig {
    let mut cfg = real_text_cfg();
    cfg.hidden = 96;
    cfg.n_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.indexer_head_dim = 24;
    cfg.indexer_budget = 8;
    cfg.indexer_compress_ratio = 4;
    cfg.max_position_embeddings = 64;
    cfg.rope_parameters.rope_theta = 10.0;
    cfg.rope_parameters.mrope_section = vec![2, 1, 1];
    cfg
}

/// Deterministic pseudo-random f32 draw in `[-0.5, 0.5]` (SplitMix64's finalizer via
/// `rivoli_core::hash::splitmix_finalize`) so every head/position is distinct and no structural
/// swap can cancel.
fn det_vec(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = rivoli_core::hash::splitmix_finalize(s);
            ((z >> 40) as f64 / ((1u64 << 24) as f64) - 0.5) as f32
        })
        .collect()
}

// ── 1. Oracle parity against the vendored S2 prefill golden ─────────────────────────────────

/// Build an [`IndexerGeom`] directly from the vendored S2 prefill golden's recorded config/widths.
fn prefill_indexer_geom(d: &h::Draw) -> IndexerGeom {
    IndexerGeom {
        n_heads: d.c("indexer_n_heads"),
        kv_heads: 1,
        head_dim: d.w("indexer_head_dim"),
        compress_ratio: d.c("indexer_compress_ratio"),
        token_budget: d.c("indexer_budget"),
        block_topk: d.w("block_topk"),
        norm_eps: 1e-6,
        rope: RopeSchedule::Default {
            rotary_dim: d.w("rotary_dim"),
            theta: d.rope_theta(),
            max_ctx: d.decode_pos(),
        },
    }
}

/// Load the vendored S2 prefill golden's layer-3 indexer tensors and recover zero-centred `w_k`
/// from block 0 of the final `k_layernorm` ladder rung.
struct PrefillGolden {
    geom: IndexerGeom,
    raw_keys: Vec<f32>,
    q_normed: Vec<f32>,
    k_norm_w: Vec<f32>,
    want_kbar: Vec<f32>,
    want_scores: Vec<f32>,
}

fn load_prefill_golden() -> PrefillGolden {
    let d = h::prefill_draw();
    let geom = prefill_indexer_geom(&d);
    let seq = geom.rope.max_ctx();
    let n_blocks = geom.complete_blocks(seq);
    let prefix = "model.layers.3.self_attn.indexer";

    let qk_flat = d.flat(&format!("{prefix}.index_qk_proj"), seq * geom.qk_width());
    let raw_keys: Vec<f32> = qk_flat
        .chunks_exact(geom.qk_width())
        .flat_map(|tok| &tok[geom.q_width()..])
        .copied()
        .collect();
    let last_rung = seq - (geom.compress_ratio - 1);
    let ladder_last = d.flat(
        &format!("{prefix}.k_layernorm#{last_rung}"),
        n_blocks * geom.head_dim,
    );
    let block0: Vec<f64> = (0..geom.head_dim)
        .map(|col| {
            let sum: f64 = (0..geom.compress_ratio)
                .map(|t| f64::from(raw_keys[t * geom.head_dim + col]))
                .sum();
            sum / geom.compress_ratio as f64
        })
        .collect();
    let rms_inv =
        1.0 / (block0.iter().map(|v| v * v).sum::<f64>() / geom.head_dim as f64 + 1e-6).sqrt();
    let k_norm_w: Vec<f32> = (0..geom.head_dim)
        .map(|col| (f64::from(ladder_last[col]) / (block0[col] * rms_inv) - 1.0) as f32)
        .collect();

    PrefillGolden {
        geom,
        raw_keys,
        q_normed: d.flat(&format!("{prefix}.q_layernorm"), seq * geom.q_width()),
        k_norm_w,
        want_kbar: d.flat(&format!("{prefix}.pooled_keys"), n_blocks * geom.head_dim),
        want_scores: d.flat(&format!("{prefix}.scores"), n_blocks),
    }
}

#[test]
fn qsa_indexer_matches_first_party_prefill_oracle() {
    let g = load_prefill_golden();
    let seq = g.geom.rope.max_ctx();
    let n_blocks = g.geom.complete_blocks(seq);
    let mut state = HostIndexerState::new(g.geom);
    assert_eq!(
        state
            .append_keys(0, &g.raw_keys, &g.k_norm_w)
            .expect("append raw keys"),
        n_blocks
    );

    let tol = h::qwen_tol("indexer");
    let kbar_err = h::rel(state.block_keys(), &g.want_kbar);
    assert!(
        kbar_err < tol,
        "pooled_keys err {kbar_err:e} exceeds indexer tol {tol:e}"
    );

    let last_pos = seq - 1;
    let mut last_q =
        g.q_normed[last_pos * g.geom.q_width()..(last_pos + 1) * g.geom.q_width()].to_vec();
    g.geom
        .rope
        .apply_heads_in_place(&mut last_q, g.geom.head_dim, last_pos)
        .expect("rope last query");
    let got_scores = state
        .score_query(last_pos, &last_q)
        .expect("score last query");
    let score_err = h::rel(&got_scores, &g.want_scores);
    assert!(
        score_err < tol,
        "scores err {score_err:e} exceeds indexer tol {tol:e}"
    );

    // Red-proof check: roping blocks at block END instead of block START must redden (trap T7).
    let mut wrong_kbar = state.block_keys().to_vec();
    for b in 0..state.n_blocks() {
        g.geom
            .rope
            .apply_split_half_in_place(
                &mut wrong_kbar[b * g.geom.head_dim..(b + 1) * g.geom.head_dim],
                g.geom.compress_ratio - 1,
            )
            .expect("shift block key");
    }
    assert!(
        h::rel(&wrong_kbar, &g.want_kbar) > tol * 100.0,
        "block-end RoPE red proof must separate far above indexer tol"
    );
}

// ── 2. Dense-at-or-under-budget and sparse-above-budget boundary ────────────────────────────

#[test]
fn qsa_dense_at_or_below_budget_and_sparse_above() {
    let cfg = real_text_cfg();
    let geom = IndexerGeom::from_config(&cfg, NATIVE_MAX_CTX).expect("real indexer geom");
    assert_eq!(geom.block_topk, 512);
    assert_eq!(geom.compress_ratio, 4);
    assert_eq!(geom.dense_token_ceiling(), 2051);

    // At visible == 2051 (pos == 2050): 512 complete blocks + 3 tail tokens → PROVABLY DENSE.
    let sel_2051 = select_tokens_for_query(geom, 2050, &[]).expect("dense at 2051");
    assert!(sel_2051.is_dense);
    assert_eq!(sel_2051.tokens.len(), 2051);
    assert_eq!(sel_2051.tokens, (0..2051).collect::<Vec<_>>());

    // At visible == 2052 (pos == 2051): 513 complete blocks, 0 tail → SPARSE, keeps 512 blocks
    // (2048 tokens) and drops the single lowest-scoring block.
    let mut scores_513: Vec<f32> = (0..513).map(|b| (b as f32) + 1.0).collect();
    scores_513[7] = -10.0; // make block 7 strictly lowest
    let sel_2052 = select_tokens_for_query(geom, 2051, &scores_513).expect("sparse at 2052");
    assert!(!sel_2052.is_dense);
    assert_eq!(sel_2052.tokens.len(), 2048);
    assert!(
        sel_2052.tokens.windows(2).all(|w| w[0] < w[1]),
        "strictly ascending"
    );
    // Block 7 covers tokens 28..32 — none may appear.
    for dropped in 28..32 {
        assert!(
            !sel_2052.tokens.contains(&dropped),
            "lowest-scoring block 7 token {dropped} leaked into sparse selection"
        );
    }

    // At visible == 2055 (pos == 2054): 513 complete blocks + 3 unscored tail tokens (2052, 2053,
    // 2054) → 512*4 + 3 = 2051 tokens, tail unconditionally included.
    let sel_2055 = select_tokens_for_query(geom, 2054, &scores_513).expect("sparse + tail at 2055");
    assert!(!sel_2055.is_dense);
    assert_eq!(sel_2055.tokens.len(), 2051);
    assert_eq!(&sel_2055.tokens[2048..], &[2052, 2053, 2054]);
}

// ── 3. Partial RoPE order & in-place aliasing ───────────────────────────────────────────────

#[test]
fn qsa_partial_rope_and_in_place_aliasing_match_reference() {
    let cfg = real_text_cfg();
    let qsa = QsaGeom::from_config(&cfg, NATIVE_MAX_CTX).expect("real QSA geom");
    let rope = qsa.rope();
    assert_eq!(rope.rotary_dim(), 64);

    let orig = det_vec(101, qsa.n_heads * qsa.head_dim);
    let mut in_place = orig.clone();
    rope.apply_heads_in_place(&mut in_place, qsa.head_dim, 17)
        .expect("in-place partial RoPE");

    // Verify dims [64..256) are bit-identical to input on every head (trap T16),
    // and dims [0..64) match the split-half `(j, j + 32)` oracle.
    let mut moved_prefix = 0usize;
    for h in 0..qsa.n_heads {
        let s = &orig[h * qsa.head_dim..(h + 1) * qsa.head_dim];
        let g = &in_place[h * qsa.head_dim..(h + 1) * qsa.head_dim];
        assert_eq!(
            &g[64..],
            &s[64..],
            "head {h}: unrotated tail dims [64..256) changed"
        );
        for j in 0..32 {
            let ang = 17.0f64 / 1e7f64.powf((2 * j) as f64 / 64.0);
            let want_a = (f64::from(s[j]) * ang.cos() - f64::from(s[32 + j]) * ang.sin()) as f32;
            let want_b = (f64::from(s[32 + j]) * ang.cos() + f64::from(s[j]) * ang.sin()) as f32;
            assert!((g[j] - want_a).abs() < 1e-6);
            assert!((g[32 + j] - want_b).abs() < 1e-6);
            if g[j] != s[j] {
                moved_prefix += 1;
            }
        }
    }
    assert!(moved_prefix > 0, "prefix must actually rotate at pos 17");

    // In-place sigmoid gate matches out-of-place calculation bit-for-bit.
    let gate = det_vec(202, qsa.out_width());
    let mut gated = orig.clone();
    apply_sigmoid_output_gate_in_place(&mut gated, &gate).expect("sigmoid gate");
    for i in 0..orig.len() {
        let want = (f64::from(orig[i]) / (1.0 + (-f64::from(gate[i])).exp())) as f32;
        assert_eq!(gated[i].to_bits(), want.to_bits());
    }
}

// ── 4. Per-head Q/gate split (trap T4) ──────────────────────────────────────────────────────

#[test]
fn qsa_per_head_q_gate_split_separates_from_block_split() {
    let geom = QsaGeom::from_config(&tiny_text_cfg(), 64).expect("tiny QSA geom");
    let (nh, hd) = (geom.n_heads, geom.head_dim);
    let q_proj: Vec<f32> = (0..(2 * nh * hd)).map(|i| i as f32).collect();
    let mut q = vec![0.0f32; nh * hd];
    let mut gate = vec![0.0f32; nh * hd];
    geom.split_q_and_gate_per_head(&q_proj, &mut q, &mut gate)
        .expect("per-head split");

    for h in 0..nh {
        for j in 0..hd {
            assert_eq!(q[h * hd + j], (h * 2 * hd + j) as f32);
            assert_eq!(gate[h * hd + j], (h * 2 * hd + hd + j) as f32);
        }
    }
    // Red-proof check: block split `[all_Q | all_gate]` disagrees on head 1..nh.
    let naive_block_q = &q_proj[..nh * hd];
    assert_ne!(q.as_slice(), naive_block_q);
}

// ── 5. First-party selection & output oracle across dense→sparse boundary + red proofs ──────

/// Zero-centred RMSNorm in f64 for one head row (independent reference helper).
fn ref_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let msq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (msq + f64::from(eps)).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&v, &wi)| (f64::from(v) * inv * (1.0 + f64::from(wi))) as f32)
        .collect()
}

/// Apply zero-centred RMSNorm + partial split-half RoPE to `heads` rows of `hd` at `pos`.
fn ref_norm_and_rope(
    rope: RopeSchedule,
    buf: &mut [f32],
    (heads, hd, pos): (usize, usize, usize),
    (w, eps): (&[f32], f32),
) {
    for h_i in 0..heads {
        let sl = &mut buf[h_i * hd..(h_i + 1) * hd];
        let normed = ref_rmsnorm(sl, w, eps);
        sl.copy_from_slice(&normed);
    }
    rope.apply_heads_in_place(buf, hd, pos).unwrap();
}

/// Reference block-key pooling + selection for one token `t`.
fn ref_indexer_step(
    geom: IndexerGeom,
    (t, iq, ik_raw): (usize, &[f32], &[f32]),
    k_norm_w: &[f32],
    state: &mut (Vec<Vec<f32>>, Vec<Vec<f32>>),
) -> Vec<usize> {
    let (inh, ihd, ratio, topk) = (
        geom.n_heads,
        geom.head_dim,
        geom.compress_ratio,
        geom.block_topk,
    );
    state.0.push(ik_raw.to_vec());
    let visible = t + 1;
    if visible.is_multiple_of(ratio) {
        let start = visible - ratio;
        let pooled: Vec<f32> = (0..ihd)
            .map(|j| {
                (0..ratio)
                    .map(|r| f64::from(state.0[start + r][j]))
                    .sum::<f64>() as f32
                    / ratio as f32
            })
            .collect();
        let mut kb = ref_rmsnorm(&pooled, k_norm_w, geom.norm_eps);
        geom.rope.apply_split_half_in_place(&mut kb, start).unwrap();
        state.1.push(kb);
    }
    let n_complete = visible / ratio;
    if n_complete <= topk {
        return (0..visible).collect();
    }
    let idx_scale = 1.0f32 / (ihd as f64).sqrt() as f32;
    let mut scored: Vec<(usize, f32)> = (0..n_complete)
        .map(|b| {
            let kb = &state.1[b];
            let acc: f32 = (0..inh)
                .map(|h_i| {
                    let qh = &iq[h_i * ihd..(h_i + 1) * ihd];
                    qh.iter()
                        .zip(kb.iter())
                        .map(|(&a, &c)| a * c)
                        .sum::<f32>()
                        .max(0.0)
                        * idx_scale
                })
                .sum();
            (b, acc)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut keep_blocks: Vec<usize> = scored[..topk].iter().map(|&(b, _)| b).collect();
    keep_blocks.sort_unstable();
    let mut toks = Vec::with_capacity(topk * ratio + (visible % ratio));
    for b in keep_blocks {
        toks.extend(b * ratio..(b + 1) * ratio);
    }
    toks.extend(n_complete * ratio..visible);
    toks
}

/// Reference gated GQA attend for one token over `sel` using bf16-cached K/V.
fn ref_gated_gqa_step(
    geom: QsaGeom,
    (q, gate): (&[f32], &[f32]),
    (k_cache, v_cache): (&[u16], &[u16]),
    sel: &[usize],
) -> Vec<f32> {
    let (nh, hd, group, kv_w) = (geom.n_heads, geom.head_dim, geom.gqa_group, geom.kv_width());
    let scale = f64::from(geom.attn_scale);
    let mut o = vec![0.0f32; geom.out_width()];
    for h_i in 0..nh {
        let kvh = h_i / group;
        let qh = &q[h_i * hd..(h_i + 1) * hd];
        let logits: Vec<f64> = sel
            .iter()
            .map(|&tok| {
                let kb = &k_cache[tok * kv_w + kvh * hd..tok * kv_w + (kvh + 1) * hd];
                let dot: f64 = qh
                    .iter()
                    .zip(kb.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(rivoli_core::num::bf16_to_f32(b)))
                    .sum();
                dot * scale
            })
            .collect();
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|&l| (l - m).exp()).collect();
        let inv = 1.0 / exps.iter().sum::<f64>();
        for i in 0..hd {
            let acc: f64 = sel
                .iter()
                .zip(exps.iter())
                .map(|(&tok, &e)| {
                    (e * inv)
                        * f64::from(rivoli_core::num::bf16_to_f32(
                            v_cache[tok * kv_w + kvh * hd + i],
                        ))
                })
                .sum();
            o[h_i * hd + i] = (acc / (1.0 + (-f64::from(gate[h_i * hd + i])).exp())) as f32;
        }
    }
    o
}

/// Independent f64 reference for one QSA sequence (no calls into `qsa_step_host` or
/// `select_tokens_for_query`).
fn reference_qsa_sequence(
    geom: QsaGeom,
    inp: &QsaStepInputs<'_>,
    seq: usize,
) -> (Vec<Vec<usize>>, Vec<f32>) {
    let (nh, hd) = (geom.n_heads, geom.head_dim);
    let (q_w, kv_w, out_w) = (geom.q_proj_width(), geom.kv_width(), geom.out_width());
    let (iq_w, iqk_w) = (geom.indexer.q_width(), geom.indexer.qk_width());
    let mut k_cache = Vec::<u16>::with_capacity(seq * kv_w);
    let mut v_cache = Vec::<u16>::with_capacity(seq * kv_w);
    let mut idx_state = (Vec::with_capacity(seq), Vec::new());
    let (mut want_sels, mut want_out) = (Vec::with_capacity(seq), Vec::with_capacity(seq * out_w));

    for t in 0..seq {
        let (mut q, mut gate) = (vec![0.0f32; out_w], vec![0.0f32; out_w]);
        let qp = &inp.q_proj[t * q_w..(t + 1) * q_w];
        for h_i in 0..nh {
            q[h_i * hd..(h_i + 1) * hd].copy_from_slice(&qp[2 * h_i * hd..(2 * h_i + 1) * hd]);
            gate[h_i * hd..(h_i + 1) * hd]
                .copy_from_slice(&qp[(2 * h_i + 1) * hd..(2 * h_i + 2) * hd]);
        }
        ref_norm_and_rope(
            geom.rope(),
            &mut q,
            (nh, hd, t),
            (inp.q_norm_w, geom.norm_eps),
        );
        push_normed_bf16_kv_row(geom, inp, t, (&mut k_cache, &mut v_cache));

        let irow = &inp.index_qk_proj[t * iqk_w..(t + 1) * iqk_w];
        let mut iq = irow[..iq_w].to_vec();
        ref_norm_and_rope(
            geom.rope(),
            &mut iq,
            (geom.indexer.n_heads, geom.indexer.head_dim, t),
            (inp.idx_q_norm_w, geom.indexer.norm_eps),
        );
        let sel = ref_indexer_step(
            geom.indexer,
            (t, &iq, &irow[iq_w..]),
            inp.idx_k_norm_w,
            &mut idx_state,
        );
        let o = ref_gated_gqa_step(geom, (&q, &gate), (&k_cache, &v_cache), &sel);
        want_sels.push(sel);
        want_out.extend_from_slice(&o);
    }
    (want_sels, want_out)
}

/// Bundle the 4 projection slices and 4 norm-weight slices into a zero-based [`QsaStepInputs`].
fn make_step_inputs<'a>(
    projs: (&'a [f32], &'a [f32], &'a [f32], &'a [f32]),
    norms: (&'a [f32], &'a [f32], &'a [f32], &'a [f32]),
) -> QsaStepInputs<'a> {
    QsaStepInputs {
        start_pos: 0,
        q_proj: projs.0,
        k_proj: projs.1,
        v_proj: projs.2,
        index_qk_proj: projs.3,
        q_norm_w: norms.0,
        k_norm_w: norms.1,
        idx_q_norm_w: norms.2,
        idx_k_norm_w: norms.3,
    }
}

#[test]
fn qsa_first_party_selection_and_output_across_sparse_boundary_with_red_proofs() {
    let cfg = tiny_text_cfg();
    let geom = QsaGeom::from_config(&cfg, 64).expect("tiny QSA geom");
    let seq = 24usize; // crosses dense ceiling (11): positions 0..=10 dense, 11..=23 sparse

    let q_proj = det_vec(1, seq * geom.q_proj_width());
    let k_proj = det_vec(2, seq * geom.kv_width());
    let v_proj = det_vec(3, seq * geom.kv_width());
    let idx_qk_w = geom.indexer.qk_width();
    let index_qk_proj = det_vec(4, seq * idx_qk_w);
    let q_norm_w = det_vec(5, geom.head_dim);
    let k_norm_w = det_vec(6, geom.head_dim);
    let idx_q_norm_w = det_vec(7, geom.indexer.head_dim);
    let idx_k_norm_w = det_vec(8, geom.indexer.head_dim);

    let full_inp = make_step_inputs(
        (&q_proj, &k_proj, &v_proj, &index_qk_proj),
        (&q_norm_w, &k_norm_w, &idx_q_norm_w, &idx_k_norm_w),
    );

    let (want_sels, want_out) = reference_qsa_sequence(geom, &full_inp, seq);

    let mut st_full = QsaLayerState::new(geom);
    let out_full = qsa_step_host(&mut st_full, &full_inp).expect("unchunked prefill");
    let mut st_chunked = QsaLayerState::new(geom);
    let out_chunked = qsa_prefill_chunked_host(&mut st_chunked, &full_inp, 5).expect("chunked");
    let mut st_decode = QsaLayerState::new(geom);
    let out_decode = qsa_prefill_chunked_host(&mut st_decode, &full_inp, 1).expect("decode");

    for (pos, want) in want_sels.iter().enumerate() {
        assert_eq!(
            out_full.selections[pos].tokens.as_slice(),
            want.as_slice(),
            "pos {pos}"
        );
        assert_eq!(out_full.selections[pos].is_dense, pos < 11, "pos {pos}");
    }
    assert_eq!(out_full.selections, out_chunked.selections);
    assert_eq!(out_full.selections, out_decode.selections);
    assert!(
        h::rel(&out_full.gated_attn_out, &want_out) < 1e-6,
        "host QSA output must match independent f64 reference"
    );
    assert_eq!(out_full.gated_attn_out, out_chunked.gated_attn_out);
    assert_eq!(out_full.gated_attn_out, out_decode.gated_attn_out);

    assert_selection_red_proofs(geom, &full_inp, seq, (&want_sels, &want_out));
}

/// Append one post-norm/RoPE bf16 K/V row to the host reference caches.
fn push_normed_bf16_kv_row(
    geom: QsaGeom,
    inp: &QsaStepInputs<'_>,
    t: usize,
    caches: (&mut Vec<u16>, &mut Vec<u16>),
) {
    let (k_cache, v_cache) = caches;
    let kv_w = geom.kv_width();
    let mut k = inp.k_proj[t * kv_w..(t + 1) * kv_w].to_vec();
    ref_norm_and_rope(
        geom.rope(),
        &mut k,
        (geom.n_kv_heads, geom.head_dim, t),
        (inp.k_norm_w, geom.norm_eps),
    );
    k_cache.extend(k.iter().map(|&x| rivoli_core::num::f32_to_bf16(x)));
    v_cache.extend(
        inp.v_proj[t * kv_w..(t + 1) * kv_w]
            .iter()
            .map(|&x| rivoli_core::num::f32_to_bf16(x)),
    );
}

fn build_bf16_kv_cache(geom: QsaGeom, inp: &QsaStepInputs<'_>, seq: usize) -> (Vec<u16>, Vec<u16>) {
    let kv_w = geom.kv_width();
    let (mut k_bf16, mut v_bf16) = (
        Vec::with_capacity(seq * kv_w),
        Vec::with_capacity(seq * kv_w),
    );
    for t in 0..seq {
        push_normed_bf16_kv_row(geom, inp, t, (&mut k_bf16, &mut v_bf16));
    }
    (k_bf16, v_bf16)
}

fn attend_query_with_selection(
    geom: QsaGeom,
    inp: &QsaStepInputs<'_>,
    (k_bf16, v_bf16): (&[u16], &[u16]),
    (pos, sel): (usize, &[usize]),
) -> Vec<f32> {
    let out_w = geom.out_width();
    let (mut q, mut gate) = (vec![0.0f32; out_w], vec![0.0f32; out_w]);
    geom.split_q_and_gate_per_head(
        &inp.q_proj[pos * geom.q_proj_width()..(pos + 1) * geom.q_proj_width()],
        &mut q,
        &mut gate,
    )
    .unwrap();
    ref_norm_and_rope(
        geom.rope(),
        &mut q,
        (geom.n_heads, geom.head_dim, pos),
        (inp.q_norm_w, geom.norm_eps),
    );
    let mut out = vec![0.0f32; out_w];
    sparse_gqa_attend_query(
        geom,
        &q,
        Bf16KvRows {
            k: k_bf16,
            v: v_bf16,
        },
        SparseQuery {
            selected: sel,
            out: &mut out,
        },
    )
    .unwrap();
    apply_sigmoid_output_gate_in_place(&mut out, &gate).unwrap();
    out
}

/// Red proofs for dense-ceiling drop, wrong top-k block swap, and dropped unscored tail.
fn assert_selection_red_proofs(
    geom: QsaGeom,
    inp: &QsaStepInputs<'_>,
    seq: usize,
    (want_sels, want_out): (&[Vec<usize>], &[f32]),
) {
    let out_w = geom.out_width();
    let (k_bf16, v_bf16) = build_bf16_kv_cache(geom, inp, seq);
    let check = |pos: usize, bad_sel: &[usize], label: &str| {
        assert_ne!(bad_sel, want_sels[pos].as_slice());
        let got = attend_query_with_selection(geom, inp, (&k_bf16, &v_bf16), (pos, bad_sel));
        assert!(
            h::rel(&got, &want_out[pos * out_w..(pos + 1) * out_w]) > 1e-3,
            "red proof ({label}): perturbed selection must separate cleanly from reference"
        );
    };

    // 1. Wrong dense selection at pos 10 (visible = 11, dense ceiling).
    let wrong_dense_sel: Vec<usize> = (1..11).collect();
    check(10, &wrong_dense_sel, "wrong dense selection");

    // 2. Wrong top-k block at pos 11 (visible = 12, 3 blocks, topk = 2).
    let pos_sparse = 11usize;
    let dropped_blk = (0..3usize)
        .find(|&b| !want_sels[pos_sparse].contains(&(b * 4)))
        .expect("one block dropped at pos 11");
    let kept_blk = (0..3usize)
        .find(|&b| want_sels[pos_sparse].contains(&(b * 4)))
        .expect("one block kept at pos 11");
    let mut wrong_topk_sel: Vec<usize> = want_sels[pos_sparse]
        .iter()
        .copied()
        .filter(|&tok| tok / 4 != kept_blk)
        .collect();
    wrong_topk_sel.extend(dropped_blk * 4..(dropped_blk + 1) * 4);
    wrong_topk_sel.sort_unstable();
    check(pos_sparse, &wrong_topk_sel, "wrong top-k block choice");

    // 3. Dropped unscored tail at pos 14 (visible = 15 = 3 blocks + 3 tail tokens).
    let pos_tail = 14usize;
    assert_eq!(&want_sels[pos_tail][8..], &[12, 13, 14]);
    check(pos_tail, &want_sels[pos_tail][..8], "dropped unscored tail");
}

// ── 6. Device-host parity across dense→sparse boundary (`rocm`) ─────────────────────────────

#[cfg(feature = "rocm")]
struct DeviceQsaFixture {
    geom: QsaGeom,
    wq_f: Vec<f32>,
    wk_f: Vec<f32>,
    wv_f: Vec<f32>,
    wo_f: Vec<f32>,
    wiqk_f: Vec<f32>,
    q_norm_w: Vec<f32>,
    k_norm_w: Vec<f32>,
    idx_q_norm_w: Vec<f32>,
    idx_k_norm_w: Vec<f32>,
    wq_d: rivoli_engine::device::DeviceBuf,
    wk_d: rivoli_engine::device::DeviceBuf,
    wv_d: rivoli_engine::device::DeviceBuf,
    wo_d: rivoli_engine::device::DeviceBuf,
    wiqk_d: rivoli_engine::device::DeviceBuf,
    q_norm_d: rivoli_engine::device::DeviceBuf,
    k_norm_d: rivoli_engine::device::DeviceBuf,
    iq_norm_d: rivoli_engine::device::DeviceBuf,
    ik_norm_d: rivoli_engine::device::DeviceBuf,
}

#[cfg(feature = "rocm")]
impl DeviceQsaFixture {
    fn build(geom: QsaGeom) -> Self {
        use rivoli_core::num::{bf16_to_f32, f32_to_bf16};
        use rivoli_engine::device::{DeviceBuf, as_le_bytes};
        let (hid, q_w, kv_w, out_w, iqk_w) = (
            geom.hidden,
            geom.q_proj_width(),
            geom.kv_width(),
            geom.out_width(),
            geom.indexer.qk_width(),
        );
        let bf16_w = |seed: u64, n_out: usize, n_in: usize| -> (Vec<f32>, DeviceBuf) {
            let bf16: Vec<u16> = det_vec(seed, n_out * n_in)
                .into_iter()
                .map(f32_to_bf16)
                .collect();
            let f32_q: Vec<f32> = bf16.iter().map(|&b| bf16_to_f32(b)).collect();
            let mut dev = DeviceBuf::new(std::mem::size_of_val(bf16.as_slice())).unwrap();
            dev.copy_in_at(0, as_le_bytes(&bf16)).unwrap();
            (f32_q, dev)
        };
        let f32_buf = |vals: &[f32]| -> DeviceBuf {
            let mut dev = DeviceBuf::new(std::mem::size_of_val(vals)).unwrap();
            dev.copy_in_at(0, as_le_bytes(vals)).unwrap();
            dev
        };
        let (wq_f, wq_d) = bf16_w(11, q_w, hid);
        let (wk_f, wk_d) = bf16_w(12, kv_w, hid);
        let (wv_f, wv_d) = bf16_w(13, kv_w, hid);
        let (wo_f, wo_d) = bf16_w(14, hid, out_w);
        let (wiqk_f, wiqk_d) = bf16_w(15, iqk_w, hid);
        let q_norm_w = det_vec(21, geom.head_dim);
        let k_norm_w = det_vec(22, geom.head_dim);
        let idx_q_norm_w = det_vec(23, geom.indexer.head_dim);
        let idx_k_norm_w = det_vec(24, geom.indexer.head_dim);
        let idx_k_one_plus: Vec<f32> = idx_k_norm_w.iter().map(|&v| v + 1.0).collect();
        Self {
            geom,
            wq_f,
            wk_f,
            wv_f,
            wo_f,
            wiqk_f,
            q_norm_d: f32_buf(&q_norm_w),
            k_norm_d: f32_buf(&k_norm_w),
            iq_norm_d: f32_buf(&idx_q_norm_w),
            ik_norm_d: f32_buf(&idx_k_one_plus),
            q_norm_w,
            k_norm_w,
            idx_q_norm_w,
            idx_k_norm_w,
            wq_d,
            wk_d,
            wv_d,
            wo_d,
            wiqk_d,
        }
    }

    fn weights(&self) -> rivoli_engine::qwen::qsa::QsaDeviceWeights {
        rivoli_engine::qwen::qsa::QsaDeviceWeights {
            q_proj: self.wq_d.ptr().cast(),
            k_proj: self.wk_d.ptr().cast(),
            v_proj: self.wv_d.ptr().cast(),
            o_proj: self.wo_d.ptr().cast(),
            q_norm: self.q_norm_d.ptr().cast(),
            k_norm: self.k_norm_d.ptr().cast(),
            index_qk_proj: self.wiqk_d.ptr().cast(),
            idx_q_norm: self.iq_norm_d.ptr().cast(),
            idx_k_norm_one_plus_w: self.ik_norm_d.ptr().cast(),
        }
    }

    fn reference_for(&self, xs: &[f32], seq: usize) -> (Vec<Vec<usize>>, Vec<f32>) {
        let (hid, q_w, kv_w, iqk_w) = (
            self.geom.hidden,
            self.geom.q_proj_width(),
            self.geom.kv_width(),
            self.geom.indexer.qk_width(),
        );
        let (mut q_proj, mut k_proj, mut v_proj, mut index_qk_proj) = (
            Vec::with_capacity(seq * q_w),
            Vec::with_capacity(seq * kv_w),
            Vec::with_capacity(seq * kv_w),
            Vec::with_capacity(seq * iqk_w),
        );
        for t in 0..seq {
            let x = &xs[t * hid..(t + 1) * hid];
            q_proj.extend_from_slice(&common::matvec_f64(&self.wq_f, x, q_w, hid));
            k_proj.extend_from_slice(&common::matvec_f64(&self.wk_f, x, kv_w, hid));
            v_proj.extend_from_slice(&common::matvec_f64(&self.wv_f, x, kv_w, hid));
            index_qk_proj.extend_from_slice(&common::matvec_f64(&self.wiqk_f, x, iqk_w, hid));
        }
        let inp = make_step_inputs(
            (&q_proj, &k_proj, &v_proj, &index_qk_proj),
            (
                &self.q_norm_w,
                &self.k_norm_w,
                &self.idx_q_norm_w,
                &self.idx_k_norm_w,
            ),
        );
        reference_qsa_sequence(self.geom, &inp, seq)
    }
}

#[cfg(feature = "rocm")]
#[test]
fn qsa_device_matches_host_across_dense_to_sparse_boundary() {
    use rivoli_backend::NULL_STREAM;
    use rivoli_backend::hip::device_sync;
    use rivoli_engine::device::{DeviceBuf, as_le_bytes};
    use rivoli_engine::qwen::qsa::{QsaDeviceState, QsaTokenIo};

    let geom = QsaGeom::from_config(&tiny_text_cfg(), 64).expect("tiny QSA geom");
    let seq = 24usize;
    let (hid, out_w) = (geom.hidden, geom.out_width());
    let fix = DeviceQsaFixture::build(geom);
    let xs = det_vec(31, seq * hid);
    let (want_sels, want_gated) = fix.reference_for(&xs, seq);
    let weights = fix.weights();

    let mut dev_state = QsaDeviceState::new(geom).expect("device QSA state");
    let mut x_dev = DeviceBuf::new(hid * size_of::<f32>()).unwrap();
    let mut out_dev = DeviceBuf::new(hid * size_of::<f32>()).unwrap();

    for pos in 0..seq {
        x_dev
            .copy_in_at(0, as_le_bytes(&xs[pos * hid..(pos + 1) * hid]))
            .unwrap();
        let io = QsaTokenIo {
            x_dev: x_dev.ptr().cast(),
            out_dev: out_dev.ptr_mut().cast(),
            stream: NULL_STREAM,
        };
        let sel = unsafe {
            dev_state
                .step_token(pos, weights, io)
                .expect("device QSA step_token")
        };
        device_sync().unwrap();
        assert_eq!(
            sel.tokens, want_sels[pos],
            "device vs host selection at pos {pos}"
        );
        assert_eq!(sel.is_dense, pos < 11, "dense regime flag at pos {pos}");
        let got = rivoli_artifact::quant::read_f32(&out_dev.copy_out().unwrap());
        let want_o = common::matvec_f64(
            &fix.wo_f,
            &want_gated[pos * out_w..(pos + 1) * out_w],
            hid,
            out_w,
        );
        let err = h::rel(&got, &want_o);
        assert!(
            err < 2e-2,
            "pos {pos} (dense={}): device vs host QSA o_proj rel err {err:e} exceeds 2e-2",
            sel.is_dense
        );
    }
}

// ── 7. 1M YaRN schedule, pin-floor sizing, and loud refusals ────────────────────────────────

/// First-party YaRN schedule: the factor-4 ramp bounds, `attention_factor`, and the
/// NTK-by-parts frequency interpolation.
fn assert_yarn_schedule(cfg: &QwenTextConfig, qsa_1m: QsaGeom) {
    let rope = qsa_1m.rope();
    assert!(rope.is_yarn(), "1M context must activate YaRN");
    assert_eq!(rope.max_ctx(), YARN_1M_MAX_CTX);

    // First-party expected values from `qwen-architecture.md` §7:
    // low = 14, high = 22, attention_factor = 0.1 * ln(4) + 1 = 1.138629436111989.
    let (low, high) = yarn_ramp_bounds(YarnRampCfg {
        rotary_dim: 64,
        theta: 1e7,
        original_max_pos: NATIVE_MAX_CTX,
        beta_fast: YARN_BETA_FAST,
        beta_slow: YARN_BETA_SLOW,
    });
    assert_eq!((low, high), (14.0, 22.0));
    let want_attn_factor = 0.1 * 4.0f64.ln() + 1.0;
    assert!((rope.attention_factor() - want_attn_factor).abs() < 1e-12);

    // NTK-by-parts frequency ramp: low indices (high freq) extrapolate unchanged, high indices
    // (low freq) interpolate by 1/4, and indices 15..22 ramp strictly between them.
    let default_freqs = RopeSchedule::from_config(cfg, NATIVE_MAX_CTX)
        .expect("native schedule")
        .inv_freqs();
    let yarn_freqs = rope.inv_freqs();
    assert_eq!(yarn_freqs.len(), 32);
    assert!((yarn_freqs[0] - default_freqs[0]).abs() < 1e-15);
    assert!((yarn_freqs[14] - default_freqs[14]).abs() < 1e-15);
    assert!((yarn_freqs[31] - default_freqs[31] / 4.0).abs() < 1e-15);
    for i in 15..22 {
        assert!(
            yarn_freqs[i] < default_freqs[i] && yarn_freqs[i] > default_freqs[i] / 4.0,
            "index {i} must sit strictly inside the YaRN interpolation ramp"
        );
    }
}

/// Applying YaRN at position 1,048,575 scales the rotated subspace by `attention_factor` and
/// leaves dims `[64..256)` untouched.
fn assert_yarn_rotation(qsa_1m: QsaGeom) {
    let rope = qsa_1m.rope();
    let want_attn_factor = 0.1 * 4.0f64.ln() + 1.0;
    let mut row = det_vec(999, qsa_1m.head_dim);
    let orig = row.clone();
    rope.apply_split_half_in_place(&mut row, YARN_1M_MAX_CTX - 1)
        .expect("YaRN at 1M - 1");
    assert_eq!(&row[64..], &orig[64..], "partial tail untouched at 1M");
    let l2_norm = |xs: &[f32]| -> f64 {
        xs.iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
    };
    let norm_before = l2_norm(&orig[..64]);
    let norm_after = l2_norm(&row[..64]);
    assert!(
        ((norm_after / norm_before) - want_attn_factor).abs() < 1e-5,
        "YaRN attention_factor must scale rotated subspace norm by {want_attn_factor}"
    );
}

/// 1M sizing: 12 QSA layers of device-resident f32 KV + exact indexer caches + the decode and
/// tile scratch, and the 64 GiB floor (R512 leaves ~7.5 GiB headroom).
fn assert_1m_sizing(cfg: &QwenTextConfig, qsa_1m: QsaGeom) {
    let sizing = qsa_1m
        .sizing(cfg.sparse_attention_layers())
        .expect("1M sizing");
    assert_eq!(sizing.n_qsa_layers, 12);
    let want_kv_per_layer = 2 * YARN_1M_MAX_CTX * 512 * size_of::<f32>(); // 4 GiB/layer = 48 GiB
    assert_eq!(sizing.kv_per_layer_bytes, want_kv_per_layer);
    let max_blocks_1m = YARN_1M_MAX_CTX / 4;
    let tile = rivoli_engine::qwen::qsa::QSA_TILE_ROWS_MAX;
    // `pending_raw` + `block_keys`, the TILE-sized `uniform_w` (`tile · n_heads`) and
    // `scores_dev` (`tile · max_blocks`), and the host `scores_host` (`max_blocks`) — the
    // single-query path shares the tile-sized buffers with `s = 1`.
    let want_idx_per_layer =
        ((4 + max_blocks_1m) * 128 + tile * 4 + tile * max_blocks_1m + max_blocks_1m)
            * size_of::<f32>();
    assert_eq!(sizing.indexer_per_layer_bytes, want_idx_per_layer);
    // Decode scratch plus the tile scratch `QsaSizing` budgets for `step_tile` (`QSA_TILE_ROWS_MAX`
    // rows of every tile buffer, the three replicated norm weights it still counts although the
    // layer now cycles one weight row, and the block-id slab).
    let want_scratch_per_layer = (2 * 2051 * 512
        + 12288
        + 3 * 6144
        + 2 * 512
        + 640
        + tile * (12288 + 4 * 6144 + 3 * 512 + 2 * 512 + 128 + 512))
        * size_of::<f32>();
    assert_eq!(sizing.per_layer_scratch_bytes, want_scratch_per_layer);
    assert_eq!(sizing.total_scratch_bytes, 12 * want_scratch_per_layer);
    // R512's exact total is 60,692,355,072 B (~56.5 GiB): 64 GiB leaves ~7.5 GiB headroom,
    // while the larger tile still fits the same 100 GiB acceptance arm alongside the FP8 pool.
    assert!(
        sizing.total_bytes() <= 64usize << 30,
        "1M QSA footprint {} B exceeds the 64 GiB QSA floor budget",
        sizing.total_bytes()
    );
}

#[test]
fn qsa_yarn_1m_schedule_and_pin_floor_sizing() {
    let cfg = real_text_cfg();
    let qsa_1m = QsaGeom::from_config(&cfg, YARN_1M_MAX_CTX).expect("1M QSA geom");
    assert_yarn_schedule(&cfg, qsa_1m);
    assert_yarn_rotation(qsa_1m);
    assert_1m_sizing(&cfg, qsa_1m);
}

#[test]
fn qsa_refuses_unsupported_rope_and_positions() {
    // 1. Unsupported `rope_type` (e.g. "linear" / "dynamic") refused loudly.
    let mut bad_type = real_text_cfg();
    bad_type.rope_parameters.rope_type = "linear".to_string();
    assert!(RopeSchedule::from_config(&bad_type, 4096).is_err());

    // 2. Context exceeding factor-4 YaRN ceiling (1,048,576 + 1) refused loudly.
    let cfg = real_text_cfg();
    assert!(RopeSchedule::from_config(&cfg, YARN_1M_MAX_CTX + 1).is_err());
    assert!(RopeSchedule::from_config(&cfg, 0).is_err());

    // 3. `mrope_interleaved = false` refused loudly.
    let mut bad_mrope = real_text_cfg();
    bad_mrope.rope_parameters.mrope_interleaved = false;
    assert!(RopeSchedule::from_config(&bad_mrope, 4096).is_err());

    // 4. Non-sigmoid output gate refused loudly.
    let mut bad_gate = real_text_cfg();
    bad_gate.output_gate_type = "silu".to_string();
    assert!(QsaGeom::from_config(&bad_gate, 4096).is_err());

    // 5. Out-of-bounds position refused loudly.
    let rope = RopeSchedule::from_config(&cfg, 128).expect("ctx 128");
    let mut row = vec![0.0f32; 256];
    assert!(rope.apply_split_half_in_place(&mut row, 128).is_err());
}
