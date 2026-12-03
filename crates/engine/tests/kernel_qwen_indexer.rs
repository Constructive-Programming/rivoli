//! **The QSA lightning indexer's block-key pipeline, scored against the S2 prefill window** —
//! one new kernel (`index_pool_norm_f32`) and two REUSES proven rather than assumed.
//!
//! The reference's pipeline is four steps (`qwen-architecture.md` §3, MOD:672-701): mean-pool
//! `compress_ratio` cached raw keys per block **in fp32**, RMSNorm each pooled row, partial-RoPE
//! it at the block's FIRST token position, and score every query against every block as
//! `I_ib = sum_h ReLU(<q_i^h, kbar_b>) / sqrt(d)`. This suite drives all four and scores the two
//! the anchor captures: `pooled_keys` (the final `kbar`, post-RoPE — see below) and `scores`.
//!
//! # What is new and what is reused, and why
//!
//! * **NEW `index_pool_norm_f32`.** `index_pool_push` folds one token into a block pool whose
//!   width is the compile-time `MISA_BLOCK` (1024); `compress_ratio` here is **4**, so it cannot
//!   express the geometry at all. The kernel fuses the pool with the RMSNorm for the reason the
//!   measurement below forces: the norm CANCELS the pool's scale, so there is no scoreable
//!   boundary between them and a second pass over the keys would buy nothing.
//! * **REUSE `launch_rope_split_half`.** Its pairing is `(x[j], x[j + seg/2])` over the FIRST
//!   `seg` elements of each `stride`-strided row, with `inv_freq = theta^(-2j/seg)` — which is
//!   `apply_rotary_pos_emb` over `q[..., :rotary_dim]` with `rotate_half` exactly (MOD:566-600).
//!   Measured, not read: [`the_split_half_rope_launcher_is_qwens_partial_rope`].
//! * **NEW `index_score_blocks_f32`, and it exists because a REUSE was REFUTED HERE.** The
//!   scoring formula is `launch_index_score_blocks`' with `w` filled with `1/sqrt(d)`, and that
//!   algebra is right — but the V4 kernel rounds to **bf16 three times** because its reference
//!   does, and qwen's runs in fp32 (MOD:690-693). Every deviceless test agreed, because this
//!   fixture's oracle is f64 and the roundings live only inside the kernel; the first device arm
//!   measured **2.8701737e-3** against the 1.14e-4 tolerance, which is bf16's resolution and not a
//!   scale, an ordering or a mask. Trap T6 still holds — there are no learned per-head weights and
//!   no tensor to plant — and what this suite now shows is the fp32 twin reproducing the
//!   reference's own `scores`. **The refutation is the finding: an algebraic reuse argument cannot
//!   see a precision contract, and only the device arm could.**
//!
//! # `pooled_keys` is the POST-RoPE key, and that had to be measured
//!
//! The capture order (`q_layernorm`, thirteen `k_layernorm`s, `pooled_keys`, `scores`) reads as
//! though `pooled_keys` were the pool's output. It is not: the mean of the raw key rows misses it
//! by **8.842e-1**, while `rope(k_layernorm#13, block_starts)` reproduces it to **6.177e-8**. So
//! `pooled_keys` is the finished `kbar` the score consumes, and the pool's own output is captured
//! nowhere — which is why the ladder below is scored through a RECOVERED norm weight.
//!
//! # The recovered weight, and exactly what it can and cannot say
//!
//! No weight tensor is in the golden. The norm's `[d]` weight is recovered from block 0 of the
//! thirteenth call and used to predict every other row of the ladder — 1 row in, 3 distinct block
//! rows out across 13 calls. That is a real asymmetry and it is a NARROW one, so the two things
//! it cannot see are stated here rather than left to be assumed:
//!
//! * **the norm's offset convention.** Recovering `w` under the bare `w . xhat` form and
//!   predicting with `(1 + w)` cancels exactly, so this fixture is blind to it. It is settled
//!   elsewhere, on real bytes:
//!   `crates/artifact/tests/qwen_names.rs::the_gdn_output_norm_weight_is_ones_centred`.
//! * **mean versus sum in the pool.** `RMSNorm(c·x) = RMSNorm(x)` for any `c > 0`, so a pool that
//!   SUMS instead of averaging is cancelled by the very next operation. Measured on the vendored
//!   bytes: summing moves the ladder by **4.843e-5**, and that residue is the epsilon term
//!   becoming 16x smaller relative to a 4x larger row — not a scale signal. A port must therefore
//!   read MOD:681's `.mean(dim=1)`; this fixture cannot tell, and [`POOL_SUM_IS_CANCELLED`]
//!   records the number so nobody re-derives it as a defect.
//!
//! # RED PROOF, OBSERVED 2026-09-01 — deviceless, on the host oracle
//!
//! Class: **indexer relu/pool/budget** (the matrix's `indexer_*` rows). [`pool_norm`]'s REFERENCE
//! `base` was moved to `b * ratio + 1`; `cmp` against a saved copy returns 1 and the run
//! recompiled.
//!
//! * [`the_host_pool_and_norm_reproduces_the_whole_ladder`] **RED** at the first rung —
//!   `q3 k_layernorm: 6.136655e-1 is outside the 1.14e-4 operator tolerance`.
//! * `kernel_qwen_gdn_recurrent` stayed **GREEN**, 8 passed, so the plant is scoped to the
//!   operator it names.
//! * Reverted, `cmp` rc 0, recompiled, 10 passed exit 0.
//!
//! **One thing the plant did that a red-proof note has to say out loud:**
//! [`the_block_keys_are_roped_at_the_blocks_first_token`] did not fail its assertion — it PANICKED
//! at `index out of bounds: the len is 384 but the index is 384`, because the last block then
//! reads a row past the window. A crash is not the assertion going red, and had the primary rung
//! test not existed the exit code alone would have read as "the proof worked".
//!
//! The partial-RoPE convention this pipeline composes with has its own suite,
//! `kernel_qwen_rope.rs`: it is a claim about `launch_rope_split_half` and the QSA attention's own
//! captures, not about the block-key stage, and it was split out here when this file crossed the
//! 800-line soft cap.
//!
//! # DEVICE ARM, 2026-09-01 — and the arm that REFUTED a reuse
//!
//! First run: rc 101, witness empty, `device scores: 2.8701737e-3 is outside the 1.14e-4 operator
//! tolerance` while `pooled_keys` passed. That is bf16's resolution, and it is why
//! `index_score_blocks_f32` exists — the header's first section carries the finding. With the fp32
//! scorer: **rc 0, witness EMPTY, 13 passed.**
//!
//! Kernel-side red proofs, both built outside the lock, both reverted with `cmp` rc 0 and the tree
//! re-run green:
//!
//! * **P2**, the pool grouped one token late in `index_pool_norm_f32` -> `device pooled_keys:
//!   6.5731794e-1`. Note it reddened on `pooled_keys` — the FIRST scored quantity in the chain —
//!   where the deviceless plant of the same shape reddened the ladder at 6.136655e-1;
//! * **P5**, the ReLU dropped from `index_score_blocks_f32` -> `device scores: 6.86686e-1`, against
//!   the 6.867e-1 the host variant measures. Same number, so the fp32 twin is computing the host
//!   oracle's arithmetic.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod kernel_qwen_harness;

use kernel_qwen_harness as h;

// See `kernel_qwen_gdn_recurrent.rs` for the `duplicate_mod` argument: `common/mod.rs` does not
// compile deviceless, the harness reaches `common/scoring.rs` by `#[path]`, and this declaration
// loads that same ONE file a second time through the umbrella under `rocm`.
#[cfg(feature = "rocm")]
#[allow(clippy::duplicate_mod)]
mod common;
#[cfg(feature = "rocm")]
use {common::DeviceBuf, rivoli_backend::gpustream::HipStream};

/// The QSA layer the prefill window captures. Index 3 is the first `full_attention` entry in the
/// checkpoint's own `layer_types`, which the reference ALIASES to `qwen_sparse_attention` before
/// validating (CFG:180-184) — so it is an indexer layer, which is trap T19.
const QSA_LAYER: usize = 3;

/// The worst the f64 host pipeline shows against the anchor: the pool-and-norm ladder, the RoPE
/// composition and the block scores. Measured 2026-09-01 over all thirteen ladder calls and the
/// last query's four block scores; the three readings are 8.7523e-8, 6.1766e-8 and 7.6405e-8, so
/// this is the ladder's.
const HOST_WORST: f32 = 8.7523e-8;

/// Defect separations, **minima over the thirteen ladder rungs**, measured 2026-09-01, with the
/// maxima beside them so the spread is visible: stride 6.0676e-1..6.2726e-1, first-row
/// 1.1043e0..1.3693e0, norm-dropped 8.6482e-1..8.9855e-1, norm-over-the-sum 7.9587e-1 flat.
///
/// Minima and not maxima: the bar a variant must clear is the WEAKEST rung's, and quoting the
/// strongest would let a form that is nearly invisible at one block count pass on another's
/// number. `first_row_only` spans 1.24x across the rungs and was the one that caught this — the
/// first draft of these constants recorded maxima and the test reddened at 1.10428e0 against a
/// 1.3693e0 floor.
const POOL_STRIDE_OFF_BY_ONE: f32 = 6.0676e-1;
const POOL_FIRST_ROW_ONLY: f32 = 1.1043e0;
const NORM_DROPPED: f32 = 8.6482e-1;
const NORM_OVER_THE_SUM: f32 = 7.9587e-1;

/// **Not a defect this fixture can price** — recorded so it is not re-derived as one.
///
/// A pool that sums instead of averaging moves the ladder by this much, which is 1.9x the bar the
/// fixture enforces and 0.4x the `indexer` tolerance. It is the epsilon residue of a 4x larger
/// row, not the 4x itself: the RMSNorm divides the scale straight back out. The three epsilon
/// readings sit in the same band and are equally unpriceable here — eps 0 at 3.6167e-5..5.1665e-5,
/// eps outside the root at 2.7662e-5..4.1663e-5, eps 1e-5 at 3.2533e-4..4.6491e-4 (the only one
/// above the tolerance, and only at its strongest rung). So the
/// pool's reduction and the norm's epsilon are both pinned by READING the reference (MOD:681's
/// `.mean(dim=1)`, `rms_norm_eps` 1e-6), which is the same conclusion K3's anchor reached for the
/// MLA eps and for the same arithmetic reason.
const POOL_SUM_IS_CANCELLED: f32 = 4.843e-5;

/// The score-side separations, measured on the last query's four block scores.
const SCORE_RELU_OFF: f32 = 6.867e-1;
const SCORE_UNSCALED: f32 = 3.899e0;
const ROPE_AT_BLOCK_END: f32 = 1.774e-1;
const ROPE_AT_POSITION_ZERO: f32 = 2.134e-1;

/// The indexer's prefill window, at the widths the launchers take.
struct Idx {
    /// `indexer_n_heads`.
    heads: usize,
    /// `indexer_head_dim`.
    hd: usize,
    /// `indexer_compress_ratio` — TOKENS per block, not blocks per anything (trap T8).
    ratio: usize,
    /// `rotary_dim` (the partial-RoPE width inside `hd`) and `rope_theta`.
    rot: h::Rotary,
    seq: usize,
    /// `[seq][hd]` — the ONE shared indexer key head, raw and un-normed, as the cache holds it.
    keys: Vec<f32>,
    /// `[seq][heads][hd]` — post-RMSNorm, pre-RoPE query rows.
    q_normed: Vec<f32>,
    /// `[n_blocks]` — the FIRST token position of each complete block.
    starts: Vec<i64>,
    /// The recovered `[hd]` norm weight. See the header for what it can and cannot say.
    weight: Vec<f32>,
    /// `[n_blocks][hd]` — the finished, RoPE'd block keys.
    want_kbar: Vec<f32>,
    /// `[n_blocks]` — the last query's block scores.
    want_scores: Vec<f32>,
}

impl Idx {
    /// The complete-block count visible to query `q`: `(q + 1) / ratio`, floored (MOD:672).
    fn blocks_at(&self, q: usize) -> usize {
        (q + 1) / self.ratio
    }
    fn n_blocks(&self) -> usize {
        self.starts.len()
    }
}

fn rms_over_mean(row: &[f64], eps: f64) -> f64 {
    let m: f64 = row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64;
    1.0 / (m + eps).sqrt()
}

/// Which arithmetic the pool-and-norm oracle performs. The variants ARE the defects.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pool {
    Reference,
    /// Blocks grouped one token late — `[b·r+1, (b+1)·r+1)`. Every block still reads `r` real
    /// cached rows, so nothing structural sees it.
    StrideOffByOne,
    /// The block's FIRST key taken as the block key. Not a scale, so unlike the sum it survives
    /// the norm.
    FirstRowOnly,
    /// The norm skipped entirely, the weight applied to the pooled row.
    NormDropped,
    /// The norm taken over the SUM of squares (an L2 norm) rather than their MEAN — a real
    /// `sqrt(d)` factor, which is a scale and would cancel if anything followed it; nothing does.
    NormOverTheSum,
}

/// Mean-pool and RMSNorm the first `n_blocks` complete blocks.
fn pool_norm(c: &Idx, n_blocks: usize, form: Pool) -> Vec<f32> {
    let mut out = vec![0.0f32; n_blocks * c.hd];
    for b in 0..n_blocks {
        let base = match form {
            Pool::StrideOffByOne => (b * c.ratio + 1).min(c.seq - c.ratio),
            _ => b * c.ratio,
        };
        let rows = if form == Pool::FirstRowOnly {
            1
        } else {
            c.ratio
        };
        let pooled: Vec<f64> = (0..c.hd)
            .map(|j| {
                let s: f64 = (0..rows)
                    .map(|r| f64::from(c.keys[(base + r) * c.hd + j]))
                    .sum();
                s / rows as f64
            })
            .collect();
        let inv = match form {
            Pool::NormDropped => 1.0,
            Pool::NormOverTheSum => {
                let s: f64 = pooled.iter().map(|x| x * x).sum();
                1.0 / (s + 1e-6).sqrt()
            }
            _ => rms_over_mean(&pooled, 1e-6),
        };
        for j in 0..c.hd {
            out[b * c.hd + j] = (pooled[j] * inv * f64::from(c.weight[j])) as f32;
        }
    }
    out
}

/// Where a block's RoPE position comes from. `Start` is the reference (MOD:683-688, TR Eq. 13-14:
/// pooling before roping "avoids averaging token representations with different rotary phases").
#[derive(Clone, Copy, PartialEq, Eq)]
enum At {
    Start,
    End,
    Zero,
}

fn rope_blocks(c: &Idx, kbar: &[f32], at: At) -> Vec<f32> {
    let mut out = kbar.to_vec();
    for b in 0..c.n_blocks() {
        let pos = match at {
            At::Start => c.starts[b] as usize,
            At::End => c.starts[b] as usize + c.ratio - 1,
            At::Zero => 0,
        };
        let row = &mut out[b * c.hd..(b + 1) * c.hd];
        h::rope_row(row, h::Pairing::SplitHalf, c.rot, pos);
    }
    out
}

/// Which block score: the reference, or it with one of its two operations dropped.
enum Score {
    Reference,
    ReluDropped,
    Unscaled,
}

/// `I_ib = sum_h ReLU(<q_i^h, kbar_b>) / sqrt(hd)` for one query row over `kbar` (`kbar.len()/hd` blocks).
fn block_scores(c: &Idx, q_roped: &[f32], kbar: &[f32], form: Score) -> Vec<f32> {
    let (relu, scaled) = match form {
        Score::Reference => (true, true),
        Score::ReluDropped => (false, true),
        Score::Unscaled => (true, false),
    };
    let scale = if scaled {
        1.0 / (c.hd as f64).sqrt()
    } else {
        1.0
    };
    let nb = kbar.len() / c.hd;
    (0..nb)
        .map(|b| {
            let s: f64 = (0..c.heads)
                .map(|hh| {
                    let dot: f64 = (0..c.hd)
                        .map(|j| f64::from(q_roped[hh * c.hd + j]) * f64::from(kbar[b * c.hd + j]))
                        .sum();
                    if relu { dot.max(0.0) } else { dot }
                })
                .sum();
            (s * scale) as f32
        })
        .collect()
}
/// Select the top-`min(topk, scores.len())` block indices (descending score, lower index breaks
/// ties), returned in ascending block order.
fn select_topk_blocks(scores: &[f32], topk: usize) -> Vec<usize> {
    let k = topk.min(scores.len());
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    ids.truncate(k);
    ids.sort_unstable();
    ids
}

/// The last query's RoPE'd indexer query rows, `[heads][hd]`.
fn last_query_roped(c: &Idx) -> Vec<f32> {
    let q = c.seq - 1;
    let mut rows = c.q_normed[q * c.heads * c.hd..(q + 1) * c.heads * c.hd].to_vec();
    for row in rows.chunks_mut(c.hd) {
        h::rope_row(row, h::Pairing::SplitHalf, c.rot, q);
    }
    rows
}

/// The window, assembled. Widths from the golden's own recorded maps and config, never literals.
fn window() -> Idx {
    let d = h::prefill_draw();
    let heads = d.c("indexer_n_heads");
    let hd = d.w("indexer_head_dim");
    let ratio = d.c("indexer_compress_ratio");
    let rd = d.w("rotary_dim");
    let seq = d.decode_pos();
    let a = format!("model.layers.{QSA_LAYER}.self_attn.indexer");
    // `index_qk_proj` is ONE matrix, split `[heads·hd | kv_heads·hd]` with the QUERY heads FIRST
    // (MOD:645-650). The k half is the single shared key head; reading the split the other way
    // round addresses real floats and is trap T3's shape one operator over.
    let qk = d.flat(&format!("{a}.index_qk_proj"), seq * (heads + 1) * hd);
    let stride = (heads + 1) * hd;
    let keys: Vec<f32> = (0..seq)
        .flat_map(|t| qk[t * stride + heads * hd..(t + 1) * stride].to_vec())
        .collect();
    let starts = d.i(&format!("{a}.block_starts"));
    let nb = starts.len();
    let want_kbar = d.flat(&format!("{a}.pooled_keys"), nb * hd);
    // The norm weight, recovered from block 0 of the LAST ladder call. Recovered from ONE row and
    // then used to predict every other, which is where the power is — see the header for the two
    // things it cannot see.
    // The LAST rung of the ladder — the only call whose block count is `n_blocks`. Its index is
    // derived, not written: the norm runs once per query that has at least one complete block, so
    // there are `seq - (ratio - 1)` calls and the last is the one query 15 made.
    let last_call = seq - (ratio - 1);
    let ladder_last = d.flat(&format!("{a}.k_layernorm#{last_call}"), nb * hd);
    let block0: Vec<f64> = (0..hd)
        .map(|j| (0..ratio).map(|r| f64::from(keys[r * hd + j])).sum::<f64>() / ratio as f64)
        .collect();
    let inv = rms_over_mean(&block0, 1e-6);
    let weight: Vec<f32> = (0..hd)
        .map(|j| (f64::from(ladder_last[j]) / (block0[j] * inv)) as f32)
        .collect();
    Idx {
        heads,
        hd,
        ratio,
        rot: h::Rotary {
            rd,
            theta: d.rope_theta(),
        },
        seq,
        keys,
        q_normed: d.flat(&format!("{a}.q_layernorm"), seq * heads * hd),
        starts,
        weight,
        want_kbar,
        want_scores: d.flat(&format!("{a}.scores"), nb),
    }
}

/// One ladder rung: the k-th `k_layernorm` capture, the query it belongs to, and its block count.
///
/// The thirteen calls are queries 3..15 — queries 0, 1 and 2 have no complete block and never
/// reach the norm, which is why 8 rungs are dense while the dense TOTAL is 11.
fn ladder(c: &Idx, d: &h::Draw) -> Vec<(usize, usize, Vec<f32>)> {
    let a = format!("model.layers.{QSA_LAYER}.self_attn.indexer");
    let calls = c.seq - (c.ratio - 1);
    (1..=calls)
        .map(|call| {
            let q = call + c.ratio - 2;
            let nb = c.blocks_at(q);
            let name = if call == 1 {
                format!("{a}.k_layernorm")
            } else {
                format!("{a}.k_layernorm#{call}")
            };
            (q, nb, d.flat(&name, nb * c.hd))
        })
        .collect()
}

// ── deviceless ──────────────────────────────────────────────────────────────────────────────

/// The reference indexer mask and its configured top-k, shared by host and device selection gates.
fn reference_mask_and_topk(c: &Idx, d: &h::Draw) -> (Vec<f32>, usize) {
    let topk = d.w("block_topk");
    let mask = d.flat(
        &format!("model.layers.{QSA_LAYER}.self_attn.indexer"),
        c.seq * c.seq,
    );
    (mask, topk)
}

/// The thirteen `k_layernorm` captures span BOTH selection regimes, and the reference's own
/// `[1, 1, 16, 16]` indexer mask proves which blocks are selected for every dense and selective
/// query (not just block counts).
///
/// With `indexer_budget = 8` and `compress_ratio = 4`, `block_topk = 2`:
/// - queries `3..=10` have `1..=2` complete blocks (<= `block_topk`), so every complete block plus
///   the causal tail is unmasked (dense);
/// - queries `11..=15` have `3..=4` complete blocks (> `block_topk`), so exactly `block_topk`
///   complete blocks are kept (those with the highest block scores) and the remaining complete
///   blocks are masked out, while the trailing `visible % ratio` tokens remain unmasked.
///
/// RED PROOF: dropping selection (making selective queries attend all visible tokens) or selecting
/// the wrong top-k blocks fails the per-query selected-block-id assertions against the reference
/// mask below.
#[test]
fn the_ladder_carries_both_selection_regimes() {
    let c = window();
    let d = h::prefill_draw();
    let rungs = ladder(&c, &d);
    assert_eq!(rungs.len(), 13, "queries 3..15 reach the block norm");
    let (ref_mask, topk) = reference_mask_and_topk(&c, &d);
    assert_eq!(
        topk,
        d.c("indexer_budget") / c.ratio,
        "block_topk = budget / ratio"
    );
    let counts: Vec<usize> = rungs.iter().map(|(_, nb, _)| *nb).collect();
    assert_eq!(counts, vec![1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4]);
    let dense = counts.iter().filter(|nb| **nb <= topk).count();
    let selective = counts.len() - dense;
    assert_eq!(
        (dense, selective),
        (8, 5),
        "8 dense rungs and 5 selective ones; the three queries with no complete block never \
         reach the norm, which is what makes 8 + 5 + 3 = 16"
    );
    assert_eq!(
        counts[12] * c.ratio,
        c.seq,
        "query 15 sees 16 tokens in 4 complete blocks and no tail; a ceil() pool would invent a \
         fifth block out of rows the cache does not have"
    );

    let kbar_all = rope_blocks(&c, &pool_norm(&c, c.n_blocks(), Pool::Reference), At::Start);
    for &(q, nb, _) in &rungs {
        assert_rung_selection(&c, &ref_mask, &kbar_all, (q, nb, topk));
    }
}

/// Check one ladder rung `(q, nb, topk)` against the reference's `[seq, seq]` indexer mask:
/// uniform block masking, unmasked unscored tail, exact host top-k block-id match, and regime count.
fn assert_rung_selection(
    c: &Idx,
    ref_mask: &[f32],
    kbar_all: &[f32],
    (q, nb, topk): (usize, usize, usize),
) {
    let row = &ref_mask[q * c.seq..(q + 1) * c.seq];
    let ref_blocks: Vec<usize> = (0..nb)
        .filter(|&blk| {
            let block_slice = &row[blk * c.ratio..(blk + 1) * c.ratio];
            let all_open = block_slice.iter().all(|&v| v == 0.0);
            let all_closed = block_slice.iter().all(|&v| v < -1.0);
            assert!(
                all_open || all_closed,
                "q{q} block {blk} must be uniformly unmasked or masked, got {block_slice:?}"
            );
            all_open
        })
        .collect();
    for (t, &v) in row.iter().enumerate().take(q + 1).skip(nb * c.ratio) {
        assert_eq!(
            v, 0.0,
            "q{q} tail token {t} must always be unmasked (MOD:700-701)"
        );
    }
    let mut q_row = c.q_normed[q * c.heads * c.hd..(q + 1) * c.heads * c.hd].to_vec();
    for hr in q_row.chunks_mut(c.hd) {
        h::rope_row(hr, h::Pairing::SplitHalf, c.rot, q);
    }
    let scores = block_scores(c, &q_row, &kbar_all[..nb * c.hd], Score::Reference);
    let want_blocks = select_topk_blocks(&scores, topk);
    assert_eq!(
        want_blocks, ref_blocks,
        "q{q} (nb={nb}, topk={topk}): host selected blocks {want_blocks:?} != reference mask \
         blocks {ref_blocks:?} (scores={scores:?})"
    );
    if nb <= topk {
        let all_complete: Vec<usize> = (0..nb).collect();
        assert_eq!(
            ref_blocks, all_complete,
            "dense query q{q} must attend every complete block"
        );
    } else {
        assert_eq!(
            ref_blocks.len(),
            topk,
            "selective query q{q} must keep exactly block_topk={topk} blocks"
        );
    }
}

/// The f64 pool-and-norm reproduces every rung of the ladder from ONE recovered weight.
#[test]
fn the_host_pool_and_norm_reproduces_the_whole_ladder() {
    let c = window();
    let d = h::prefill_draw();
    let b = h::Bar::at("indexer", HOST_WORST);
    for (q, nb, want) in ladder(&c, &d) {
        let got = pool_norm(&c, nb, Pool::Reference);
        b.site(&format!("q{q}")).hold("k_layernorm", &got, &want);
    }
}

/// `pooled_keys` is the pool, the norm and the RoPE at the block's FIRST token — and neither of
/// the two other plausible positions reproduces it.
///
/// > **This test is also where a red proof PANICKED instead of asserting, 2026-09-01.** The plant
/// > that moved the reference pool to `b · ratio + 1` made the last block read a row past the
/// > window, and this test died at `index out of bounds: the len is 384 but the index is 384`
/// > rather than at its own comparison. The plant was still a good one — the ladder test reddened
/// > properly at `q3 k_layernorm: 6.136655e-1` — but read off the exit code alone, a crash and a
/// > reddened assertion are the same colour, and only one of them is evidence.
#[test]
fn the_block_keys_are_roped_at_the_blocks_first_token() {
    let c = window();
    let b = h::Bar::at("indexer", HOST_WORST);
    let kbar = pool_norm(&c, c.n_blocks(), Pool::Reference);
    let roped = rope_blocks(&c, &kbar, At::Start);
    let prefill = b.site("prefill");
    prefill.hold("pooled_keys", &roped, &c.want_kbar);
    for (at, name, floor) in [
        (At::End, "block end", ROPE_AT_BLOCK_END),
        (At::Zero, "position zero", ROPE_AT_POSITION_ZERO),
    ] {
        let moved = h::rel(&rope_blocks(&c, &kbar, at), &c.want_kbar);
        prefill.separates(name, moved);
        assert!(
            moved >= floor * 0.9,
            "{name}: {moved:e} against the {floor:e} recorded — the variant is not moving what \
             its name says"
        );
    }
}

/// The block scores reproduce, and dropping either the ReLU or the `1/sqrt(hd)` moves them clear.
#[test]
fn the_host_block_scores_reproduce_the_reference() {
    let c = window();
    let b = h::Bar::at("indexer", HOST_WORST);
    let q = last_query_roped(&c);
    let scores = block_scores(&c, &q, &c.want_kbar, Score::Reference);
    let prefill = b.site("prefill");
    prefill.hold("scores", &scores, &c.want_scores);
    for (form, name, floor) in [
        (Score::ReluDropped, "ReLU dropped", SCORE_RELU_OFF),
        (Score::Unscaled, "1/sqrt(hd) dropped", SCORE_UNSCALED),
    ] {
        let moved = h::rel(&block_scores(&c, &q, &c.want_kbar, form), &c.want_scores);
        prefill.separates(name, moved);
        assert!(
            moved >= floor * 0.9,
            "{name}: {moved:e} against the {floor:e} recorded"
        );
    }
    // Two blocks can tie at EXACTLY 0.0 — a block whose every raw head score is negative scores
    // zero after the ReLU, and `qwen-anchor-2`'s do. So the claim that matters is not that the
    // four scores are distinct, it is that the cut is clean: rank `block_topk - 1` must sit
    // strictly above rank `block_topk`, or which blocks the budget keeps is decided by the sort
    // and not by the model. `torch.topk`'s tie-break is OPEN and unpriced (anchor.md), and this
    // is the assertion that says this fixture is not standing on it.
    let mut sorted = c.want_scores.clone();
    sorted.sort_by(|x, y| y.total_cmp(x));
    let topk = 2usize;
    assert!(
        sorted[topk - 1] > sorted[topk],
        "the budget cut falls inside a tie ({sorted:?}); which blocks are selected is then the \
         sort's decision, and no comparison against these bytes can see a different tie-break"
    );
}

/// Each pool-and-norm defect moves the ladder clear of the bar, by at least its recorded minimum.
///
/// **Blind to a wrong REFERENCE arm** — it scores variant-against-golden and never reads one, so it
/// stayed green under the plant that reddened [`the_host_pool_and_norm_reproduces_the_whole_ladder`].
/// `h::separations`' doc carries the general statement and the four observations behind it.
#[test]
fn every_pool_defect_prices_the_difference_it_names() {
    let c = window();
    let d = h::prefill_draw();
    let rungs = ladder(&c, &d);
    for (form, name, floor) in [
        (
            Pool::StrideOffByOne,
            "blocks grouped one token late",
            POOL_STRIDE_OFF_BY_ONE,
        ),
        (
            Pool::FirstRowOnly,
            "first key taken as the block key",
            POOL_FIRST_ROW_ONLY,
        ),
        (Pool::NormDropped, "block norm dropped", NORM_DROPPED),
        (
            Pool::NormOverTheSum,
            "norm over the sum, not the mean",
            NORM_OVER_THE_SUM,
        ),
    ] {
        let sites: Vec<(String, f32)> = rungs
            .iter()
            .map(|(q, nb, want)| (format!("q{q}"), h::rel(&pool_norm(&c, *nb, form), want)))
            .collect();
        h::separations(h::Bar::at("indexer", HOST_WORST), name, floor, &sites);
    }
}

/// **The pool's reduction is NOT priceable at this boundary, and the number is the evidence.**
///
/// A gate that asserted otherwise would be asserting a rounding residue. This test asserts the
/// residue is still a residue: summing must move the ladder by something in the epsilon band and
/// NOT by the 4x a scale would give — so if a future re-vendor made it separable, this test says
/// so and the constant's argument has to be rewritten.
#[test]
fn a_summing_pool_is_cancelled_by_the_norm_that_follows_it() {
    let c = window();
    let d = h::prefill_draw();
    let mut worst = 0.0f32;
    for (_, nb, want) in ladder(&c, &d) {
        let summed: Vec<f32> = pool_norm(&c, nb, Pool::Reference);
        // The sum, spelled here rather than as a `Pool` variant, because it is not a defect the
        // variant set should offer: nothing may score against it.
        let scaled: Vec<f32> = {
            let mut v = vec![0.0f32; nb * c.hd];
            for bb in 0..nb {
                let pooled: Vec<f64> = (0..c.hd)
                    .map(|j| {
                        (0..c.ratio)
                            .map(|r| f64::from(c.keys[(bb * c.ratio + r) * c.hd + j]))
                            .sum()
                    })
                    .collect();
                let inv = rms_over_mean(&pooled, 1e-6);
                for j in 0..c.hd {
                    v[bb * c.hd + j] = (pooled[j] * inv * f64::from(c.weight[j])) as f32;
                }
            }
            v
        };
        assert!(
            h::rel(&summed, &want) < 1e-6,
            "the reference arm must still agree"
        );
        worst = worst.max(h::rel(&scaled, &want));
    }
    let tol = h::qwen_tol("indexer");
    assert!(
        worst < tol,
        "summing now moves the ladder by {worst:e}, ABOVE the {tol:e} indexer tolerance — the \
         norm no longer cancels the pool's scale, so this claim and the kernel's comment about \
         reading MOD:681 both need rewriting"
    );
    assert!(
        (worst - POOL_SUM_IS_CANCELLED).abs() < POOL_SUM_IS_CANCELLED,
        "the residue is {worst:e} against the {POOL_SUM_IS_CANCELLED:e} recorded; it is the \
         epsilon term, so a factor-of-two move means the epsilon or the widths changed"
    );
}

// ── on the device ───────────────────────────────────────────────────────────────────────────

/// **The whole block-key pipeline on the device**: the new pool-and-norm, the reused split-half
/// RoPE at each block's first token, the reused block scorer — scored against `pooled_keys` and
/// `scores`, the two tensors the reference actually captured.
///
/// Four launches on one stream, which is what the decode path does: a block key is finished ONCE,
/// when its fourth token arrives, and then cached. That is why the RoPE reuse needs no per-row
/// position array — `launch_rope_split_half` takes one `pos`, and one block per call is exactly
/// the granularity production has. The prefill batch case is a loop here and stays a loop until
/// something measures it as the bottleneck.
///
/// # RED-PROOF PLAN — for the integrator's first device run
///
/// Mutations go in `crates/kernels/src/indexer.rs`'s `index_pool_norm_f32` (was
/// `kernels/indexer.hip`) (recipe repointed to the Rust twin 2026-11-20; any red recorded against
/// it was on the hipcc kernel); each must redden this test while
/// [`the_host_pool_and_norm_reproduces_the_whole_ladder`] stays green. Magnitudes are the
/// constants above, already shown reachable deviceless:
///
/// * pool from `b·ratio + 1` — ~6.1e-1;
/// * take `keys[b·ratio]` instead of the mean — ~1.1e0;
/// * drop the norm — ~8.6e-1;
/// * normalise over the SUM of squares instead of the mean — 8.0e-1;
/// * **do NOT plant a summing pool** — it moves the result by 3.4e-5, inside the 1.14e-4
///   tolerance, and a plant that cannot redden is not a proof of anything about this kernel.
///
/// On the RoPE stage, roping each block at its LAST token instead of its first moves
/// `pooled_keys` by 1.8e-1 and roping at position 0 by 2.1e-1 — both reachable by changing the
/// `pos` this test passes, so they are proofs of the CALL rather than of the kernel.
#[cfg(feature = "rocm")]
#[test]
fn the_block_key_pipeline_matches_the_anchor() {
    use common::{back, dev, f32b, f32v, ok, stream, zeros};
    use rivoli_backend::hip::{device_sync, launch_index_pool_norm_f32, launch_rope_split_half};

    let c = window();
    let b = h::Bar::at("indexer", HOST_WORST);
    let s = stream();
    let nb = c.n_blocks();
    let cp = |d: &DeviceBuf| d.ptr() as *const f32;
    let h::Rotary { rd, theta } = c.rot;

    let keys = dev(&f32b(&c.keys));
    let weight = dev(&f32b(&c.weight));
    let mut kbar = zeros(nb * c.hd * 4);
    let kbar_out = kbar.ptr_mut() as *mut f32;
    // SAFETY: `keys` holds `n_blocks · ratio · hd` f32 (the whole 16-token window), `weight` holds
    // `hd`, `kbar` is a distinct `n_blocks · hd` destination, and all three outlive the stream.
    ok(
        unsafe {
            launch_index_pool_norm_f32(
                cp(&keys),
                cp(&weight),
                nb,
                c.ratio,
                c.hd,
                1e-6,
                kbar_out,
                s.raw(),
            )
        },
        "index_pool_norm_f32",
    );
    // **Join `s` before the RoPE: a defect in this TEST, fixed 2026-11-19 (`rust-kernels.md` §5,
    // Phase 1 integration, Step 4).** The pool-norm runs on `s`, which `common::stream()` creates
    // non-blocking; `launch_rope_split_half` takes no stream, so it runs on the legacy null stream,
    // which does not order against a non-blocking one — the in-place RoPE raced the pool-norm
    // writing `kbar`. The hipcc build passed by winning that race on timing; the Rust launch path
    // lost it. The tolerance is untouched: the fix is the missing join, not a looser bar.
    ok(
        device_sync(),
        "join the pool-norm's stream before the null-stream RoPE",
    );
    // One RoPE launch per block, each at that block's FIRST token position. `count = 1` and
    // `stride = hd` address exactly one row; `seg = rotary_dim` is the partial width, so dims
    // `rotary_dim..hd` pass through untouched — which is the half of trap T16 a fixture with
    // `hd == rotary_dim` could not see.
    for blk in 0..nb {
        let row = unsafe { kbar_out.add(blk * c.hd) };
        // SAFETY: `row` is inside the `n_blocks · hd` buffer above, and the kernel rewrites the
        // first `seg` of the `hd` it is handed, in place.
        ok(
            unsafe { launch_rope_split_half(row, 1, c.hd, rd, c.starts[blk] as usize, theta) },
            "rope_split_half on a block key",
        );
    }
    let device = b.site("device");
    device.hold("pooled_keys", &f32v(&back(&kbar)), &c.want_kbar);
    device.hold(
        "scores",
        &query_scores_at(&c, &s, &kbar, (c.seq - 1, nb)),
        &c.want_scores,
    );
    // Exercise BOTH dense (q=7, nb=2 <= block_topk=2) and selective (q=15, nb=4 > block_topk=2)
    // queries on-device and assert the selected block ids match the reference mask.
    let d = h::prefill_draw();
    let (ref_mask, topk) = reference_mask_and_topk(&c, &d);
    for (label, q, q_nb) in [("dense", 7usize, 2usize), ("selective", c.seq - 1, nb)] {
        let dev_scores = query_scores_at(&c, &s, &kbar, (q, q_nb));
        let got_blocks = select_topk_blocks(&dev_scores, topk);
        let row = &ref_mask[q * c.seq..(q + 1) * c.seq];
        let want_blocks: Vec<usize> = (0..q_nb).filter(|&blk| row[blk * c.ratio] == 0.0).collect();
        assert_eq!(
            got_blocks, want_blocks,
            "device {label} query q{q}: selected blocks {got_blocks:?} != reference {want_blocks:?}"
        );
    }
}

/// The query side and the score stage of [`the_block_key_pipeline_matches_the_anchor`], for query
/// `q` against the first `nb` RoPE'd block keys in `kbar`, read back.
#[cfg(feature = "rocm")]
fn query_scores_at(c: &Idx, s: &HipStream, kbar: &DeviceBuf, (q, nb): (usize, usize)) -> Vec<f32> {
    use common::{back, dev, f32b, f32v, ok, zeros};
    use rivoli_backend::abi::ScoreDims;
    use rivoli_backend::hip::{
        ScoreBufs, device_sync, launch_index_score_blocks_f32, launch_rope_split_half,
    };
    let h::Rotary { rd, theta } = c.rot;
    // The query side: the reference's own normed rows, RoPE'd at the query's position in ONE
    // launch — `count = heads`, `stride = hd`, so the four head rows are contiguous and share a
    // position, which is what a decode step has.
    let mut qrows = dev(&f32b(
        &c.q_normed[q * c.heads * c.hd..(q + 1) * c.heads * c.hd],
    ));
    let q_out = qrows.ptr_mut() as *mut f32;
    // SAFETY: `qrows` holds `heads · hd` f32 and the kernel rotates in place.
    ok(
        unsafe { launch_rope_split_half(q_out, c.heads, c.hd, rd, q, theta) },
        "rope_split_half on the indexer query",
    );
    // The same race in reverse, joined for the same reason: this RoPE ran on the null stream and
    // the score below reads `qrows` on `s`. It was ordered only by accident, by the two blocking
    // null-stream uploads (`w`, `scores`) that happen to sit between the launches.
    ok(
        device_sync(),
        "join the null-stream RoPE before the score on `s`",
    );
    let cp = |d: &DeviceBuf| d.ptr() as *const f32;
    // The score: `w` filled with `1/sqrt(hd)`, which is the scale MOD:693 applies after the sum —
    // a positive uniform factor distributes over it — and NOT a learned per-head weight, of which
    // this model has none (trap T6).
    //
    // **`launch_index_score_blocks_f32` and not `launch_index_score_blocks`, and the earlier
    // reading of this line is the reason it exists.** The bf16 twin was scored here as a REUSE and
    // refuted by this very test on 2026-09-01 at 2.8701737e-3 — see the header.
    let w = dev(&f32b(&vec![1.0f32 / (c.hd as f32).sqrt(); c.heads]));
    let mut scores = zeros(nb * 4);
    let score_out = scores.ptr_mut() as *mut f32;
    // SAFETY: `q` is `1 · heads · hd`, `kv` is `n_comp · hd`, `w` is `1 · heads`, `score` is
    // `1 · n_comp`; all four are distinct live allocations outliving the stream.
    ok(
        unsafe {
            launch_index_score_blocks_f32(
                ScoreBufs {
                    q: cp(&qrows),
                    kv: cp(kbar),
                    w: cp(&w),
                    score: score_out,
                },
                ScoreDims {
                    s: 1,
                    n_comp: nb,
                    heads: c.heads,
                    hd: c.hd,
                },
                s.raw(),
            )
        },
        "index_score_blocks_f32",
    );
    f32v(&back(&scores))
}

/// The new launcher refuses the four argument shapes that mean the caller misread a config field.
#[cfg(feature = "rocm")]
#[test]
fn the_pool_launcher_refuses_geometry_it_cannot_mean() {
    use common::{assert_guard, dev, f32b, zeros};
    use rivoli_backend::hip::launch_index_pool_norm_f32;

    let src = dev(&f32b(&[1.0f32; 256]));
    let mut out = zeros(256 * 4);
    let dst = out.ptr_mut() as *mut f32;
    let p = src.ptr() as *const f32;
    let call = |n_blocks: usize, ratio: usize, hd: usize, eps: f32| {
        // SAFETY: the buffers are large enough for every legal case; the illegal ones are refused
        // before a pointer is read, which is what is under test.
        unsafe {
            launch_index_pool_norm_f32(p, p, n_blocks, ratio, hd, eps, dst, std::ptr::null_mut())
        }
    };
    assert_guard(call(0, 4, 8, 1e-6), Some(1001), "zero blocks");
    assert_guard(
        call(2, 1, 8, 1e-6),
        Some(1004),
        "ratio 1 — the budget read as blocks",
    );
    assert_guard(
        call(1, 4, 2048, 1e-6),
        Some(1002),
        "a block past the launch limit",
    );
    assert_guard(call(1, 4, 8, f32::NAN), Some(1006), "a NaN epsilon");
    assert_guard(call(2, 4, 8, 0.0), None, "eps zero is legal and exact");
}
