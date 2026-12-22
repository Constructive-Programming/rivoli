//! **The QSA indexer's host oracles and device launch sequence**, one copy for
//! `kernel_qwen_indexer.rs` and `kernel_qwen_indexer_classed.rs`. Both load it by `#[path]`, beside
//! their `mod kernel_qwen_harness`; the umbrella `common/mod.rs` has no harness to lend it.

// Compiled into two binaries, and only one of them builds the defect variants of the oracles.
#![allow(dead_code)]

use crate::kernel_qwen_harness as h;

pub fn rms_over_mean(row: &[f64], eps: f64) -> f64 {
    let m: f64 = row.iter().map(|x| x * x).sum::<f64>() / row.len() as f64;
    1.0 / (m + eps).sqrt()
}

/// Which arithmetic the pool-and-norm oracle performs. The variants ARE the defects.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pool {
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

/// Mean-pool and RMSNorm the first `n_blocks` blocks of `ratio` rows of `keys` (`[seq][hd]`).
/// `weight` is the `[hd]` multiplier applied as it is.
pub fn pool_norm(
    keys: &[f32],
    weight: &[f32],
    (ratio, n_blocks): (usize, usize),
    form: Pool,
) -> Vec<f32> {
    let hd = weight.len();
    let seq = keys.len() / hd;
    let mut out = vec![0.0f32; n_blocks * hd];
    for b in 0..n_blocks {
        let base = match form {
            Pool::StrideOffByOne => (b * ratio + 1).min(seq - ratio),
            _ => b * ratio,
        };
        let rows = if form == Pool::FirstRowOnly { 1 } else { ratio };
        let pooled: Vec<f64> = (0..hd)
            .map(|j| {
                let s: f64 = (0..rows)
                    .map(|r| f64::from(keys[(base + r) * hd + j]))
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
        for j in 0..hd {
            out[b * hd + j] = (pooled[j] * inv * f64::from(weight[j])) as f32;
        }
    }
    out
}

/// Rotate row `i` of `rows`, one row per entry of `positions`, to `positions[i]`.
pub fn rope_rows(rows: &[f32], positions: &[usize], rot: h::Rotary) -> Vec<f32> {
    let mut out = rows.to_vec();
    let hd = rows.len() / positions.len();
    for (row, &pos) in out.chunks_mut(hd).zip(positions) {
        h::rope_row(row, h::Pairing::SplitHalf, rot, pos);
    }
    out
}

/// Which block score: the reference, or it with one of its two operations dropped.
pub enum Score {
    Reference,
    ReluDropped,
    Unscaled,
}

/// `I_ib = sum_h ReLU(<q_i^h, kbar_b>) / sqrt(hd)` for one query's `[heads][hd]` rows over `kbar`
/// (`kbar.len()/hd` blocks).
pub fn block_scores(q_roped: &[f32], kbar: &[f32], hd: usize, form: Score) -> Vec<f32> {
    let (relu, scaled) = match form {
        Score::Reference => (true, true),
        Score::ReluDropped => (false, true),
        Score::Unscaled => (true, false),
    };
    let scale = if scaled {
        1.0 / (hd as f64).sqrt()
    } else {
        1.0
    };
    let heads = q_roped.len() / hd;
    let nb = kbar.len() / hd;
    (0..nb)
        .map(|b| {
            let s: f64 = (0..heads)
                .map(|hh| {
                    let dot: f64 = (0..hd)
                        .map(|j| f64::from(q_roped[hh * hd + j]) * f64::from(kbar[b * hd + j]))
                        .sum();
                    if relu { dot.max(0.0) } else { dot }
                })
                .sum();
            (s * scale) as f32
        })
        .collect()
}

/// The same three stages as launches, in the order the decode path runs them.
#[cfg(feature = "rocm")]
pub mod device {
    use super::h;
    use crate::common::{DeviceBuf, back, dev, f32b, f32v, ok, zeros};
    use rivoli_backend::abi::ScoreDims;
    use rivoli_backend::gpustream::HipStream;
    use rivoli_backend::hip::{
        ScoreBufs, device_sync, launch_index_pool_norm_f32, launch_index_score_blocks_f32,
        launch_rope_split_half,
    };

    fn cp(d: &DeviceBuf) -> *const f32 {
        d.ptr() as *const f32
    }

    /// Pool and norm every complete block of `keys` (`[seq][hd]`, `hd = weight.len()`) on `s`,
    /// returning the `[n_blocks][hd]` keys with the stream joined.
    pub fn pool_keys(s: &HipStream, keys: &[f32], weight: &[f32], ratio: usize) -> DeviceBuf {
        let hd = weight.len();
        let nb = keys.len() / hd / ratio;
        let keys = dev(&f32b(keys));
        let weight = dev(&f32b(weight));
        let mut kbar = zeros(nb * hd * 4);
        let kbar_out = kbar.ptr_mut() as *mut f32;
        // SAFETY: `keys` holds at least `n_blocks · ratio · hd` f32, `weight` holds `hd`, `kbar` is
        // a distinct `n_blocks · hd` destination, and the stream is joined before the uploads drop.
        ok(
            unsafe {
                launch_index_pool_norm_f32(
                    cp(&keys),
                    cp(&weight),
                    nb,
                    ratio,
                    hd,
                    1e-6,
                    kbar_out,
                    s.raw(),
                )
            },
            "index_pool_norm_f32",
        );
        // **Join `s` before anything on the null stream touches `kbar`** (fixed 2026-11-19,
        // `rust-kernels.md` §5, Phase 1 integration, Step 4). The pool-norm runs on `s`, which
        // `common::stream()` creates non-blocking; `launch_rope_split_half` takes no stream, so it
        // runs on the legacy null stream, which does not order against a non-blocking one — the
        // in-place RoPE raced the pool-norm writing `kbar`. The hipcc build passed by winning that
        // race on timing; the Rust launch path lost it.
        ok(
            device_sync(),
            "join the pool-norm's stream before the null-stream RoPE",
        );
        kbar
    }

    /// Rotate block `i` of `kbar` (`[n_blocks][hd]`) to `starts[i]`, its first token's position.
    ///
    /// One launch per block: `count = 1` and `stride = hd` address exactly one row; `seg =
    /// rotary_dim` is the partial width, so dims `rotary_dim..hd` pass through untouched — which is
    /// the half of trap T16 a fixture with `hd == rotary_dim` could not see.
    pub fn rope_block_keys(kbar: &mut DeviceBuf, hd: usize, starts: &[usize], rot: h::Rotary) {
        let kbar_out = kbar.ptr_mut() as *mut f32;
        for (blk, &pos) in starts.iter().enumerate() {
            let row = unsafe { kbar_out.add(blk * hd) };
            // SAFETY: `row` is inside the `n_blocks · hd` buffer, and the kernel rewrites the
            // first `seg` of the `hd` it is handed, in place.
            ok(
                unsafe { launch_rope_split_half(row, 1, hd, rot.rd, pos, rot.theta) },
                "rope_split_half on a block key",
            );
        }
    }

    /// One query's `[heads][hd]` rows, uploaded and rotated to `pos` in ONE launch — `count =
    /// heads`, `stride = hd`, so the head rows are contiguous and share a position, which is what a
    /// decode step has.
    pub fn rope_query(rows: &[f32], heads: usize, pos: usize, rot: h::Rotary) -> DeviceBuf {
        let hd = rows.len() / heads;
        let mut qrows = dev(&f32b(rows));
        let q_out = qrows.ptr_mut() as *mut f32;
        // SAFETY: `qrows` holds `heads · hd` f32 and the kernel rotates in place.
        ok(
            unsafe { launch_rope_split_half(q_out, heads, hd, rot.rd, pos, rot.theta) },
            "rope_split_half on the indexer query",
        );
        // The same race as in `pool_keys`, in reverse: this RoPE ran on the null stream and the
        // score reads `qrows` on a non-blocking one.
        ok(
            device_sync(),
            "join the null-stream RoPE before the score on `s`",
        );
        qrows
    }

    /// Score `dims.s` queries' roped rows against `dims.n_comp` block keys: `[s][n_comp]`, read
    /// back.
    pub fn score_blocks(
        s: &HipStream,
        qrows: &DeviceBuf,
        kbar: &DeviceBuf,
        dims: ScoreDims,
    ) -> Vec<f32> {
        // The score: `w` filled with `1/sqrt(hd)`, which is the scale MOD:693 applies after the
        // sum — a positive uniform factor distributes over it — and NOT a learned per-head weight,
        // of which this model has none (trap T6).
        //
        // **`launch_index_score_blocks_f32` and not `launch_index_score_blocks`, and the earlier
        // reading of this line is the reason it exists.** The bf16 twin was scored here as a REUSE
        // and refuted by `kernel_qwen_indexer.rs` on 2026-09-01 at 2.8701737e-3 — see its header.
        let w = dev(&f32b(&vec![
            1.0f32 / (dims.hd as f32).sqrt();
            dims.s * dims.heads
        ]));
        let mut scores = zeros(dims.s * dims.n_comp * 4);
        let score_out = scores.ptr_mut() as *mut f32;
        // SAFETY: `q` is `s · heads · hd`, `kv` is `n_comp · hd`, `w` is `s · heads`, `score` is
        // `s · n_comp`; all four are distinct allocations, and `back` joins before they drop.
        ok(
            unsafe {
                launch_index_score_blocks_f32(
                    ScoreBufs {
                        q: cp(qrows),
                        kv: cp(kbar),
                        w: cp(&w),
                        score: score_out,
                    },
                    dims,
                    s.raw(),
                )
            },
            "index_score_blocks_f32",
        );
        f32v(&back(&scores))
    }
}
