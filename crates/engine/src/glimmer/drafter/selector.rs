//! DFlash2's candidate selector on the HOST: two bf16 codebooks and the greedy walk.
//!
//! The codebooks stay in host memory (`[vocab, rank]` bf16, 103.4 MB apiece) because one draft
//! block reads 15 predecessor rows and 240 successor rows — 130 KB — so residency would spend
//! 207 MB of VRAM to save that read. `mod.rs`'s header carries the measurement.

use anyhow::{Context, Result, ensure};
use rivoli_artifact::drafter_config::DFlash2Params;
use rivoli_artifact::format::{Dtype, Safetensors};

/// The selector's inputs, grouped so the walk stays at two arguments.
pub(super) struct Candidates<'a> {
    pub unary: &'a [f32],
    pub indices: &'a [i32],
    pub hidden: &'a [f32],
    pub rows: usize,
}

/// The host-side candidate selector: two bf16 codebooks and the greedy walk.
pub(super) struct Selector {
    predecessor: Vec<u16>,
    successor: Vec<u16>,
    pub(super) rank: usize,
    top_k: usize,
}

impl Selector {
    pub(super) fn load(src: &Safetensors, p: &DFlash2Params) -> Result<Self> {
        let (pred, shape) = src
            .typed("candidate_selector.predecessor_codebook", Dtype::Bf16)
            .context("read the predecessor codebook")?;
        ensure!(
            shape.len() == 2 && shape[1] == p.selector_rank,
            "predecessor_codebook {shape:?} is not [vocab, {}]",
            p.selector_rank
        );
        let (succ, sshape) = src
            .typed("candidate_selector.successor_codebook", Dtype::Bf16)
            .context("read the successor codebook")?;
        ensure!(
            sshape == shape,
            "successor_codebook {sshape:?} != predecessor {shape:?}"
        );
        Ok(Self {
            predecessor: decode_bf16(pred),
            successor: decode_bf16(succ),
            rank: p.selector_rank,
            top_k: p.selector_top_k,
        })
    }

    fn row(table: &[u16], token: u32, rank: usize) -> Result<&[u16]> {
        let start = token as usize * rank;
        table
            .get(start..start + rank)
            .with_context(|| format!("codebook row for token {token} is out of range"))
    }

    /// The reference's `CandidateSelector.select` at `temperature = 0`:
    ///
    /// `score_k = unary_k + Σ_r predecessor[prev][r] · hidden[r] · successor[cand_k][r]`
    ///
    /// and the winning candidate becomes the next position's predecessor. `prev · hidden` is
    /// folded once per position (256 multiplies) rather than once per candidate.
    pub(super) fn select(&self, anchor: u32, c: Candidates<'_>) -> Result<Vec<u32>> {
        let mut prev = anchor;
        let mut path = Vec::with_capacity(c.rows);
        for p in 0..c.rows {
            let pred = Self::row(&self.predecessor, prev, self.rank)?;
            let hp = &c.hidden[p * self.rank..(p + 1) * self.rank];
            let mut best = f32::NEG_INFINITY;
            let mut pick = 0usize;
            for k in 0..self.top_k {
                let cand = c.indices[p * self.top_k + k];
                ensure!(
                    cand >= 0,
                    "top-16 left a padding candidate at row {p}, rank {k}"
                );
                let succ = Self::row(&self.successor, cand as u32, self.rank)?;
                let mut dot = 0.0f32;
                for r in 0..self.rank {
                    let w = rivoli_core::num::bf16_to_f32(pred[r]) * hp[r];
                    dot += w * rivoli_core::num::bf16_to_f32(succ[r]);
                }
                let score = c.unary[p * self.top_k + k] + dot;
                if score > best {
                    best = score;
                    pick = k;
                }
            }
            prev = c.indices[p * self.top_k + pick] as u32;
            path.push(prev);
        }
        Ok(path)
    }
}

/// `[vocab, rank]` bf16 codebook bytes to `u16` words.
fn decode_bf16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[cfg(test)]
mod tests {
    //! The selector's arithmetic, against hand-computed scores — no device, no artifact.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn bf(v: f32) -> u16 {
        rivoli_core::num::f32_to_bf16(v)
    }

    /// A rank-2, top-2 selector over four tokens — the smallest one the walk's arithmetic fits.
    fn tiny(predecessor: Vec<u16>, successor: Vec<u16>) -> Selector {
        Selector {
            predecessor,
            successor,
            rank: 2,
            top_k: 2,
        }
    }

    /// The walk from anchor 0, unwrapped — both tests below differ only in their inputs.
    fn select_from_zero(sel: &Selector, c: Candidates<'_>) -> Vec<u32> {
        sel.select(0, c).unwrap()
    }

    /// `rank = 2`, `top_k = 2`, four tokens. Position 0 picks candidate 1 (token 1) because
    /// `succ[1][0] = 2.0` beats `0.5 + succ[3][0] = 0.6`; position 1 then uses token 1's
    /// predecessor row and picks candidate 0 (token 0) at `1.3 > 0.5`.
    #[test]
    fn select_matches_hand_computed_scores() {
        let mut pred = vec![0u16; 4 * 2];
        let mut succ = vec![0u16; 4 * 2];
        pred[0] = bf(1.0); // token 0: [1, 0]
        pred[3] = bf(1.0); // token 1: [0, 1]
        succ[1] = bf(0.5); // token 0: [0, 0.5]
        succ[2] = bf(2.0); // token 1: [2, 0]
        succ[5] = bf(0.25); // token 2: [0, 0.25]
        succ[6] = bf(0.1); // token 3: [0.1, 0]
        let sel = tiny(pred, succ);
        let unary = [0.5, 0.0, 0.0, 0.3];
        let indices = [3i32, 1, 2, 0];
        let hidden = [1.0f32, 2.0, 1.0, 2.0];
        let path = select_from_zero(
            &sel,
            Candidates {
                unary: &unary,
                indices: &indices,
                hidden: &hidden,
                rows: 2,
            },
        );
        assert_eq!(path, vec![1, 0]);
    }

    /// Equal scores keep the FIRST candidate, which is `torch.argmax`'s rule and the reason the
    /// top-16 kernel orders ties by lower index.
    #[test]
    fn select_keeps_the_first_of_equal_scores() {
        let mut pred = vec![0u16; 2 * 2];
        pred[0] = bf(1.0);
        let succ = vec![bf(1.0); 2 * 2];
        let sel = tiny(pred, succ);
        let path = select_from_zero(
            &sel,
            Candidates {
                unary: &[0.0, 0.0],
                indices: &[0, 1],
                hidden: &[1.0, 1.0],
                rows: 1,
            },
        );
        assert_eq!(path, vec![0]);
    }
}
