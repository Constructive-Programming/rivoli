//! Hashed n-gram embeddings (PLE) for Qwen3.8-Flash-Next (`qwen-architecture.md` §5).
//!
//! Host-side token history ring + exact hash derivation (`rivoli_artifact::census::qwen::ngram_hash`),
//! plus direct shard reader over the 128 `ngram.{000..127}.safetensors` files via mmap (no table
//! repacking or materialisation).
//!
//! History is padded with `cfg.eos_token_id` (248044) and resets at every occurrence of that EOS
//! so an n-gram never spans a document boundary (MOD:1053-1076).

use anyhow::{Context as _, Result, ensure};
use rivoli_artifact::census::qwen::{NgramHash, ngram_hash};
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_artifact::qwen_config::QwenTextConfig;
use rivoli_core::num::e4m3_to_f32;

/// Pure host n-gram history and hash calculator — ungated so deviceless CI tests it.
#[derive(Clone)]
pub struct NgramHasher {
    hash: NgramHash,
    heads_per_ngram: usize,
    ngram_size: usize,
    eos_id: u64,
    /// Recent token history `[t_0, t_1, t_2, ...]` where index 0 is the current token.
    history: Vec<u64>,
}

impl NgramHasher {
    /// Build from the validated config for `ple_layer_index = 0` (the single PLE host at layer 1).
    pub fn new(cfg: &QwenTextConfig) -> Result<Self> {
        let hash = ngram_hash(cfg, 0)?;
        let eos_id = u64::try_from(cfg.eos_token_id)
            .with_context(|| format!("eos_token_id {} does not fit u64", cfg.eos_token_id))?;
        Ok(Self {
            hash,
            heads_per_ngram: cfg.heads_per_ngram,
            ngram_size: cfg.ngram_size,
            eos_id,
            history: vec![eos_id; cfg.ngram_size],
        })
    }

    /// Reset history to `eos_token_id` at the start of a new generation.
    pub fn reset(&mut self) {
        self.history.fill(self.eos_id);
    }

    /// Advance one token and return the `ngram_heads` (16) global row indices into the padded
    /// n-gram table.
    ///
    /// Follows MOD:1053-1110 (`_shift_right_ignore_eos` + `NGramEmbedding.forward`):
    /// - Bigram heads `0..heads_per_ngram`: `(t_0 * m_0) ^ (t_1 * m_1)`
    /// - Trigram heads `heads_per_ngram..2*heads_per_ngram`: `(t_0 * m_0) ^ (t_1 * m_1) ^ (t_2 * m_2)`
    /// - If `t_1 == eos_id` (or `t_0 == eos_id`), earlier history is masked to `eos_id` so n-grams
    ///   never cross a document boundary.
    pub fn step(&mut self, tok: u32, out_rows: &mut Vec<u64>) {
        self.push_history(u64::from(tok));
        let (t0, t1, t2) = self.effective_window();
        let m = &self.hash.multipliers;
        let bigram_mix = t0.wrapping_mul(m[0]) ^ t1.wrapping_mul(m[1]);
        let trigram_mix = m
            .get(2)
            .map_or(bigram_mix, |&m2| bigram_mix ^ t2.wrapping_mul(m2));

        out_rows.clear();
        for h in 0..self.hash.vocab_sizes.len() {
            let mix = if h < self.heads_per_ngram {
                bigram_mix
            } else {
                trigram_mix
            };
            out_rows.push((mix % self.hash.vocab_sizes[h]) + self.hash.offsets[h]);
        }
    }

    /// Shift recent token history right by 1, resetting older context on EOS.
    fn push_history(&mut self, tok: u64) {
        if self.ngram_size < 2 {
            if let Some(first) = self.history.first_mut() {
                *first = tok;
            }
            return;
        }
        if self.history[0] == self.eos_id {
            self.history.fill(self.eos_id);
        } else {
            self.history.copy_within(0..self.ngram_size - 1, 1);
        }
        self.history[0] = tok;
    }

    /// Effective `(t0, t1, t2)` masked at EOS boundaries (`_shift_right_ignore_eos`).
    fn effective_window(&self) -> (u64, u64, u64) {
        let t0 = self.history[0];
        // `_shift_right_ignore_eos` uses the PREVIOUS EOS to delimit context: an EOS token's own
        // bigram/trigram still reads the tokens before it; the reset takes effect on the NEXT one.
        let t1 = self.history.get(1).copied().unwrap_or(self.eos_id);
        let t2 = if t1 == self.eos_id {
            self.eos_id
        } else {
            self.history.get(2).copied().unwrap_or(self.eos_id)
        };
        (t0, t1, t2)
    }

    pub fn n_heads(&self) -> usize {
        self.hash.vocab_sizes.len()
    }
}

/// Mmap-backed reader over the 128 `ngram.{000..127}.safetensors` shards written by `convert_qwen`.
///
/// Never repacks or materialises the 51.2 GB table: each token gathers 16 rows of 160 F8_E4M3 bytes
/// (`2560` bytes total) directly from the mmap'd shards and dequantizes with the single per-tensor
/// BF16 `weight_scale` scalar into f32.
pub struct NgramTable {
    shards: Vec<Safetensors>,
    tensor_names: Vec<String>,
    rows_per_shard: u64,
    padded_rows: u64,
    head_dim: usize,
    scale: f32,
}

impl NgramTable {
    /// Open all `split_ngram_parts` (128) `ngram.{s:03}.safetensors` shards in `dir`.
    pub fn open(dir: &str, cfg: &QwenTextConfig, scale: f32) -> Result<Self> {
        ensure!(
            scale.is_finite() && scale > 0.0,
            "ngram weight_scale must be positive finite, got {scale}"
        );
        let hash = ngram_hash(cfg, 0)?;
        let head_dim = cfg.ngram_head_dim()?;
        let parts = cfg.split_ngram_parts;
        let mut shards = Vec::with_capacity(parts);
        let mut tensor_names = Vec::with_capacity(parts);
        let mut first_row = 0u64;
        for s in 0..parts {
            let path = format!("{dir}/ngram.{s:03}.safetensors");
            let st = Safetensors::open_file(&path)
                .with_context(|| format!("open n-gram shard {path}"))?;
            let tname = format!("ngram.rows.{first_row}");
            let (_, shape) = st.typed(&tname, Dtype::F8E4M3)?;
            let want_rows = usize::try_from(hash.rows_per_shard).with_context(|| {
                format!("rows_per_shard {} overflows usize", hash.rows_per_shard)
            })?;
            ensure!(
                shape == [want_rows, head_dim],
                "{path} tensor {tname} has shape {shape:?}, expected [{want_rows}, {head_dim}]"
            );
            shards.push(st);
            tensor_names.push(tname);
            first_row += hash.rows_per_shard;
        }
        Ok(Self {
            shards,
            tensor_names,
            rows_per_shard: hash.rows_per_shard,
            padded_rows: hash.padded_rows,
            head_dim,
            scale,
        })
    }

    /// Where `global_row` lives: its shard and its byte range in that shard's tensor.
    fn locate(&self, global_row: u64) -> Result<(usize, usize)> {
        ensure!(
            global_row < self.padded_rows,
            "ngram row {global_row} >= padded_rows {}",
            self.padded_rows
        );
        let local_row = (global_row % self.rows_per_shard) as usize;
        Ok((
            (global_row / self.rows_per_shard) as usize,
            local_row * self.head_dim,
        ))
    }

    /// Ask the kernel for `rows`' pages without waiting: 16 cold rows then cost one read's latency
    /// together, where [`Self::gather_dequant`] faulting them one by one cost 6-8 ms a token.
    pub fn prefetch(&self, rows: &[u64]) -> Result<()> {
        rows.iter().try_for_each(|&row| {
            let (shard, start) = self.locate(row)?;
            self.shards[shard].will_need(&self.tensor_names[shard], start..start + self.head_dim)
        })
    }

    /// Gather `rows.len()` (16) rows of `head_dim` (160) fp8 bytes and dequantize into `out`
    /// (`ple_embed_dim = 2560` f32) using the per-tensor `weight_scale`.
    pub fn gather_dequant(&self, rows: &[u64], out: &mut [f32]) -> Result<()> {
        let want = rows.len() * self.head_dim;
        ensure!(
            out.len() == want,
            "ngram gather output len {} != {} heads * {} head_dim",
            out.len(),
            rows.len(),
            self.head_dim
        );
        for (h, &global_row) in rows.iter().enumerate() {
            let (shard_idx, start) = self.locate(global_row)?;
            let (bytes, _) =
                self.shards[shard_idx].typed(&self.tensor_names[shard_idx], Dtype::F8E4M3)?;
            let row_bytes = &bytes[start..start + self.head_dim];
            let dst = &mut out[h * self.head_dim..(h + 1) * self.head_dim];
            for (d, &b) in dst.iter_mut().zip(row_bytes.iter()) {
                *d = e4m3_to_f32(b) * self.scale;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use super::*;

    #[test]
    fn hasher_resets_at_eos_and_stays_in_bounds() {
        let cfg = super::super::geometry::shipped_test_config();
        let mut h = NgramHasher::new(&cfg.text).expect("hasher builds");
        let mut r1 = Vec::new();
        let mut r2 = Vec::new();
        let eos = cfg.text.eos_token_id as u32;

        h.step(42, &mut r1);
        assert_eq!(r1.len(), 16);
        assert!(r1.iter().all(|&r| r < h.hash.padded_rows));

        // Advancing through EOS must reset context so the next token hashes identically to fresh.
        h.step(eos, &mut r2);
        h.step(42, &mut r2);
        assert_eq!(r1, r2, "EOS must reset n-gram history");

        // Bigram heads (0..8) and trigram heads (8..16) must land in their respective offset bands.
        for (idx, &row) in r1.iter().enumerate() {
            let off = h.hash.offsets[idx];
            let v = h.hash.vocab_sizes[idx];
            assert!(
                row >= off && row < off + v,
                "head {idx} row {row} outside [{off}, {})",
                off + v
            );
        }
    }
}
