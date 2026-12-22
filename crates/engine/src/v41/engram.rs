//! The two Engram tables, read in place from the snapshot: two `pread`s per hash id.
//!
//! **189 GiB cannot be resident, pinned, cached or repacked** — the two tables are 39.7% of
//! the checkpoint and about twice the residency budget (port doc §3.2), and their ids are
//! uniform over ~16M-row buckets, so a cache has no working set to exploit. What is left is
//! O(1) addressing: a hash id is a multiply into each of the table's two arrays, a 256-byte
//! F8_E4M3 row and its eight F8_E8M0 block scales ([`EngramRows`]).
//!
//! **No mmap, deliberately.** A first-touch major fault on a 101 GB mapping costs more than
//! the queued read it replaces, and 48 of them per token would dominate the step. The caller
//! (the layer loop) is where the reads are batched and prefetched; this module is the row
//! fetch and the dequant, and nothing else.
//!
//! **Every id is checked before the first read.** A table is 384M rows and a hash id is
//! arithmetic over a token, so an out-of-range id is the one way a silent wrong row can
//! arrive; validating the whole 24-id set first also means a refusal cannot leave the output
//! holding 23 dequantized rows and one stale one.

use anyhow::{Context, Result, ensure};
use rivoli_artifact::engram::{
    ENGRAM_LAYERS, EngramRows, HASH_COLS, HEAD_DIM, HashLayout, LAYER_IDS, MAX_NGRAM_SIZE,
    NUM_EMBEDDINGS, PAD_TOKEN_ID, ROW_BYTES, build_compressed_token_map,
};
use rivoli_artifact::format::Safetensors;
use rivoli_artifact::quant::f4::e8m0;
use rivoli_artifact::v41_config::QUANT_BLOCK;
use rivoli_core::num::e4m3_to_f32;
use std::sync::Arc;

/// The two Engram tables, indexed by the schedule's slot (`0` at layer 1, `1` at layer 14).
///
/// One [`EngramRows`] per slot and the derived [`HashLayout`] — the layout is computed once here
/// rather than per token, and it is the same layout [`rivoli_artifact::engram`] pins against
/// the vendor's table, so a slot index and a hash column cannot be interpreted under two
/// different drawings.
pub struct EngramTables {
    /// `ENGRAM_LAYERS` open tables, in [`LAYER_IDS`] order (Arc-wrapped for async prefetch).
    tables: Vec<Arc<EngramRows>>,
    layout: HashLayout,
    /// S5 compressed token map (`[vocab_size] -> compressed_id`), built once from `tokenizer.json`.
    token_map: Vec<u32>,
    pad_id: u32,
}

impl EngramTables {
    /// Open both tables in the snapshot at `dir`, each shape-checked against its row count.
    pub fn open(dir: &str) -> Result<Self> {
        let st = Safetensors::open_dir(dir)?;
        let tables = LAYER_IDS
            .iter()
            .zip(NUM_EMBEDDINGS)
            .map(|(&layer, rows)| EngramRows::open(&st, layer, rows).map(Arc::new))
            .collect::<Result<Vec<_>>>()?;
        let tok_path = std::path::Path::new(dir).join("tokenizer.json");
        let token_map = build_compressed_token_map(&tok_path)?;
        let pad_id = token_map
            .get(PAD_TOKEN_ID as usize)
            .copied()
            .with_context(|| format!("pad id {PAD_TOKEN_ID} outside token_map"))?;
        Ok(Self {
            tables,
            layout: HashLayout::reference(),
            token_map,
            pad_id,
        })
    }

    /// Map a raw token id through the S5 compressed vocabulary (falls back to `pad_id`).
    fn compress_id(&self, raw: u32) -> u64 {
        u64::from(
            self.token_map
                .get(raw as usize)
                .copied()
                .unwrap_or(self.pad_id),
        )
    }

    /// The 24 hash ids of each of `positions` on `slot`: the position's own token and up to three
    /// back from `history`, through the compressed map, the pad id where the sequence has none.
    pub fn hash_ids(
        &self,
        slot: usize,
        history: &[u32],
        positions: std::ops::Range<usize>,
    ) -> Vec<[u64; HASH_COLS]> {
        positions
            .map(|pos| {
                let mut toks = [u64::from(self.pad_id); MAX_NGRAM_SIZE];
                for (back, tok) in toks.iter_mut().enumerate() {
                    if pos >= back {
                        *tok = self.compress_id(history[pos - back]);
                    }
                }
                self.layout.hash_position(slot, &toks)
            })
            .collect()
    }

    /// Fetch and dequantize the 24 rows one position hashed to, one column per hash id.
    ///
    /// `out_f32` is `HASH_COLS · HEAD_DIM = 6,144` f32 (24 KiB), column-major by hash column —
    /// the concatenation `wkv`'s one GEMM consumes. Dequantized in fp32 exactly as the
    /// reference does (`value_block × scale_block`); narrowing to bf16 is the projection's
    /// business, not the table read's.
    pub fn fetch_rows(
        &self,
        slot: usize,
        row_ids: &[u64; HASH_COLS],
        out_f32: &mut [f32],
    ) -> Result<()> {
        ensure!(
            out_f32.len() == HASH_COLS * HEAD_DIM,
            "Engram output is {} f32, expected {HASH_COLS}·{HEAD_DIM}",
            out_f32.len()
        );
        validate_ids(slot, row_ids)?;
        let table = self
            .tables
            .get(slot)
            .with_context(|| format!("Engram table {slot} is not open"))?;
        read_rows(table, row_ids, out_f32)
            .with_context(|| format!("Engram table L{:02}", LAYER_IDS[slot]))
    }

    /// Spawn a background thread to prefetch & dequantize `batches.len()` Engram rows for `slot`
    /// (used at layer 0 to prefetch layer 14's 24 rows per token during layers 0..13).
    pub fn prefetch_batch(
        &self,
        slot: usize,
        batches: Vec<[u64; HASH_COLS]>,
    ) -> Result<std::thread::JoinHandle<Result<Vec<f32>>>> {
        for row_ids in &batches {
            validate_ids(slot, row_ids)?;
        }
        let table = Arc::clone(
            self.tables
                .get(slot)
                .with_context(|| format!("Engram table {slot} is not open"))?,
        );
        let layer_id = LAYER_IDS[slot];
        Ok(std::thread::spawn(move || {
            let stride = HASH_COLS * HEAD_DIM;
            let mut out = vec![0.0f32; batches.len() * stride];
            for (t, ids) in batches.iter().enumerate() {
                read_rows(&table, ids, &mut out[t * stride..(t + 1) * stride])
                    .with_context(|| format!("Engram prefetch L{layer_id:02}"))?;
            }
            Ok(out)
        }))
    }
}

/// Every id against its table's extent, all before the first read, so a bad id cannot leave
/// the output holding 23 dequantized rows and one stale one. [`EngramRows::read_row`] bounds
/// each id again, against the table it actually opened.
fn validate_ids(slot: usize, row_ids: &[u64; HASH_COLS]) -> Result<()> {
    let rows = NUM_EMBEDDINGS
        .get(slot)
        .copied()
        .with_context(|| format!("Engram slot {slot} is outside 0..{ENGRAM_LAYERS}"))?;
    for &id in row_ids {
        ensure!(
            id < rows,
            "Engram row id {id} is outside table {slot}'s 0..{rows}"
        );
    }
    Ok(())
}

/// The 24 row reads and their dequant.
fn read_rows(table: &EngramRows, row_ids: &[u64; HASH_COLS], out: &mut [f32]) -> Result<()> {
    let mut row = [0u8; ROW_BYTES];
    for (column, &id) in row_ids.iter().enumerate() {
        table.read_row(id, &mut row)?;
        let slice = &mut out[column * HEAD_DIM..(column + 1) * HEAD_DIM];
        let dst: &mut [f32; HEAD_DIM] = slice
            .try_into()
            .context("Engram output row is not HEAD_DIM wide")?;
        dequant_row(&row, dst)?;
    }
    Ok(())
}

/// One 264-byte row into [`HEAD_DIM`] f32: eight blocks of [`QUANT_BLOCK`] values, each
/// multiplied by its own e8m0 scale byte.
///
/// The e8m0 decoder is [`rivoli_artifact::quant::f4::e8m0`], which REFUSES `0xFF` (NaN)
/// rather than returning one. The 1214 snapshot's tables hold no `0xFF` scale (scanned whole by
/// `crates/cli/tests/v41_snapshot_equiv.rs`), so reaching the refusal means a different
/// checkpoint, which is worth a named error and not a silent NaN that propagates into the gate.
fn dequant_row(row: &[u8; ROW_BYTES], out: &mut [f32; HEAD_DIM]) -> Result<()> {
    for (block, values) in out.chunks_mut(QUANT_BLOCK).enumerate() {
        let scale = e8m0(row[HEAD_DIM + block])?;
        let bytes = &row[block * QUANT_BLOCK..][..values.len()];
        for (value, &byte) in values.iter_mut().zip(bytes) {
            *value = e4m3_to_f32(byte) * scale;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

    use super::*;

    /// A row whose 256 weight bytes are all `weight` and whose eight scales are `scales`.
    fn row(weight: u8, scales: [u8; HEAD_DIM / QUANT_BLOCK]) -> [u8; ROW_BYTES] {
        let mut row = [weight; ROW_BYTES];
        row[HEAD_DIM..].copy_from_slice(&scales);
        row
    }

    /// Each 32-value block takes ITS OWN scale: `0x38` is e4m3 1.0, so a block's output is its
    /// scale byte's value. A decoder that used one scale for the row, or V4's 128-value block,
    /// gets the first 32 right and the rest wrong — which is why every boundary is asserted.
    #[test]
    fn a_row_dequantizes_block_by_block() {
        let mut scales = [127u8; HEAD_DIM / QUANT_BLOCK]; // 2^0
        scales[3] = 126; // 2^-1
        let mut out = [0.0f32; HEAD_DIM];
        dequant_row(&row(0x38, scales), &mut out).expect("the shipped row shape must decode");
        assert!(out[..96].iter().all(|&v| v == 1.0));
        assert!(out[96..128].iter().all(|&v| v == 0.5));
        assert!(out[128..].iter().all(|&v| v == 1.0));
    }

    /// The e8m0 NaN code is refused by name rather than propagated into the gate.
    #[test]
    fn the_nan_scale_byte_is_refused() {
        let mut scales = [127u8; HEAD_DIM / QUANT_BLOCK];
        scales[7] = 0xFF;
        let mut out = [0.0f32; HEAD_DIM];
        let err = dequant_row(&row(0x38, scales), &mut out).expect_err("0xFF is NaN");
        assert!(format!("{err}").contains("0xFF"), "wrong refusal: {err}");
    }

    /// Every extent is checked BEFORE the first read, so a bad id cannot leave the output
    /// holding 23 dequantized rows and one stale one.
    #[test]
    fn the_extents_are_refused_before_any_read() {
        let tables = EngramTables {
            tables: Vec::new(),
            layout: HashLayout::reference(),
            token_map: Vec::new(),
            pad_id: PAD_TOKEN_ID,
        };
        let ids = [0u64; HASH_COLS];
        let mut short = [0.0f32; HASH_COLS * HEAD_DIM - 1];
        assert!(
            tables.fetch_rows(0, &ids, &mut short).is_err(),
            "a short output must refuse"
        );
        let mut out = [0.0f32; HASH_COLS * HEAD_DIM];
        assert!(
            tables.fetch_rows(ENGRAM_LAYERS, &ids, &mut out).is_err(),
            "a slot past the two tables must refuse"
        );
        let mut bad = ids;
        bad[HASH_COLS - 1] = NUM_EMBEDDINGS[0];
        let err = tables
            .fetch_rows(0, &bad, &mut out)
            .expect_err("an id past the table must refuse");
        assert!(
            format!("{err}").contains(&NUM_EMBEDDINGS[0].to_string()),
            "wrong refusal: {err}"
        );
    }
}
