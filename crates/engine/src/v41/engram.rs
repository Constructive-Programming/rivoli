//! The two Engram tables as row-addressed side files: one `pread` per hash id.
//!
//! **189 GiB cannot be resident, pinned, cached or repacked** — the two tables are 39.7% of
//! the checkpoint and about twice the residency budget (port doc §3.2), and their ids are
//! uniform over ~16M-row buckets, so a cache has no working set to exploit. What is left is
//! O(1) addressing: each layer is one flat file of `rows × `[`ROW_BYTES`] bytes, a 256-byte
//! F8_E4M3 row followed by its eight F8_E8M0 block scales, no header, no padding. A hash id
//! is a multiply and a 264-byte read.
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
    ENGRAM_LAYERS, HASH_COLS, HEAD_DIM, HashLayout, LAYER_IDS, NUM_EMBEDDINGS, PAD_TOKEN_ID,
    ROW_BYTES, build_compressed_token_map,
};
use rivoli_artifact::quant::f4::e8m0;
use rivoli_artifact::v41_config::QUANT_BLOCK;
use rivoli_core::num::e4m3_to_f32;
use std::{fs::File, os::unix::fs::FileExt, sync::Arc};

/// The two Engram tables, indexed by the schedule's slot (`0` at layer 1, `1` at layer 14).
///
/// One `File` per slot and the derived [`HashLayout`] — the layout is computed once here
/// rather than per token, and it is the same layout [`rivoli_artifact::engram`] pins against
/// the vendor's table, so a slot index and a hash column cannot be interpreted under two
/// different drawings.
pub struct EngramTables {
    /// `ENGRAM_LAYERS` open files, in [`LAYER_IDS`] order (Arc-wrapped for async prefetch).
    files: Vec<Arc<File>>,
    layout: HashLayout,
    /// S5 compressed token map (`[vocab_size] -> compressed_id`), built once from `tokenizer.json`.
    token_map: Vec<u32>,
    pad_id: u32,
}

impl EngramTables {
    /// Open both side files and verify each is EXACTLY `rows × ROW_BYTES` long.
    ///
    /// Length and not presence: the converter renames a finished table into place, so a file
    /// of the wrong length is a partial write or another model's, and trusting it would hash
    /// into a tail that silently reads row 0 forever.
    pub fn open(dir: &str) -> Result<Self> {
        let mut files = Vec::with_capacity(ENGRAM_LAYERS);
        for (slot, &rows) in NUM_EMBEDDINGS.iter().enumerate() {
            let path = path_of(dir, slot);
            let file = File::open(&path).with_context(|| format!("open {path}"))?;
            let len = file
                .metadata()
                .with_context(|| format!("stat {path}"))?
                .len();
            let want = byte_len(rows)?;
            ensure!(
                len == want,
                "{path}: {len} bytes, expected {want} ({rows} rows of {ROW_BYTES} B)"
            );
            files.push(Arc::new(file));
        }
        let tok_path = std::path::Path::new(dir).join("tokenizer.json");
        let token_map = build_compressed_token_map(&tok_path)?;
        let pad_id = token_map
            .get(PAD_TOKEN_ID as usize)
            .copied()
            .with_context(|| format!("pad id {PAD_TOKEN_ID} outside token_map"))?;
        Ok(Self {
            files,
            layout: HashLayout::reference(),
            token_map,
            pad_id,
        })
    }

    /// Map a raw token id through the S5 compressed vocabulary (falls back to `pad_id`).
    pub fn compress_id(&self, raw: u32) -> u64 {
        u64::from(
            self.token_map
                .get(raw as usize)
                .copied()
                .unwrap_or(self.pad_id),
        )
    }

    /// Compressed pad id (`token_map[PAD_TOKEN_ID]`).
    pub fn compressed_pad_id(&self) -> u64 {
        u64::from(self.pad_id)
    }

    /// The derived bucket tables every id in this run is addressed through.
    pub fn layout(&self) -> &HashLayout {
        &self.layout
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
        let file = self
            .files
            .get(slot)
            .with_context(|| format!("Engram table {slot} is not open"))?;
        read_rows(file, row_ids, out_f32)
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
        let file = Arc::clone(
            self.files
                .get(slot)
                .with_context(|| format!("Engram table {slot} is not open"))?,
        );
        let layer_id = LAYER_IDS[slot];
        Ok(std::thread::spawn(move || {
            let stride = HASH_COLS * HEAD_DIM;
            let mut out = vec![0.0f32; batches.len() * stride];
            for (t, ids) in batches.iter().enumerate() {
                read_rows(&file, ids, &mut out[t * stride..(t + 1) * stride])
                    .with_context(|| format!("Engram prefetch L{layer_id:02}"))?;
            }
            Ok(out)
        }))
    }
}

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

/// `<dir>/L01.engram` / `<dir>/L14.engram`, from the schedule's layer ids so the reader and
/// the converter cannot disagree about a file name.
fn path_of(dir: &str, slot: usize) -> String {
    format!("{dir}/L{:02}.engram", LAYER_IDS[slot])
}

/// `rows × ROW_BYTES`, refused rather than wrapped.
fn byte_len(rows: u64) -> Result<u64> {
    rows.checked_mul(ROW_BYTES as u64)
        .with_context(|| format!("Engram byte length overflows u64: {rows} rows"))
}

/// The 24 preads and their dequant. Every id was checked by [`EngramTables::fetch_rows`], so
/// `id · ROW_BYTES` is inside the file and cannot wrap (the largest is ~1.0e11).
fn read_rows(file: &File, row_ids: &[u64; HASH_COLS], out: &mut [f32]) -> Result<()> {
    let mut row = [0u8; ROW_BYTES];
    for (column, &id) in row_ids.iter().enumerate() {
        let offset = id * ROW_BYTES as u64;
        file.read_exact_at(&mut row, offset)
            .with_context(|| format!("pread {ROW_BYTES} B at offset {offset}"))?;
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
/// rather than returning one. The converter maps that decoder over every scale byte it
/// writes, so a table this build produced cannot contain it — reaching the refusal here means
/// the file is not one this engine wrote, which is worth a named error and not a silent NaN
/// that propagates into the gate.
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
            files: Vec::new(),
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
