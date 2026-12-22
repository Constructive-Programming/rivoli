//! One Engram table read in place from an upstream snapshot.
//!
//! The snapshot ships a table as two arrays — `[rows, 256]` e4m3 values and `[rows, 8]` e8m0
//! block scales — the second ~100 GB past the first in the same shard. A row is therefore two
//! reads, assembled into the [`ROW_BYTES`] row the dequant takes: its values, then its
//! scales. That is the byte order the retired `L01.engram`/`L14.engram` side files stored,
//! so the dequant is unchanged.
//!
//! Buffered `pread`, not O_DIRECT: a row is 256 + 8 bytes, and an O_DIRECT read of either is
//! a whole 4 KiB block, 16× and 512× the useful bytes.

use std::{fs::File, os::unix::fs::FileExt};

use anyhow::{Context, Result, ensure};

use super::{HEAD_DIM, ROW_BYTES, SCALE_BYTES};
use crate::format::{Dtype, Safetensors};

/// One Engram table's two arrays, opened in place.
pub struct EngramRows {
    weights: Column,
    scales: Column,
    rows: u64,
}

/// One array of a table: its shard and the file offset of row 0.
struct Column {
    file: File,
    begin: u64,
}

impl Column {
    fn open(st: &Safetensors, name: &str, dtype: Dtype, shape: [usize; 2]) -> Result<Self> {
        let (at, got) = st.locate(name, dtype)?;
        ensure!(got == shape, "{name}: shape {got:?}, expected {shape:?}");
        let path = st.shard_path(at.shard)?;
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        Ok(Self {
            file,
            begin: at.begin as u64,
        })
    }

    /// Row `id` of this array, `dst.len()` bytes wide.
    fn read(&self, id: u64, dst: &mut [u8]) -> Result<()> {
        let offset = self.begin + id * dst.len() as u64;
        self.file
            .read_exact_at(dst, offset)
            .with_context(|| format!("pread {} B at offset {offset}", dst.len()))
    }
}

impl EngramRows {
    /// Open layer `layer`'s table (`layers.{layer}.engram.embed.{weight,scale}`), refusing any
    /// shape but `[rows, 256]` and `[rows, 8]`.
    pub fn open(st: &Safetensors, layer: u32, rows: u64) -> Result<Self> {
        let base = format!("layers.{layer}.engram.embed");
        let n = usize::try_from(rows).context("Engram row count does not fit usize")?;
        Ok(Self {
            weights: Column::open(st, &format!("{base}.weight"), Dtype::F8E4M3, [n, HEAD_DIM])?,
            scales: Column::open(
                st,
                &format!("{base}.scale"),
                Dtype::F8E8M0,
                [n, SCALE_BYTES],
            )?,
            rows,
        })
    }

    /// Row `id`: its [`HEAD_DIM`] values, then its [`SCALE_BYTES`] scales.
    pub fn read_row(&self, id: u64, row: &mut [u8; ROW_BYTES]) -> Result<()> {
        ensure!(
            id < self.rows,
            "Engram row id {id} is outside 0..{}",
            self.rows
        );
        let (values, scales) = row.split_at_mut(HEAD_DIM);
        self.weights.read(id, values)?;
        self.scales.read(id, scales)
    }
}
