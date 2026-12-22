//! FROZEN ORACLE: the Engram row packer of `convert_v41` (deleted 2026-12-19), kept so
//! `v41_snapshot_equiv.rs` can score the snapshot loader's `EngramRows` against what that
//! converter wrote into its `L<layer>.engram` side files.
//!
//! The converter's side file was one flat file per layer of `rows × 264` bytes: 256
//! F8_E4M3 weight bytes then that row's 8 F8_E8M0 block scales, in row order, no header, no
//! padding — O(1) addressing per hash id, because the two tables are 189 GiB (39.7% of the
//! checkpoint, `v41-port.md` §3.2) and cannot be resident. Only the packer survives: the
//! writer, its resume-by-length rule and its read-back verifier wrote and checked files that
//! no longer exist, and the gate never called them.

use anyhow::{Context, Result, ensure};
// The 264-byte row stride comes from the format crate, where the loader also takes it.
use rivoli_artifact::engram::{HEAD_DIM, ROW_BYTES, SCALE_BYTES};
use rivoli_artifact::format::{Dtype, Safetensors};

use super::census::EngramTable;

/// The two source arrays of one layer, as row-addressed slices.
pub struct Table<'a> {
    weights: &'a [u8],
    scales: &'a [u8],
}

impl<'a> Table<'a> {
    pub fn open(src: &'a Safetensors, table: &EngramTable) -> Result<Self> {
        let base = format!("layers.{}.engram.embed", table.layer);
        let (weights, wshape) = src.typed(&format!("{base}.weight"), Dtype::F8E4M3)?;
        let (scales, sshape) = src.typed(&format!("{base}.scale"), Dtype::F8E8M0)?;
        let rows = usize::try_from(table.rows).context("Engram row count does not fit usize")?;
        ensure!(
            wshape == [rows, HEAD_DIM],
            "{base}.weight: shape {wshape:?}, expected [{rows}, {HEAD_DIM}]"
        );
        ensure!(
            sshape == [rows, SCALE_BYTES],
            "{base}.scale: shape {sshape:?}, expected [{rows}, {SCALE_BYTES}]"
        );
        Ok(Self { weights, scales })
    }

    /// Pack `n` rows starting at `first` into interleaved `ROW_BYTES` rows.
    pub fn pack(&self, first: usize, n: usize, buf: &mut [u8]) {
        for (i, dst) in buf.chunks_exact_mut(ROW_BYTES).take(n).enumerate() {
            let row = first + i;
            dst[..HEAD_DIM].copy_from_slice(&self.weights[row * HEAD_DIM..(row + 1) * HEAD_DIM]);
            dst[HEAD_DIM..]
                .copy_from_slice(&self.scales[row * SCALE_BYTES..(row + 1) * SCALE_BYTES]);
        }
    }
}
