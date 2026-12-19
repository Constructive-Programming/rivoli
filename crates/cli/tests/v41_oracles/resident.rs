//! FROZEN ORACLE: the trunk resident set of `convert_v41` (deleted 2026-12-19) — every
//! non-routed, non-Engram-table tensor, copied or widened — as the in-memory writer that
//! converter filled before writing `resident.safetensors`. `v41_snapshot_equiv.rs` scores
//! the snapshot loader's views against it; the file write itself went with the converter.
//!
//! The work list comes from [`super::census`] — this module owns only WHAT to do with each
//! [`rivoli_artifact::format::Emit`], never WHICH tensors there are, so no tensor reaches the
//! writer without first having been counted and shape-checked against the config.

use anyhow::{Context, Result};
use rivoli_artifact::format::{SafeWriter, Safetensors};

use super::census::ResidentTensor;

/// The census's work list as the writer that would emit it — every entry shape-checked.
pub fn build<'a>(src: &'a Safetensors, tensors: &[ResidentTensor]) -> Result<SafeWriter<'a>> {
    let mut writer = SafeWriter::new();
    for tensor in tensors {
        // Every variant's shape is confronted: `copy_fp8_e8m0_block` checks an fp8 SCALE grid
        // against its weight, but nothing else checks the weight against the config.
        src.expect_shape(&tensor.name, &tensor.shape)
            .and_then(|()| writer.emit(src, &tensor.name, tensor.emit))
            .with_context(|| format!("resident {}", tensor.name))?;
    }
    Ok(writer)
}
