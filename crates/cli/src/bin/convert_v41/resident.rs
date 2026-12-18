//! The resident set: every non-routed, non-Engram-table tensor, copied or widened.
//!
//! The work list comes from [`super::census`] — this module owns only WHAT to do with each
//! [`rivoli_artifact::format::Emit`], never WHICH tensors there are. That split is what keeps the census a gate: a
//! tensor cannot be written without first having been counted and shape-checked against the
//! config, and the writer cannot grow a name the census does not expect.
//!
//! **Always rewritten, never reused.** `resident.safetensors` is one file spanning all 40
//! layers, so a resume that trusted an existing one after a killed run would have no way to
//! tell a complete file from a short one; it is ~9 GB and cheap against the 92,160 experts.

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

/// Write `<out_dir>/resident.safetensors` from the census's work list.
pub fn write(src: &Safetensors, tensors: &[ResidentTensor], out_dir: &str) -> Result<()> {
    let path = format!("{out_dir}/resident.safetensors");
    build(src, tensors)?.write(&path)?;
    eprintln!(
        "convert_v41: wrote {path} ({} source tensors)",
        tensors.len()
    );
    Ok(())
}
