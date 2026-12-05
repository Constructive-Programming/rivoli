//! The resident set: every non-routed, non-Engram-table tensor, copied or widened.
//!
//! The work list comes from [`super::census`] — this module owns only WHAT to do with each
//! [`Emit`], never WHICH tensors there are. That split is what keeps the census a gate: a
//! tensor cannot be written without first having been counted and shape-checked against the
//! config, and the writer cannot grow a name the census does not expect.
//!
//! **Always rewritten, never reused.** `resident.safetensors` is one file spanning all 40
//! layers, so a resume that trusted an existing one after a killed run would have no way to
//! tell a complete file from a short one; it is ~9 GB and cheap against the 92,160 experts.

use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{SafeWriter, Safetensors};
use rivoli_artifact::v41_config::QUANT_BLOCK;

use super::census::{Emit, ResidentTensor};

/// Write `<out_dir>/resident.safetensors` from the census's work list.
pub fn write(src: &Safetensors, tensors: &[ResidentTensor], out_dir: &str) -> Result<()> {
    let mut writer = SafeWriter::new();
    for tensor in tensors {
        emit(&mut writer, src, tensor).with_context(|| format!("resident {}", tensor.name))?;
    }
    let path = format!("{out_dir}/resident.safetensors");
    writer.write(&path)?;
    eprintln!(
        "convert_v41: wrote {path} ({} source tensors)",
        tensors.len()
    );
    Ok(())
}

/// One tensor, through the path its [`Emit`] names. The shape check runs for every variant:
/// `copy_fp8_e8m0_block` already confronts an fp8 SCALE grid with its weight, but nothing
/// confronts the weight itself with the config, and `wq_b`'s `[32768, 1280]` read as
/// `[1280, 32768]` is the same byte count.
fn emit<'a>(
    writer: &mut SafeWriter<'a>,
    src: &'a Safetensors,
    tensor: &ResidentTensor,
) -> Result<()> {
    match tensor.emit {
        Emit::Fp8E8m0 => {
            let weight = format!("{}.weight", tensor.name);
            confront_shape(src, &weight, &tensor.shape)?;
            writer.copy_fp8_e8m0_block(src, &tensor.name, QUANT_BLOCK)
        }
        Emit::Verbatim(dtype) => {
            confront_shape(src, &tensor.name, &tensor.shape)?;
            writer.copy_verbatim(src, &tensor.name, dtype)
        }
        Emit::WidenToF32 => {
            confront_shape(src, &tensor.name, &tensor.shape)?;
            writer.add_widened(src, &tensor.name)
        }
    }
}

fn confront_shape(src: &Safetensors, name: &str, want: &[usize]) -> Result<()> {
    let got = src.shape(name)?;
    ensure!(
        got == want,
        "{name}: shape {got:?}, config implies {want:?}"
    );
    Ok(())
}
