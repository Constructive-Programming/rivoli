//! `manifest.json` for `convert_inkling`: the source config verbatim, the `format` section, the
//! `inkling_source` provenance, and the `<fmt>_source` blocks the loader reads its layer ranges
//! from. Split from the bin root for the 800-line soft cap.

use super::Mode;
use super::nvfp4_pass::Tail;
use anyhow::Result;
use rivoli_artifact::format::{FormatMeta, f4_source, mxfp8_source, nvfp4_source};
use rivoli_artifact::quant::FP8_BLOCK;

impl Mode {
    /// The manifest's `inkling_source.experts` and the closing log line's name for the experts.
    pub(super) fn label(self) -> &'static str {
        match (self.nvfp4, self.f4, self.mxfp8) {
            (Some(Tail::Mxfp8), _, _) => "nvfp4+mxfp8-streamed",
            (Some(Tail::F4), _, _) => "nvfp4+f4-streamed",
            (None, true, _) => "f4-streamed",
            (None, false, true) => "mxfp8-streamed",
            (None, false, false) => "dequantized-to-bf16",
        }
    }
}

/// Every layer, and under `--nvfp4` the NVFP4 and MXFP8 ranges that tile it — what the manifest's
/// `<fmt>_source` blocks state.
pub(super) struct Layers {
    pub(super) all: std::ops::Range<usize>,
    pub(super) split: Option<(std::ops::Range<usize>, std::ops::Range<usize>)>,
}

/// `manifest.json` = the source config VERBATIM (wrapper and all) + the `format` section +
/// `inkling_source` provenance, plus the `<fmt>_source` blocks the loader reads its layer ranges
/// from: one over every layer for `--mxfp8`/`--f4`, two for `--nvfp4` (the NVFP4 layers, then the
/// tail's container). The loader's `routed_layer_plan` holds them to tiling the layers exactly.
///
/// `fp8_block` in `format` is inert (Glimmer's precedent); `--fp8`'s presence is recorded in
/// `inkling_source.dense`, which nothing reads — it is there for a human six months later.
pub(super) fn build_manifest(
    src_dir: &str,
    mode: Mode,
    layers: Layers,
) -> Result<serde_json::Value> {
    let mut manifest = FormatMeta::manifest_from_config(src_dir, FP8_BLOCK)?;
    let experts = mode.label();
    manifest["inkling_source"] = serde_json::json!({
        "tool": "convert_inkling",
        "src": src_dir,
        "member": "inkling2_loop",
        "experts": experts,
    });
    if mode.fp8 {
        manifest["inkling_source"]["dense"] = serde_json::json!("fp8-block128");
    }
    let n_layers = layers.all.end;
    if let (Some(tail), Some((native, rest))) = (mode.nvfp4, layers.split) {
        manifest["nvfp4_source"] = nvfp4_source("convert_inkling", src_dir, native);
        match tail {
            // The vendor's MXFP8 bytes, repacked: `mxfp8_source`'s own chain is true of them.
            Tail::Mxfp8 => {
                manifest["mxfp8_source"] = mxfp8_source("convert_inkling", src_dir, rest)
            }
            Tail::F4 => {
                manifest["f4_source"] = f4_source("convert_inkling", src_dir, rest);
                manifest["f4_source"]["chain"] = serde_json::json!("fp8 -> fp4 (quantize)");
            }
        }
    }
    if mode.mxfp8 {
        manifest["mxfp8_source"] = mxfp8_source("convert_inkling", src_dir, 0..n_layers);
        // The shared producer's chain names ONE source encoding; Mini is mixed (0..20 NVFP4
        // re-quantized, 20..24 repacked), so the truthful string is stamped here.
        manifest["mxfp8_source"]["chain"] = serde_json::json!("nvfp4+fp8 -> fp8 (quantize/repack)");
    }
    if mode.f4 {
        manifest["f4_source"] = f4_source("convert_inkling", src_dir, 0..n_layers);
        // Same mixed-source argument as the `.mxfp8` chain above: `f4_source`'s literal says
        // `fp4->fp4 (repack)`, which is true of V4 and K3 and false of this checkpoint.
        manifest["f4_source"]["chain"] = serde_json::json!("nvfp4+fp8 -> fp4 (quantize)");
    }
    Ok(manifest)
}
