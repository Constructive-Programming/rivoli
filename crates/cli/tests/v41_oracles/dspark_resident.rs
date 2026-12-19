//! FROZEN ORACLE: the DSpark drafter's resident set of `convert_v41_dspark` (deleted
//! 2026-12-19) — which `mtp.*` tensors that converter copied, widened or paired, and how — so
//! `v41_snapshot_equiv.rs` can score the snapshot loader against exactly what it wrote.

use anyhow::{Context, Result};
use rivoli_artifact::format::{Dtype, SafeWriter, Safetensors};
use rivoli_artifact::v41_config::{QUANT_BLOCK, V41TextConfig};

const SHARED_PROJS: [&str; 3] = ["w1", "w3", "w2"];
const ATTN_PROJS: [&str; 5] = ["wq_a", "wq_b", "wkv", "wo_a", "wo_b"];

fn add_mtp_layer<'a>(w: &mut SafeWriter<'a>, src: &'a Safetensors, layer: usize) -> Result<()> {
    let base = format!("mtp.{layer}");
    for suffix in [
        "attn_norm.weight",
        "ffn_norm.weight",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
        "ffn.gate.weight",
    ] {
        let name = format!("{base}.{suffix}");
        w.add_widened(src, &name)
            .with_context(|| format!("widen {name}"))?;
    }
    for suffix in ["attn.attn_sink", "ffn.gate.bias", "ffn.gate.bias_vl"] {
        w.copy_verbatim(src, &format!("{base}.{suffix}"), Dtype::F32)?;
    }
    for proj in ATTN_PROJS {
        w.copy_fp8_e8m0_block(src, &format!("{base}.attn.{proj}"), QUANT_BLOCK)?;
    }
    for proj in SHARED_PROJS {
        w.copy_fp8_e8m0_block(
            src,
            &format!("{base}.ffn.shared_experts.{proj}"),
            QUANT_BLOCK,
        )?;
    }
    for (hc, suffix) in [
        ("hc_attn", "_base"),
        ("hc_attn", "_fn"),
        ("hc_attn", "_scale"),
        ("hc_ffn", "_base"),
        ("hc_ffn", "_fn"),
        ("hc_ffn", "_scale"),
    ] {
        w.copy_verbatim(src, &format!("{base}.{hc}{suffix}"), Dtype::F32)?;
    }
    Ok(())
}

/// The drafter's whole resident set, in write order, as the writer that would emit it.
pub fn build<'a>(src: &'a Safetensors, cfg: &V41TextConfig) -> Result<SafeWriter<'a>> {
    let mut w = SafeWriter::new();
    for layer in 0..cfg.num_nextn_predict_layers {
        add_mtp_layer(&mut w, src, layer)?;
    }
    let last = cfg.num_nextn_predict_layers - 1;
    w.copy_fp8_e8m0_block(src, "mtp.0.main_proj", QUANT_BLOCK)?;
    for name in [
        "mtp.0.main_norm.weight".to_string(),
        format!("mtp.{last}.norm.weight"),
        format!("mtp.{last}.confidence_head.proj.weight"),
    ] {
        w.add_widened(src, &name)?;
    }
    for kind in ["embed", "head"] {
        w.copy_verbatim(
            src,
            &format!("mtp.{last}.markov_head.{kind}.weight"),
            Dtype::Bf16,
        )?;
    }
    Ok(w)
}
