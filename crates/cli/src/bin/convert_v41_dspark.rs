//! `convert_v41_dspark` — DeepSeek-V4.1-Flash-1017 DSpark 3-layer drafter (`mtp.0..2`,
//! shards 44–46) → a standalone rivoli drafter artifact (`resident.safetensors` + `L00..L02.f4`).
//!
//! Total size: ~7.42 GiB (fits 100% resident inside the RX 5700's 7.98 GiB GDDR6).

use anyhow::{Context, Result, ensure};
use clap::Parser;
use rivoli_artifact::format::{ArtifactDirs, Dtype, F4_NAMING_V4, FormatMeta};
use rivoli_artifact::format::{RoutedRepack, SafeWriter, Safetensors, f4_source, finish_artifact};
use rivoli_artifact::v41_config::{QUANT_BLOCK, V41Config, V41TextConfig};
use std::path::Path;
const SHARED_PROJS: [&str; 3] = ["w1", "w3", "w2"];
const ATTN_PROJS: [&str; 5] = ["wq_a", "wq_b", "wkv", "wo_a", "wo_b"];

#[derive(Parser)]
#[command(
    name = "convert_v41_dspark",
    about = "Convert DeepSeek-V4.1-Flash-1017 DSpark 3-layer drafter (mtp.0..2) into a rivoli drafter artifact"
)]
struct DsparkArgs {
    /// Source DeepSeek-V4.1-Flash-1017 checkpoint directory.
    src_dir: String,
    /// Output drafter artifact directory.
    out_dir: String,
    /// Verify repacked `.f4` layers byte-for-byte after writing.
    #[arg(long)]
    verify: bool,
}
fn main() -> Result<()> {
    run(DsparkArgs::parse())
}

fn mtp_expert_base(layer: usize, expert: usize) -> String {
    format!("mtp.{layer}.ffn.experts.{expert}")
}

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

fn write_dspark_resident(src: &Safetensors, cfg: &V41TextConfig, out_dir: &str) -> Result<()> {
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
    let out_file = Path::new(out_dir).join("resident.safetensors");
    w.write(&out_file.to_string_lossy())?;
    eprintln!("convert_v41_dspark: wrote {}", out_file.display());
    Ok(())
}

fn run(cli: DsparkArgs) -> Result<()> {
    let cfg = V41Config::load(&cli.src_dir)?;
    let text = cfg.text();
    let (n_mtp, n_exp) = (text.num_nextn_predict_layers, text.dspark_n_routed_experts);
    ensure!(
        n_mtp == 3 && n_exp == 128,
        "unexpected DSpark {n_mtp}x{n_exp}"
    );
    std::fs::create_dir_all(&cli.out_dir)?;
    let src = Safetensors::open_indexed(&cli.src_dir, |name| name.starts_with("mtp."))?;
    write_dspark_resident(&src, text, &cli.out_dir)?;
    repack_mtp(&src, text, &cli)?;
    write_manifest(&cli, text)
}

fn repack_mtp(src: &Safetensors, text: &V41TextConfig, cli: &DsparkArgs) -> Result<()> {
    let repack = RoutedRepack {
        verify: cli.verify,
        write: true,
        n_experts: text.dspark_n_routed_experts,
        moe_inter: text.moe_intermediate_size,
        expert_in: text.hidden_size,
        naming: &F4_NAMING_V4,
        src,
        out_dir: &cli.out_dir,
        tool: "convert_v41_dspark",
    };
    for layer in 0..text.num_nextn_predict_layers {
        repack.layer(layer, |e| mtp_expert_base(layer, e))?;
    }
    Ok(())
}

fn write_manifest(cli: &DsparkArgs, text: &V41TextConfig) -> Result<()> {
    let n_mtp = text.num_nextn_predict_layers;
    let mut manifest = FormatMeta::manifest_from_config(&cli.src_dir, QUANT_BLOCK)?;
    manifest["f4_source"] = f4_source("convert_v41_dspark", &cli.src_dir, 0..n_mtp);
    manifest["dspark_drafter"] = serde_json::json!({
        "n_layers": n_mtp,
        "n_experts": text.dspark_n_routed_experts,
        "top_k": text.dspark_num_experts_per_tok,
        "block_size": text.dspark_block_size,
        "markov_rank": text.dspark_markov_rank,
        "target_layers": text.dspark_target_layer_ids,
    });
    let dirs = ArtifactDirs {
        src: &cli.src_dir,
        out: &cli.out_dir,
    };
    finish_artifact("convert_v41_dspark", dirs, &manifest, &[])?;
    eprintln!("convert_v41_dspark: wrote {}", cli.out_dir);
    Ok(())
}
