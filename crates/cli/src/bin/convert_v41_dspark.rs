//! `convert_v41_dspark` — DeepSeek-V4.1-Flash-1017 DSpark 3-layer drafter (`mtp.0..2`,
//! shards 44–46) → a standalone rivoli drafter artifact (`resident.safetensors` + `L00..L02.f4`).
//!
//! Total size: ~7.42 GiB (fits 100% resident inside the RX 5700's 7.98 GiB GDDR6).

use anyhow::{Context, Result, ensure};
use clap::Parser;
use rivoli_artifact::format::meta::ArtifactRun;
use rivoli_artifact::format::{
    Dtype, ExpertShape, F4_NAMING_V4, RoutedRepack, SafeWriter, Safetensors, f4_source,
};
use rivoli_artifact::v41_config::{QUANT_BLOCK, V41Config, V41TextConfig};
use std::path::Path;

const SHARED_PROJS: [&str; 3] = ["w1", "w3", "w2"];
const ATTN_PROJS: [&str; 5] = ["wq_a", "wq_b", "wkv", "wo_a", "wo_b"];

#[derive(Parser)]
#[command(
    name = "convert_v41_dspark",
    about = "Convert DeepSeek-V4.1-Flash-1017 DSpark 3-layer drafter (mtp.0..2) into a rivoli drafter artifact"
)]
struct Args {
    /// Source DeepSeek-V4.1-Flash-1017 checkpoint directory.
    src_dir: String,
    /// Output drafter artifact directory.
    out_dir: String,
    /// Verify repacked `.f4` layers byte-for-byte after writing.
    #[arg(long)]
    verify: bool,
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

// No aux: the drafter decodes beside its target, whose artifact carries the tokenizer.
fn main() -> Result<()> {
    rivoli::convert::run("convert_v41_dspark", &[], |args: &Args, run| {
        let cfg = V41Config::load(run.dirs.src)?;
        let text = cfg.text();
        let (n_mtp, n_exp) = (text.num_nextn_predict_layers, text.dspark_n_routed_experts);
        ensure!(
            n_mtp == 3 && n_exp == 128,
            "unexpected DSpark {n_mtp}x{n_exp}"
        );
        std::fs::create_dir_all(run.dirs.out)?;
        let src = Safetensors::open_indexed(run.dirs.src, |name| name.starts_with("mtp."))?;
        write_dspark_resident(&src, text, run.dirs.out)?;
        repack_mtp(&run, &src, text, args.verify)?;
        write_manifest(&run, text)
    })
}

fn repack_mtp(
    run: &ArtifactRun<'_>,
    src: &Safetensors,
    text: &V41TextConfig,
    verify: bool,
) -> Result<()> {
    let shape = ExpertShape {
        expert_in: text.hidden_size,
        moe_inter: text.moe_intermediate_size,
        n_experts: text.dspark_n_routed_experts,
    };
    RoutedRepack {
        verify,
        ..RoutedRepack::for_run(run, src, &F4_NAMING_V4, shape)
    }
    .layers(0..text.num_nextn_predict_layers, mtp_expert_base)
}

fn write_manifest(run: &ArtifactRun<'_>, text: &V41TextConfig) -> Result<()> {
    let n_mtp = text.num_nextn_predict_layers;
    let drafter = serde_json::json!({
        "n_layers": n_mtp,
        "n_experts": text.dspark_n_routed_experts,
        "top_k": text.dspark_num_experts_per_tok,
        "block_size": text.dspark_block_size,
        "markov_rank": text.dspark_markov_rank,
        "target_layers": text.dspark_target_layer_ids,
    });
    let provenance = f4_source(run.tool, run.dirs.src, 0..n_mtp);
    run.finish_from_config(
        QUANT_BLOCK,
        [("f4_source", provenance), ("dspark_drafter", drafter)],
    )?;
    eprintln!("{}: wrote {}", run.tool, run.dirs.out);
    Ok(())
}
