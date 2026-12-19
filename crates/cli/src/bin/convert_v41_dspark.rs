//! `convert_v41_dspark` — DeepSeek-V4.1-Flash-1017 DSpark 3-layer drafter (`mtp.0..2`,
//! shards 44–46) → a standalone rivoli drafter artifact (`resident.safetensors` + `L00..L02.f4`).
//!
//! Total size: ~7.42 GiB (fits 100% resident inside the RX 5700's 7.98 GiB GDDR6).

use anyhow::{Result, ensure};
use clap::Parser;
use rivoli_artifact::format::meta::ArtifactRun;
use rivoli_artifact::format::{ExpertShape, F4_NAMING_V4, RoutedRepack, Safetensors, f4_source};
use rivoli_artifact::quant::v41_mtp_expert_base;
use rivoli_artifact::v41_config::{QUANT_BLOCK, V41Config, V41TextConfig};
use std::path::Path;

#[path = "../../tests/v41_oracles/dspark_resident.rs"]
mod resident;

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

fn write_dspark_resident(src: &Safetensors, cfg: &V41TextConfig, out_dir: &str) -> Result<()> {
    let out_file = Path::new(out_dir).join("resident.safetensors");
    resident::build(src, cfg)?.write(&out_file.to_string_lossy())?;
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
    .layers(0..text.num_nextn_predict_layers, v41_mtp_expert_base)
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
