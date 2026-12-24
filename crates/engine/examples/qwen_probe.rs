#![allow(clippy::expect_used)]

#[cfg(feature = "pred-probe")]
fn write_rows(out: &str, prefix: &str, rows: &[Vec<f32>]) -> anyhow::Result<()> {
    for (i, row) in rows.iter().enumerate() {
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{out}/{prefix}-{i:02}.bin"), bytes)?;
    }
    Ok(())
}

#[cfg(feature = "pred-probe")]
fn write_probe(
    out: &str,
    rows: &rivoli_engine::qwen::probe::ProbeRows,
    n_layers: usize,
    top_k: usize,
) -> anyhow::Result<()> {
    let stages = [
        (&rows.layers, n_layers + 1),
        (&rows.attention, n_layers),
        (&rows.moe_input, n_layers),
        (&rows.shared, n_layers),
        (&rows.gated_shared, n_layers),
        (&rows.moe_output, n_layers),
        (&rows.router_probs, n_layers),
        (&rows.router_weights, n_layers),
        (&rows.expert_down, n_layers),
    ];
    anyhow::ensure!(
        stages.iter().all(|(rows, want)| rows.len() == *want),
        "probe captured incomplete stage coverage"
    );
    anyhow::ensure!(
        rows.group_input.len() == n_layers * top_k && rows.selected.len() == rows.group_input.len(),
        "probe captured {} expert-input rows, want {}",
        rows.group_input.len(),
        n_layers * top_k
    );
    std::fs::create_dir_all(out)?;
    write_rows(out, "logits", std::slice::from_ref(&rows.logits))?;
    for (prefix, rows) in [
        ("layer", &rows.layers),
        ("attention", &rows.attention),
        ("moe-input", &rows.moe_input),
        ("shared", &rows.shared),
        ("gated-shared", &rows.gated_shared),
        ("moe-output", &rows.moe_output),
        ("router-probs", &rows.router_probs),
        ("router-weights", &rows.router_weights),
        ("expert-down", &rows.expert_down),
    ] {
        write_rows(out, prefix, rows)?;
    }
    for ((layer, rank), row) in &rows.group_input {
        write_rows(
            out,
            &format!("group-input-{layer:02}-rank-{rank:02}"),
            std::slice::from_ref(row),
        )?;
    }
    for ((layer, rank), expert) in &rows.selected {
        std::fs::write(
            format!("{out}/selection-{layer:02}-rank-{rank:02}.txt"),
            expert.to_string(),
        )?;
    }
    Ok(())
}

/// The text half of whichever member `dir` holds.
#[cfg(feature = "pred-probe")]
fn text_config(dir: &str) -> anyhow::Result<rivoli_artifact::qwen_config::QwenTextConfig> {
    use rivoli_artifact::arch::Arch;
    use rivoli_artifact::qwen_config::{Qwen4MoeConfig, QwenConfig};

    Ok(match rivoli_artifact::schema::arch_of_artifact(dir)? {
        Arch::QwenFlashNext => QwenConfig::load(dir)?.text,
        Arch::Qwen4Moe => Qwen4MoeConfig::load(dir)?.text,
        other => anyhow::bail!("{dir} holds {other:?}, not a Qwen member"),
    })
}

#[cfg(feature = "pred-probe")]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context as _, ensure};
    use rivoli_artifact::tokenizer::Tokenizer;
    use rivoli_engine::qwen::engine::QwenEngine;
    use rivoli_engine::qwen::geometry::Speculative;
    use rivoli_engine::qwen::pin::QwenPin;
    use rivoli_engine::resident::PinCfg;

    let dir =
        std::env::var("RIVOLI_QWEN_ARTIFACT").context("either member's artifact directory")?;
    let prompt_path = std::env::var("RIVOLI_QWEN_PROBE_PROMPT").context("probe prompt path")?;
    let out = std::env::var("RIVOLI_QWEN_PROBE_OUT").context("probe output directory")?;
    let position: usize = std::env::var("RIVOLI_QWEN_PROBE_POSITION")
        .context("probe token position")?
        .parse()?;
    let capacity = match std::env::var("RIVOLI_QWEN_PREFILL_MEM_GIB") {
        Ok(v) => v.parse::<usize>()? << 30,
        Err(_) => 100 << 30,
    };
    let cfg = text_config(&dir)?;
    let tok = Tokenizer::load(&dir)?;
    let text = std::fs::read_to_string(&prompt_path)?;
    let ids = tok.encode(&text)?;
    ensure!(position < ids.len(), "probe position is past the prompt");
    let extent = (ids.len() + 1, Speculative(false));
    let pin = QwenPin::build(&dir, &cfg, PinCfg::stock(capacity), extent)?;
    let mut engine = QwenEngine::new(pin, &cfg, ids.len() + 1)?;
    let rows = engine.prefill_probe(&ids, position)?;
    write_probe(&out, &rows, cfg.n_layers, cfg.top_k)?;
    println!(
        "wrote {} layers for token {position} of {} to {out}",
        rows.layers.len(),
        cfg.model_type
    );
    Ok(())
}

#[cfg(not(feature = "pred-probe"))]
fn main() {
    eprintln!("qwen_probe requires --features pred-probe");
}
