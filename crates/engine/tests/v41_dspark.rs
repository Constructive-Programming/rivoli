//! GPU smoke test for DeepSeek-V4.1-Flash's 3-layer DSpark drafter resident on RX 5700 (`gfx1010`).
//!
//! Reads the 1214 snapshot at `RIVOLI_V41_ART`, default the one the shell gates use
//! (`tests/v41-snapshot.path`). Skips cleanly only when no secondary GPU is present; a missing snapshot
//! fails. Run flocked: `flock /var/run/sys-gpu.lock -c 'CARGO_TARGET_DIR=... cargo test -p
//! rivoli-engine --test v41_dspark -- --test-threads=1 --nocapture'`

#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rivoli_artifact::v41_config::V41Config;
use rivoli_engine::secondary::probe_secondary;
use rivoli_engine::v41::dspark::{DsparkDrafter, DsparkPin};
use std::path::Path;

/// `RIVOLI_V41_ART`, else the shell gates' default (`tests/v41-snapshot.path`, embedded here).
fn snapshot_dir() -> String {
    std::env::var("RIVOLI_V41_ART")
        .unwrap_or_else(|_| include_str!("../../../tests/v41-snapshot.path").trim().to_string())
}

/// The loaded pin, its config, the card it sits on, and the load's wall time — or `None` with
/// the reason printed, which is how both tests below skip on a box that cannot run them.
fn fixture() -> Option<(DsparkPin, V41Config, String, f64)> {
    let dir = snapshot_dir();
    assert!(
        Path::new(&dir)
            .join("model.safetensors.index.json")
            .exists(),
        "no snapshot at {dir}: set RIVOLI_V41_ART"
    );
    let Some(sec) = probe_secondary() else {
        eprintln!("skipping: no supported secondary GPU");
        return None;
    };
    let cfg = V41Config::load(&dir).expect("load DSpark config");
    let t0 = std::time::Instant::now();
    let pin = DsparkPin::load_on(&dir, cfg.text(), sec.id).expect("load DSparkPin on RX 5700");
    Some((pin, cfg, sec.name, t0.elapsed().as_secs_f64()))
}

#[test]
fn dspark_loads_100pct_resident_on_rx5700() {
    let Some((pin, cfg, card, load_s)) = fixture() else {
        return;
    };
    let mut drafter = DsparkDrafter::new(pin, cfg.text()).expect("allocate DsparkDrafter");
    drafter.reset().expect("reset DSpark window KV rings");
    eprintln!(
        "DsparkDrafter loaded 100% resident on {:?} ({card}) in {load_s:.2}s: {} layers, block_size={}, noise_id={}",
        drafter.device(),
        drafter.layer_count(),
        drafter.block_size(),
        drafter.noise_token_id(),
    );
    assert_eq!(drafter.layer_count(), 3);
    assert_eq!(drafter.block_size(), 5);
}

/// A deterministic small-magnitude vector: no RNG, no zero row, finite by construction.
fn synth(n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) * scale / 50.0)
        .collect()
}

/// The whole drafter path on synthetic inputs: the prompt seeds the rings, one draft step runs
/// 3 layers of window attention + MoE, and the Markov head projects one embedding row.
#[test]
fn dspark_forward_on_synthetic_inputs_is_finite() {
    let Some((pin, cfg, _, _)) = fixture() else {
        return;
    };
    let text = cfg.text();
    let mut drafter = DsparkDrafter::new(pin, text).expect("allocate DsparkDrafter");
    drafter.reset().expect("reset DSpark window KV rings");

    let (dim, block) = (text.hidden_size, text.dspark_block_size);
    let seqlen = 6usize;
    let prompt = synth(seqlen * 3 * dim, 0.05);
    drafter.prefill(&prompt, seqlen).expect("prefill");

    let last = synth(3 * dim, 0.05);
    let seed = synth(dim, 0.02);
    let noise = synth(dim, 0.02);
    let hidden = drafter
        .draft_hidden(&last, (&seed, &noise), seqlen)
        .expect("draft_hidden");
    assert_eq!(hidden.len(), block * dim, "draft hidden shape");
    assert!(
        hidden.iter().all(|v| v.is_finite()),
        "draft hidden has a non-finite value"
    );

    let bias = drafter.markov_bias(7).expect("markov_bias");
    assert_eq!(bias.len(), text.vocab_size, "markov bias shape");
    assert!(
        bias.iter().all(|v| v.is_finite()),
        "markov bias has a non-finite value"
    );
}
