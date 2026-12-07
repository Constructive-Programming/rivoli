//! GPU smoke test for DeepSeek-V4.1-Flash's 3-layer DSpark drafter resident on RX 5700 (`gfx1010`).
//!
//! Skips cleanly if `/var/db/rivoli/v41-dspark-f4` or a secondary GPU is absent.
//! Run flocked: `flock /var/run/sys-gpu.lock -c 'CARGO_TARGET_DIR=... cargo test -p rivoli-engine --test v41_dspark -- --test-threads=1 --nocapture'`

#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rivoli_artifact::v41_config::V41Config;
use rivoli_engine::secondary::probe_secondary;
use rivoli_engine::v41::dspark::{DsparkDrafter, DsparkPin};
use std::path::Path;

const DSPARK_DIR: &str = "/var/db/rivoli/v41-dspark-f4";

#[test]
fn dspark_loads_100pct_resident_on_rx5700() {
    if !Path::new(DSPARK_DIR).join("manifest.json").exists() {
        eprintln!("skipping: {DSPARK_DIR} not present");
        return;
    }
    let Some(sec) = probe_secondary() else {
        eprintln!("skipping: no supported secondary GPU");
        return;
    };
    let cfg = V41Config::load(DSPARK_DIR).expect("load DSpark config");
    let t0 = std::time::Instant::now();
    let pin =
        DsparkPin::load_on(DSPARK_DIR, cfg.text(), sec.id).expect("load DSparkPin on RX 5700");
    let mut drafter = DsparkDrafter::new(pin, cfg.text()).expect("allocate DsparkDrafter");
    drafter.reset().expect("reset DSpark window KV rings");
    eprintln!(
        "DsparkDrafter loaded 100% resident on {:?} ({}) in {:.2}s: {} layers, block_size={}, noise_id={}",
        drafter.device(),
        sec.name,
        t0.elapsed().as_secs_f64(),
        drafter.layer_count(),
        drafter.block_size(),
        drafter.noise_token_id(),
    );
    assert_eq!(drafter.layer_count(), 3);
    assert_eq!(drafter.block_size(), 5);
}
