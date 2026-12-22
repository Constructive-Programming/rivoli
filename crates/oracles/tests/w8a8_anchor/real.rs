//! **T1, T2 and S1 on the real-weight rows** (port doc §14 O5, and S1's third condition in E2): the
//! scorers of the synthetic draws, with their bounds and their flip rule, over the two most-routed
//! experts of two layers of the checkpoint driven by real text. Live: the golden does not hold the
//! weights, so this runs where `RIVOLI_QWEN4_MOE_CKPT` names the source checkout and is a visible
//! SKIP elsewhere, which `RIVOLI_QWEN4_MOE_CKPT_REQUIRED=1` turns into a failure.

use super::draws::{DOWN, UP};
use super::golden_read::float;
use super::live::qwen4_moe_source;
use super::scored::{ModuleTaps, at_floor};
use super::w8a8_real::{self, RealLayer};
use super::{consumer, w8a8_s1::S1_REAL_FLIPS};

/// Per layer: the worst `|acc − d| / B_oracle` (T1), the worst `|acc_A − d| / B_engine` (S1) and
/// S1's outputs off `fl(d)`. Records and not tolerances, as `W8A8_ACC` and `S1_PINS` are. Predicted
/// 2026-12-22 by an exact-fma numpy replay over the vendored bytes and the checkpoint's weights,
/// before this test ran.
const REAL_PINS: [(&str, f64, f64, usize); 2] = [
    ("L0", 8.171e-3, 1.221e-1, 88_764),
    ("L39", 4.593e-3, 5.255e-2, 88_594),
];

#[test]
fn the_real_rows_hold_t1_t2_and_s1_on_the_checkpoints_weights() {
    let hole = "the real-weight accumulators and outputs (T1, T2, S1)";
    let Some(dir) = qwen4_moe_source("W8A8 anchor real rows", hole) else {
        return;
    };
    let g = w8a8_real::golden();
    let layers = RealLayer::all(&g);
    let named: Vec<&str> = layers.iter().map(|l| l.tap.as_str()).collect();
    assert_eq!(named, REAL_PINS.map(|p| p.0), "the layers scored");
    let mut flips = Vec::new();
    for (layer, (tap, t1_floor, s1_floor, want_off)) in layers.iter().zip(REAL_PINS) {
        let w = [UP, DOWN].map(|proj| layer.weights(&dir, proj));
        let taps = ModuleTaps {
            g: &g,
            up_quant: &format!("{tap}.up."),
            prefix: tap,
            x: float(&g, &format!("{tap}.x")).1.to_vec(),
            experts: layer.routes(&g),
        };
        let t1 = taps.score(&w, "real", &mut |r, wp, what| r.score(wp, what));
        at_floor(t1.worst, t1_floor, &format!("{tap}: worst |acc - d|/B"));
        let mut off = 0;
        let s1 = taps.score(&w, "real", &mut |r, wp, what| {
            consumer::score(r, wp, what, &mut off)
        });
        at_floor(s1.worst, s1_floor, &format!("{tap}: worst |acc_A - d|/B_e"));
        assert_eq!(off, want_off, "{tap}: outputs where acc_A is not fl(d)");
        flips.push((tap, s1.flips));
    }
    assert_eq!(flips, S1_REAL_FLIPS, "S1 flip counts per layer");
}
