//! `softmax_pool4_bf16` against the f64 pooling of `rivoli_oracles::keypool`.
//!
//! The reference is a set: the bf16 sums reachable when each softmax weight is evaluated within 10x
//! its measured fp32 floor (`SOFTMAX_FLOOR`) and every rounding is first-party's. All but a few
//! windows in ten thousand admit one value, so the comparison is bitwise there. That it refuses six
//! wrong poolings, a rounding dropped among them, is proven deviceless in
//! `crates/oracles/tests/keypool_floor.rs` over the same draws.
#![cfg(feature = "rocm")]
// Tests: a refused launch or a failed readback is the failure being reported.
#![allow(clippy::expect_used)]

mod common;
use common::{
    Classes, STRIDED_REFUSALS, assert_refused, back, dev, f32b, f32v, launched_prefix, ok, padded,
    stream,
};
use rivoli_backend::hip::launch_softmax_pool4_bf16;
use rivoli_oracles::keypool::{KEY_WIDTH, POOL, Window, windows};
use std::ptr::null_mut;

/// `pools` windows of `d` channels, token rows `stride` apart, the gates `gate` words after the
/// keys.
#[derive(Clone, Copy, Debug)]
struct Layout {
    pools: usize,
    d: usize,
    stride: usize,
    gate: usize,
}

const fn layout(pools: usize, d: usize, stride: usize, gate: usize) -> Layout {
    Layout {
        pools,
        d,
        stride,
        gate,
    }
}

/// The shipped width inside a stacked `[tokens][288]` projection, one window and a tile; then keys
/// and gates packed one after the other, at a width that is no multiple of anything.
const LAYOUTS: [Layout; 4] = [
    layout(1, KEY_WIDTH, 288, KEY_WIDTH),
    layout(13, KEY_WIDTH, 288, KEY_WIDTH),
    layout(9, 37, 37, 9 * POOL * 37),
    layout(300, 1, 2, 1),
];

impl Layout {
    /// The token rows and the `[POOL][d]` embedding. Words of no key and no gate are NaN, so one
    /// read by mistake shows.
    fn fill(self, w: &[Window]) -> [Vec<f32>; 2] {
        let mut rows = vec![f32::NAN; self.pools * POOL * self.stride + self.gate];
        let mut ape = vec![0.0; POOL * self.d];
        for (i, w) in w.iter().enumerate() {
            let (p, c) = (i / self.d, i % self.d);
            for j in 0..POOL {
                let at = (p * POOL + j) * self.stride + c;
                rows[at] = w.key[j];
                rows[at + self.gate] = w.gate[j];
                ape[j * self.d + c] = w.ape[j];
            }
        }
        [rows, ape]
    }

    fn run(self, w: &[Window]) -> Vec<f32> {
        let [rows, ape] = self.fill(w).map(|v| dev(&f32b(&v)));
        let mut out = dev(&f32b(&padded(&vec![-7.5; w.len()])));
        let s = stream();
        let key: *const f32 = rows.ptr().cast();
        // SAFETY: `rows` holds every token row of both operands, `ape` and `out` their extents;
        // `back` joins the device before a buffer or the stream drops.
        let r = unsafe {
            launch_softmax_pool4_bf16(
                key,
                key.add(self.gate),
                ape.ptr().cast(),
                out.ptr_mut().cast(),
                self.pools,
                self.d,
                self.stride,
                s.raw(),
            )
        };
        ok(r, "softmax_pool4_bf16");
        launched_prefix(f32v(&back(&out)), w.len(), "softmax_pool4_bf16")
    }
}

#[test]
fn every_window_is_an_admissible_pooling_over_64_seeds() {
    let mut seen = Classes::default();
    for seed in 0..64 {
        let layout = LAYOUTS[seed as usize % LAYOUTS.len()];
        let w = windows(layout.pools, layout.d, seed);
        let got = layout.run(&w);
        for (i, (w, &g)) in w.iter().zip(&got).enumerate() {
            assert!(
                w.admits(g),
                "seed {seed} {layout:?} word {i}: {g:e} is none of {:?} for {w:?}",
                w.admissible()
            );
        }
        seen.count(&got);
    }
    println!("softmax_pool4_bf16: {seen:?}");
    seen.assert_every_class();
}

#[test]
fn malformed_launches_are_refused() {
    let past_i32 = (1002, "2^31 channels", [1 << 16, 1 << 15, 1 << 15]);
    let cases = STRIDED_REFUSALS.into_iter().chain([past_i32]);
    // SAFETY: every case is refused before a launch.
    assert_refused(cases, |p, [pools, d, stride]| unsafe {
        launch_softmax_pool4_bf16(p, p, p, p.add(512), pools, d, stride, null_mut())
    });
}
