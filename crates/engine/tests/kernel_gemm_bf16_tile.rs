//! `gemm_bf16`'s many-row block (`crates/kernels/src/gemm_tile.rs`) against its one-row launch, and
//! the kernel's speed by row count.
//!
//! The one-row launch takes the few-row body, which `kernel_decode_ops.rs` holds to the host's lane
//! fold. NaN is compared as a class. `kernel_gemm_bf16_grouped.rs` holds the grouped form.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
// Tests: a refused launch or a failed readback is the failure being reported.
#![allow(clippy::expect_used)]

mod common;
use common::{
    BF16_BAD, Classes, GemmOnDevice, GemmOperands, Lcg, dev, draws, f32b, timed, u16b, zeros,
};
use rivoli_backend::{NULL_STREAM, hip::launch_gemm_bf16};
use rivoli_core::num::f32_to_bf16;

/// Around the row count that switches bodies, whole blocks of sixteen rows, the half block a wave
/// folds, and a sweep of 128.
const ROWS: [usize; 14] = [19, 20, 23, 24, 25, 31, 32, 33, 40, 41, 127, 128, 129, M];
const M: usize = 145;
/// Around a wave's eight outputs and a block's thirty-two.
const OUTPUTS: [usize; 9] = [1, 7, 8, 9, 31, 32, 33, 40, N];
const N: usize = 65;
/// Around the narrowest width of the block, one to three 128-column windows and the lane rounds past
/// them; the odd ones take no window.
const WIDTHS: [usize; 9] = [126, 128, 129, 130, 158, 161, 256, 290, 384];

/// `M` activation rows and `N` weight rows; where `poisoned`, some of each hold infinities, NaNs,
/// signed zeros and subnormals.
fn operands(k: usize, poisoned: bool) -> GemmOperands {
    let mut r = Lcg(0x711e + k as u64);
    let (mut x, mut w) = (draws(&mut r, M * k), draws(&mut r, N * k));
    if poisoned {
        for (side, step) in [(&mut x, 3), (&mut w, 5)] {
            for (i, row) in side.chunks_mut(k).enumerate().skip(1).step_by(step) {
                row[i * 7 % k] = BF16_BAD[i % BF16_BAD.len()];
            }
        }
    }
    let w = w.into_iter().map(f32_to_bf16).collect();
    GemmOperands { k, x, w }
}

/// The first `m` rows of the first `n` columns of `[M][N]`.
fn corner(whole: &[f32], m: usize, n: usize) -> Vec<f32> {
    let rows = whole.chunks(N).take(m);
    rows.flat_map(|row| &row[..n]).copied().collect()
}

#[test]
fn every_row_is_its_one_row_launch() {
    let mut seen = Classes::default();
    for (k, poisoned) in WIDTHS.into_iter().flat_map(|k| [(k, false), (k, true)]) {
        let a = operands(k, poisoned);
        // 1 leaves every weight row off a dword, 2 on a dword and off 16 bytes.
        for skip in [0, 1, 2] {
            let device = GemmOnDevice::new(&a, skip);
            let single = |r| device.answer(r..r + 1, N).words;
            let want: Vec<f32> = (0..M).flat_map(single).collect();
            for (m, n) in ROWS.into_iter().flat_map(|m| OUTPUTS.map(|n| (m, n))) {
                let got = device.answer(0..m, n);
                got.holds(&corner(&want, m, n));
                seen.count(&got.words);
            }
        }
    }
    println!("gemm_bf16 many rows: {seen:?}");
    seen.assert_every_class();
}

/// GLM-5.3-Flash's linear-attention projections, `[n, k]`: the stacked q, k, v and write gate, the
/// output, a low-rank gate's two halves, and the relative-position logits' width of another model.
const SHIPPED: [[usize; 2]; 5] = [
    [24640, 4096],
    [4096, 8192],
    [128, 4096],
    [8192, 128],
    [1024, 16],
];

/// Median device time of each shipped projection by row count, as weight GB/s and TFLOP/s.
#[test]
#[ignore]
fn bench_rows() {
    const TIMED: [usize; 9] = [1, 4, 8, 16, 24, 42, 256, 1503, 2048];
    let mut r = Lcg(0x71);
    for [n, k] in SHIPPED {
        // 64 Ki draws repeated: the host's draw would outlast the device's work.
        let some = draws(&mut r, 1 << 16);
        let x = dev(&f32b(&some).repeat((2048 * k).div_ceil(some.len())));
        let codes: Vec<u16> = some.iter().map(|&v| f32_to_bf16(v)).collect();
        let w = dev(&u16b(&codes).repeat((n * k).div_ceil(codes.len())));
        let mut out = zeros(2048 * n * 4);
        for m in TIMED {
            // SAFETY: the buffers hold 2048 rows of `k` and of `n`, and `n` weight rows.
            let us = timed(|| unsafe {
                let (x, w, out) = (x.ptr().cast(), w.ptr().cast(), out.ptr_mut().cast());
                launch_gemm_bf16(x, w, out, m, n, k, NULL_STREAM)
            });
            let cells = (n * k) as f64;
            println!(
                "n {n:5} k {k:4} m {m:4}: {us:10.1} us  {:6.1} GB/s  {:6.3} TFLOP/s",
                2.0 * cells / us / 1e3,
                2.0 * cells * m as f64 / us / 1e6
            );
        }
    }
}
