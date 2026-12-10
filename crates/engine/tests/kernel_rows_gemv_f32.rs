//! **The prefill router's 8-row f32 GEMV against 8 single-row launches, BIT-FOR-BIT.**
//! `launch_gemv_f32` at `nrow = 8` picks `gemv_f32_r8`, which has no C twin (the tag's
//! `rivoli_gemv_f32` refuses `nrow > 2`), so the bit-identity gate cannot reach it; this suite
//! holds every row to the C-twinned `nrow = 1` launch over the same addresses. Shapes: V4.1's
//! router `[384, 7168]` (the shape the prefill runs), a tail-only width, and an unaligned row.
//!
//! Run on the device under `flock /var/run/sys-gpu.lock`, single-threaded (`--test-threads=1`).
#![cfg(feature = "rocm")]

use rivoli_backend::hip::launch_gemv_f32;

mod common;
use common::{RowCase, Verdict, dev, f32b, fill, score_rows};

/// Row counts past `common::NROWS` that only the f32 GEMV instantiates. `kernel_coverage`'s
/// `ROW_SUITES` census reads this literal for `gemv_f32_r8`.
const NROWS_WIDE: [usize; 1] = [8];

#[test]
fn gemv_f32_r8_rows_are_bit_identical_to_single_rows() {
    let mut examined = 0;
    for (o_dim, i_dim, x_off) in [(384, 7168, 0), (384, 7168, 1), (17, 20, 0), (5, 2304, 1)] {
        // Uniform signed weights, salted per shape (the token rows carry the adversarial kinds).
        let wb = dev(&f32b(&fill(o_dim * i_dim, (o_dim * i_dim) as u64, 0.1)));
        let w = wb.ptr() as *const f32;
        let null = std::ptr::null_mut();
        // SAFETY: `x` holds `nrow·i_dim` f32 from its offset, `y` `nrow·o_dim`, `w`
        // `o_dim·i_dim`; all live past the launcher's own sync in `score_rows`.
        let launch = |x, nrow, y| unsafe { launch_gemv_f32(x, w, o_dim, i_dim, nrow, y, null) };
        for nrow in NROWS_WIDE {
            let cases = [0xf1, 0xf2].map(|seed| RowCase {
                o_dim,
                i_dim,
                nrow,
                x_off,
                seed,
            });
            examined += cases
                .into_iter()
                .map(|c| score_rows(c, "gemv_f32", &launch, Verdict::Bits))
                .sum::<usize>();
        }
    }
    println!("gemv_f32_r8: {examined} outputs examined in all");
}
