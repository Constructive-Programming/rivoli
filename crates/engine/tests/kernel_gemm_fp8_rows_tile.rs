//! `gemm_fp8_bf16_rows` at the edges of its register tile, bit for bit against `gemv_fp8_bf16` run
//! on each row alone, and its timing at a routed expert's shapes.
//!
//! One wave folds a tile of activation rows and outputs, so the kernel has edges the row-per-wave
//! form did not: a row group that is not full, a last output group that is not full, and a block
//! whose last waves have no outputs. [`ROWS`] and [`OUTPUTS`] walk each of them on both sides.
//! `kernel_qwen_prefill_gemm.rs` holds the same kernel over adversarial operands.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]

mod common;
use common::{
    Answer, DeviceBuf, Lcg, STALE, block_scales, dev, draws, examined, f32b, timed, zeros,
};
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{launch_gemm_fp8_bf16_rows, launch_gemv_fp8_bf16};
use rivoli_core::num::f32_to_e4m3;

/// Columns that fill a lane's unrolled steps once, then a single step for some of its lanes.
const COLUMNS: usize = 1156;
/// Every count to one past two full row groups.
const ROWS: std::ops::RangeInclusive<usize> = 1..=17;
/// One wave's outputs and their neighbours, then one block's.
const OUTPUTS: [usize; 9] = [1, 3, 4, 5, 31, 32, 33, 129, 256];

#[derive(Clone, Copy, Debug)]
struct Shape {
    rows: usize,
    n_out: usize,
    k: usize,
    /// The scale tile's side.
    block: usize,
}

/// One draw's operands on the device: activations, weights, tile scales.
struct Operands {
    shape: Shape,
    x: DeviceBuf,
    w: DeviceBuf,
    scale: DeviceBuf,
}

impl Operands {
    fn draw(shape: Shape, seed: u64) -> Self {
        let Shape {
            rows,
            n_out,
            k,
            block,
        } = shape;
        let mut r = Lcg(seed);
        let w: Vec<u8> = draws(&mut r, n_out * k)
            .into_iter()
            .map(f32_to_e4m3)
            .collect();
        let scale = block_scales(&mut r, n_out.div_ceil(block) * k.div_ceil(block));
        Self {
            shape,
            x: dev(&f32b(&draws(&mut r, rows * k))),
            w: dev(&w),
            scale: dev(&f32b(&scale)),
        }
    }

    /// The first `rows` rows through the kernel under test.
    fn tiled(&self, rows: usize, out: *mut f32) -> anyhow::Result<()> {
        let Shape {
            n_out, k, block, ..
        } = self.shape;
        let (x, w, scale) = (self.x.ptr().cast(), self.w.ptr(), self.scale.ptr().cast());
        // SAFETY: live operands at `shape`, `rows` within them, and `out` holds `rows * n_out`.
        unsafe { launch_gemm_fp8_bf16_rows(x, w, scale, out, rows, n_out, k, block, NULL_STREAM) }
    }

    /// Every row alone through the decode kernel.
    fn row_by_row(&self, out: *mut f32) -> anyhow::Result<()> {
        let Shape {
            rows,
            n_out,
            k,
            block,
        } = self.shape;
        let (w, scale) = (self.w.ptr(), self.scale.ptr().cast());
        (0..rows).try_for_each(|r| {
            let x = self.x.ptr().cast::<f32>().wrapping_add(r * k);
            let out = out.wrapping_add(r * n_out);
            // SAFETY: row `r` of live operands, and of the `rows * n_out` that `out` holds.
            unsafe { launch_gemv_fp8_bf16(x, w, scale, 1, n_out, k, block, 1, out, NULL_STREAM) }
        })
    }

    /// The words that carried information, all of them bit-identical.
    fn compared(&self) -> usize {
        let Shape { rows, n_out, .. } = self.shape;
        let stale = vec![STALE; rows * n_out];
        let case = format!("{:?}", self.shape);
        let want = Answer::landed(format!("{case} by row"), &stale, |out| self.row_by_row(out));
        let got = Answer::landed(case, &stale, |out| self.tiled(rows, out));
        got.holds(&want.words)
    }
}

/// Words compared over every row count, `n_out` and tile side given.
fn over_rows(rows: impl IntoIterator<Item = usize>, [n_out, k, block]: [usize; 3]) -> usize {
    let compared = |rows| {
        let shape = Shape {
            rows,
            n_out,
            k,
            block,
        };
        Operands::draw(shape, (rows * 1000 + n_out) as u64).compared()
    };
    rows.into_iter().map(compared).sum()
}

#[test]
fn every_tile_edge_matches_the_decode_kernel() {
    let words = OUTPUTS.map(|n_out| over_rows(ROWS, [n_out, COLUMNS, FP8_BLOCK]));
    examined(words.iter().sum(), "tile edges");
}

/// The outputs of a wave read one scale row, which holds down to a scale tile as wide as they are;
/// narrower ones go column by column.
#[test]
fn narrow_scale_tiles_match_the_decode_kernel() {
    let words = [1, 2, 4, 32].map(|block| over_rows([1, 4, 7, 9], [37, COLUMNS, block]));
    examined(words.iter().sum(), "narrow scale tiles");
}

/// One output: the only shape whose columns need not be a multiple of four (weight rows start on a
/// dword).
#[test]
fn the_column_tail_matches_the_decode_kernel_at_every_row_count() {
    let words = over_rows(ROWS, [1, COLUMNS - 1, FP8_BLOCK]);
    examined(words, "column tail");
}

#[test]
fn a_routed_expert_matches_the_decode_kernel() {
    let words =
        [[2048, 4096], [4096, 2048]].map(|[n_out, k]| over_rows([42], [n_out, k, FP8_BLOCK]));
    examined(words.iter().sum(), "routed expert");
}

/// Eight matrices in turn, 64 MiB against the part's 32 MiB last-level cache, so every launch reads
/// its weights from DRAM as a prefill does.
#[test]
#[ignore]
fn bench_routed_expert_by_row_count() {
    const N: usize = 8;
    for (n_out, k) in [(2048, 4096), (4096, 2048)] {
        let shape = Shape {
            rows: 256,
            n_out,
            k,
            block: FP8_BLOCK,
        };
        let ops: Vec<Operands> = (0..N).map(|i| Operands::draw(shape, i as u64)).collect();
        let mut out = zeros(shape.rows * n_out * size_of::<f32>());
        for rows in [1, 2, 3, 4, 5, 8, 16, 42, 256] {
            let us = timed(|| {
                ops.iter()
                    .try_for_each(|o| o.tiled(rows, out.ptr_mut().cast()))
            }) / N as f64;
            let macs = (rows * n_out * k) as f64;
            println!(
                "{n_out}x{k} rows {rows}: {us:.1} us, {:.1} GB/s of weights, {:.2} TFLOP/s",
                (n_out * k) as f64 / us / 1e3,
                2.0 * macs / us / 1e6
            );
        }
    }
}
