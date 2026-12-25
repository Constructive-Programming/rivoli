//! [`SharedMlp`] on the device: it needs the GPU lock and `--test-threads=1`.
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use super::dense::SharedMlp;
use crate::device::{DeviceBuf, as_le_bytes};
use crate::moe_table::arith::DeviceRows;
use crate::moe_table::arith::expert_quantise;
use crate::resident::Fp8Weight;
use crate::resident::{Fp8Mlp, Shape};
use crate::v4::engine::Fp8Bf16Gemv;
use rivoli_artifact::quant::ExpertArith;
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_backend::NULL_STREAM;

const DIM: usize = 256;
const INTER: usize = 384;
/// A prefill's height, where the matrix cores would take over.
const ROWS: usize = 16;

fn dev<T: Copy>(v: &[T]) -> DeviceBuf {
    let bytes = as_le_bytes(v);
    let mut b = DeviceBuf::new(bytes.len()).expect("alloc");
    b.copy_in_at(0, bytes).expect("upload");
    b
}

/// Finite e4m3 codes of both signs under distinct tile scales: `(codes, scales)`.
fn matrix(salt: usize) -> (DeviceBuf, DeviceBuf) {
    let code = |i: usize| ((i * 37 + salt) % 120) as u8 | (i.is_multiple_of(3) as u8) << 7;
    let codes: Vec<u8> = (0..DIM * INTER).map(code).collect();
    let tiles = DIM.div_ceil(FP8_BLOCK) * INTER.div_ceil(FP8_BLOCK);
    let scales: Vec<f32> = (0..tiles).map(|t| 1e-3 / (t + 3) as f32).collect();
    (dev(&codes), dev(&scales))
}

fn weight((codes, scales): &(DeviceBuf, DeviceBuf), o_dim: usize, i_dim: usize) -> Fp8Weight {
    Fp8Weight {
        packed: codes.ptr(),
        scale: scales.ptr().cast(),
        block: FP8_BLOCK,
        o_dim,
        i_dim,
    }
}

/// The MLP over `x`, `rows` at a time.
fn run(x: &DeviceBuf, w: Fp8Mlp, rows: usize) -> Vec<u8> {
    let zeros = |n: usize| dev(&vec![0.0f32; n]);
    let (mut g, mut u) = (zeros(rows * INTER), zeros(rows * INTER));
    let mut out = zeros(ROWS * DIM);
    for t in (0..ROWS).step_by(rows) {
        let x = x.ptr().cast::<f32>().wrapping_add(t * DIM);
        let call = SharedMlp {
            from_xq: Fp8Bf16Gemv::on_null(x, (rows, DIM), FP8_BLOCK),
            inter: INTER,
            arith: ExpertArith::AmaxDivBf16,
            g: g.ptr_mut().cast(),
            u: u.ptr_mut().cast(),
            out: out.ptr_mut().cast::<f32>().wrapping_add(t * DIM),
        };
        // SAFETY: every buffer holds `rows` rows from `t`; `copy_out` joins before they drop.
        unsafe { call.run(w) }.expect("mlp");
    }
    out.copy_out().expect("readback")
}

/// A prefill-high pass under the amax rule equals the one-row passes bit for bit. It fails if
/// the projections go to the matrix cores, which round the quantised activation to bf16.
#[test]
fn an_amax_scaled_mlp_is_row_exact_at_prefill_height() {
    let x: Vec<f32> = (0..ROWS * DIM)
        .map(|i| ((i * 7919 % 1009) as f32 - 504.0) * 0.0137)
        .collect();
    let mut x = dev(&x);
    let rows = DeviceRows {
        buf: x.ptr_mut(),
        shape: Shape {
            i_dim: DIM,
            nrow: ROWS,
        },
        block: FP8_BLOCK,
        stream: NULL_STREAM,
    };
    // SAFETY: `x` holds `ROWS · DIM` f32.
    unsafe { expert_quantise(ExpertArith::AmaxDivBf16, rows) }.expect("quantise");
    let (gate, up, down) = (matrix(1), matrix(5), matrix(11));
    let w = Fp8Mlp {
        gate: weight(&gate, INTER, DIM),
        up: weight(&up, INTER, DIM),
        down: weight(&down, DIM, INTER),
    };
    let tall = run(&x, w, ROWS);
    assert!(tall.iter().any(|&b| b != 0), "the MLP wrote nothing");
    assert_eq!(tall, run(&x, w, 1));
}
