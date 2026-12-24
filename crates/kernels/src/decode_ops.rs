//! One token's launches that replaced a host round trip or a per-expert launch chain. No C twin:
//! `crates/engine/tests/kernel_decode_ops.rs` scores each bit for bit against what it replaced.

use crate::gpu::{bid, elementwise, fp8_lut, tid};
use crate::prefill_gemm::{Fp8Matrix, fp8_output};
use crate::prelude::hostexp::sigmoid;
use crate::prelude::reduce::{ROWS_PER_BLOCK, WAVE};
use rivoli_abi::decode_ops::{Fp8Table, SigmoidScale, SiluScaled};

/// `y[r][i] = silu(x[r * x_stride + i] * scale)` with the host's `exp`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn silu_scaled_f32(a: SiluScaled) {
    elementwise(a.n * a.rows, |i| {
        let (r, c) = (i / a.n as usize, i % a.n as usize);
        let v = *a.x.add(r * a.x_stride as usize + c) * a.scale;
        *a.y.add(i) = v * sigmoid(v);
    });
}

/// `x[r][i] = 0 + sigmoid(gate[r * gate_stride]) * x[r][i]` with the host's `exp`. The `0 +` is the zeroed row the
/// decode used to accumulate into: it turns a `-0.0` product into `+0.0`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn sigmoid_scale_f32(a: SigmoidScale) {
    elementwise(a.n * a.rows, |i| {
        let s = sigmoid(*a.gate.add(i / a.n as usize * a.gate_stride as usize));
        *a.x.add(i) = 0.0 + s * *a.x.add(i);
    });
}

/// `out[t][j] = bf16(x_t · w_t[j])` for a table of same-shaped fp8 matrices: one wave per output,
/// each the `gemv_fp8_bf16` dot. Neighbouring waves take the same `j` of neighbouring matrices, so
/// an expert that two rows selected is read from memory once.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gemv_fp8_bf16_table(a: Fp8Table) {
    let lut = fp8_lut();
    let id = bid() as usize * ROWS_PER_BLOCK + tid() as usize / WAVE;
    let n_out = a.n_out as usize;
    if id >= a.count as usize * n_out {
        return;
    }
    let count = a.count as usize;
    let (j, t) = (id / count, id % count);
    let m = Fp8Matrix {
        w: a.w[t],
        scale: a.scale[t],
        k: a.k,
        block: a.block,
    };
    fp8_output(a.x[t], m, (j, lut), a.out.add(t * n_out + j));
}
