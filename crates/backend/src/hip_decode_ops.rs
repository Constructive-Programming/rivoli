//! Host halves of `crates/kernels/src/decode_ops.rs`: guards, grids and launches. Guard codes are
//! `hip_prefill_gemm.rs`'s: 1001 extents, 1002 a count past `int`, 1003 a scale tile that is not a power of two, 1006 a
//! non-finite scale.

use crate::hip::{ensure_hip_status, launchers};
use crate::hip_prefill_gemm::{Checked, blocks, extents_positive, fp8_guard, fp8_waves};
use crate::launch::run;
use crate::module::Kernel;
use anyhow::Result;
use rivoli_abi::decode_ops::{FP8_TABLE_MAX, Fp8Table, SigmoidScale, SiluScaled};
use rivoli_abi::geom::ELEMENTWISE_BLOCK;
use std::ffi::c_void;

static SILU_SCALED: Kernel<SiluScaled> = Kernel::new(c"silu_scaled_f32");
static SIGMOID_SCALE: Kernel<SigmoidScale> = Kernel::new(c"sigmoid_scale_f32");
static FP8_TABLE: Kernel<Fp8Table> = Kernel::new(c"gemv_fp8_bf16_table");

/// One thread per element of `rows` rows of `n`, refused unless both are positive and the strides
/// are `sound` (1001) and the kernel's `int` can count them (1002).
fn rows_grid(n: i32, rows: i32, sound: bool) -> Checked {
    let sized = extents_positive(&[n, rows]) && sound;
    let len = i64::from(sized) * i64::from(n) * i64::from(rows);
    if len > i64::from(i32::MAX) {
        return Err(1002);
    }
    blocks(len, ELEMENTWISE_BLOCK, ELEMENTWISE_BLOCK, 0)
}

/// # Safety
/// The `launch_silu_scaled_f32` contract.
unsafe fn rivoli_silu_scaled_f32(a: SiluScaled, stream: *mut c_void) -> i32 {
    let checked = rows_grid(a.n, a.rows, a.x_stride >= a.n).and_then(|g| {
        if a.scale.is_finite() {
            Ok(g)
        } else {
            Err(1006)
        }
    });
    unsafe { run(&SILU_SCALED, checked, stream, &a) }
}

/// # Safety
/// The `launch_sigmoid_scale_f32` contract.
unsafe fn rivoli_sigmoid_scale_f32(a: SigmoidScale, stream: *mut c_void) -> i32 {
    let grid = rows_grid(a.n, a.rows, a.gate_stride >= 0);
    unsafe { run(&SIGMOID_SCALE, grid, stream, &a) }
}

/// # Safety
/// The `launch_gemv_fp8_bf16_table` contract.
unsafe fn rivoli_gemv_fp8_bf16_table(a: Fp8Table, stream: *mut c_void) -> i32 {
    let table = a.count as usize <= FP8_TABLE_MAX;
    let checked = fp8_guard(&[a.count, a.n_out, a.k], a.block)
        .and(if table { Ok(()) } else { Err(1001) })
        .and_then(|()| fp8_waves(i64::from(a.count) * i64::from(a.n_out)));
    unsafe { run(&FP8_TABLE, checked, stream, &a) }
}

launchers! {
    /// `y[r][i] = silu(x[r * x_stride + i] * scale)`, bit for bit `rivoli_core::num::silu` on the
    /// host. `y` may be `x` when `x_stride == n`.
    ///
    /// # Safety
    /// `x` is `rows` rows of `n` live f32, `x_stride` apart, and `y` `rows · n` writable f32, until
    /// `stream` completes; `stream` is live, or null for the default.
    launch_silu_scaled_f32 => rivoli_silu_scaled_f32(SiluScaled { x, y, scale, n: n as i32, rows: rows as i32, x_stride: x_stride as i32 }, stream), "silu_scaled_f32" (
        x: *const f32,
        y: *mut f32,
        scale: f32,
        n: usize,
        rows: usize,
        x_stride: usize,
        stream: *mut c_void,
    );

    /// `x[r][i] = 0 + sigmoid(gate[r * gate_stride]) * x[r][i]` in place, the sigmoid the host's bit for bit.
    ///
    /// # Safety
    /// `x` is `rows · n` live f32 and `gate` `rows` f32 outside it, `gate_stride` apart, until `stream` completes; `stream`
    /// is live, or null for the default.
    launch_sigmoid_scale_f32 => rivoli_sigmoid_scale_f32(SigmoidScale { x, gate, n: n as i32, rows: rows as i32, gate_stride: gate_stride as i32 }, stream), "sigmoid_scale_f32" (
        x: *mut f32,
        gate: *const f32,
        n: usize,
        rows: usize,
        gate_stride: usize,
        stream: *mut c_void,
    );

    /// `table.count` single-row `launch_gemv_fp8_bf16` calls in one launch, bit for bit:
    /// `out[t][j] = bf16(x_t · w_t[j])`.
    ///
    /// # Safety
    /// For every `t < count`: `w[t]` is `n_out · k` live bytes, `scale[t]` its
    /// `ceil(n_out/block) · ceil(k/block)` f32 tile grid and `x[t]` `k` live f32;
    /// `out` is `count · n_out` writable f32 that alias none of them. All live until `stream`
    /// completes; `stream` is live, or null for the default.
    launch_gemv_fp8_bf16_table => rivoli_gemv_fp8_bf16_table(table, stream), "gemv_fp8_bf16_table" (
        table: Fp8Table,
        stream: *mut c_void,
    );
}
