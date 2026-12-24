//! Argument blocks of `decode_ops.rs`: one decoded token's device-side activations and its routed
//! experts' batched fp8 projections.

/// The most matrices one [`Fp8Table`] launch takes: gate and up of ten experts for each
/// of a decode step's four rows.
pub const FP8_TABLE_MAX: usize = 80;

/// `silu_scaled_f32` — `rows` rows of `n` elements, `x_stride` apart in `x` and packed in `y`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SiluScaled {
    pub x: *const f32,
    pub y: *mut f32,
    pub scale: f32,
    pub n: i32,
    pub rows: i32,
    pub x_stride: i32,
}
const _: () = assert!(size_of::<SiluScaled>() == 32);

/// `sigmoid_scale_f32` — `rows` rows of `n` elements in place, row `r` by the pre-sigmoid
/// `gate[r * gate_stride]`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SigmoidScale {
    pub x: *mut f32,
    pub gate: *const f32,
    pub n: i32,
    pub rows: i32,
    pub gate_stride: i32,
}
const _: () = assert!(size_of::<SigmoidScale>() == 32);

/// `gemv_fp8_bf16_table` — `count` fp8 matrices of `[n_out, k]` and the activation row each reads,
/// their pointers carried by value.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fp8Table {
    pub w: [*const u8; FP8_TABLE_MAX],
    pub scale: [*const f32; FP8_TABLE_MAX],
    pub x: [*const f32; FP8_TABLE_MAX],
    pub out: *mut f32,
    pub count: i32,
    pub n_out: i32,
    pub k: i32,
    pub block: i32,
}
const _: () = assert!(size_of::<Fp8Table>() == 1944);
