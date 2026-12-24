//! The host's `expf`, bit for bit, on the device.
//!
//! The Qwen decode ran three activations on the host (`rivoli_core::num::silu`, two sigmoids) for
//! one reason: their `exp` is the C library's, and the device library's differs in the last bit.
//! This is that `expf` (glibc `sysdeps/ieee754/flt-32/e_expf.c`, its FMA build): a 32-entry table
//! of `2^(i/32)` and a cubic, in f64. Equal to `f32::exp` on x86-64 glibc for all 2^32 inputs,
//! NaN as a class (exhaustive host run, 2026-12-24); `kernel_decode_ops.rs` holds the device to it.

use core::intrinsics::fma;

/// `bits(2^(i/32)) - (i << 47)`, so adding `k << 47` restores the exponent.
const T: [u64; 32] = [
    0x3ff0000000000000,
    0x3fefd9b0d3158574,
    0x3fefb5586cf9890f,
    0x3fef9301d0125b51,
    0x3fef72b83c7d517b,
    0x3fef54873168b9aa,
    0x3fef387a6e756238,
    0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715,
    0x3feef1a7373aa9cb,
    0x3feedea64c123422,
    0x3feece086061892d,
    0x3feebfdad5362a27,
    0x3feeb42b569d4f82,
    0x3feeab07dd485429,
    0x3feea47eb03a5585,
    0x3feea09e667f3bcd,
    0x3fee9f75e8ec5f74,
    0x3feea11473eb0187,
    0x3feea589994cce13,
    0x3feeace5422aa0db,
    0x3feeb737b0cdc5e5,
    0x3feec49182a3f090,
    0x3feed503b23e255d,
    0x3feee89f995ad3ad,
    0x3feeff76f2fb5e47,
    0x3fef199bdd85529c,
    0x3fef3720dcef9069,
    0x3fef5818dcfba487,
    0x3fef7c97337b9b5f,
    0x3fefa4afa2a490da,
    0x3fefd0765b6e4540,
];
/// The cubic's coefficients, over `r` in units of `ln2 / 32`.
const C: [f64; 3] = [
    f64::from_bits(4520605740625372052),
    f64::from_bits(4552787166160930035),
    f64::from_bits(4581900536177775318),
];
/// `32 / ln 2`.
const INV_LN2_N: f64 = f64::from_bits(4631694138158056190);
/// `1.5 * 2^52`: adding it rounds to an integer held in the low mantissa bits.
const SHIFT: f64 = 6755399441055744.0;
/// `ln(2^128)` and `ln(2^-150)`: above the first the answer is infinity, below the second zero.
const OVERFLOW: f32 = f32::from_bits(0x42b1_7217);
const UNDERFLOW: f32 = f32::from_bits(0xc2cf_f1b4);

/// `f32::exp` as the host computes it.
#[inline(always)]
pub fn expf(x: f32) -> f32 {
    if x > OVERFLOW {
        return f32::INFINITY;
    }
    if x < UNDERFLOW {
        return 0.0;
    }
    let xd = f64::from(x);
    let shifted = fma(INV_LN2_N, xd, SHIFT);
    let k = shifted.to_bits();
    let r = fma(INV_LN2_N, xd, -(shifted - SHIFT));
    let s = f64::from_bits(T[(k % 32) as usize].wrapping_add(k << 47));
    let y = fma(fma(C[0], r, C[1]), r * r, fma(C[2], r, 1.0));
    (y * s) as f32
}

/// `rivoli_core::num::sigmoid`, bit for bit.
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}
