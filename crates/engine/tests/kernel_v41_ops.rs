//! GPU oracle tests for V4.1's `engram_gate_f32` and `bf16_scale_inplace_f32` kernels.
//!
//! Run flocked: `flock /var/run/sys-gpu.lock -c 'CARGO_TARGET_DIR=... cargo test -p rivoli-engine --test kernel_v41_ops -- --test-threads=1 --nocapture'`

#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rivoli_backend::{
    NULL_STREAM, device_sync, launch_bf16_scale_inplace_f32, launch_engram_gate_f32,
};
use rivoli_core::num;
use rivoli_engine::device::{DeviceBuf, as_le_bytes};

fn cpu_engram_gate(h: &mut [f32], kv: &[f32], weight: &[f32], (hc, dim, eps): (usize, usize, f32)) {
    let value = &kv[hc * dim..];
    for c in 0..hc {
        let row = &h[c * dim..(c + 1) * dim];
        let key = &kv[c * dim..(c + 1) * dim];
        let mean = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>() / dim as f32;
        let rstd = (mean(row) + eps).sqrt().recip() * (mean(key) + eps).sqrt().recip();
        let dot: f32 = row
            .iter()
            .zip(key)
            .zip(&weight[c * dim..(c + 1) * dim])
            .map(|((h, k), w)| h * k * w)
            .sum::<f32>()
            * rstd
            * (dim as f32).powf(-0.5);
        let z = dot.abs().max(1e-6).sqrt().copysign(dot);
        let gate = 1.0 / (1.0 + (-z).exp());
        for (dst, v) in h[c * dim..(c + 1) * dim].iter_mut().zip(value) {
            *dst += gate * v;
        }
    }
}

fn synth(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 13 + 7) % 101) as f32 - 50.0) * 0.02)
        .collect()
}

fn read_f32_buf(buf: &DeviceBuf) -> Vec<f32> {
    rivoli_artifact::quant::read_f32(&buf.copy_out().expect("copy_out"))
}

#[test]
fn engram_gate_f32_matches_cpu_oracle() {
    let (rows, hc, dim, eps) = (3usize, 4usize, 512usize, 1e-6f32);
    let mut h_cpu = synth(rows * hc * dim, 1);
    let kv = synth(rows * (hc + 1) * dim, 2);
    let w = synth(hc * dim, 3);

    let mut h_dev = DeviceBuf::new(h_cpu.len() * 4).expect("alloc h");
    let mut kv_dev = DeviceBuf::new(kv.len() * 4).expect("alloc kv");
    let mut w_dev = DeviceBuf::new(w.len() * 4).expect("alloc w");
    h_dev.copy_in_at(0, as_le_bytes(&h_cpu)).expect("h2d h");
    kv_dev.copy_in_at(0, as_le_bytes(&kv)).expect("h2d kv");
    w_dev.copy_in_at(0, as_le_bytes(&w)).expect("h2d w");

    // SAFETY: buffers sized for `(rows, hc, dim)`, non-overlapping.
    unsafe {
        launch_engram_gate_f32(
            h_dev.ptr_mut().cast(),
            kv_dev.ptr().cast(),
            w_dev.ptr().cast(),
            rows,
            hc,
            dim,
            eps,
            NULL_STREAM,
        )
        .expect("launch_engram_gate_f32");
    }
    device_sync().expect("sync");
    let h_gpu = read_f32_buf(&h_dev);

    for t in 0..rows {
        cpu_engram_gate(
            &mut h_cpu[t * hc * dim..(t + 1) * hc * dim],
            &kv[t * (hc + 1) * dim..(t + 1) * (hc + 1) * dim],
            &w,
            (hc, dim, eps),
        );
    }
    let max_err = h_cpu
        .iter()
        .zip(&h_gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-5,
        "engram_gate_f32 max_err={max_err} exceeds 1e-5"
    );
    println!(
        "engram_gate_f32: {} outputs examined, max_err={max_err:.2e}",
        h_gpu.len()
    );
}

#[test]
fn bf16_scale_inplace_f32_is_bit_identical_to_cpu() {
    let n = 256usize;
    let scale = (128.0f32).powf(-0.5) * (64.0f32).powf(-0.5);
    let input = synth(n, 9);
    let mut dev = DeviceBuf::new(n * 4).expect("alloc x");
    dev.copy_in_at(0, as_le_bytes(&input)).expect("h2d x");

    // SAFETY: `dev` holds `n` f32 on primary.
    unsafe {
        launch_bf16_scale_inplace_f32(dev.ptr_mut().cast(), n, scale, NULL_STREAM)
            .expect("launch_bf16_scale_inplace_f32");
    }
    device_sync().expect("sync");
    let got = read_f32_buf(&dev);

    for (i, (&x, &g)) in input.iter().zip(&got).enumerate() {
        let r = num::bf16_to_f32(num::f32_to_bf16(x));
        let want = num::bf16_to_f32(num::f32_to_bf16(r * scale));
        assert_eq!(
            g.to_bits(),
            want.to_bits(),
            "bf16_scale_inplace_f32 mismatch at {i}: got {g} want {want}"
        );
    }
    println!("bf16_scale_inplace_f32: {n} outputs bit-identical");
}
