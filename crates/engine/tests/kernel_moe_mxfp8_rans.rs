//! GPU oracle + bit-identity suite for the fused on-the-fly Wave32 11-bit 4-state-ILP rANS
//! + MXFP8 MoE pair (`launch_moe_expert_range_mxfp8_rans_situ`).
//!
//! Scores the fused kernel BIT-FOR-BIT (`acc: Vec<u64>` and `h: Vec<f32>` exact bit equality)
//! against the shipped unfused `launch_moe_expert_range_mxfp8_situ` across Mini-shaped,
//! Small-shaped, and multi-expert offset-range geometries, plus guard-code refusals (1001,
//! 1002, 1003, 1004, 1006) and a latency micro-benchmark (`#[ignore]`).
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use rivoli_artifact::quant::{mxfp8_expert_bytes, mxfp8_slot_offsets};
use rivoli_artifact::rans::{RANS_TILE_BYTES, encode_block};
use rivoli_artifact::rans_mxfp8::encode_mxfp8_expert;
use rivoli_backend::hip::{
    ExpertDescF4, SituRangeLaunch, device_sync, launch_moe_expert_range_mxfp8_rans_situ,
    launch_moe_expert_range_mxfp8_situ, launch_rans_decode,
};
use std::ptr::null_mut;
use std::time::Instant;

mod common;

use common::moe::f4_descs;
use common::{DeviceBuf, dev, f32b};

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }
    fn f32_sym(&mut self) -> f32 {
        (self.next_u32() as f64 / u32::MAX as f64) as f32 * 2.0 - 1.0
    }
}

fn fill_spans(buf: &mut [u8], spans: [(usize, usize); 3], mut draw: impl FnMut() -> u8) {
    for (start, len) in spans {
        for b in &mut buf[start..start + len] {
            *b = draw();
        }
    }
}

/// Build one synthetic MXFP8 expert raw block (realistic e4m3 codes + ue8m0 scales).
fn make_raw_expert(rng: &mut Rng, hidden: usize, inter: usize) -> Vec<u8> {
    let raw_len = mxfp8_expert_bytes(hidden, inter);
    let off = mxfp8_slot_offsets(hidden, inter);
    let mut raw = vec![0u8; raw_len];
    let (gp, gs) = (inter * hidden, inter * (hidden / 32));
    let (dp, ds) = (hidden * inter, hidden * (inter / 32));
    fill_spans(&mut raw, [(off[0], gp), (off[2], gp), (off[4], dp)], || {
        let v = rng.next_u32();
        ((v & 0x1F) + ((v >> 8) & 0x1F)) as u8
    });
    fill_spans(&mut raw, [(off[1], gs), (off[3], gs), (off[5], ds)], || {
        0x70 + (rng.next_u32() % 15) as u8
    });
    raw
}

fn raw_descs_buf(bufs: &[DeviceBuf], off: &[usize; 6]) -> DeviceBuf {
    f4_descs(bufs.len(), |e, slot| unsafe {
        bufs[e].ptr().add(off[slot])
    })
}

fn fmx8_descs_buf(bufs: &[DeviceBuf]) -> DeviceBuf {
    f4_descs(bufs.len(), |e, slot| {
        if slot == 0 {
            bufs[e].ptr()
        } else {
            std::ptr::null()
        }
    })
}

fn zero_buf(bytes: usize) -> DeviceBuf {
    dev(&vec![0u8; bytes])
}

fn read_bytes(buf: &DeviceBuf, nbytes: usize) -> Vec<u8> {
    let mut raw = buf.copy_out().unwrap();
    raw.truncate(nbytes);
    raw
}

struct RangeRun<'a> {
    d_x: &'a DeviceBuf,
    d_descs: &'a DeviceBuf,
    d_w: &'a DeviceBuf,
    d_h: &'a DeviceBuf,
    d_acc: &'a DeviceBuf,
    dims: (usize, usize),
    span: (usize, usize, usize),
    betas: (f32, f32),
}

fn run_range(launch: SituRangeLaunch, r: &RangeRun<'_>) {
    unsafe {
        launch(
            r.d_x.ptr() as *const f32,
            r.dims.0,
            r.dims.1,
            r.span.1,
            r.span.2,
            r.span.0,
            r.d_descs.ptr() as *const ExpertDescF4,
            r.d_w.ptr() as *const f32,
            r.betas.0,
            r.betas.1,
            r.d_h.ptr() as *mut f32,
            r.d_acc.ptr() as *mut u64,
            1,
            null_mut(),
        )
        .unwrap();
    }
}

fn time_loop(iters: usize, mut body: impl FnMut()) -> f64 {
    for _ in 0..3 {
        body();
    }
    device_sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        body();
    }
    device_sync().unwrap();
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

fn assert_bit_exact_range(
    seed: u64,
    (hidden, inter): (usize, usize),
    (n_desc, e_start, e_count): (usize, usize, usize),
    weights: &[f32],
) {
    let mut rng = Rng(seed);
    let off = mxfp8_slot_offsets(hidden, inter);
    let x_host: Vec<f32> = (0..hidden).map(|_| rng.f32_sym()).collect();
    let d_x = dev(&f32b(&x_host));

    let mut raw_bufs = Vec::with_capacity(n_desc);
    let mut enc_bufs = Vec::with_capacity(n_desc);
    for _ in 0..n_desc {
        let raw = make_raw_expert(&mut rng, hidden, inter);
        let enc = encode_mxfp8_expert(&raw, hidden, inter).unwrap();
        if hidden >= 1024 {
            assert!(enc.len() < raw.len());
        }
        raw_bufs.push(dev(&raw));
        enc_bufs.push(dev(&enc));
    }

    let d_raw_descs = raw_descs_buf(&raw_bufs, &off);
    let d_enc_descs = fmx8_descs_buf(&enc_bufs);
    let d_w = dev(&f32b(weights));
    let d_h_ref = zero_buf(n_desc * inter * 4);
    let d_acc_ref = zero_buf(hidden * 8);
    let d_h_got = zero_buf(n_desc * inter * 4);
    let d_acc_got = zero_buf(hidden * 8);

    for (launch, descs, d_h, d_acc) in [
        (
            launch_moe_expert_range_mxfp8_situ as SituRangeLaunch,
            &d_raw_descs,
            &d_h_ref,
            &d_acc_ref,
        ),
        (
            launch_moe_expert_range_mxfp8_rans_situ as SituRangeLaunch,
            &d_enc_descs,
            &d_h_got,
            &d_acc_got,
        ),
    ] {
        run_range(
            launch,
            &RangeRun {
                d_x: &d_x,
                d_descs: descs,
                d_w: &d_w,
                d_h,
                d_acc,
                dims: (hidden, inter),
                span: (n_desc, e_start, e_count),
                betas: (2.0, 3.0),
            },
        );
    }
    device_sync().unwrap();

    assert_eq!(
        read_bytes(&d_h_got, n_desc * inter * 4),
        read_bytes(&d_h_ref, n_desc * inter * 4),
        "pass-1 h mismatch ({hidden},{inter})"
    );
    assert_eq!(
        read_bytes(&d_acc_got, hidden * 8),
        read_bytes(&d_acc_ref, hidden * 8),
        "pass-2 acc mismatch ({hidden},{inter})"
    );
    drop((raw_bufs, enc_bufs));
}

#[test]
fn fused_mxfp8_rans_is_bit_exact_on_chunk16_and_dword_geometries() {
    assert_bit_exact_range(1, (512, 256), (2, 0, 2), &[0.65, 0.35]);
    assert_bit_exact_range(2, (640, 384), (3, 1, 2), &[0.9, 0.45, 0.0]);
    assert_bit_exact_range(3, (2304, 1152), (3, 1, 2), &[0.5, 0.72, 0.28]);
}

#[test]
fn fused_mxfp8_rans_guards_refuse_invalid_args() {
    let p_f32 = 16usize as *const f32;
    let p_mut = 16usize as *mut f32;
    let p_u64 = 16usize as *mut u64;
    let p_desc = 16usize as *const ExpertDescF4;
    let call = |h, i, es, ec, nd, b1, b2, nr| unsafe {
        launch_moe_expert_range_mxfp8_rans_situ(
            p_f32,
            h,
            i,
            es,
            ec,
            nd,
            p_desc,
            p_f32,
            b1,
            b2,
            p_mut,
            p_u64,
            nr,
            null_mut(),
        )
    };
    let cases = [
        (call(512, 256, 0, 0, 1, 2.0, 2.0, 1), "1001"),
        (call(160, 256, 0, 1, 1, 2.0, 2.0, 1), "1002"),
        (call(512, 256, 0, 1, 1, 2.0, 2.0, 2), "1003"),
        (call(512, 256, 1, 2, 2, 2.0, 2.0, 1), "1004"),
        (call(512, 256, 0, 1, 1, 0.0, 2.0, 1), "1006"),
        (call(512, 256, 0, 1, 1, 2.0, f32::NAN, 1), "1006"),
    ];
    for (res, want) in cases {
        assert!(
            format!("{res:?}").contains(want),
            "expected {want}, got {res:?}"
        );
    }
}

fn decode_unfused_batch(ran3_bufs: &[DeviceBuf], sc_bufs: &[DeviceBuf], raw_len: usize) {
    let n_tiles = raw_len.div_ceil(RANS_TILE_BYTES);
    for (src, dst) in ran3_bufs.iter().zip(sc_bufs) {
        unsafe {
            launch_rans_decode(
                src.ptr(),
                dst.ptr() as *mut u8,
                raw_len,
                n_tiles,
                null_mut(),
            )
            .unwrap();
        }
    }
}

fn bench_one_shape(label: &str, (hidden, inter): (usize, usize), n_exp: usize) {
    let mut rng = Rng(42 + hidden as u64);
    let off = mxfp8_slot_offsets(hidden, inter);
    let raw_len = mxfp8_expert_bytes(hidden, inter);
    let d_x = dev(&f32b(
        &(0..hidden).map(|_| rng.f32_sym()).collect::<Vec<_>>(),
    ));
    let d_w = dev(&f32b(&vec![0.25f32; n_exp]));
    let raw = make_raw_expert(&mut rng, hidden, inter);
    let (ran3, fmx8) = (
        encode_block(&raw).unwrap(),
        encode_mxfp8_expert(&raw, hidden, inter).unwrap(),
    );
    let raw_bufs: Vec<DeviceBuf> = (0..n_exp).map(|_| dev(&raw)).collect();
    let ran3_bufs: Vec<DeviceBuf> = (0..n_exp).map(|_| dev(&ran3)).collect();
    let fmx8_bufs: Vec<DeviceBuf> = (0..n_exp).map(|_| dev(&fmx8)).collect();
    let sc_bufs: Vec<DeviceBuf> = (0..n_exp).map(|_| zero_buf(raw_len)).collect();
    let (d_raw_descs, d_sc_descs, d_fmx8_descs) = (
        raw_descs_buf(&raw_bufs, &off),
        raw_descs_buf(&sc_bufs, &off),
        fmx8_descs_buf(&fmx8_bufs),
    );
    let (d_h, d_acc) = (zero_buf(n_exp * inter * 4), zero_buf(hidden * 8));
    let mk_run = |descs| RangeRun {
        d_x: &d_x,
        d_descs: descs,
        d_w: &d_w,
        d_h: &d_h,
        d_acc: &d_acc,
        dims: (hidden, inter),
        span: (n_exp, 0, n_exp),
        betas: (2.0, 3.0),
    };
    let (r_raw, r_sc, r_fmx8) = (
        mk_run(&d_raw_descs),
        mk_run(&d_sc_descs),
        mk_run(&d_fmx8_descs),
    );
    let raw_us = time_loop(20, || run_range(launch_moe_expert_range_mxfp8_situ, &r_raw));
    let unfused_us = time_loop(20, || {
        decode_unfused_batch(&ran3_bufs, &sc_bufs, raw_len);
        run_range(launch_moe_expert_range_mxfp8_situ, &r_sc);
    });
    let fused_us = time_loop(20, || {
        run_range(launch_moe_expert_range_mxfp8_rans_situ, &r_fmx8);
    });
    let gb = (n_exp * raw_len) as f64 / 1e9;
    println!(
        "{label}: raw={raw_us:.1} us ({:.1} GB/s) | unfused_v3={unfused_us:.1} us ({:.1} GB/s) | fused_v4={fused_us:.1} us ({:.1} GB/s) | vs_v3={:.2}x, vs_raw={:.2}x",
        gb / (raw_us * 1e-6),
        gb / (unfused_us * 1e-6),
        gb / (fused_us * 1e-6),
        unfused_us / fused_us,
        raw_us / fused_us,
    );
}

/// Latency micro-benchmark comparing raw v1, unfused v3, and fused v4 on Mini and Small shapes.
#[test]
#[ignore]
fn bench_fused_mxfp8_rans_vs_unfused_and_raw() {
    for (label, dims, n_exp) in [
        ("Mini-1exp (2304x1152)", (2304, 1152), 1),
        ("Mini-8exp (2304x1152)", (2304, 1152), 8),
        ("Small-1exp (4608x2304)", (4608, 2304), 1),
        ("Small-8exp (4608x2304)", (4608, 2304), 8),
    ] {
        bench_one_shape(label, dims, n_exp);
    }
}
