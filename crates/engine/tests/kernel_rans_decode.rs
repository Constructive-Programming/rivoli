//! Wave32 11-bit tiled rANS (`RAN4`) decode on the device, scored byte-for-byte against the
//! CPU codec and the uncompressed input.
//!
//! `rans_decode` has no C twin — it is new in the rewrite — so `kernel_coverage.rs`'s
//! `ORACLE_VALIDATED` cites this suite as its oracle.
//!
//! Run on the device under `flock /var/run/sys-gpu.lock`, single-threaded (`--test-threads=1`).
#![cfg(feature = "rocm")]
#![allow(clippy::expect_used)]

use rivoli_artifact::rans::{
    RANS_RECORD_HEADER_BYTES, RANS_TILE_BYTES, RANS_TILE_META_BYTES, decode_block_into,
    encode_block, rans_tile_count,
};
use rivoli_backend::hip::launch_rans_decode;
use rivoli_engine::fetch::stream::rans_decode_record;

mod common;
use common::{assert_guards, back, dev, stream, time_on, zeros};

/// Byte offset of the `stream_u16s` section: the fixed header plus one metadata table per tile.
fn stream_offset(record: &[u8]) -> usize {
    let n_tiles = u32::from_le_bytes(record[8..12].try_into().expect("n_tiles")) as usize;
    RANS_RECORD_HEADER_BYTES + n_tiles * RANS_TILE_META_BYTES
}

/// One GPU decode of a record produced by the CPU encoder.
fn gpu_decode(record: &[u8], raw_len: usize) -> Vec<u8> {
    let src = dev(record);
    let mut dst = zeros(raw_len);
    let s = stream();
    // SAFETY: `src` holds the whole record, `dst` is `raw_len` bytes apart from it, and `back`
    // reads `dst` only after the device has finished.
    unsafe { rans_decode_record(src.ptr(), dst.ptr_mut(), raw_len, s.raw()) }
        .expect("rans_decode launch");
    back(&dst)
}

/// Encode on the CPU, decode on both CPU and GPU, and require byte-identity with `raw`.
fn assert_roundtrip(raw: &[u8], what: &str) {
    let record = encode_block(raw).expect("encode");
    let mut cpu = vec![0u8; raw.len()];
    decode_block_into(&record, &mut cpu).expect("cpu decode");
    assert_eq!(cpu.as_slice(), raw, "{what}: CPU decode mismatch");
    let got = gpu_decode(&record, raw.len());
    assert_eq!(got.as_slice(), raw, "{what}: GPU decode mismatch");
}

/// One LCG draw, returning the high 32 bits.
fn next_draw(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

/// Deterministic near-uniform bytes, so every symbol has a comparable frequency.
fn uniform_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed;
    (0..n).map(|_| (next_draw(&mut s) >> 8) as u8).collect()
}

/// Deterministic MXFP8-like skew: most bytes near zero, a small tail uniform.
fn skewed_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let r = next_draw(&mut s);
            match r % 100 {
                0..45 => 0x00,
                45..65 => 0x80,
                65..90 => r as u8 & 0x0f,
                _ => (r >> 8) as u8,
            }
        })
        .collect()
}

/// One quad up to a ragged wave split, including wave counts that are not multiples of four.
#[test]
fn small_blocks_match_cpu_and_input() {
    for quads in [1usize, 2, 3, 300, 301] {
        let raw = uniform_bytes(7 + quads as u64, quads * 128);
        assert_roundtrip(&raw, &format!("{quads} quads"));
    }
}

/// Multiple tiles: the second and third tiles rewrite the shared LUT and index past the first
/// tile's metadata.
#[test]
fn multi_tile_matches_cpu_and_input() {
    let raw = uniform_bytes(17, 600 * 1024);
    assert_roundtrip(&raw, "600 KiB across three tiles");
}

/// A realistic skewed routed-expert byte distribution at the 4 MiB scale.
#[test]
fn skewed_mxfp8_distribution_matches() {
    let raw = skewed_bytes(23, 4 * 1024 * 1024);
    assert_roundtrip(&raw, "4 MiB MXFP8-like skew");
}

/// A single-symbol tile has `freq == RANS_M` (2048, the whole 11-bit scale): the one frequency
/// that needs the decode table's 12-bit field to hold one more than 11 bits can, so decode must
/// take it as the full range rather than as an empty or truncated symbol.
#[test]
fn single_symbol_tiles_use_full_frequency() {
    for (what, sym) in [("zero", 0u8), ("nonzero", 0xA5)] {
        let raw = vec![sym; RANS_TILE_BYTES];
        assert_roundtrip(&raw, what);
    }
}

/// Every argument guard, by CODE. A refusal that fires for the wrong reason is not a refusal.
#[test]
fn launcher_guards_reject_malformed_geometry() {
    let src = dev(&[0u8; 16]);
    let mut dst = zeros(1024);
    let s = stream();
    // SAFETY: NOT unconditional. These rows are malformed on purpose (`src` is 16 bytes, `dst`
    // 1024), and they are safe only because the host-side guards this test exists to check refuse
    // every one before any launch. If a guard regresses, its row launches and the kernel reads
    // `src` and writes `dst` out of bounds.
    let mut fire = |raw_len, n_tiles| unsafe {
        launch_rans_decode(src.ptr(), dst.ptr_mut(), raw_len, n_tiles, s.raw())
    };
    assert_guards([
        (1001, "raw_len 0", fire(0, 1)),
        (1001, "raw_len not a multiple of 128", fire(300, 3)),
        (1001, "n_tiles 0", fire(128, 0)),
        (1002, "n_tiles below ceil", fire(128, 2)),
        (1002, "n_tiles above ceil", fire(300 * 128, 2)),
    ]);
}

/// Red proof: flipping one bit of the compressed stream changes the GPU output, so a decode
/// that ignored the stream (or a comparison that examined nothing) cannot pass.
#[test]
fn flipping_a_stream_bit_changes_the_decode() {
    let raw = uniform_bytes(31, 300 * 128);
    let mut flipped = encode_block(&raw).expect("encode");
    let off = stream_offset(&flipped);
    flipped[off + 1] ^= 0x08;
    let got = gpu_decode(&flipped, raw.len());
    assert_eq!(got.len(), raw.len());
    assert_ne!(
        got.as_slice(),
        raw,
        "a one-bit stream flip must change the output"
    );
}

/// Standalone GPU rANS throughput micro-benchmark on real Mini (8.21 MB) and Small (32.85 MB)
/// MXFP8 experts (HIP events, warmed up, byte-exact verified). Run explicitly with `--ignored`.
fn time_rans_iters(
    srcs: &[rivoli_engine::device::DeviceBuf],
    dst: &mut rivoli_engine::device::DeviceBuf,
    iters: usize,
    s: &rivoli_backend::Stream,
) -> f64 {
    let raw_len = dst.len();
    let t = time_on(s.raw(), || {
        for i in 0..iters {
            // SAFETY: every `srcs` entry holds the whole record, `dst` is its `raw_len` bytes, and
            // `time_on` syncs the device before returning.
            unsafe {
                rans_decode_record(srcs[i % srcs.len()].ptr(), dst.ptr_mut(), raw_len, s.raw())
            }
            .expect("bench");
        }
    });
    t.event_us / 1e3 / iters as f64
}

fn bench_one_expert(label: &str, path: &str, n_experts: usize) {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).expect("open expert layer");
    let raw_len = ((f.metadata().expect("stat").len() as usize) - 4096) / n_experts;
    let mut raw = vec![0u8; raw_len];
    f.seek(SeekFrom::Start(4096)).expect("seek");
    f.read_exact(&mut raw).expect("read expert");

    let record = encode_block(&raw).expect("encode");
    let n_tiles = rans_tile_count(raw_len);
    let srcs: Vec<_> = (0..8).map(|_| dev(&record)).collect();
    let mut dst = zeros(raw_len);
    let s = stream();

    let _ = time_rans_iters(&srcs[..1], &mut dst, 3, &s);
    assert_eq!(back(&dst).as_slice(), raw.as_slice(), "{label}: mismatch");

    let warm_ms = time_rans_iters(&srcs[..1], &mut dst, 32, &s);
    let cold_ms = time_rans_iters(&srcs, &mut dst, 32, &s);
    let ratio = record.len() as f64 / raw_len as f64 * 100.0;
    let warm_gbps = (raw_len as f64 / 1e9) / (warm_ms / 1e3);
    let cold_gbps = (raw_len as f64 / 1e9) / (cold_ms / 1e3);
    let eff_bw = ((raw_len + record.len()) as f64 / 1e9) / (cold_ms / 1e3);
    eprintln!(
        "BENCH {label}: raw={:.2} MB comp={:.2} MB ({ratio:.2}%) n_tiles={n_tiles} | \
         warm {warm_ms:.3} ms ({warm_gbps:.2} GB/s raw) | \
         cold {cold_ms:.3} ms ({cold_gbps:.2} GB/s raw, {eff_bw:.2} GB/s R+W DRAM) | BIT-EXACT",
        raw_len as f64 / 1e6,
        record.len() as f64 / 1e6,
    );
}

#[test]
#[ignore = "GPU throughput micro-benchmark; run explicitly with --ignored --nocapture"]
fn bench_real_mxfp8_experts() {
    bench_one_expert(
        "mini-L00-e0",
        "/var/cache/rivoli/scratch/mini-v1/L00.mxfp8",
        128,
    );
    bench_one_expert(
        "small-L00-e0",
        "/swarm/storage/ai/rivoli/inkling-2-small-mxfp8-art/L00.mxfp8",
        384,
    );
}
