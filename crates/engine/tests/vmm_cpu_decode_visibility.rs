//! Device tripwire for CPU chunked-zstd decode into a `VmmBuf` slot being visible to a
//! consumer stream that was already waiting on the fetch timeline.
//!
//! The engine's compressed fetch path decodes on the reaper thread into the pool's host
//! mapping and then signals the slot's timeline on the fetch stream (`AsyncFetch::run_job`).
//! The consumer has already enqueued its `wait` and its kernels on its own stream. This test
//! reproduces that order at 64 alternating payloads into one REUSED `VmmBuf` slot: pre-enqueue
//! wait + fold, decode with 16 worker threads directly into the host mapping, signal, sync,
//! and assert the device fold matches the CPU fold for every iteration.
#![cfg(feature = "rocm")]
#![allow(clippy::expect_used)]

use rivoli_backend::{HashSpan, Stream, Timeline, launch_hash_rows};
use rivoli_engine::device::{DeviceBuf, VmmBuf};

mod common;

const SIZE: usize = 256 * 1024;
const CHUNKS: u8 = 16;
const ITERS: u64 = 64;

fn payload(seed: u8) -> Vec<u8> {
    let mut out = vec![0u8; SIZE];
    for (i, b) in out.iter_mut().enumerate() {
        match i % 1024 {
            0 => *b = seed.wrapping_add((i / 1024) as u8),
            1 => *b = seed,
            2 => *b = seed.wrapping_mul(3),
            _ => {}
        }
    }
    out
}

fn fold_bits(bytes: &[u8]) -> u64 {
    let words: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    rivoli_core::hash::xor_fold(&words)
}

#[test]
fn cpu_decode_into_vmm_is_visible_to_a_pre_enqueued_consumer() -> anyhow::Result<()> {
    let a = payload(0x11);
    let b = payload(0x5a);
    let records = [
        rivoli_artifact::zstd::compress_chunks(&a, CHUNKS, 1)?,
        rivoli_artifact::zstd::compress_chunks(&b, CHUNKS, 1)?,
    ];
    let want = [fold_bits(&a), fold_bits(&b)];

    let mut slot = VmmBuf::new(SIZE)?;
    let slot_dev = slot.ptr().cast::<f32>();
    let slot_host = slot.host_mut();
    let tl = Timeline::new()?;
    let consumer = Stream::new()?;
    let fetch = Stream::fetch()?;
    let mut acc = DeviceBuf::new(8)?;
    acc.copy_in_at(0, &[0u8; 8])?;

    for iter in 0..ITERS {
        let which = (iter % 2) as usize;
        // 1. PRE-ENQUEUE wait and verifying fold on the consumer stream, before any decode.
        tl.wait(consumer.raw(), iter + 1)?;
        // SAFETY: `slot` holds SIZE live device f32; `acc` one live device u64 zeroed before
        // the fold; `consumer` is live.
        unsafe {
            launch_hash_rows(
                slot_dev,
                HashSpan {
                    n: SIZE / 4,
                    stride: 1,
                    i_base: 0,
                },
                acc.ptr_mut().cast::<u64>(),
                consumer.raw(),
            )?;
        }
        // 2. CPU chunked-zstd decode, 16 workers writing directly into the VmmBuf host pointer.
        // SAFETY: `slot_host` owns SIZE writable bytes in `slot` and no device work runs until
        // the timeline signal below; `slot` outlives this slice.
        let dst = unsafe { std::slice::from_raw_parts_mut(slot_host, SIZE) };
        rivoli_artifact::zstd::decompress_chunks_into(&records[which], CHUNKS, dst)?;
        // 3. Signal on the fetch stream only after the CPU decode has returned.
        tl.signal(fetch.raw(), iter + 1)?;
        // 4. Join the consumer stream and read the fold back.
        let got = common::fold_back(&acc);
        assert_eq!(
            got, want[which],
            "iter {iter}: device fold {got:016x} != CPU fold {:016x} — CPU decode into a \
             reused VmmBuf slot was not visible to the waiting consumer stream",
            want[which]
        );
        acc.copy_in_at(0, &[0u8; 8])?;
    }
    Ok(())
}
