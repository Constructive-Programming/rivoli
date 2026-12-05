//! The device tripwire for `VmmBuf::write_at`'s promise as the Inkling MoE uses it: host stores
//! OVER bytes a kernel read one launch earlier reach the next launch on this thread, with no
//! runtime call between the stores and that launch. `MxFp8MoeScratch::tables` relies on it once
//! per layer (`inkling/moe_mxfp8.rs`, `stage_moe8`), since 2026-12-01 replaced two blocking
//! `hipMemcpy` H2D per layer with host stores (`docs/investigations/loom-hrx.md`, "Step A").
//!
//! **Why the probe behind `VmmBuf::ptr_mut`'s ordering note is not enough** (correctness review,
//! 2026-12-01): it covered a buffer written once. A rewrite can fail in a way a first write
//! cannot — a stale line of the OLD table left in the GPU's L2 by the previous reader, read
//! again by the next one. That fails as a wrong number, not a fault.
//!
//! **Check, in production order:** each iteration stores a fresh table (every word differs from
//! the previous iteration's), launches a `hash_rows` fold of it on the reader stream, then joins
//! and reads the fold back — the engine's own order: publish, launch, router readback. The fold
//! ACCUMULATES on the device (XOR) and the host keeps the matching running value, so nothing
//! zeroes the destination between iterations; a zeroing `hipMemcpy` there would be a runtime call
//! between the stores and the launch that production does not make, and could mask exactly the
//! staleness this looks for.
//!
//! **Standing red proof, run every time:** the same loop with the store made only on the first
//! iteration must see a stale read on every later one, at every size and on both streams.
//! Otherwise this check could not see an invisible store, and its green would mean nothing.
#![cfg(feature = "rocm")]
// A failed alloc, readback or stream creation in a device test should abort the test loudly;
// there is no caller to propagate it to.
#![allow(clippy::expect_used)]

use rivoli_backend::gpustream::HipStream;
use rivoli_engine::device::{VmmBuf, as_le_bytes};

mod common;
use common::{StaleRow, fold_back, hash_fold};

/// Table sizes in bytes. The first two are the Inkling tables at `top_k = 8`: the weights
/// (8 f32) and the descriptors (8 × 48 B). The rest step past them to a page and past a page, so
/// a size-dependent cache behaviour has room to show.
const SIZES: [usize; 5] = [32, 384, 4096, 4100, 64 << 10];

/// Iterations per size: each one is a rewrite of bytes the previous iteration's kernel read.
const ITERATIONS: u32 = 256;

/// Store a fresh table (or not, per `store`), fold it on `stream`, join, compare — over and over.
fn stale_rewrites(bytes: usize, stream: *mut std::ffi::c_void, store: fn(u32) -> bool) -> StaleRow {
    let n = bytes / 4;
    let mut table = VmmBuf::new(bytes).expect("alloc table");
    let mut out = common::zeros(8);
    let mut r = common::Lcg(0x0B5E ^ bytes as u64);
    let base: Vec<u32> = (0..n).map(|_| r.f().to_bits()).collect();
    // The device fold starts at the zero `zeros` gave it; the host mirrors it.
    let mut want = 0u64;
    let mut stale = 0;
    for it in 0..ITERATIONS {
        let src: Vec<f32> = base.iter().map(|&b| f32::from_bits(b ^ (it + 1))).collect();
        if store(it) {
            table.write_at(0, as_le_bytes(&src)).expect("write_at");
        }
        // SAFETY: `table` holds `n` f32 and `out` one u64; `back` joins the device before either
        // is touched again; `stream` is live or null.
        unsafe {
            hash_fold(
                table.ptr() as *const f32,
                n,
                out.ptr_mut() as *mut u64,
                stream,
            )
        };
        let got = fold_back(&out);
        want ^= rivoli_core::hash::xor_fold(&src);
        if got != want {
            stale += 1;
            // Resynchronise, so one stale read counts once rather than poisoning every later
            // comparison.
            want = got;
        }
    }
    StaleRow::report(bytes, stale, ITERATIONS as usize)
}

/// Both reader streams the MoE launches on: the null stream (resident-only layers) and a
/// non-blocking one, from the constructor the engine's compute/miss streams use (split layers).
fn each_stream(store: fn(u32) -> bool) -> Vec<(&'static str, StaleRow)> {
    let miss = HipStream::miss().expect("non-blocking stream");
    let streams = [
        ("null", rivoli_backend::NULL_STREAM),
        ("non-blocking", miss.raw()),
    ];
    streams
        .iter()
        .flat_map(|&(name, s)| {
            SIZES
                .iter()
                .map(move |&b| (name, stale_rewrites(b, s, store)))
        })
        .collect()
}

/// The tripwire. If this goes red, `stage_moe8` needs a runtime call that orders its host stores
/// — or back to `copy_in_at`.
#[test]
fn host_stores_over_a_just_read_vmm_table_reach_the_next_launch() {
    let stale: Vec<_> = each_stream(|_| true)
        .into_iter()
        .filter(|(_, row)| row.stale > 0)
        .collect();
    assert!(
        stale.is_empty(),
        "a host store over a VmmBuf table the previous kernel read was NOT visible to the next \
         launch: {stale:?}"
    );
}

/// The standing red proof: store only on iteration 0, and every later iteration must read stale.
#[test]
fn a_store_that_never_happens_is_seen_stale() {
    let blind: Vec<_> = each_stream(|it| it == 0)
        .into_iter()
        .filter(|(_, row)| row.stale != row.examined - 1)
        .collect();
    assert!(
        blind.is_empty(),
        "with the store skipped after iteration 0, these cells did not read stale on every later \
         iteration, so the tripwire beside this test could not see an invisible store: {blind:?}"
    );
}
