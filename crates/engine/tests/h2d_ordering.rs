//! The device tripwire for `DeviceBuf::copy_in_at`'s promise: a blocking pageable H2D
//! `hipMemcpy` has landed by the time it returns, so a kernel enqueued next on a
//! `hipStreamNonBlocking` stream reads the new bytes. `stage_batch` (`glm/mlp.rs`) relies on this
//! with no event. The citation is in `copy_in_at`'s doc; the full argument is in
//! `docs/investigations/rust-kernels.md` §5 "stage_batch ordering".
//!
//! **Check:** each iteration uploads fresh data, then (with no other sync) folds the destination
//! with `hash_rows` on a non-blocking stream. If the device fold differs from the host fold, the
//! kernel read bytes that had not landed yet.
//!
//! **Standing red proof, run every time:** the same loop, with the upload replaced by an
//! asynchronous copy on the null stream that waits behind a long null-stream kernel and is never
//! waited on, has to see stale reads at every size. Otherwise this check could not detect a
//! missing ordering, and its green would mean nothing.
//!
//! **The other direction** ([`overwritten_under_a_reader`]): a null-stream kernel that is still
//! queued when `copy_in_at` overwrites its input has to read the OLD bytes. Chunked prefill's
//! `run_expert_group` (`qwen/expert.rs`) relies on it: it reuses one index buffer for every
//! expert, with no join between one expert's scatter and the next expert's upload.
#![cfg(feature = "rocm")]
// A failed alloc, readback or stream creation in a device test should abort the test loudly;
// there is no caller to propagate it to.
#![allow(clippy::expect_used)]

use std::ffi::c_void;

use rivoli_backend::{NULL_STREAM, gpustream::HipStream, hiprt};
use rivoli_engine::device::{DeviceBuf, as_le_bytes};

mod common;
use common::{NullDelay, StaleRow, count_stale, fold_back, fold_differs, hash_fold, zeros};

/// Bytes per upload. The first three are the uploads `stage_batch` actually makes on GLM:
/// `wexpert` at one row (9 f32), and `descs` at nrow 1 and nrow 2 (9·48 and 17·48 bytes). All
/// three take the CLR's shader-copy path. After them come the edges of the CLR's other copy
/// paths, plus the size just past each edge (`rocsettings.cpp`, `rocblit.cpp`): up to 16 KiB a
/// staged shader copy, up to 64 KiB a staged SDMA copy, above that SDMA from the source pinned
/// in place.
const SIZES: [usize; 9] = [
    36,
    432,
    816,
    16 << 10,
    (16 << 10) + 4,
    64 << 10,
    (64 << 10) + 4,
    1 << 20,
    16 << 20,
];

/// Roughly how many bytes each size uploads in total, so small sizes get many iterations and
/// 16 MiB gets 16. The point is to keep the host fold affordable on the dev profile.
const BYTES_PER_SIZE: usize = 256 << 20;

/// Run `upload` then a `hash_rows` read on `stream`, over and over, and count the reads whose
/// device fold disagrees with the host fold.
fn stale_reads(
    bytes: usize,
    stream: &HipStream,
    mut upload: impl FnMut(&mut DeviceBuf, &[f32]),
) -> StaleRow {
    let n = bytes / 4;
    let examined = (BYTES_PER_SIZE / bytes).clamp(16, 256);
    let mut dst = DeviceBuf::new(bytes).expect("alloc dst");
    let mut out = zeros(8);
    let stale = count_stale(n, examined as u32, 0x5EED ^ bytes as u64, |src| {
        upload(&mut dst, src);
        // SAFETY: `dst` holds `n` f32 and `out` stays zeroed between calls; `stream` is live.
        unsafe { fold_differs(dst.ptr(), src, &mut out, stream.raw()) }
    });
    StaleRow::report(bytes, stale, examined)
}

/// The engine's MoE streams come from this same constructor: non-blocking, so they are not
/// ordered against the null stream.
fn reader_stream() -> HipStream {
    HipStream::miss().expect("non-blocking stream")
}

/// The tripwire: a blocking pageable `copy_in_at` is always visible to the next kernel on a
/// non-blocking stream. If this goes red, `stage_batch`'s uploads need an event that both MoE
/// streams wait on.
#[test]
fn blocking_pageable_upload_lands_before_a_nonblocking_reader() {
    let stream = reader_stream();
    let stale: Vec<StaleRow> = SIZES
        .iter()
        .map(|&b| {
            stale_reads(b, &stream, |dst, src| {
                dst.copy_in_at(0, as_le_bytes(src)).expect("copy_in_at")
            })
        })
        .filter(|row| row.stale > 0)
        .collect();
    assert!(
        stale.is_empty(),
        "a blocking pageable hipMemcpy was NOT visible to the next non-blocking-stream kernel: \
         {stale:?}"
    );
}

/// A `hipHostMalloc` buffer, freed on drop. The red arm copies from it because only a copy
/// from pinned memory is guaranteed to still be in flight when `hipMemcpyAsync` returns.
struct Pinned(*mut c_void);

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `rivoli_pinned_alloc` and is freed once, here.
        unsafe { hiprt::rivoli_pinned_free(self.0) };
    }
}

/// The standing red proof: remove the ordering and this check MUST see stale reads, at every
/// size. The planted upload is a delay kernel and then a `hipMemcpyAsync` from pinned memory,
/// both on the null stream, with no wait. The null stream does not order against the reader's
/// non-blocking stream.
#[test]
fn async_upload_without_a_wait_is_seen_stale() {
    let stream = reader_stream();
    let mut delay = NullDelay::new();
    let blind: Vec<StaleRow> = SIZES
        .iter()
        .map(|&bytes| {
            let pinned = Pinned(hiprt::rivoli_pinned_alloc(bytes as u64));
            assert!(!pinned.0.is_null(), "hipHostMalloc({bytes}) failed");
            stale_reads(bytes, &stream, |dst, src| {
                // SAFETY: `pinned` holds `bytes` host bytes and `src` is exactly `bytes` long;
                // the device is joined (`back`) before `pinned` is written again.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), pinned.0.cast(), bytes)
                };
                delay.queue();
                // SAFETY: `dst` owns `bytes` device bytes and `pinned` `bytes` pinned bytes;
                // both stay alive past the join in `back`.
                let rc = unsafe {
                    hiprt::rivoli_memcpy_h2d_async(
                        dst.ptr_mut().cast(),
                        pinned.0,
                        bytes as u64,
                        rivoli_backend::NULL_STREAM,
                    )
                };
                assert_eq!(rc, 0, "hipMemcpyAsync");
            })
        })
        .filter(|row| row.stale == 0)
        .collect();
    assert!(
        blind.is_empty(),
        "with no ordering, these sizes saw NO stale read, so the tripwire beside this test cannot \
         detect a missing ordering at them: {blind:?}"
    );
}

/// Bytes per overwrite: a one-row and a 54-row group of `(u32, u32)` index pairs, the edge of the
/// CLR's shader-copy path and just past it, and a full 4096-row group.
const OVERWRITES: [usize; 5] = [8, 432, 16 << 10, (16 << 10) + 4, 32 << 10];

/// Per size: queue a delay and then a fold of `dst` on `stream`, overwrite `dst` with
/// `copy_in_at` at once, and count the folds that did not see the bytes from before the overwrite.
fn overwritten_under_a_reader(stream: *mut c_void) -> Vec<StaleRow> {
    const ITERS: u32 = 64;
    let mut delay = NullDelay::new();
    let mut out = zeros(8);
    OVERWRITES
        .iter()
        .map(|&bytes| {
            let mut dst = DeviceBuf::new(bytes).expect("alloc dst");
            let next = vec![0xA5u8; bytes];
            let lost = count_stale(bytes / 4, ITERS, 0x0E44 ^ bytes as u64, |want| {
                dst.copy_in_at(0, as_le_bytes(want)).expect("first tenant");
                // SAFETY: `stream` is live or null; `dst` holds `want.len()` f32 and `out` a
                // zeroed u64, and both outlive the join in `fold_back`.
                unsafe {
                    delay.queue_on(stream);
                    hash_fold(dst.ptr().cast(), want.len(), out.ptr_mut().cast(), stream);
                }
                dst.copy_in_at(0, &next).expect("the overwrite");
                let lost = fold_back(&out) != rivoli_core::hash::xor_fold(want);
                out.copy_in_at(0, &[0u8; 8]).expect("re-zero the fold");
                lost
            });
            StaleRow::report(bytes, lost, ITERS as usize)
        })
        .collect()
}

/// If this goes red, `run_expert_group` needs one upload of every group's pairs per chunk, or a
/// join per group.
#[test]
fn an_overwrite_waits_for_a_queued_null_stream_reader() {
    let rows = overwritten_under_a_reader(NULL_STREAM);
    assert!(rows.iter().all(|r| r.stale == 0), "{rows:?}");
}

/// The standing red proof: a reader on a non-blocking stream is not ordered against the copy, so
/// the same overwrite MUST destroy its input at every size, on nearly every iteration: one lost
/// read could be a slow first launch, with the delay already over in the other iterations.
/// Measured 2026-12-23: 64 of 64 at every size.
#[test]
fn an_overwrite_overtakes_a_queued_reader_on_another_stream() {
    let stream = reader_stream();
    let rows = overwritten_under_a_reader(stream.raw());
    assert!(
        rows.iter().all(|r| r.stale * 10 >= r.examined * 9),
        "a size below nine in ten cannot detect a missing order: {rows:?}"
    );
}
