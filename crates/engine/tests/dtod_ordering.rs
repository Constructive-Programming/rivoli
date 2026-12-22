//! The device proof for the relocation join. V4.1 window 13 found a relocated expert's scale head
//! replaced by the head of the expert decoded into the slot it vacated
//! (`docs/investigations/v41-determinism.md`); the reading is that the relocation's null-stream
//! `hipMemcpy` (device to device) had not run when it returned, so the new tenant's write to the
//! SOURCE from a `hipStreamNonBlocking` stream reached the destination too.
//!
//! **Shape, as production:** two slots of one `VmmBuf` (the pool's memory type). The source is
//! copied to the destination with null-stream work queued ahead (in the engine, the layer's own
//! kernels; here a [`NullDelay`]), then the new tenant's scale head is written to the source on
//! the fetch stream, and the destination is folded against the bytes the source held before.
//!
//! **Three arms, all standing.** Clobbered on some iteration (red): the relocation as it was
//! (`hipMemcpy`, no join), which tests window 13's reading directly, and the relocation as it is
//! with the join removed (`memcpy_dtod_async` on the null stream), which is the plant. Never
//! clobbered (green): the relocation as it is, joined with `device_sync`. What this does NOT gate
//! is that `RoutedPool::admit_misses` makes the join; deleting it there leaves this file green,
//! and only `tests/determinism-v41.sh` is predicted to redden. If the `hipMemcpy` arm stays
//! green, the inferred cause is falsified, not merely unproven.
//!
//! `ITERS` is unmeasured: nothing has run this file yet.
#![cfg(feature = "rocm")]
// A failed alloc, readback or stream creation in a device test should abort the test loudly;
// there is no caller to propagate it to.
#![allow(clippy::expect_used)]

use rivoli_backend::{NULL_STREAM, device_sync, gpustream::HipStream, hiprt, memcpy_dtod_async};
use rivoli_engine::device::{VmmBuf, as_le_bytes};

mod common;
use common::rans::RAW_PER_EXPERT;
use common::{NullDelay, StaleRow, count_stale, dev, fold_differs, zeros};

/// The V4.1-1214 snapshot's routed pool slot stride, the bytes one relocation copies (the pool's
/// open line, "18800640B/slot", in window 13's arm logs).
const STRIDE: usize = 18_800_640;
/// Copies per arm, unmeasured. Each builds and XOR-folds a 4.7M-f32 pattern on the host, so the
/// dev profile keeps this small.
const ITERS: u32 = 16;

/// One way to relocate `STRIDE` bytes from `src` to `dst`.
///
/// # Safety
/// `dst` and `src` are distinct live `STRIDE`-byte device regions, untouched by the host until
/// the caller joins the device.
type Relocate = unsafe fn(*mut u8, *const u8);

/// The relocation as it was before 2026-12-22.
unsafe fn hip_memcpy(dst: *mut u8, src: *const u8) {
    // SAFETY: the `Relocate` contract.
    let rc = unsafe { hiprt::rivoli_memcpy_dtod(dst, src, STRIDE) };
    assert_eq!(rc, 0, "hipMemcpy");
}

/// The relocation as `RoutedPool::relocate` enqueues it, without `admit_misses`'s join.
unsafe fn null_stream_copy(dst: *mut u8, src: *const u8) {
    // SAFETY: the `Relocate` contract.
    unsafe { memcpy_dtod_async(dst, src, STRIDE, NULL_STREAM) }.expect("memcpy_dtod_async");
}

/// The relocation as `RoutedPool` does it: the copy, then the join.
unsafe fn joined_copy(dst: *mut u8, src: *const u8) {
    // SAFETY: the `Relocate` contract.
    unsafe { null_stream_copy(dst, src) };
    device_sync().expect("the join");
}

/// Relocate a fresh source slot with `relocate` `ITERS` times, then write the new tenant's head
/// over the source from the fetch stream. Counts the destinations that differ from the source's
/// pre-copy bytes.
fn clobbered(relocate: Relocate) -> StaleRow {
    let fetch = HipStream::fetch().expect("non-blocking fetch stream");
    let tenant = dev(&vec![0xA5u8; RAW_PER_EXPERT]);
    let mut delay = NullDelay::new();
    let mut out = zeros(8);
    // Slot 0 is the source, slot 1 the destination.
    let mut pool = VmmBuf::new(2 * STRIDE).expect("two pool slots");
    let stale = count_stale(STRIDE / 4, ITERS, 0x0D2D, |want| {
        pool.write_at(0, as_le_bytes(want))
            .expect("fill the source");
        let src = pool.ptr_mut();
        // SAFETY: `pool` is 2 * STRIDE bytes, so both slots are in bounds and distinct; the
        // host touches neither again before `fold_differs` joins the whole device. The source
        // slot holds STRIDE >= RAW_PER_EXPERT bytes for the tenant write, `tenant` lives past
        // the join, and `out` stays zeroed between calls.
        unsafe {
            let dst = src.add(STRIDE);
            delay.queue();
            relocate(dst, src);
            memcpy_dtod_async(src, tenant.ptr(), RAW_PER_EXPERT, fetch.raw())
                .expect("tenant write");
            fold_differs(dst, want, &mut out, NULL_STREAM)
        }
    });
    StaleRow::report(STRIDE, stale, ITERS as usize)
}

/// The fix: with the join, the destination always holds the source's pre-copy bytes.
#[test]
fn joined_relocation_survives_a_tenant_write() {
    let row = clobbered(joined_copy);
    assert_eq!(row.stale, 0, "the join did not retire the copy: {row:?}");
}

/// Assert the standing red arm `name` saw at least one clobbered destination. If one stops going
/// red, the joined arm proves nothing on this device against that copy.
fn assert_red(name: &str, relocate: Relocate) {
    let row = clobbered(relocate);
    assert!(
        row.stale > 0,
        "{name} was never clobbered without a join, so the joined arm cannot detect a missing \
         one: {row:?}"
    );
}

/// Window 13's reading: the old relocation's `hipMemcpy` returns before its copy has run.
#[test]
fn unjoined_hip_memcpy_is_clobbered() {
    assert_red("hipMemcpy", hip_memcpy);
}

/// The plant: today's relocation copy with `admit_misses`'s join removed.
#[test]
fn unjoined_null_stream_copy_is_clobbered() {
    assert_red("memcpy_dtod_async on the null stream", null_stream_copy);
}
