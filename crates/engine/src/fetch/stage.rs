//! The staging operations' HIP FFI: allocate/free the pinned host arena, move one staged
//! read into its pool slot, and the investigation's touch-region read. Split out of
//! `stream.rs` 2026-08-19 when that file crossed its line cap; nothing here knows what a
//! [`super::stream::Streamer`] is, and with the Vulkan backend retired there is exactly one
//! implementation.
//!
//! Nothing else in `stream.rs` is backend-specific; this file is the whole of what is.

use std::ffi::c_void;

/// async.hip's four staging entry points, direct FFI since 2026-11-18 — same names, same
/// return convention (`rivoli_backend::hiprt` carries both and the touch-region record).
use rivoli_backend::hiprt as ffi;

/// A HIP-PINNED host arena, which is what makes the copy below a DMA rather than a
/// staged CPU memcpy, and `mlock`ed. Null on failure.
///
/// **Why `mlock`:** on this APU the arena is host memory the GPU driver tracks by address
/// without pinning it, so when kernel compaction migrates one of its pages, KFD suspends EVERY
/// queue of the process on both GPUs and revalidates before restoring them: 0.15–2.9 s each,
/// every one of 70 measured evictions starting inside a page-migration burst (against 19–39%
/// of random 250 ms windows). With `vm.compact_unevictable_allowed = 0` compaction skips
/// mlocked pages. Measured 2026-12-09, V4.1 + DSpark bench, seven arms each way, witnesses
/// clean, ids identical: decode eviction mean ~300 → ~35 ms per run, prefill ~910 → ~110 ms
/// (`evicted_ms` from `/sys/class/kfd/kfd/proc/<pid>/stats_*`). Without that sysctl, or past
/// `RLIMIT_MEMLOCK`, the lock buys nothing or fails; a failure is logged, never fatal — the
/// arena still works, it is only exposed to the stall again.
pub fn alloc(bytes: usize) -> *mut u8 {
    let p = ffi::rivoli_pinned_alloc(bytes as u64);
    if !p.is_null() {
        mlock_arena(p, bytes);
    }
    p as *mut u8
}

/// A CACHEABLE aligned host arena for CPU-read bounce modes — ordinary `std::alloc` RAM,
/// NOT HIP-pinned — `mlock`ed like [`alloc`] and null on an invalid layout or OOM.
///
/// `O_DIRECT` still DMAs into it normally and CPU zstd workers read it at full cacheable
/// LPDDR5 bandwidth, but it must never be handed to `hipMemcpyAsync` or a GPU kernel: the
/// raw fallback copies it on the CPU, and `corruption-probe`'s bounce fold is skipped.
pub fn alloc_host_cacheable(bytes: usize, align: usize) -> *mut u8 {
    let Ok(layout) = std::alloc::Layout::from_size_align(bytes, align) else {
        return std::ptr::null_mut();
    };
    // `std::alloc::alloc` requires a non-zero-size layout; an empty arena is a failed one.
    if bytes == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: `layout` came from `Layout` with a non-zero size and valid alignment.
    let p = unsafe { std::alloc::alloc(layout) };
    if !p.is_null() {
        mlock_arena(p.cast(), bytes);
    }
    p
}

/// Reverse [`alloc_host_cacheable`]: unlock, then free with the same `bytes` and `align`.
///
/// # Safety
/// `p` came from [`alloc_host_cacheable`] with this exact `bytes` and `align`, and is
/// freed exactly once.
pub unsafe fn free_host_cacheable(p: *mut u8, bytes: usize, align: usize) {
    // SAFETY: caller's contract — `p` is the live locked allocation from
    // `alloc_host_cacheable`; unmapping/deallocating below releases it.
    unsafe { munlock(p.cast(), bytes) };
    // SAFETY: `bytes`/`align` were accepted by `Layout::from_size_align` in the allocator.
    let layout = unsafe { std::alloc::Layout::from_size_align_unchecked(bytes, align) };
    // SAFETY: `p` came from the global allocator with exactly this layout.
    unsafe { std::alloc::dealloc(p, layout) };
}

unsafe extern "C" {
    fn mlock(addr: *const c_void, len: usize) -> i32;
    fn munlock(addr: *const c_void, len: usize) -> i32;
}

/// `mlock` `p`'s `bytes` and warn when compaction can still migrate them — the same
/// protection [`alloc`] documents. A failed lock or a sysctl that is not `0` is logged,
/// never fatal: the arena still works, it is only exposed to the stall again.
fn mlock_arena(p: *const c_void, bytes: usize) {
    // SAFETY: `p` owns `bytes` mapped bytes, kept live by the caller until unlock/free.
    if unsafe { mlock(p, bytes) } != 0 {
        tracing::warn!(
            "bounce arena mlock({bytes} B) failed: {} — compaction can migrate its pages, \
             and each migration suspends every GPU queue of this process",
            std::io::Error::last_os_error()
        );
    }
    let sysctl = std::fs::read_to_string(UNEVICTABLE_SYSCTL);
    if !compaction_skips_locked(sysctl.as_deref().unwrap_or("")) {
        tracing::warn!(
            "{UNEVICTABLE_SYSCTL} reads {sysctl:?}, not 0: compaction still migrates the \
             mlocked bounce arena, and each migration suspends every GPU queue of this process \
             (0.15-2.9 s measured); set vm.compact_unevictable_allowed = 0"
        );
    }
}

/// The sysctl that decides whether compaction may migrate mlocked pages.
const UNEVICTABLE_SYSCTL: &str = "/proc/sys/vm/compact_unevictable_allowed";

/// Whether the sysctl's contents make [`alloc`]'s `mlock` protective: only `0` does. An
/// unreadable or unexpected value is not trusted to.
fn compaction_skips_locked(sysctl: &str) -> bool {
    sysctl.trim() == "0"
}

/// HIP tracks the pinned registration's size itself, so this takes only the pointer.
///
/// It took an unused `_bytes` until 2026-08-06 so both backends' `free` were called
/// identically — the Vulkan one needed it because `std::alloc::dealloc` demands the
/// original `Layout`. With one backend that threaded a value through `Streamer`
/// construction and `Drop` purely to be discarded, so it is gone, on the same reasoning
/// as `device.rs::bump`'s `pad`. A backend whose deallocator needs the size needs it back.
///
/// # Safety
/// `p` came from [`alloc`] and is freed exactly once.
pub unsafe fn free(p: *mut u8) {
    unsafe { ffi::rivoli_pinned_free(p as *mut c_void) };
}

/// ASYNC bounce->slot copy — `hipMemcpyAsync` on the fetch stream: it returns before the
/// bytes land, and the read's `Signal` (armed on the same stream) is what says they have.
/// This is the op the load↔compute overlap is built on.
///
/// # Safety
/// `dst` owns `n` device bytes and stays valid until `stream`'s completion signal
/// fires; `src` is a live arena slot holding `n` bytes; `stream` is a live handle.
pub unsafe fn copy_to_slot(
    dst: *mut u8,
    src: *const u8,
    n: usize,
    stream: *mut c_void,
) -> Result<(), String> {
    // SAFETY: the caller's contract, forwarded.
    let rc = unsafe {
        ffi::rivoli_memcpy_h2d_async(dst as *mut c_void, src as *const c_void, n as u64, stream)
    };
    check(rc)
}

/// `0` is HIP success at this boundary; anything else is a POSITIVE code: a guard code, or
/// `HIP_ERR_BASE - hipError_t` (`hiprt`'s fold, async.hip's convention). Factored because
/// both staging calls end this way and the duplication gate is right that one tail should
/// exist once.
fn check(rc: i32) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("hip rc {rc}"))
    }
}

/// ARENA REFRESH: read `n` bytes of the arena window at `src` on `stream` at full width,
/// discarding the value. Enqueued before the copy, so it is stream-ordered with it and
/// needs no host sync.
///
/// # Safety
/// `src` is a live arena window valid for `n` bytes, `stream` is a live handle, and `sink` is
/// a mapped writable `u64` the kernel stores to only on a value real payloads cannot produce.
pub unsafe fn touch_region(
    src: *const u8,
    n: usize,
    stream: *mut c_void,
    sink: *mut u64,
) -> Result<(), String> {
    // SAFETY: the caller's contract, forwarded.
    let rc =
        unsafe { ffi::rivoli_touch_region_async(src as *const c_void, n as u64, stream, sink) };
    check(rc)
}

#[cfg(test)]
mod sysctl_tests {
    /// Only an explicit `0` counts; the kernel's default `1`, an empty read and junk warn.
    #[test]
    fn only_zero_makes_the_lock_protective() {
        assert!(super::compaction_skips_locked("0\n"));
        for v in ["1\n", "", "x"] {
            assert!(!super::compaction_skips_locked(v), "{v:?}");
        }
    }
}

#[cfg(all(test, feature = "rocm"))]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)] // test: a failed read is the failure.

    /// `VmLck` of this process, in kB.
    fn locked_kb() -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let line = status.lines().find(|l| l.starts_with("VmLck:")).unwrap();
        line.split_whitespace().nth(1).unwrap().parse().unwrap()
    }

    /// The cacheable host arena needs no HIP runtime: aligned, writable, and freed cleanly.
    #[test]
    fn cacheable_host_arena_is_aligned_writable_and_freeable() {
        const BYTES: usize = 4096;
        let p = super::alloc_host_cacheable(BYTES, 4096);
        assert!(!p.is_null(), "cacheable host alloc failed");
        assert_eq!(p as usize % 4096, 0);
        // SAFETY: `p` owns `BYTES` writable bytes from `alloc_host_cacheable`.
        unsafe {
            std::ptr::write_bytes(p, 0xA5, BYTES);
            assert_eq!(*p, 0xA5);
            assert_eq!(*p.add(BYTES - 1), 0xA5);
            super::free_host_cacheable(p, BYTES, 4096);
        }
    }

    /// The arena is locked while it lives (a device test: `hipHostMalloc` needs the runtime).
    #[test]
    fn the_bounce_arena_is_mlocked() {
        const BYTES: usize = 8 << 20;
        let before = locked_kb();
        let p = super::alloc(BYTES);
        assert!(!p.is_null(), "pinned alloc failed");
        let during = locked_kb();
        // SAFETY: `p` came from `alloc` and is freed once.
        unsafe { super::free(p) };
        assert!(
            during >= before + (BYTES >> 10) as u64,
            "VmLck {before} -> {during} kB: the arena was not locked"
        );
    }
}
