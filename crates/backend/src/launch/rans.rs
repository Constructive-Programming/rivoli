//! `rans_decode`'s launcher: guards for the `RAN4` record geometry and one workgroup per tile.

use super::{Checked, run};
use crate::module::{Geometry, Kernel, LdsBytes};
use rivoli_abi::geom::{RANS_BLOCK, RANS_LDS_BYTES, RANS_QUAD_BYTES, RANS_TILE_BYTES};
use rivoli_abi::kernarg::RansDecode;
use std::ffi::c_void;

static RANS_DECODE: Kernel<RansDecode> = Kernel::new(c"rans_decode");

/// Extents and alignment (1001), then tile count against `ceil(raw_len / RANS_TILE_BYTES)`
/// (1002), else `n_tiles` blocks of [`RANS_BLOCK`] threads with the decode-table LDS.
fn checked(a: &RansDecode) -> Checked {
    let valid_extent = a.raw_len > 0 && a.raw_len.is_multiple_of(RANS_QUAD_BYTES);
    if !valid_extent || a.n_tiles == 0 {
        return Err(1001);
    }
    if a.n_tiles != a.raw_len.div_ceil(RANS_TILE_BYTES) {
        return Err(1002);
    }
    Ok(Geometry {
        blocks: a.n_tiles,
        threads: RANS_BLOCK,
        lds: LdsBytes(RANS_LDS_BYTES),
    })
}

/// Decode a `RAN4` record from `a.src` into `a.dst` on `stream`.
///
/// # Safety
/// `a.src` is valid for the record's full `disk_len` bytes, `a.dst` is `a.raw_len` writable
/// bytes and does not overlap `a.src`, and both outlive `stream`'s completion. `stream` is a
/// live `hipStream_t`, or null for the default stream.
pub(crate) unsafe fn rivoli_rans_decode(a: RansDecode, stream: *mut c_void) -> i32 {
    // SAFETY: the caller's buffer contract.
    unsafe { run(&RANS_DECODE, checked(&a), stream, &a) }
}
