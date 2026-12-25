//! `rans_decode`'s launcher: guards for the `RAN4` record geometry and one workgroup per tile.
//! And the `FFP8` record's three: the fused fp8 tables and the unpack into a raw slot.

use super::{Checked, refuse_first, run};
use crate::module::{Geometry, Kernel, LdsBytes};
use rivoli_abi::geom::{
    FFP8_SCALE_TILE, FFP8_UNPACK_GROUPS, FMX8_BLOCK, FMX8_GROUPS, FMX8_LDS_BYTES, RANS_BLOCK,
    RANS_LDS_BYTES, RANS_QUAD_BYTES, RANS_TILE_BYTES,
};
use rivoli_abi::kernarg::{FP8_RANS_TABLE_MAX, Fp8RansTable, Fp8RansUnpack, RansDecode};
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

static GEMV_FP8_RANS_TABLE_GATEUP: Kernel<Fp8RansTable> =
    Kernel::new(c"gemv_fp8_rans_table_gateup");
static GEMV_FP8_RANS_TABLE_DOWN: Kernel<Fp8RansTable> = Kernel::new(c"gemv_fp8_rans_table_down");
static FP8_RANS_UNPACK: Kernel<Fp8RansUnpack> = Kernel::new(c"fp8_rans_unpack");

/// An empty extent (1001) and a side that is not whole scale tiles (1002), else `groups` blocks
/// with the decode table's and the stream rings' LDS.
fn record_groups(hidden: u32, inter: u32, groups: u32) -> Checked {
    let tiled = |side: u32| side.is_multiple_of(FFP8_SCALE_TILE);
    refuse_first([
        (hidden == 0 || inter == 0 || groups == 0, 1001),
        (!tiled(hidden) || !tiled(inter), 1002),
    ])?;
    Ok(Geometry {
        blocks: groups,
        threads: FMX8_BLOCK,
        lds: LdsBytes(FMX8_LDS_BYTES),
    })
}

/// [`record_groups`] of `count` experts, a count past the table refused with the extents (1001).
fn table_checked(a: &Fp8RansTable) -> Checked {
    if a.count as usize > FP8_RANS_TABLE_MAX {
        return Err(1001);
    }
    record_groups(a.hidden, a.inter, a.count * FMX8_GROUPS)
}

/// [`record_groups`] of one record, then a run that is not dword-aligned (1005).
fn unpack_checked(a: &Fp8RansUnpack) -> Checked {
    let geom = record_groups(a.hidden, a.inter, FFP8_UNPACK_GROUPS)?;
    let ragged = a.runs.iter().any(|at| !at.is_multiple_of(4));
    refuse_first([(ragged, 1005)]).map(|()| geom)
}

hosts! {
    /// # Safety
    /// The `launch_gemv_fp8_rans_table_gateup` contract.
    rivoli_gemv_fp8_rans_table_gateup(; Fp8RansTable) => run(GEMV_FP8_RANS_TABLE_GATEUP, table_checked);
    /// # Safety
    /// The `launch_gemv_fp8_rans_table_down` contract.
    rivoli_gemv_fp8_rans_table_down(; Fp8RansTable) => run(GEMV_FP8_RANS_TABLE_DOWN, table_checked);
    /// # Safety
    /// The `launch_fp8_rans_unpack` contract.
    rivoli_fp8_rans_unpack(; Fp8RansUnpack) => run(FP8_RANS_UNPACK, unpack_checked);
}
