//! `linalg.hip`'s launchers: the wave-per-row GEMVs (`ceil(o_dim / ROWS_PER_BLOCK)` blocks
//! of `GEMV_BLOCK`), fp8's split-K route, and the VQ encoder.

use super::{Checked, by_rows, elementwise, run};
use crate::module::{Geometry, Kernel, LdsBytes};
use rivoli_abi::geom::{
    GEMV_BLOCK, GEMV_FP8_LDS_BYTES, ROWS_PER_BLOCK, gemv_fp8_splitk_lds_bytes,
    splitk_rows_per_block,
};
use rivoli_abi::kernarg::{Gemv, GemvFp8, Scaled, Vq, VqEncode};
use std::ffi::c_void;
use std::ptr::null_mut;

// One handle per instantiation: `nrow` picks `R` on the row-grid route (1..=4), the split-K
// route reaches only 1..=2, and the dedicated `_r4`/`_r8` launchers pick their width
// explicitly. Each launcher names every static it launches in its own body (the census's
// `LAUNCHED_BY` rule).
static GEMV_FP8: Kernel<GemvFp8> = Kernel::new(c"gemv_fp8");
static GEMV_FP8_R2: Kernel<GemvFp8> = Kernel::new(c"gemv_fp8_r2");
static GEMV_FP8_R3: Kernel<GemvFp8> = Kernel::new(c"gemv_fp8_r3");
static GEMV_FP8_R4: Kernel<GemvFp8> = Kernel::new(c"gemv_fp8_r4");
static GEMV_FP8_SPLITK: Kernel<GemvFp8> = Kernel::new(c"gemv_fp8_splitk");
static GEMV_FP8_SPLITK_R2: Kernel<GemvFp8> = Kernel::new(c"gemv_fp8_splitk_r2");
static GEMV_FP8_SPLITK_R4: Kernel<GemvFp8> = Kernel::new(c"gemv_fp8_splitk_r4");
static GEMV_FP8_R8: Kernel<GemvFp8> = Kernel::new(c"gemv_fp8_r8");
static GEMV_FP8_SPLITK_R8: Kernel<GemvFp8> = Kernel::new(c"gemv_fp8_splitk_r8");
static GEMV_I8: Kernel<Gemv<Scaled>> = Kernel::new(c"gemv_i8");
static GEMV_I8_R2: Kernel<Gemv<Scaled>> = Kernel::new(c"gemv_i8_r2");
static GEMV_F32: Kernel<Gemv<*const f32>> = Kernel::new(c"gemv_f32");
static GEMV_F32_R2: Kernel<Gemv<*const f32>> = Kernel::new(c"gemv_f32_r2");
static GEMV_F32_R8: Kernel<Gemv<*const f32>> = Kernel::new(c"gemv_f32_r8");
static GEMV_BF16: Kernel<Gemv<*const u16>> = Kernel::new(c"gemv_bf16");
static GEMV_BF16_R2: Kernel<Gemv<*const u16>> = Kernel::new(c"gemv_bf16_r2");
static GEMV_BF16_R3: Kernel<Gemv<*const u16>> = Kernel::new(c"gemv_bf16_r3");
static GEMV_BF16_R4: Kernel<Gemv<*const u16>> = Kernel::new(c"gemv_bf16_r4");
static GEMV_BF16_R8: Kernel<Gemv<*const u16>> = Kernel::new(c"gemv_bf16_r8");
static GEMV_I4: Kernel<Gemv<Scaled>> = Kernel::new(c"gemv_i4");
static GEMV_VQ: Kernel<Gemv<Vq>> = Kernel::new(c"gemv_vq");
static VQ_ENCODE: Kernel<VqEncode> = Kernel::new(c"vq_encode");

/// Wave-per-row saturates DRAM only once `o_dim` fills the machine; below that (o_proj:
/// o_dim 6144, i_dim 16384) too few blocks launch, so long reductions go split-K. The plain
/// kernel measured 255-283 GB/s at i_dim <= 2048 and ~128 at >= 8192 (the C's note).
pub const GEMV_SPLITK_MIN_IDIM: i32 = 4096;

/// The GEMVs' extent refusal (1001), else the row grid: `ceil(o_dim / ROWS_PER_BLOCK)` blocks
/// of `GEMV_BLOCK` with `lds` bytes — the C's `ROW_GRID`/`ROW_BLOCK`.
fn row_grid<W>(g: &Gemv<W>, lds: u32) -> Checked {
    if g.o_dim <= 0 || g.i_dim <= 0 {
        return Err(1001);
    }
    Ok(Geometry {
        blocks: (g.o_dim as u32).div_ceil(ROWS_PER_BLOCK),
        threads: GEMV_BLOCK,
        lds: LdsBytes(lds),
    })
}

/// `nrow` in `{1, 2}` (1004) for the batched GEMVs (`gemv_i8`, `gemv_f32`), whose `R` table
/// has only those two instantiations. The fp8 and bf16 GEMVs refuse through [`by_rows`] over
/// their own tables, which also reach `R = 3/4`.
fn nrow_checked(nrow: i32) -> Result<(), i32> {
    if nrow == 1 || nrow == 2 {
        Ok(())
    } else {
        Err(1004)
    }
}

/// A batched GEMV's refusals in the C's order — extents (1001), then `nrow` (1004) — else its
/// row grid.
fn batched_checked<W>(a: &Gemv<W>, nrow: i32) -> Checked {
    let geom = row_grid(a, 0)?;
    nrow_checked(nrow)?;
    Ok(geom)
}

/// The fp8 GEMV's refusals in the C's order — extents or `block` (1001), a tile that is not a
/// power of two (1003, `blk_shift` needs one) — else its geometry at `rows` token rows: the
/// row grid, or on the split-K route one block per `splitk_rows_per_block(rows)` output rows
/// (four at the eight-row verify width). `nrow` is checked by
/// [`fp8_checked`], which is why the selectable-`nrow` launcher keeps the C's ordered triple.
fn fp8_geom(a: &GemvFp8, rows: u32, splitk: bool) -> Checked {
    let g = &a.gemv;
    if a.block <= 0 {
        return Err(1001);
    }
    let grid = row_grid(g, GEMV_FP8_LDS_BYTES)?;
    if a.block & (a.block - 1) != 0 {
        return Err(1003);
    }
    if !splitk {
        return Ok(grid);
    }
    Ok(Geometry {
        blocks: (g.o_dim as u32).div_ceil(splitk_rows_per_block(rows)),
        threads: GEMV_BLOCK,
        lds: LdsBytes(gemv_fp8_splitk_lds_bytes(rows)),
    })
}

/// [`fp8_geom`] plus the route table's `nrow` verdict (1004): `1..=4` on the row grid,
/// `1..=2` on split-K, which has no R = 3/4. `picked` is `by_rows`' lookup, so a refused
/// `nrow` leaves the geometry an `Err` that `run` returns unlaunched. The C twin refuses
/// `nrow > 2` on both routes; the bit-identity gate's guard rows therefore probe `nrow = 5`.
fn fp8_checked(a: &GemvFp8, (nrow, picked): (i32, Result<(), i32>), splitk: bool) -> Checked {
    // A refused `nrow` may be negative, and the split-K LDS arithmetic runs before `picked` is
    // read (the C's order: extents, tile, then `nrow`), so clamp the cast rather than overflow.
    let rows = u32::try_from(nrow).unwrap_or(0);
    let geom = fp8_geom(a, rows, splitk)?;
    picked?;
    Ok(geom)
}

/// # Safety
/// The `launch_gemv_fp8` contract. Null stream, as the C.
pub(crate) unsafe fn rivoli_gemv_fp8(a: GemvFp8, nrow: i32) -> i32 {
    // ONE route decision, so the kernel and its geometry cannot disagree.
    let splitk = a.gemv.i_dim >= GEMV_SPLITK_MIN_IDIM;
    // One table per route, `R` at index `R - 1`: the lookup is both the `nrow` refusal and the
    // pick, and a refused lookup leaves `checked` an `Err` that `run` returns unlaunched.
    let table: &[&Kernel<GemvFp8>] = if splitk {
        &[&GEMV_FP8_SPLITK, &GEMV_FP8_SPLITK_R2]
    } else {
        &[&GEMV_FP8, &GEMV_FP8_R2, &GEMV_FP8_R3, &GEMV_FP8_R4]
    };
    let kernel = by_rows(table, nrow, 1004);
    let checked = fp8_checked(&a, (nrow, kernel.map(drop)), splitk);
    unsafe { run(kernel.unwrap_or(table[0]), checked, null_mut(), &a) }
}

/// The four-row fp8 GEMV: [`rivoli_gemv_fp8`]'s ONE route decision at the same
/// `GEMV_SPLITK_MIN_IDIM` threshold, so each row is bit-identical to the single-row kernel on
/// that row — the property a verify pass needs to reproduce decode. `nrow` is not a parameter:
/// the kernel IS four rows, and a caller with a remainder runs this then `nrow = 1`.
///
/// # Safety
/// The `launch_gemv_fp8_r4` contract: four rows.
pub(crate) unsafe fn rivoli_gemv_fp8_r4(a: GemvFp8) -> i32 {
    let splitk = a.gemv.i_dim >= GEMV_SPLITK_MIN_IDIM;
    let checked = fp8_geom(&a, 4, splitk);
    if splitk {
        unsafe { run(&GEMV_FP8_SPLITK_R4, checked, null_mut(), &a) }
    } else {
        unsafe { run(&GEMV_FP8_R4, checked, null_mut(), &a) }
    }
}

/// The eight-row fp8 GEMV — [`rivoli_gemv_fp8_r4`] at the width a DFlash2 verify step uses, so
/// a step reads the target's 25.8 GB of weights ONCE instead of twice. The route decision is
/// the same one at the same `GEMV_SPLITK_MIN_IDIM` threshold, so each row is bit-identical to
/// the single-row kernel on that row; `nrow` is not a parameter, the kernel IS eight rows.
///
/// # Safety
/// The `launch_gemv_fp8_r8` contract: `x` is `8·i_dim` live f32, `y` `8·o_dim` writable.
pub(crate) unsafe fn rivoli_gemv_fp8_r8(a: GemvFp8) -> i32 {
    let splitk = a.gemv.i_dim >= GEMV_SPLITK_MIN_IDIM;
    let checked = fp8_geom(&a, 8, splitk);
    if splitk {
        unsafe { run(&GEMV_FP8_SPLITK_R8, checked, null_mut(), &a) }
    } else {
        unsafe { run(&GEMV_FP8_R8, checked, null_mut(), &a) }
    }
}

/// # Safety
/// The `launch_gemv_vq` contract.
pub(crate) unsafe fn rivoli_gemv_vq(a: Gemv<Vq>) -> i32 {
    unsafe { run(&GEMV_VQ, row_grid(&a, 0), null_mut(), &a) }
}

/// # Safety
/// The `launch_gemv_i4` contract.
pub(crate) unsafe fn rivoli_gemv_i4(a: Gemv<Scaled>) -> i32 {
    unsafe { run(&GEMV_I4, row_grid(&a, 0), null_mut(), &a) }
}

/// # Safety
/// The `launch_gemv_i8` contract.
pub(crate) unsafe fn rivoli_gemv_i8(a: Gemv<Scaled>, nrow: i32) -> i32 {
    let checked = batched_checked(&a, nrow);
    // `else` is `nrow == 1`: any other `nrow` is already a refusal in `checked`, which `run`
    // returns unlaunched.
    if nrow == 2 {
        unsafe { run(&GEMV_I8_R2, checked, null_mut(), &a) }
    } else {
        unsafe { run(&GEMV_I8, checked, null_mut(), &a) }
    }
}

/// # Safety
/// The `launch_gemv_f32` contract.
pub(crate) unsafe fn rivoli_gemv_f32(a: Gemv<*const f32>, nrow: i32, stream: *mut c_void) -> i32 {
    // `R = 8` is Rust-only (the prefill router's rows; the C twin refuses it with 1004), so
    // it is checked here rather than in the shared `{1, 2}` table the twin mirrors.
    let checked = if nrow == 8 {
        row_grid(&a, 0)
    } else {
        batched_checked(&a, nrow)
    };
    let k = match nrow {
        8 => &GEMV_F32_R8,
        2 => &GEMV_F32_R2,
        // `else` as in `rivoli_gemv_i8`: a refused `nrow` never reaches the kernel.
        _ => &GEMV_F32,
    };
    unsafe { run(k, checked, stream, &a) }
}

/// The bf16 GEMV: extents (1001), then the `R` table's `nrow` verdict, or `nrow > 1` at an
/// `i_dim` that is not a multiple of 4 (1004), else the row grid with no LDS. The second half
/// keeps every row on the path row 0 takes: the kernel decides its vector bound on row 0's
/// address, and row `r` sits `4·r·i_dim` bytes past it, which is 16-byte congruent to row 0
/// only when `i_dim % 4 == 0` (`dot_bf16_wave_r`'s note) — Mini's 2304/4608/64 all are.
///
/// # Safety
/// The `launch_gemv_bf16` contract.
pub(crate) unsafe fn rivoli_gemv_bf16(a: Gemv<*const u16>, nrow: i32, stream: *mut c_void) -> i32 {
    // `R` at index `R - 1`; `nrow = 1` is the serial decode's own kernel.
    let table = [&GEMV_BF16, &GEMV_BF16_R2, &GEMV_BF16_R3, &GEMV_BF16_R4];
    let kernel = by_rows(&table, nrow, 1004);
    let checked = row_grid(&a, 0).and_then(|geom| {
        kernel?;
        if nrow > 1 && a.i_dim % 4 != 0 {
            return Err(1004);
        }
        Ok(geom)
    });
    unsafe { run(kernel.unwrap_or(table[0]), checked, stream, &a) }
}

/// Four token rows through one read of the bf16 weights — the verify-block shape, each row
/// bit-identical to [`rivoli_gemv_bf16`] on that row when `i_dim % 4 == 0` (the shared
/// row-alignment condition). Same refusals as the row grid, no LDS; the grid is HALF the row
/// grid, because each wave owns two output rows (`linalg.rs::gemv_bf16_rows2`).
///
/// # Safety
/// The `launch_gemv_bf16_r4` contract: `x` is `4·i_dim` live f32, `y` is `4·o_dim` writable.
pub(crate) unsafe fn rivoli_gemv_bf16_r4(a: Gemv<*const u16>, stream: *mut c_void) -> i32 {
    let pairs = row_grid(&a, 0).map(|geom| Geometry {
        blocks: (a.o_dim as u32).div_ceil(2 * ROWS_PER_BLOCK),
        ..geom
    });
    unsafe { run(&GEMV_BF16_R4, pairs, stream, &a) }
}

/// Eight token rows through one read of the bf16 weights — the DFlash2 verify block's `lm_head`
/// call, each row bit-identical to [`rivoli_gemv_bf16`] on that row when `i_dim % 4 == 0`. Same
/// refusals and row grid, no LDS.
///
/// # Safety
/// The `launch_gemv_bf16_r8` contract: `x` is `8·i_dim` live f32, `y` is `8·o_dim` writable.
pub(crate) unsafe fn rivoli_gemv_bf16_r8(a: Gemv<*const u16>, stream: *mut c_void) -> i32 {
    unsafe { run(&GEMV_BF16_R8, row_grid(&a, 0), stream, &a) }
}

/// # Safety
/// The `launch_vq_encode` contract.
pub(crate) unsafe fn rivoli_vq_encode(a: VqEncode) -> i32 {
    unsafe { run(&VQ_ENCODE, elementwise(i64::from(a.n)), null_mut(), &a) }
}
