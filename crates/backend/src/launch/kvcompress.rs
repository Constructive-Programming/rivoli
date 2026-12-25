//! `kvcompress.hip`'s launchers (tag `archive/hip-kernels`): the compressor's bf16 GEMM, the state deposit and the two pooling
//! phases. The C took `CompGeom`/`CompFinish` by POINTER across the wall and refused a null one
//! (1000); the wrappers take references, so that refusal has no Rust spelling and the guards start
//! at the geometry.

use super::{Checked, Rows, any_nonpositive, elementwise, elementwise_cells, refuse_first, run};
use crate::module::{Geometry, Kernel, LdsBytes};
use rivoli_abi::CompGeom;
use rivoli_abi::geom::{
    COMPRESS_BLOCK, COMPRESS_ENTS_MAX, COMPRESS_LDS_BYTES, GEMM_BF16_BLOCK, GEMM_BF16_LDS_BYTES,
    GEMM_BF16_ROWS, GEMM_TILE_BLOCK_OUTPUTS, GEMM_TILE_BLOCK_ROWS, GEMM_TILE_LDS_BYTES, WAVE,
};
use rivoli_abi::kernarg::{
    CompressDecode, CompressPrefill, Deposit, GemmBf16, GemmBf16Grouped, SoftmaxPool4, Strided,
};
use std::ffi::c_void;

static GEMM_BF16: Kernel<GemmBf16> = Kernel::new(c"gemm_bf16");
static GEMM_BF16_GROUPED: Kernel<GemmBf16Grouped> = Kernel::new(c"gemm_bf16_grouped");
static SOFTMAX_POOL4_BF16: Kernel<SoftmaxPool4> = Kernel::new(c"softmax_pool4_bf16");
static KV_COMPRESS_DEPOSIT: Kernel<Strided<Deposit>> = Kernel::new(c"kv_compress_deposit");
static KV_COMPRESS_PREFILL: Kernel<CompressPrefill> = Kernel::new(c"kv_compress_prefill");
static KV_COMPRESS_DECODE: Kernel<CompressDecode> = Kernel::new(c"kv_compress_decode");

/// The threads of a `gemm_bf16` launch and each block's LDS: a block per eight outputs and
/// [`GEMM_BF16_ROWS`] rows, or a many-row one ([`GemmBf16::many_rows`]).
fn gemm_bf16_grid(a: &GemmBf16, per_slice: u32) -> (i64, LdsBytes) {
    let (m, n) = (a.m.cast_unsigned(), a.n.cast_unsigned());
    let threads = |rows, outputs| {
        i64::from(m.div_ceil(rows)) * i64::from(n.div_ceil(outputs)) * i64::from(GEMM_BF16_BLOCK)
    };
    if a.many_rows(per_slice) {
        let threads = threads(GEMM_TILE_BLOCK_ROWS, GEMM_TILE_BLOCK_OUTPUTS);
        (threads, LdsBytes(GEMM_TILE_LDS_BYTES))
    } else {
        let threads = threads(GEMM_BF16_ROWS, GEMM_BF16_BLOCK / WAVE);
        (threads, LdsBytes(GEMM_BF16_LDS_BYTES))
    }
}

/// [`gemm_bf16_grid`] in elementwise blocks (`GEMM_BF16_BLOCK` = `ELEMENTWISE_BLOCK`), refused
/// where the C's one wave per output is.
fn gemm_bf16_checked(a: &GemmBf16, per_slice: u32) -> Checked {
    if any_nonpositive(&[a.m, a.n, a.k]) {
        return Err(1001);
    }
    let (threads, lds) = gemm_bf16_grid(a, per_slice);
    elementwise(i64::from(a.m) * i64::from(a.n) * i64::from(WAVE))
        .and_then(|_| elementwise(threads))
        .map(|g| Geometry { lds, ..g })
}

/// # Safety
/// The `launch_gemm_bf16` contract.
pub(crate) unsafe fn rivoli_gemm_bf16(a: GemmBf16, stream: *mut c_void) -> i32 {
    unsafe { run(&GEMM_BF16, gemm_bf16_checked(&a, 0), stream, &a) }
}

/// `gemm_bf16`'s refusals and `groups > 0` (1001), whole groups (1004), and whole blocks of eight
/// outputs in a group (1005): the block's waves share one activation slice. Its geometry.
fn gemm_bf16_grouped_checked(a: &GemmBf16Grouped) -> Checked {
    gemm_bf16_checked(&a.gemm, 0)?;
    if a.groups <= 0 {
        return Err(1001);
    }
    if a.gemm.n % a.groups != 0 {
        return Err(1004);
    }
    let per_slice = (a.gemm.n / a.groups).cast_unsigned();
    if !per_slice.is_multiple_of(GEMM_BF16_BLOCK / WAVE) {
        return Err(1005);
    }
    gemm_bf16_checked(&a.gemm, per_slice)
}

/// Extents and `stride >= d` (1001), then `pools · d` inside the `i32` the kernel indexes with
/// (1002). One thread per pooled channel.
fn softmax_pool4_checked(a: &SoftmaxPool4) -> Checked {
    if any_nonpositive(&[a.pools, a.d]) || a.stride < a.d {
        return Err(1001);
    }
    elementwise_cells(a.pools, a.d)
}

hosts! {
    /// No C twin.
    ///
    /// # Safety
    /// The `launch_gemm_bf16_grouped` contract.
    rivoli_gemm_bf16_grouped(; GemmBf16Grouped) => run(GEMM_BF16_GROUPED, gemm_bf16_grouped_checked);

    /// No C twin.
    ///
    /// # Safety
    /// The `launch_softmax_pool4_bf16` contract.
    rivoli_softmax_pool4_bf16(; SoftmaxPool4) => run(SOFTMAX_POOL4_BF16, softmax_pool4_checked);
}

/// The compressor's shared refusals (the C's `compress_guard`), in its order: extents and
/// `coff ∈ {1, 2}` (1001), `rd` within `d` and even (1002), the DERIVED `cd`/`ents` (1003), the LDS
/// tables (1004), and `overlap ⇔ ratio == 4` (1010). `ratio <= 1` because at 1 the deposit writes
/// nothing and the pool reads an unfilled slot. The products and sums WRAP, as hipcc's `int`
/// arithmetic did in practice: a debug build's overflow check would panic where the C returned a
/// code (correctness review, 2026-11-19).
fn compress_guard(p: &CompGeom) -> Result<(), i32> {
    refuse_first([
        (
            p.ratio <= 1 || any_nonpositive(&[p.d, p.rd]) || !(1..=2).contains(&p.coff),
            1001,
        ),
        (p.rd > p.d || p.rd & 1 != 0, 1002),
        (
            p.cd != p.coff.wrapping_mul(p.d) || p.ents != p.coff.wrapping_mul(p.ratio),
            1003,
        ),
        (p.ents > COMPRESS_ENTS_MAX as i32, 1004),
        ((p.coff == 2) != (p.ratio == 4), 1010),
    ])
}

/// One pooling block per row of `COMPRESS_BLOCK` threads with the window's LDS.
fn pool(Rows(n): Rows) -> Geometry {
    Geometry {
        blocks: n as u32,
        threads: COMPRESS_BLOCK,
        lds: LdsBytes(COMPRESS_LDS_BYTES),
    }
}

/// The geometry (above), `s > 0` (1005), then a run that stays inside the `[ratio, cd]` `ape` table
/// (1008). Grid-strided, so any grid is correct; this one covers the larger loop in one pass, and
/// the kernel strides by exactly the threads launched.
///
/// # Safety
/// The `launch_kv_compress_deposit` contract.
pub(crate) unsafe fn rivoli_kv_compress_deposit(a: Deposit, stream: *mut c_void) -> i32 {
    let p = a.p;
    let checked = compress_guard(&p).and_then(|()| {
        if a.s <= 0 {
            return Err(1005);
        }
        let rem = a.s % p.ratio;
        if a.slot0 < 0 || a.slot0.wrapping_add(rem) > p.ratio {
            return Err(1008);
        }
        elementwise(i64::from(p.ratio.max(rem)) * i64::from(p.cd))
    });
    let threads = checked.map_or(0, |g| u64::from(g.blocks) * u64::from(g.threads));
    unsafe {
        run(
            &KV_COMPRESS_DEPOSIT,
            checked,
            stream,
            &Strided { a, threads },
        )
    }
}

/// The geometry, then `nblk > 0` (1006 — NOT a no-op success: the caller believed a block would
/// be emitted). One block per compressed output block.
///
/// # Safety
/// The `launch_kv_compress_prefill` contract.
pub(crate) unsafe fn rivoli_kv_compress_prefill(
    nblk: Rows,
    a: CompressPrefill,
    stream: *mut c_void,
) -> i32 {
    let checked = compress_guard(&a.p).and_then(|()| {
        if nblk.0 <= 0 {
            Err(1006)
        } else {
            Ok(pool(nblk))
        }
    });
    unsafe { run(&KV_COMPRESS_PREFILL, checked, stream, &a) }
}

/// The geometry, `start_pos > 0` (1007; 0 is the prefill path), then a position that COMPLETES a
/// window (1009). ONE block, always: its barriers order the pool against the window slide.
///
/// # Safety
/// The `launch_kv_compress_decode` contract.
pub(crate) unsafe fn rivoli_kv_compress_decode(a: CompressDecode, stream: *mut c_void) -> i32 {
    let checked = compress_guard(&a.p).and_then(|()| {
        if a.start_pos <= 0 {
            Err(1007)
        } else if a.start_pos.wrapping_add(1) % a.p.ratio != 0 {
            Err(1009)
        } else {
            Ok(pool(Rows(1)))
        }
    });
    unsafe { run(&KV_COMPRESS_DECODE, checked, stream, &a) }
}
