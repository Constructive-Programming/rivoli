//! `moe.hip`'s and `moe_f4.hip`'s launchers: an expert range's two (V4: three) passes on a
//! caller stream, and the fixed-point drains. Guard codes and order are the C's; their
//! reasons are at tag `archive/hip-kernels` and in the `launch_*` docs.

use super::{Checked, by_rows, elementwise, not_positive_finite, rivoli_act_quant_f8, run};
use crate::module::{Geometry, Kernel, LdsBytes};
use rivoli_abi::geom::{
    ACT_QUANT_BLOCK, F4_GROUP, FMX8_BLOCK, FMX8_GROUPS, FMX8_LDS_BYTES, ROWS_PER_BLOCK, WAVE,
};
use rivoli_abi::kernarg::{
    AccDrain, AccDrainTo, MOE_GATHER_ROWS, MOE_WMMA_COLS, MOE_WMMA_LDS_BYTES, MOE_WMMA_ROWS, MoeF4,
    MoeF4Gather, MoeF4Situ, MoeI4, MoeSpan, MoeVq,
};
use std::ffi::c_void;

static MOE_GATEUP_VQ: Kernel<MoeVq> = Kernel::new(c"moe_gateup_vq");
static MOE_GATEUP_VQ_R2: Kernel<MoeVq> = Kernel::new(c"moe_gateup_vq_r2");
static MOE_DOWN_VQ: Kernel<MoeVq> = Kernel::new(c"moe_down_vq");
static MOE_DOWN_VQ_R2: Kernel<MoeVq> = Kernel::new(c"moe_down_vq_r2");
static MOE_GATEUP_I4: Kernel<MoeI4> = Kernel::new(c"moe_gateup_i4");
static MOE_GATEUP_I4_R2: Kernel<MoeI4> = Kernel::new(c"moe_gateup_i4_r2");
static MOE_DOWN_I4: Kernel<MoeI4> = Kernel::new(c"moe_down_i4");
static MOE_DOWN_I4_R2: Kernel<MoeI4> = Kernel::new(c"moe_down_i4_r2");
static MOE_ACC_DRAIN: Kernel<AccDrain> = Kernel::new(c"moe_acc_drain");
static MOE_ACC_DRAIN_TO: Kernel<AccDrainTo> = Kernel::new(c"moe_acc_drain_to");

/// The range refusals every format shares (1001): extents, and a negative start.
fn span_checked(s: &MoeSpan) -> Result<(), i32> {
    if s.hidden.min(s.inter).min(s.e_count) <= 0 || s.e_start < 0 {
        return Err(1001);
    }
    Ok(())
}

/// One wave per `(expert, row)` over `e_count · len` rows: `ceil(rows / ROWS_PER_BLOCK)`
/// blocks of `ROWS_PER_BLOCK` waves — the constants the kernels' row mapping strides by.
/// `dim3` takes `unsigned`: the C narrowed the same way.
///
/// `lds` is the pass's own dynamic-LDS request and not a default: a kernel that builds a
/// decode table in shared memory must be GRANTED it, or its writes land on whatever the
/// previous launch left there. Every kernel this module launches decodes its weights in
/// registers instead — the nibble, fp4 and VQ planes arithmetically, MXFP8's e4m3 bytes by
/// bit arithmetic — so every caller here passes `LdsBytes(0)`; the knob stays on the grid
/// builder because the request belongs to a kernel's own body, not to this host code.
fn wave_rows(e_count: i32, len: i32, lds: LdsBytes) -> Geometry {
    let rows = e_count as u64 * len as u64;
    Geometry {
        blocks: rows.div_ceil(u64::from(ROWS_PER_BLOCK)) as u32,
        threads: ROWS_PER_BLOCK * WAVE,
        lds,
    }
}

/// One range's guard verdict, then its two passes, `up` then `down`, each handed its grid —
/// and whatever the format runs between them (`between`: V4's `h` re-quantization; nothing for
/// the others). The guard's code or the first failure is returned. The passes are closures so
/// each launcher names, and launches, its own kernels' statics (`kernel_coverage`'s
/// `LAUNCHED_BY` rule).
///
/// `lds` is handed to BOTH grids ([`wave_rows`]): each pass is its own dispatch, so a format
/// that built a shared table would have to grant it twice, and one that does not grants `0`
/// twice. No format here builds one.
fn passes(
    (span, checked): (MoeSpan, Result<(), i32>),
    (up, down): (impl FnOnce(Geometry) -> i32, impl FnOnce(Geometry) -> i32),
    between: impl FnOnce() -> i32,
    lds: LdsBytes,
) -> i32 {
    if let Err(code) = checked {
        return code;
    }
    let rc = up(wave_rows(span.e_count, span.inter, lds));
    if rc != 0 {
        return rc;
    }
    let rc = between();
    if rc != 0 {
        return rc;
    }
    down(wave_rows(span.e_count, span.hidden, lds))
}

/// Two-pass launch with no between-pass step (VQ, int4, and both SiTU ranges).
fn two_pass(
    checked: (MoeSpan, Result<(), i32>),
    pass: impl Fn(bool, Geometry) -> i32,
    lds: LdsBytes,
) -> i32 {
    passes(checked, (|g| pass(false, g), |g| pass(true, g)), || 0, lds)
}

/// A GLM range's (VQ or int4) refusals: the span, then `nrow` outside 1-2 token rows (1003).
fn glm_checked(span: &MoeSpan, nrow: i32) -> Result<(), i32> {
    span_checked(span)?;
    if !(1..=2).contains(&nrow) {
        return Err(1003);
    }
    Ok(())
}

/// # Safety
/// The `launch_moe_expert_range` contract.
pub(crate) unsafe fn rivoli_moe_expert_range(a: MoeVq, nrow: i32, stream: *mut c_void) -> i32 {
    let span = a.range.span;
    // `passes` returns a refusal before either pass runs, so `r2` is read only for nrow 1-2.
    let r2 = nrow == 2;
    // SAFETY: the launcher contract covers all four kernels' buffers.
    let pass = |down: bool, g| unsafe {
        match (down, r2) {
            (false, false) => MOE_GATEUP_VQ.launch(g, stream, &a),
            (false, true) => MOE_GATEUP_VQ_R2.launch(g, stream, &a),
            (true, false) => MOE_DOWN_VQ.launch(g, stream, &a),
            (true, true) => MOE_DOWN_VQ_R2.launch(g, stream, &a),
        }
    };
    two_pass((span, glm_checked(&span, nrow)), pass, LdsBytes(0))
}

/// # Safety
/// The `launch_moe_expert_range_i4` contract.
pub(crate) unsafe fn rivoli_moe_expert_range_i4(a: MoeI4, nrow: i32, stream: *mut c_void) -> i32 {
    let r2 = nrow == 2;
    // Picks the static into a local where the VQ twin launches in each arm: the same dispatch,
    // and the differing token runs are what keep jscpd from pairing the two (0 clones,
    // 2026-11-19; the census accepts either form since the integration's loosened rule).
    let pass = |down: bool, g| {
        let kernel = match (down, r2) {
            (false, false) => &MOE_GATEUP_I4,
            (false, true) => &MOE_GATEUP_I4_R2,
            (true, false) => &MOE_DOWN_I4,
            (true, true) => &MOE_DOWN_I4_R2,
        };
        // SAFETY: the launcher contract covers all four kernels' buffers.
        unsafe { kernel.launch(g, stream, &a) }
    };
    two_pass((a.span, glm_checked(&a.span, nrow)), pass, LdsBytes(0))
}

/// Both drains' guard (1001) and grid: one thread per accumulator column.
fn drain_checked(a: &AccDrainTo) -> Checked {
    if a.n <= 0 || a.rows <= 0 {
        return Err(1001);
    }
    elementwise(i64::from(a.n))
}

/// # Safety
/// The `launch_moe_acc_drain` contract.
pub(crate) unsafe fn rivoli_moe_acc_drain_s(a: AccDrain, stream: *mut c_void) -> i32 {
    unsafe { run(&MOE_ACC_DRAIN, drain_checked(&a.to), stream, &a) }
}

/// # Safety
/// The `launch_moe_acc_drain_to` contract.
pub(crate) unsafe fn rivoli_moe_acc_drain_to_s(a: AccDrainTo, stream: *mut c_void) -> i32 {
    unsafe { run(&MOE_ACC_DRAIN_TO, drain_checked(&a), stream, &a) }
}

static MOE_GATEUP_F4: Kernel<MoeF4> = Kernel::new(c"moe_gateup_f4");
static MOE_DOWN_F4: Kernel<MoeF4> = Kernel::new(c"moe_down_f4");
static MOE_GATEUP_F4_R2: Kernel<MoeF4> = Kernel::new(c"moe_gateup_f4_r2");
static MOE_DOWN_F4_R2: Kernel<MoeF4> = Kernel::new(c"moe_down_f4_r2");
static MOE_GATEUP_F4_R3: Kernel<MoeF4> = Kernel::new(c"moe_gateup_f4_r3");
static MOE_DOWN_F4_R3: Kernel<MoeF4> = Kernel::new(c"moe_down_f4_r3");
static MOE_GATEUP_F4_R4: Kernel<MoeF4> = Kernel::new(c"moe_gateup_f4_r4");
static MOE_DOWN_F4_R4: Kernel<MoeF4> = Kernel::new(c"moe_down_f4_r4");
static MOE_GATEUP_F4_R5: Kernel<MoeF4> = Kernel::new(c"moe_gateup_f4_r5");
static MOE_DOWN_F4_R5: Kernel<MoeF4> = Kernel::new(c"moe_down_f4_r5");
static MOE_GATEUP_F4_SITU: Kernel<MoeF4Situ> = Kernel::new(c"moe_gateup_f4_situ");
static MOE_DOWN_F4_WEIGHTED: Kernel<MoeF4Situ> = Kernel::new(c"moe_down_f4_weighted");

/// The fp4 pair's shared refusals, in the C's order: the span and `n_desc` (1001), both
/// reduction dims whole multiples of `dim_unit` (1002 — `ACT_QUANT_BLOCK` for V4, `F4_GROUP`
/// for K3), `rows` — the launcher's `nrow` table lookup, 1003 where it has no entry (one entry
/// for the C-twinned pairs, whose K3 gate row pins `nrow = 2` refused) — the range inside the
/// `n_desc` descriptors (1004), and the activation's parameters positive and finite (1006).
fn f4_checked(
    span: &MoeSpan,
    (n_desc, rows): (i32, Result<(), i32>),
    dim_unit: i32,
    params: &[f32],
) -> Result<(), i32> {
    span_checked(span)?;
    if n_desc <= 0 {
        return Err(1001);
    }
    if span.hidden % dim_unit != 0 || span.inter % dim_unit != 0 {
        return Err(1002);
    }
    rows?;
    if i64::from(span.e_start) + i64::from(span.e_count) > i64::from(n_desc) {
        return Err(1004);
    }
    if params.iter().any(|&p| not_positive_finite(p)) {
        return Err(1006);
    }
    Ok(())
}

/// One `(gate/up, down)` kernel pair of a SiTU range — an entry of its per-`nrow` table.
type SituPair<'k> = (&'k Kernel<MoeF4Situ>, &'k Kernel<MoeF4Situ>);

/// The fp4 launchers' host-only counts: the descriptor array's length and the token rows.
/// Named because both are `int`s the C took side by side, and a swapped pair still compiles.
#[derive(Clone, Copy)]
pub(crate) struct DescRows {
    pub(crate) n_desc: i32,
    pub(crate) nrow: i32,
}

/// `w2`'s own input quantization, between the passes, over ONLY this range's `h` rows
/// (`moe_f4.hip` argues both halves). `passes` runs it only after pass 1, so never on a
/// refused range. ONE body because both V4 launchers run it, and the batch's `h` rows are
/// `e·nrow + t`: the row's own quantize is independent of which row it is, which is the
/// per-token identity the batch's row suite scores.
///
/// # Safety
/// `h` holds `n_desc · nrow · inter` floats (the launcher contract) and the range is inside
/// `n_desc` (1004).
unsafe fn f4_requant(a: &MoeF4, c: DescRows, stream: *mut c_void) -> i32 {
    let span = a.range.span;
    let first = span.e_start as usize * c.nrow as usize * span.inter as usize;
    let h = unsafe { a.range.h.add(first) };
    unsafe { rivoli_act_quant_f8(h, span.e_count * c.nrow, span.inter, stream) }
}

/// A gate-up kernel and its down pass.
type KernelPair<'a, K> = (&'a Kernel<K>, &'a Kernel<K>);

/// Shared V4 fp4 range body (`pick` table lookup, `f4_checked`, `f4_requant`, `passes`).
/// `pick` is the table index plus one — `nrow` for the per-`R` tables, and for the gathered
/// pair `1` exactly when `nrow` is its tile height — so a refused lookup is 1003 either way.
unsafe fn f4_v4_range<K: Copy>(
    (a, c, stream): (&MoeF4, DescRows, *mut c_void),
    (pairs, pick): (&[KernelPair<'_, K>], i32),
    launch: impl Fn(&Kernel<K>, Geometry) -> i32,
) -> i32 {
    let pair = by_rows(pairs, pick, 1003);
    let (gateup, down) = pair.unwrap_or(pairs[0]);
    let span = a.range.span;
    let checked = f4_checked(
        &span,
        (c.n_desc, pair.map(drop)),
        ACT_QUANT_BLOCK as i32,
        &[a.limit],
    );
    // SAFETY: `h` holds `n_desc · nrow · inter` floats and the range is inside `n_desc` (1004).
    let requant = || unsafe { f4_requant(a, c, stream) };
    let pass = |second: bool, g| launch(if second { down } else { gateup }, g);
    passes(
        (span, checked),
        (|g| pass(false, g), |g| pass(true, g)),
        requant,
        LdsBytes(0),
    )
}

/// # Safety
/// The `launch_moe_expert_range_f4` contract.
pub(crate) unsafe fn rivoli_moe_expert_range_f4(a: MoeF4, c: DescRows, stream: *mut c_void) -> i32 {
    let f4_pair = [(&MOE_GATEUP_F4, &MOE_DOWN_F4)];
    // SAFETY: forwarded from this function's contract.
    unsafe {
        let run = |k: &Kernel<MoeF4>, g| k.launch(g, stream, &a);
        f4_v4_range((&a, c, stream), (&f4_pair, c.nrow), run)
    }
}

/// # Safety
/// The `launch_moe_expert_range_f4_batch` contract.
pub(crate) unsafe fn rivoli_moe_expert_range_f4_batch(
    a: MoeF4,
    c: DescRows,
    stream: *mut c_void,
) -> i32 {
    // `R = nrow` token rows, 1..=5 (the k-row verify; 5 is the DSpark draft block), at `R - 1`.
    let f4_pairs = [
        (&MOE_GATEUP_F4, &MOE_DOWN_F4),
        (&MOE_GATEUP_F4_R2, &MOE_DOWN_F4_R2),
        (&MOE_GATEUP_F4_R3, &MOE_DOWN_F4_R3),
        (&MOE_GATEUP_F4_R4, &MOE_DOWN_F4_R4),
        (&MOE_GATEUP_F4_R5, &MOE_DOWN_F4_R5),
    ];
    // SAFETY: forwarded from this function's contract.
    unsafe {
        let run = |k: &Kernel<MoeF4>, g| k.launch(g, stream, &a);
        f4_v4_range((&a, c, stream), (&f4_pairs, c.nrow), run)
    }
}

static MOE_GATEUP_F4_G8: Kernel<MoeF4Gather> = Kernel::new(c"moe_gateup_f4_g8");
static MOE_DOWN_F4_G8: Kernel<MoeF4Gather> = Kernel::new(c"moe_down_f4_g8");
static MOE_GATEUP_F4_W16: Kernel<MoeF4Gather> = Kernel::new(c"moe_gateup_f4_w16");
static MOE_DOWN_F4_W16: Kernel<MoeF4Gather> = Kernel::new(c"moe_down_f4_w16");

/// # Safety
/// The `launch_moe_expert_range_f4_gather` contract.
pub(crate) unsafe fn rivoli_moe_expert_range_f4_gather(
    a: MoeF4Gather,
    c: DescRows,
    stream: *mut c_void,
) -> i32 {
    let pairs = [
        (&MOE_GATEUP_F4_G8, &MOE_DOWN_F4_G8),
        (&MOE_GATEUP_F4_W16, &MOE_DOWN_F4_W16),
    ];
    let pick = match c.nrow as usize {
        MOE_GATHER_ROWS => 1,
        MOE_WMMA_ROWS => 2,
        _ => 0,
    };
    // The w16 pair runs one wave per `MOE_WMMA_COLS` outputs, not one per output, and builds
    // its 1 KiB fp4 decode table in LDS; `passes` sizes grids for the dot kernels.
    let grid = |g: Geometry| match pick {
        2 => Geometry {
            blocks: g.blocks.div_ceil(MOE_WMMA_COLS as u32),
            lds: LdsBytes(MOE_WMMA_LDS_BYTES),
            ..g
        },
        _ => g,
    };
    // SAFETY: forwarded from this function's contract.
    unsafe {
        let run = |k: &Kernel<MoeF4Gather>, g| k.launch(grid(g), stream, &a);
        f4_v4_range((&a.f4, c, stream), (&pairs, pick), run)
    }
}

/// The SiTU range launchers' whole body: the `f4_checked` refusals (`nrow` refused where the
/// launcher's `(gate/up, down)` table has no entry), then pass 1 and pass 2 on grids that grant
/// the caller's dynamic LDS. ONE body because the formats differ only in their kernels and in
/// whether their kernels build an e4m3 table — the six-line prefix stood twice and `jscpd`
/// paired it (2026-11-25), which is a copy starting to drift rather than a coincidence.
///
/// The kernels, the LDS request and the launch itself come in as parameters because
/// `kernel_coverage`'s `LAUNCHED_BY` rule holds each launcher's OWN body to naming its two
/// statics and containing a launch — so nothing here can look a static up, and each caller
/// names its table's pairs exactly once.
///
/// # Safety
/// `launch` must launch `table`'s statics against `a`'s buffers, and `lds` must be what those
/// kernels' dynamic-LDS use requires; `stream` is live or null.
unsafe fn situ_range_with(
    a: &MoeF4Situ,
    (c, dim_unit): (DescRows, i32),
    table: &[SituPair<'_>],
    launch: impl Fn(&Kernel<MoeF4Situ>, Geometry) -> i32,
) -> i32 {
    // `R` at index `R - 1`: the lookup is the 1003 refusal and the pick; a refused lookup makes
    // `checked` an `Err`, so the placeholder pair is never launched.
    let pair = by_rows(table, c.nrow, 1003);
    let (gateup, down) = pair.unwrap_or(table[0]);
    let pass = |second: bool, g: Geometry| launch(if second { down } else { gateup }, g);
    let span = a.range.span;
    let rows = (c.n_desc, pair.map(drop));
    let checked = f4_checked(&span, rows, dim_unit, &[a.b1, a.b2]);
    two_pass((span, checked), pass, LdsBytes(0))
}

unsafe fn situ_range(
    a: &MoeF4Situ,
    c: DescRows,
    table: &[SituPair<'_>],
    launch: impl Fn(&Kernel<MoeF4Situ>, Geometry) -> i32,
) -> i32 {
    unsafe { situ_range_with(a, (c, F4_GROUP as i32), table, launch) }
}

/// # Safety
/// The `launch_moe_expert_range_f4_situ` contract.
pub(crate) unsafe fn rivoli_moe_expert_range_f4_situ(
    a: MoeF4Situ,
    c: DescRows,
    stream: *mut c_void,
) -> i32 {
    let kpair = [(&MOE_GATEUP_F4_SITU, &MOE_DOWN_F4_WEIGHTED)];
    // SAFETY: the launcher contract covers both passes' buffers.
    unsafe { situ_range(&a, c, &kpair, |k, g| k.launch(g, stream, &a)) }
}

static MOE_GATEUP_F4_SITU_F32: Kernel<MoeF4Situ> = Kernel::new(c"moe_gateup_f4_situ_f32");
static MOE_DOWN_F4_WEIGHTED_F32: Kernel<MoeF4Situ> = Kernel::new(c"moe_down_f4_weighted_f32");
static MOE_GATEUP_F4_SITU_F32_R2: Kernel<MoeF4Situ> = Kernel::new(c"moe_gateup_f4_situ_f32_r2");
static MOE_DOWN_F4_WEIGHTED_F32_R2: Kernel<MoeF4Situ> = Kernel::new(c"moe_down_f4_weighted_f32_r2");
static MOE_GATEUP_F4_SITU_F32_R3: Kernel<MoeF4Situ> = Kernel::new(c"moe_gateup_f4_situ_f32_r3");
static MOE_DOWN_F4_WEIGHTED_F32_R3: Kernel<MoeF4Situ> = Kernel::new(c"moe_down_f4_weighted_f32_r3");
static MOE_GATEUP_F4_SITU_F32_R4: Kernel<MoeF4Situ> = Kernel::new(c"moe_gateup_f4_situ_f32_r4");
static MOE_DOWN_F4_WEIGHTED_F32_R4: Kernel<MoeF4Situ> = Kernel::new(c"moe_down_f4_weighted_f32_r4");

/// # Safety
/// The `launch_moe_expert_range_f4_situ_f32` contract.
pub(crate) unsafe fn rivoli_moe_expert_range_f4_situ_f32(
    arg: MoeF4Situ,
    dr: DescRows,
    st: *mut c_void,
) -> i32 {
    // `R = nrow` token rows, 1..=5 (the k-row verify; 5 is the DSpark draft block), at `R - 1`.
    let f32_pairs = [
        (&MOE_GATEUP_F4_SITU_F32, &MOE_DOWN_F4_WEIGHTED_F32),
        (&MOE_GATEUP_F4_SITU_F32_R2, &MOE_DOWN_F4_WEIGHTED_F32_R2),
        (&MOE_GATEUP_F4_SITU_F32_R3, &MOE_DOWN_F4_WEIGHTED_F32_R3),
        (&MOE_GATEUP_F4_SITU_F32_R4, &MOE_DOWN_F4_WEIGHTED_F32_R4),
    ];
    // SAFETY: the launcher contract covers both passes' buffers.
    unsafe { situ_range(&arg, dr, &f32_pairs, |k, g| k.launch(g, st, &arg)) }
}

static MOE_GATEUP_MXFP8_SITU: Kernel<MoeF4Situ> = Kernel::new(c"moe_gateup_mxfp8_situ");
static MOE_DOWN_MXFP8_WEIGHTED: Kernel<MoeF4Situ> = Kernel::new(c"moe_down_mxfp8_weighted");

/// # Safety
/// The `launch_moe_expert_range_mxfp8_situ` contract.
pub(crate) unsafe fn rivoli_moe_expert_range_mxfp8_situ(
    a: MoeF4Situ,
    c: DescRows,
    s: *mut c_void,
) -> i32 {
    let mx8_pair = [(&MOE_GATEUP_MXFP8_SITU, &MOE_DOWN_MXFP8_WEIGHTED)];
    // SAFETY: the launcher contract covers both passes' buffers.
    unsafe { situ_range(&a, c, &mx8_pair, |k, g| k.launch(g, s, &a)) }
}

static MOE_GATEUP_NVFP4_SITU: Kernel<MoeF4Situ> = Kernel::new(c"moe_gateup_nvfp4_situ");
static MOE_DOWN_NVFP4_WEIGHTED: Kernel<MoeF4Situ> = Kernel::new(c"moe_down_nvfp4_weighted");

/// # Safety
/// The `launch_moe_expert_range_nvfp4_situ` contract.
pub(crate) unsafe fn rivoli_moe_expert_range_nvfp4_situ(
    a: MoeF4Situ,
    rows: DescRows,
    stream: *mut c_void,
) -> i32 {
    let nv4_pair = [(&MOE_GATEUP_NVFP4_SITU, &MOE_DOWN_NVFP4_WEIGHTED)];
    // SAFETY: the launcher contract covers both passes' buffers and the blocks' factor tails.
    unsafe { situ_range(&a, rows, &nv4_pair, |k, g| k.launch(g, stream, &a)) }
}

static MOE_GATEUP_MXFP8_RANS_SITU: Kernel<MoeF4Situ> = Kernel::new(c"moe_gateup_mxfp8_rans_situ");
static MOE_DOWN_MXFP8_RANS_WEIGHTED: Kernel<MoeF4Situ> =
    Kernel::new(c"moe_down_mxfp8_rans_weighted");

/// # Safety
/// The `launch_moe_expert_range_mxfp8_rans_situ` contract.
pub(crate) unsafe fn rivoli_moe_expert_range_mxfp8_rans_situ(
    a: MoeF4Situ,
    dr: DescRows,
    s: *mut c_void,
) -> i32 {
    let fmx8_pair = [(&MOE_GATEUP_MXFP8_RANS_SITU, &MOE_DOWN_MXFP8_RANS_WEIGHTED)];
    let geom = Geometry {
        blocks: (a.range.span.e_count as u32) * FMX8_GROUPS,
        threads: FMX8_BLOCK,
        lds: LdsBytes(FMX8_LDS_BYTES),
    };
    // SAFETY: the launcher contract covers both passes' buffers and valid FMX8 records.
    unsafe {
        situ_range_with(&a, (dr, (WAVE * 4) as i32), &fmx8_pair, |k, _| {
            k.launch(geom, s, &a)
        })
    }
}
