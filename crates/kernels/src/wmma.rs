//! The matrix-core tile loop every prefill GEMM shares: `D[16 × 16] = A · Bᵀ` through
//! `v_wmma_f32_16x16x16_bf16`, over a block-scaled weight format named by [`WCol`].
//! `moe_wmma.rs` (fp4, e8m0 scales) and `gemm_fp8_wmma.rs` (fp8 e4m3, f32 scales) plug in.
//!
//! **Why bf16, and why the inputs are exact.** gfx1151 (RDNA 3.5) has no fp8/fp4 WMMA; bf16 and
//! fp16 run at the same rate. Every operand here is exactly a bf16: the activations are
//! `act_quant`'s fp8 values times a power-of-two scale (`fast_round_scale`), so they keep 3
//! mantissa bits and an f32 exponent; an e2m1 weight has 2 mantissa bits, an e4m3 one 3 (its
//! subnormals too: `m/8 · 2^-6` needs 3 bits at exponent `2^-9..2^-7`). fp16 would lose the far
//! exponents. The weight block scale is applied after each 32-wide group's two WMMAs, in f32.
//! So the products are exact and only the summation differs from the dot kernels — which is
//! why every user is scored against an oracle at a measured tolerance, not bit for bit.
//!
//! **The accumulator is not IEEE.** Measured on gfx1151, 2026-12-09
//! (`/var/cache/rivoli/scratch/wmma-probe`): it truncates — an exact small-integer sum comes
//! back low under cancellation (`-6 → c0c0000b`, 11 ulp), at worst `2^-22.06 · Σ|terms|` per
//! WMMA over 5.1M outputs. That bound, not bit identity, is what the gates hold.
//!
//! **Layouts** (measured with the same probe, 256/256 exact on non-negative inputs): lane `l`'s
//! A operand is row `l % 16`'s 16 `k` values, its B operand column `l % 16`'s; lanes 16..31
//! repeat lanes 0..15 (zeroing them breaks the result). D's element `v` of lane `l` is row
//! `2v + l / 16`, column `l % 16`.
//!
//! Not built for gfx1010 (no WMMA); the secondary object never runs a prefill.

use core::simd::Simd;

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.amdgcn.wmma.f32.16x16x16.bf16"]
    fn wmma_bf16(a: Simd<i16, 16>, b: Simd<i16, 16>, c: Simd<f32, 8>) -> Simd<f32, 8>;
}

/// Rows per tile: the WMMA's M.
pub(crate) const T: usize = 16;
/// The scale group along `k`: two WMMA k-steps.
pub(crate) const GROUP: usize = 32;

/// One lane's weight row (its D column) in a block-scaled format.
pub(crate) trait WCol: Copy {
    /// One 32-wide group's packed weights.
    type Bytes: Copy;
    /// One group's stored scale.
    type Scale: Copy;
    /// Groups `g0 .. g0 + G`'s weights, one load burst.
    unsafe fn bytes<const G: usize>(self, g0: usize) -> [Self::Bytes; G];
    /// Groups `g0 .. g0 + G`'s scales.
    unsafe fn scales<const G: usize>(self, g0: usize) -> [Self::Scale; G];
    /// Half `h` (16 weights) of a group as the B operand, unscaled, through the format's
    /// LDS decode table.
    unsafe fn half(lut: *const u32, b: &Self::Bytes, h: usize) -> Simd<i16, 16>;
    fn scale(s: Self::Scale) -> f32;
}

/// What every group of one tile reads besides the weights: the format's decode table and the
/// lane's A row.
#[derive(Clone, Copy)]
pub(crate) struct Src {
    pub(crate) lut: *const u32,
    pub(crate) a: *const f32,
}

/// 16 consecutive activations as the A operand. Truncation is exact on bf16-valued input (the
/// module header's argument); pairs pack low element first, the `k` order.
#[inline(always)]
unsafe fn acts(x: *const f32) -> Simd<i16, 16> {
    let v: [u32; 16] = *x.cast();
    let words: [u32; 8] = core::array::from_fn(|i| (v[2 * i] >> 16) | (v[2 * i + 1] & 0xFFFF_0000));
    core::mem::transmute(words)
}

/// `D = A · Bᵀ` over `k` for `N` columns sharing one A: lane `l` streams A row `l % 16` from
/// `src.a` and column `p`'s row from `b[p]`; each group's two WMMAs start from zero and land in
/// the running sum times the scale of THIS lane's D column (the column `l % 16` of the D layout,
/// which is the lane's own B column). `LINE` groups load per burst (`chunk`).
#[inline(always)]
pub(crate) unsafe fn tile_dot<const N: usize, const LINE: usize, C: WCol>(
    src: Src,
    b: [C; N],
    k: usize,
) -> [Simd<f32, 8>; N] {
    let mut acc = [Simd::<f32, 8>::splat(0.0); N];
    let groups = k / GROUP;
    let full = groups - groups % LINE;
    let mut g = 0;
    while g < full {
        chunk::<N, LINE, C>(src, &b, g, &mut acc);
        g += LINE;
    }
    while g < groups {
        chunk::<N, 1, C>(src, &b, g, &mut acc);
        g += 1;
    }
    acc
}

/// `G <= 8` groups from group `g0`, every weight and scale loaded before the first WMMA. Each
/// lane walks its own row, so a per-group load touched 16 lines per instruction and came back
/// to each line across the compute between; the lines were evicted in between and refetched
/// (plant 2026-12-09, fp4 5120 × 2304: weight loads pinned to one address took gate/up 17.3 →
/// 3.5 ms, activation loads pinned 17.3 → 15.4 ms). One burst per 128-byte line fetches it once.
#[inline(always)]
unsafe fn chunk<const N: usize, const G: usize, C: WCol>(
    src: Src,
    b: &[C; N],
    g0: usize,
    acc: &mut [Simd<f32, 8>; N],
) {
    let w: [[C::Bytes; G]; N] = core::array::from_fn(|p| b[p].bytes::<G>(g0));
    let s: [[C::Scale; G]; N] = core::array::from_fn(|p| b[p].scales::<G>(g0));
    // Unrolled by hand: a rolled `g` loop indexes `w` dynamically, which puts it in scratch
    // (53 scratch ops measured in the first fp4 build of this chunk, 4 WMMAs in the body).
    macro_rules! unroll {
        ($($g:literal)*) => {$(
            if $g < G {
                group::<N, C>(src, core::array::from_fn(|p| (w[p][$g], s[p][$g])), g0 + $g, acc);
            }
        )*};
    }
    unroll!(0 1 2 3 4 5 6 7);
}

/// One 32-wide group `g` of each column's `(weights, scale)`: two WMMAs from zero per column,
/// then the running sum plus the part times this lane's column scale.
#[inline(always)]
unsafe fn group<const N: usize, C: WCol>(
    src: Src,
    ws: [(C::Bytes, C::Scale); N],
    g: usize,
    acc: &mut [Simd<f32, 8>; N],
) {
    let mut part = [Simd::<f32, 8>::splat(0.0); N];
    for h in 0..2 {
        let av = acts(src.a.add(g * GROUP + h * 16));
        for p in 0..N {
            part[p] = wmma_bf16(av, C::half(src.lut, &ws[p].0, h), part[p]);
        }
    }
    for p in 0..N {
        acc[p] += part[p] * Simd::splat(C::scale(ws[p].1));
    }
}
