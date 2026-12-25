//! The many-row body of `gemm_bf16` and `gemm_bf16_grouped`: a wave holds a register tile of
//! [`R`] rows by [`U`] outputs, so a weight it loads serves every row and an activation every
//! output.

use crate::gpu::{bid, fma, for_i32, lds, tid};
use crate::prelude::formats::bf16f;
use crate::prelude::reduce::{WAVE, sync_threads, wave_sum};
use crate::prelude::rowview::{Align16, for_strided};
use core::intrinsics::{unchecked_div, unchecked_rem};
use rivoli_abi::geom::{
    GEMM_TILE_BLOCK_OUTPUTS, GEMM_TILE_BLOCK_ROWS, GEMM_TILE_OUTPUTS, GEMM_TILE_ROWS,
    GEMM_TILE_WINDOW,
};
use rivoli_abi::kernarg::GemmBf16;

const R: usize = GEMM_TILE_ROWS as usize;
const U: usize = GEMM_TILE_OUTPUTS as usize;
const BLOCK_ROWS: usize = GEMM_TILE_BLOCK_ROWS as usize;
const BLOCK_OUTPUTS: usize = GEMM_TILE_BLOCK_OUTPUTS as usize;
/// The row groups a block's waves split.
const ROW_GROUPS: usize = BLOCK_ROWS / R;
/// Columns of one window: eight contiguous columns to a thread.
const WINDOW: usize = GEMM_TILE_WINDOW as usize;
/// The threads that share one line of a window.
const LINE: usize = WINDOW / 8;
/// Words of one LDS park of either side: a line per activation row, a line per pair of outputs.
const PARK: usize = BLOCK_ROWS * WINDOW;
/// Blocks of rows swept over every output before the next rows: these rows stay in cache while the
/// weights stream past once. GLM-5.3-Flash's 4096-wide projection runs at 2.5 TFLOP/s with one, 3.8
/// with two, 5.1 with four and 5.9 with eight; twelve and sixteen are within the noise of eight
/// (gfx1151, 512 rows, 2026-12-25).
const SWEEP: usize = 8;

/// `[f(0), …, f(7)]`, straight-line.
#[inline(always)]
fn eight<T>(mut f: impl FnMut(usize) -> T) -> [T; 8] {
    [f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7)]
}

/// [`eight`] of four.
#[inline(always)]
fn four<T>(mut f: impl FnMut(usize) -> T) -> [T; 4] {
    [f(0), f(1), f(2), f(3)]
}

/// The accumulators, `[row][output]`.
type Tile = [[f32; U]; R];

/// Fold one of this lane's columns into the tile. Neighbours in this order share no operand, which
/// is what lets the compiler issue them in pairs (VOPD wants its sources in different banks).
#[inline(always)]
fn fold(acc: &mut Tile, x: [f32; R], w: [f32; U]) {
    eight(|d| {
        eight(|q| {
            let u = (q + d) % U;
            acc[q][u] = fma(x[q], w[u], acc[q][u]);
        })
    });
}

/// The operands of a launch, and where this block starts in them. Past the last row or output its
/// waves fold the last one's operands and store nothing.
#[derive(Clone, Copy)]
struct Block<X> {
    a: GemmBf16,
    /// `x_row(r, c)`: the row of `a.x` that activation row `r` reads for the block at output `c`.
    x_row: X,
    r0: usize,
    c0: usize,
}

impl<X: Fn(usize, usize) -> usize> Block<X> {
    #[inline(always)]
    unsafe fn new(a: GemmBf16, x_row: X) -> Self {
        let rows = (a.m as usize).div_ceil(BLOCK_ROWS);
        let sweep = (a.n as usize).div_ceil(BLOCK_OUTPUTS) * SWEEP;
        // SAFETY (all three): `n > 0` (1001), and a block past `first` has rows left.
        let first = unchecked_div(bid() as usize, sweep) * SWEEP;
        let b = unchecked_rem(bid() as usize, sweep);
        let here = (rows - first).min(SWEEP);
        Self {
            a,
            x_row,
            r0: (first + unchecked_rem(b, here)) * BLOCK_ROWS,
            c0: unchecked_div(b, here) * BLOCK_OUTPUTS,
        }
    }

    #[inline(always)]
    unsafe fn x(&self, r: usize) -> *const f32 {
        let r = (self.r0 + r).min(self.a.m as usize - 1);
        self.a.x.add((self.x_row)(r, self.c0) * self.a.k as usize)
    }

    #[inline(always)]
    unsafe fn w(&self, c: usize) -> *const u16 {
        let c = (self.c0 + c).min(self.a.n as usize - 1);
        self.a.w.add(c * self.a.k as usize)
    }

    #[inline(always)]
    unsafe fn store(&self, (r, c): (usize, usize), sum: f32) {
        let (r, c, n) = (self.r0 + r, self.c0 + c, self.a.n as usize);
        if r < self.a.m as usize && c < n {
            *self.a.out.add(r * n + c) = sum;
        }
    }
}

/// This thread's share of a window: eight columns of one activation row, and of two weight rows.
struct Share {
    x: *const f32,
    w: [*const u16; 2],
    /// Where both go in a park.
    at: usize,
}

impl Share {
    /// Park the window at `base`. The two outputs' weights of a column go into one word, the even
    /// output's low, so a lane folds two of them for one LDS load.
    #[inline(always)]
    unsafe fn park(&self, base: usize, (px, pw): (*mut f32, *mut u32)) {
        let x = self.x.add(base).cast::<[[f32; 4]; 2]>().read();
        let even = self.w[0].add(base).cast::<[u32; 4]>().read();
        let odd = self.w[1].add(base).cast::<[u32; 4]>().read();
        let low = |j: usize| even[j] & 0xffff | odd[j] << 16;
        let high = |j: usize| even[j] >> 16 | odd[j] & 0xffff_0000;
        // SAFETY: `at` is a multiple of 8: both parks are 16-byte aligned.
        let (px, pw) = (px.add(self.at), pw.add(self.at));
        *px.cast() = Align16(x[0]);
        *px.add(4).cast() = Align16(x[1]);
        *pw.cast() = Align16([low(0), high(0), low(1), high(1)]);
        *pw.add(4).cast() = Align16([low(2), high(2), low(3), high(3)]);
    }
}

/// A thread's lane, and the first row and output of its wave's tile in the block.
#[inline(always)]
fn tile_of(t: u32) -> (u32, usize, usize) {
    let wave = t as usize / WAVE;
    let (r, c) = (wave % ROW_GROUPS * R, wave / ROW_GROUPS * U);
    (t % WAVE as u32, r, c)
}

/// `t`, from a register the compiler knows nothing about.
#[inline(always)]
fn opaque(mut t: u32) -> u32 {
    // SAFETY: no instruction.
    unsafe {
        core::arch::asm!(
            "/* {t} */",
            t = inout(vgpr32) t,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    t
}

/// Park the first `wide` columns a window at a time and fold them. The parks alternate, as the
/// few-row body's do, so one barrier a window orders both.
#[inline(always)]
unsafe fn fold_windows<X: Fn(usize, usize) -> usize>(block: &Block<X>, wide: usize) -> Tile {
    let t = tid() as usize;
    let (lane, r, c) = tile_of(tid());
    let (line, col) = (t / LINE, t % LINE * 8);
    let share = Share {
        x: block.x(line).add(col),
        w: [block.w(2 * line).add(col), block.w(2 * line + 1).add(col)],
        at: line * WINDOW + col,
    };
    // This lane's first column of the tile's lines, in either park.
    let (at_x, at_w) = (r * WINDOW + lane as usize, c / 2 * WINDOW + lane as usize);
    let px = lds::<f32>();
    let pw = px.add(2 * PARK).cast::<u32>();
    let mut acc: Tile = [[0.0; U]; R];
    let mut base = 0;
    while base < wide {
        let park = base / WINDOW % 2 * PARK;
        let (px, pw) = (px.add(park), pw.add(park));
        share.park(base, (px, pw));
        sync_threads();
        for_strided::<{ WINDOW / WAVE }>(0, WINDOW, WAVE, |i| {
            let x = eight(|q| *px.add(at_x + q * WINDOW + i));
            let pairs = four(|u| *pw.add(at_w + u * WINDOW + i));
            let w = eight(|u| bf16f((pairs[u / 2] >> (u % 2 * 16)) as u16));
            fold(&mut acc, x, w);
        });
        base += WINDOW;
    }
    acc
}

/// Hand `add` the `(row, output, x, w)`s of the quarter tile at `(r, c)` of the block, for the
/// columns from `start`, this lane's first, up.
#[inline(always)]
unsafe fn fold_tail<X: Fn(usize, usize) -> usize>(
    block: &Block<X>,
    start: u32,
    (r, c): (usize, usize),
    mut add: impl FnMut(usize, usize, f32, f32),
) {
    let (x, w) = (four(|q| block.x(r + q)), four(|u| block.w(c + u)));
    for_i32(start, block.a.k, WAVE as u32, |i| {
        let (x, w) = (four(|q| *x[q].add(i)), four(|u| bf16f(*w[u].add(i))));
        four(|q| four(|u| add(q, u, x[q], w[u])));
    });
}

/// `gemm_bf16_outputs` for a [`GemmBf16::many_rows`] launch, whose first `wide` columns are whole
/// windows. Each output's arithmetic is the few-row body's: column `i` to lane
/// `i % 32`, each lane ascending with `fma`, then `wave_sum`.
///
/// **It must stay within 144 VGPRs.** Both bodies are one kernel, so this one's register count
/// bounds the waves in flight of a decode launch too: at 145 (nine waves a SIMD, not ten) an 8192 x
/// 128 product at four rows takes 34.0 us instead of 31.9 (gfx1151, 2026-12-25). Hence the tail by
/// quarters, whose row pointers are not all held at once, and [`opaque`], which stops what only the
/// tail and the stores read from staying in registers through the windows.
#[inline(always)]
pub(crate) unsafe fn gemm_bf16_tile(
    a: GemmBf16,
    wide: usize,
    x_row: impl Fn(usize, usize) -> usize,
) {
    let block = Block::new(a, x_row);
    let later = opaque(tid());
    let mut acc = fold_windows(&block, wide);
    let (lane, r, c) = tile_of(later);
    let mut quarter = |q0: usize, u0: usize| {
        fold_tail(
            &block,
            wide as u32 + lane,
            (r + q0, c + u0),
            |q, u, x, w| {
                let acc = &mut acc[q0 + q][u0 + u];
                *acc = fma(x, w, *acc);
            },
        );
    };
    quarter(0, 0);
    quarter(0, 4);
    quarter(4, 0);
    quarter(4, 4);
    eight(|q| {
        eight(|u| {
            let sum = wave_sum(acc[q][u]);
            if lane == 0 {
                block.store((r + q, c + u), sum);
            }
        })
    });
}
