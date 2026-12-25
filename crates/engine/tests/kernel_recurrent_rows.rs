//! `short_conv_silu_rows_f32` and `gated_delta_recurrent_rows_f32`, and the delta attention chain
//! over them, bit for bit against one-row launches.
//!
//! The one-row kernels are the reference: `kernel_k3_conv_norm.rs` and `kernel_k3_recurrent.rs`
//! score them against the first-party captures, and the bit-identity gate against their C twins. So
//! a tile has no tolerance: one word off its row-by-row run is a defect (NaN is compared as a
//! class). Each differential also scores a wrong tile (the rows in the wrong order, or the carry
//! not advanced), which must differ on the same data, or the data prove nothing.
//!
//! RED PROOFS to plant in `crates/kernels/src/recurrent.rs` on the first device run: in the
//! convolution, `input(r + j)` for `input(r + 1 + j)` reddens the first test; in the recurrence,
//! `lo * lo` alone for the pair's sum, or `first` dropped from `state`, reddens the second at `head_dim` 128 and leaves 32 and 64 green.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]

mod common;
use common::{
    Got, Lcg, Want, assert_guards, back, dev, f32b, f32v, fill, launched_prefix, nan_class_diff,
    ok, padded,
};
use rivoli_backend::hip::{
    DeltaInputs, GatedDelta, GatedDeltaRows, HeadCount, HeadDim, ShortConv, ShortConvRows,
    launch_gated_delta_recurrent_f32, launch_gated_delta_recurrent_rows_f32,
    launch_short_conv_silu_f32, launch_short_conv_silu_rows_f32,
};
use rivoli_engine::device::DeviceBuf;
use rivoli_engine::kda::{
    KdaGeom, KdaProjected, KdaScratch, KdaStep, KdaWeights, advance, gated_norm,
};
use rivoli_engine::recurrent_carry::{Carry, RowCarry};
use std::ops::Range;
use std::ptr::{null, null_mut};

/// Tile lengths: one row, fewer rows than taps, as many, and past them.
const ROWS: [usize; 5] = [1, 2, 3, 4, 9];
/// Floats between a tile's rows where a caller stacks other projections beside them.
const GAP: usize = 37;

/// What a run over a tile leaves: every row's output, then the carry.
struct Left {
    out: Vec<f32>,
    carry: Vec<f32>,
}

impl Left {
    fn differing(&self, other: &Self) -> usize {
        [(&self.out, &other.out), (&self.carry, &other.carry)]
            .map(|(a, b)| nan_class_diff(Want(a), Got(b)).differing)
            .iter()
            .sum()
    }

    /// The tile holds the row-by-row words, and `wrong` does not.
    fn holds(&self, want: &Self, wrong: &Self, case: &str) {
        assert!(!want.out.is_empty(), "{case}: nothing examined");
        assert!(want.out.iter().any(|x| x.is_finite() && *x != 0.0));
        assert_eq!(
            self.differing(want),
            0,
            "{case}: words off the row-by-row run"
        );
        let red = self.differing(wrong);
        assert!(red > 0, "{case}: cannot see a wrong tile");
        println!("{case}: identical; a wrong tile moves {red} words");
    }
}

/// Launch over a sentinel-padded `out` of `n` floats and a copy of `carry`, and read both back.
fn leave(
    n: usize,
    carry: &[f32],
    case: &str,
    launch: impl FnOnce(*mut f32, *mut f32) -> anyhow::Result<()>,
) -> Left {
    let mut o = dev(&f32b(&padded(&vec![0.0; n])));
    let mut c = dev(&f32b(&padded(carry)));
    ok(launch(o.ptr_mut().cast(), c.ptr_mut().cast()), case);
    let read = |b: &DeviceBuf, n| launched_prefix(f32v(&back(b)), n, case);
    Left {
        out: read(&o, n),
        carry: read(&c, carry.len()),
    }
}

/// `n` draws with an infinity and a NaN among them once there is room for finite neighbours.
fn adversarial(n: usize, salt: u64, scale: f32) -> Vec<f32> {
    let mut v = fill(n, salt, scale);
    if n > 512 {
        v[n / 3] = f32::INFINITY;
        v[n / 2] = f32::NAN;
        v[n / 5] = -0.0;
    }
    v
}

#[test]
fn a_convolved_tile_is_its_rows_one_by_one() {
    for (channels, taps) in [(8192, 4), (257, 4), (33, 16), (1, 2)] {
        for rows in ROWS {
            conv_case(channels, taps, rows);
        }
    }
}

fn conv_case(channels: usize, taps: usize, rows: usize) {
    let case = format!("conv {channels}x{taps}, {rows} rows");
    let stride = channels + GAP;
    let cur = dev(&f32b(&adversarial(rows * stride, 0xc0, 4.0)));
    let w = dev(&f32b(&fill(channels * taps, 0xc1, 1.0)));
    let win = adversarial(channels * taps, 0xc2, 4.0);
    let (cur, w): (*const f32, *const f32) = (cur.ptr().cast(), w.ptr().cast());
    // SAFETY (each launch): buffers of the shapes above, joined by `back` before they drop.
    let tile = leave(rows * channels, &win, &case, |out, win| unsafe {
        let one = ShortConv {
            cur,
            w,
            win,
            out,
            channels: channels as i32,
            taps: taps as i32,
        };
        let tile = ShortConvRows {
            one,
            rows: rows as i32,
            cur_stride: stride as i32,
        };
        launch_short_conv_silu_rows_f32(tile, null_mut())
    });
    let by_row = |from: &dyn Fn(usize) -> usize| {
        leave(rows * channels, &win, &case, |out, win| {
            (0..rows).try_for_each(|r| unsafe {
                let (cur, out) = (cur.add(from(r) * stride), out.add(r * channels));
                launch_short_conv_silu_f32(cur, w, channels, taps, win, out, null_mut())
            })
        })
    };
    if rows == 1 {
        let stale = Left {
            out: tile.out.clone(),
            carry: win.clone(),
        };
        return tile.holds(&by_row(&|r| r), &stale, &case);
    }
    tile.holds(&by_row(&|r| r), &by_row(&|r| rows - 1 - r), &case);
}

/// The recurrence's inputs over a tile, on the device.
struct Delta {
    heads: usize,
    dim: usize,
    rows: usize,
    qkv: [DeviceBuf; 3],
    decay: DeviceBuf,
    beta: DeviceBuf,
    a_log: DeviceBuf,
    dt_bias: DeviceBuf,
    state: Vec<f32>,
}

impl Delta {
    fn drawn((heads, dim): (usize, usize), rows: usize) -> Self {
        let ch = heads * dim;
        let of = |n, salt, scale| dev(&f32b(&fill(n, salt, scale)));
        let mut state = fill(ch * dim, 0xd7, 1.0);
        if dim > 2 {
            state[ch * dim / 2] = f32::INFINITY;
        }
        Self {
            heads,
            dim,
            rows,
            qkv: [0xd0, 0xd1, 0xd2].map(|salt| of(rows * ch, salt, 1.0)),
            // Wide and narrow gates in one draw: the decay reaches both of its ends.
            decay: dev(&f32b(&adversarial(rows * ch, 0xd3, 8.0))),
            beta: of(rows * (heads + GAP), 0xd4, 4.0),
            a_log: of(heads, 0xd5, 2.0),
            dt_bias: of(ch, 0xd6, 1.0),
            state,
        }
    }

    /// Row `r`'s operands.
    fn row(&self, r: usize) -> DeltaInputs {
        let at = |b: &DeviceBuf, i: usize| b.ptr().cast::<f32>().wrapping_add(i);
        let ch = self.heads * self.dim;
        let [q, k, v] = [0, 1, 2].map(|p| at(&self.qkv[p], r * ch));
        DeltaInputs {
            q,
            k,
            v,
            decay: at(&self.decay, r * ch),
            beta: at(&self.beta, r * (self.heads + GAP)),
            a_log: at(&self.a_log, 0),
            dt_bias: at(&self.dt_bias, 0),
        }
    }

    fn tile(&self, case: &str) -> Left {
        let n = self.rows * self.heads * self.dim;
        leave(n, &self.state, case, |out, state| {
            let one = GatedDelta {
                inp: self.row(0),
                state,
                out,
                head_dim: self.dim as i32,
                lower_bound: -5.0,
            };
            // SAFETY: buffers of the shapes drawn, joined by `back` before they drop.
            unsafe { launch_gated_delta_recurrent_rows_f32(self.block(one), null_mut()) }
        })
    }

    fn block(&self, one: GatedDelta) -> GatedDeltaRows {
        GatedDeltaRows {
            one,
            heads: self.heads as i32,
            rows: self.rows as i32,
            beta_stride: (self.heads + GAP) as i32,
        }
    }

    /// One launch per row, row `r` of the output from row `from(r)` of the input.
    fn by_row(&self, case: &str, from: impl Fn(usize) -> usize) -> Left {
        let ch = self.heads * self.dim;
        leave(self.rows * ch, &self.state, case, |out, state| {
            (0..self.rows).try_for_each(|r| {
                let i = self.row(from(r));
                let (heads, dim) = (HeadCount(self.heads), HeadDim(self.dim));
                // SAFETY: as in `tile`.
                unsafe {
                    launch_gated_delta_recurrent_f32(
                        i.q,
                        i.k,
                        i.v,
                        i.decay,
                        i.beta,
                        i.a_log,
                        i.dt_bias,
                        heads,
                        dim,
                        -5.0,
                        state,
                        out.add(r * ch),
                        null_mut(),
                    )
                }
            })
        })
    }
}

#[test]
fn a_recurrent_tile_is_its_rows_one_by_one() {
    for shape in [(64, 128), (3, 128), (4, 32), (3, 64), (2, 2), (1, 1)] {
        for rows in ROWS {
            let case = format!("gated delta {}x{}, {rows} rows", shape.0, shape.1);
            let d = Delta::drawn(shape, rows);
            let (tile, want) = (d.tile(&case), d.by_row(&case, |r| r));
            // One row has no order to get wrong; its wrong tile leaves the state unmoved.
            let mut wrong = d.by_row(&case, |r| rows - 1 - r);
            if rows == 1 {
                wrong.carry.clone_from(&d.state);
            }
            tile.holds(&want, &wrong, &case);
        }
    }
}

#[test]
fn the_recurrent_tile_refuses_what_it_cannot_run() {
    let one = |dim: i32, lower_bound: f32| GatedDelta {
        inp: DeltaInputs {
            q: null(),
            k: null(),
            v: null(),
            decay: null(),
            beta: null(),
            a_log: null(),
            dt_bias: null(),
        },
        state: null_mut(),
        out: null_mut(),
        head_dim: dim,
        lower_bound,
    };
    // SAFETY: every row is refused before a launch.
    let delta = |one, (heads, rows, beta_stride)| unsafe {
        let tile = GatedDeltaRows {
            one,
            heads,
            rows,
            beta_stride,
        };
        launch_gated_delta_recurrent_rows_f32(tile, null_mut())
    };
    assert_guards([
        (1001, "no heads", delta(one(128, -5.0), (0, 2, 64))),
        (1001, "no rows", delta(one(128, -5.0), (64, 0, 64))),
        (
            1001,
            "beta rows overlap",
            delta(one(128, -5.0), (64, 2, 63)),
        ),
        (
            1001,
            "blocks past int",
            delta(one(128, -5.0), (i32::MAX, 1, i32::MAX)),
        ),
        (1002, "a state past LDS", delta(one(256, -5.0), (64, 2, 64))),
        (1003, "a ragged ladder", delta(one(96, -5.0), (64, 2, 64))),
        (
            1006,
            "a bound outside the gate",
            delta(one(128, 0.0), (64, 2, 64)),
        ),
    ]);
}

#[test]
fn the_convolved_tile_refuses_what_it_cannot_run() {
    // SAFETY: every row is refused before a launch.
    let conv = |channels, taps, rows, cur_stride| unsafe {
        let one = ShortConv {
            cur: null(),
            w: null(),
            win: null_mut(),
            out: null_mut(),
            channels,
            taps,
        };
        let tile = ShortConvRows {
            one,
            rows,
            cur_stride,
        };
        launch_short_conv_silu_rows_f32(tile, null_mut())
    };
    assert_guards([
        (1001, "no channels", conv(0, 4, 2, 8)),
        (1001, "no rows", conv(8, 4, 0, 8)),
        (1001, "rows overlap", conv(8, 4, 2, 7)),
        (1002, "one tap", conv(8, 1, 2, 8)),
        (1002, "17 taps", conv(8, 17, 2, 8)),
    ]);
}

/// A layer of the chain with drawn weights and `rows` projected rows.
struct Layer {
    geom: KdaGeom,
    rows: usize,
    bufs: Vec<DeviceBuf>,
}

impl Layer {
    fn drawn(rows: usize) -> Self {
        let geom = KdaGeom {
            heads: 64,
            head_dim: 128,
            taps: 4,
            lower_bound: -5.0,
            eps: 1e-5,
        };
        let (ch, tile) = (geom.channels(), rows * geom.channels());
        let mut salt = Lcg(0xe0);
        let mut of = |n: usize, scale: f32| {
            salt.f();
            dev(&f32b(&fill(n, salt.0, scale)))
        };
        // The order `step` reads them in.
        let bufs = vec![
            of(3 * ch * geom.taps, 1.0),
            of(geom.heads, 2.0),
            of(ch, 1.0),
            of(geom.head_dim, 1.0),
            of(rows * (3 * ch + GAP), 1.0),
            of(tile, 8.0),
            of(rows * geom.heads, 4.0),
            of(tile, 4.0),
        ];
        Self { geom, rows, bufs }
    }

    fn step(&self) -> KdaStep {
        let at = |b: usize, i: usize| self.bufs[b].ptr().cast::<f32>().wrapping_add(i);
        let (geom, ch) = (self.geom, self.geom.channels());
        KdaStep {
            geom,
            w: KdaWeights {
                conv: [0, 1, 2].map(|p| at(0, p * ch * geom.taps)),
                a_log: at(1, 0),
                dt_bias: at(2, 0),
                norm: at(3, 0),
            },
            x: KdaProjected {
                qkv: [0, 1, 2].map(|p| at(4, p * ch)),
                qkv_stride: 3 * ch + GAP,
                decay: at(5, 0),
                beta: at(6, 0),
                beta_stride: geom.heads,
                gate: at(7, 0),
            },
        }
    }

    fn carry(&self) -> Carry {
        ok(
            Carry::new(self.geom.state_bytes(), self.geom.window_bytes()),
            "carry",
        )
    }

    fn scratch(&self) -> KdaScratch {
        ok(KdaScratch::new(&self.geom, self.rows), "scratch")
    }

    /// What `rows` rows in ranges of `at_once` leave: the normed heads, then the carry.
    fn ran(&self, rows: usize, at_once: usize) -> Left {
        let mut run = Run::of(self);
        run.walk(0..rows, at_once);
        // SAFETY: `step`'s buffers live in `self`, at the shapes `drawn` gives them.
        ok(
            unsafe { gated_norm(&self.step(), rows, &mut run.sc) },
            "norm",
        );
        let mut normed = Vec::new();
        let bytes = rows * self.geom.channels() * size_of::<f32>();
        // The read of the carry joins the device before the raw copy below.
        let carry = words(&run.carry);
        // SAFETY: `normed` holds `rows` rows, written and joined above.
        ok(
            unsafe { DeviceBuf::copy_out_raw(run.sc.normed(), bytes, &mut normed) },
            "normed",
        );
        Left {
            out: f32v(&normed),
            carry,
        }
    }
}

/// One sequence through a [`Layer`].
struct Run<'a> {
    layer: &'a Layer,
    carry: Carry,
    sc: KdaScratch,
}

impl<'a> Run<'a> {
    fn of(layer: &'a Layer) -> Self {
        Self {
            layer,
            carry: layer.carry(),
            sc: layer.scratch(),
        }
    }

    /// Advance over `rows`, in ranges of at most `at_once` rows.
    fn walk(&mut self, rows: Range<usize>, at_once: usize) {
        let step = self.layer.step();
        for from in rows.clone().step_by(at_once) {
            let part = from..rows.end.min(from + at_once);
            // SAFETY: `step`'s buffers live in the layer, at the shapes `drawn` gives them.
            let advanced = unsafe { advance(&step, part, &mut self.carry, &mut self.sc) };
            ok(advanced, "advance");
        }
    }
}

fn words(c: &Carry) -> Vec<f32> {
    [&c.state, &c.windows].map(|b| f32v(&back(b))).concat()
}

#[test]
fn a_tile_of_the_chain_is_its_rows_one_by_one() {
    let layer = Layer::drawn(9);
    let (tile, want) = (layer.ran(9, 9), layer.ran(9, 1));
    // The wrong tile forgets the carry of the first range.
    let mut run = Run::of(&layer);
    run.walk(4..9, 5);
    let wrong = Left {
        out: want.out.clone(),
        carry: words(&run.carry),
    };
    tile.holds(&want, &wrong, "chain, 9 rows");
}

#[test]
fn keeping_k_rows_of_a_step_is_running_k_rows() {
    let layer = Layer::drawn(5);
    for kept in 1..=5 {
        let mut sc = layer.scratch();
        let mut rows = RowCarry::new(layer.carry(), Some(layer.carry()));
        let mut step = |carry: &mut Carry, part: Range<usize>| {
            // SAFETY: as in `Run::walk`.
            unsafe { advance(&layer.step(), part, carry, &mut sc) }
        };
        ok(rows.run(5, &mut step), "run");
        let whole = words(rows.live_mut());
        ok(rows.live_mut().reset(), "reset");
        ok(rows.run(5, &mut step), "run again");
        ok(rows.keep(kept, &mut step), "keep");
        let got = words(rows.live_mut());
        let want = layer.ran(kept, 1).carry;
        let off = nan_class_diff(Want(&want), Got(&got)).differing;
        assert_eq!(off, 0, "keeping {kept} of 5 rows");
        let same = nan_class_diff(Want(&whole), Got(&got)).differing == 0;
        assert_eq!(same, kept == 5, "{kept} rows cannot tell a cut from no cut");
    }
}
