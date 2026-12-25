//! The device half: the layer padded with zeros to widths the launchers take, which changes no
//! value. An RMS norm over `f` times as many words divides by `sqrt(f)` less, so its weight is
//! divided by `sqrt(f)` and the epsilon by `f`; both are powers of two here, hence exact.

use super::common::{back, dev, f32b, f32v, glm53_dims, u16b, u16v, u32v, zeros};
use super::reference::{GROUP, Layer, Mat, Run};
use super::snapshot::ROWS;
use super::{Off, Scored, TILES, scored};
use rivoli_core::num::{bf16_to_f32, f32_to_bf16};
use rivoli_engine::block_index::BlockRule;
use rivoli_engine::device::DeviceBuf;
use rivoli_engine::glm53::geometry::{Dims, FP8_BLOCK};
use rivoli_engine::glm53::sparse::{SparseScratch, SparseState, SparseStep, forward};
use rivoli_engine::glm53::weights::{IndexPin, SparsePin};
use rivoli_engine::resident::{Bf16Weight, Fp8Weight};

/// The attend's one latent width and its smallest head count.
const LATENT: usize = 512;
const HEADS: usize = 16;

/// The padded layer's sizes. `tile_rows` is what one scoring or attending launch takes.
fn dims(l: &Layer, tile_rows: usize) -> Dims {
    let mut d = glm53_dims(ROWS, ROWS);
    let wider = LATENT / l.kv_a.o;
    d.hidden = FP8_BLOCK;
    d.norm_eps = l.eps as f32 / wider as f32;
    let g = &mut d.sparse;
    (g.heads, g.head_dim) = (HEADS, l.head_dim);
    (g.q_rank, g.kv_rank) = (l.q_a.o * wider, LATENT);
    g.index.rule = BlockRule {
        group: GROUP,
        budget: l.budget,
        max_ctx: ROWS,
    };
    (g.index.heads, g.index.head_dim) = (l.head_weights.o, l.key.o);
    g.index.raw_width = 2 * l.key.o;
    g.index.tile_rows = tile_rows;
    d
}

/// `rows` as one `[o][i]` matrix, padded with zeros.
fn padded<'a, T: Copy + Default + 'a>(
    rows: impl Iterator<Item = &'a [T]>,
    [o, i]: [usize; 2],
) -> Vec<T> {
    let mut all = vec![T::default(); o * i];
    let mut held = all.chunks_exact_mut(i);
    for row in rows {
        held.next().unwrap()[..row.len()].copy_from_slice(row);
    }
    all
}

fn floats(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// The placed layer. The pin points into `held`.
struct Placed {
    held: Vec<DeviceBuf>,
}

impl Placed {
    fn place(&mut self, bytes: &[u8]) -> *const u8 {
        self.held.push(dev(bytes));
        self.held.last().unwrap().ptr()
    }

    fn row(&mut self, v: &[f64], len: usize, over: f64) -> *const f32 {
        let v: Vec<f32> = v.iter().map(|x| (x / over) as f32).collect();
        self.place(&f32b(&padded([&v[..]].into_iter(), [1, len])))
            .cast()
    }

    fn bf16<'a>(
        &mut self,
        rows: impl Iterator<Item = &'a [f32]>,
        [o_dim, i_dim]: [usize; 2],
    ) -> Bf16Weight {
        let w = padded(rows, [o_dim, i_dim]);
        let codes: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        assert!(w.iter().zip(&codes).all(|(&v, &c)| bf16_to_f32(c) == v));
        Bf16Weight {
            packed: self.place(&u16b(&codes)).cast(),
            o_dim,
            i_dim,
        }
    }

    fn fp8(&mut self, m: &Mat, [o_dim, i_dim]: [usize; 2]) -> Fp8Weight {
        let (codes, scale) = m.fp8();
        let tiles = o_dim.div_ceil(FP8_BLOCK) * i_dim.div_ceil(FP8_BLOCK);
        let packed = self.place(&padded(codes.chunks_exact(m.i), [o_dim, i_dim]));
        let scale = self.place(&f32b(&vec![scale; tiles])).cast();
        Fp8Weight::new(packed, scale, FP8_BLOCK, [o_dim, i_dim])
    }

    /// `kv_b`'s halves as the pin holds them: the keys transposed per head, the values as stored.
    fn kv_b(&mut self, l: &Layer) -> [Bf16Weight; 2] {
        let (d, rank) = (l.head_dim, l.kv_b.i);
        let mut absorb = vec![0.0; HEADS * LATENT * d];
        let mut value = vec![0.0; HEADS * d * LATENT];
        for (h, j, i) in (0..l.heads * d * rank).map(|n| (n / rank / d, n / rank % d, n % rank)) {
            absorb[(h * LATENT + i) * d + j] = l.kv_b.row(2 * h * d + j)[i] as f32;
            value[(h * d + j) * LATENT + i] = l.kv_b.row((2 * h + 1) * d + j)[i] as f32;
        }
        [
            self.bf16(absorb.chunks_exact(d), [HEADS * LATENT, d]),
            self.bf16(value.chunks_exact(LATENT), [HEADS * d, LATENT]),
        ]
    }

    fn pin(&mut self, l: &Layer, d: &Dims) -> SparsePin {
        let g = &d.sparse;
        let over = ((LATENT / l.kv_a.o) as f64).sqrt();
        let hd = g.index.head_dim;
        let stacked = [&l.key, &l.gate, &l.head_weights];
        let kgw: Vec<f32> = stacked.iter().flat_map(|m| floats(&m.v)).collect();
        let q = floats(&l.index_q.v);
        let kgw_rows = g.index.raw_width + g.index.heads;
        let index = IndexPin {
            kgw: self.bf16(kgw.chunks_exact(l.key.i), [kgw_rows, d.hidden]),
            q: self.bf16(q.chunks_exact(l.index_q.i), [l.index_q.o, g.q_rank]),
            norm: [0, 1].map(|n| self.row(&l.key_norm[n], hd, 1.0)),
            place: self.row(&l.place.v, GROUP * hd, 1.0),
        };
        let [absorb, value] = self.kv_b(l);
        SparsePin {
            q_a: self.fp8(&l.q_a, [g.q_rank, d.hidden]),
            q_norm: self.row(&l.q_norm, g.q_rank, over),
            q_b: self.fp8(&l.q_b, [g.channels(), g.q_rank]),
            kv_a: self.fp8(&l.kv_a, [g.kv_rank, d.hidden]),
            kv_norm: self.row(&l.kv_norm, g.kv_rank, over),
            absorb,
            value,
            out: self.fp8(&l.out, [d.hidden, g.channels()]),
            index,
        }
    }
}

/// A layer on the device with its state, fed tile by tile.
struct Engine<'a> {
    of: &'a Scored,
    d: Dims,
    pin: SparsePin,
    _placed: Placed,
    x: DeviceBuf,
    state: SparseState,
    scratch: SparseScratch,
    /// What the next steps pass as [`SparseStep::reuse`].
    reuse: Option<usize>,
    /// Per position: the blocks the row selected, and its output.
    selected: Vec<Vec<u32>>,
    out: Vec<Vec<f32>>,
}

/// What must not depend on how the rows were cut into tiles.
#[derive(PartialEq)]
struct Left {
    selected: Vec<Vec<u32>>,
    out: Vec<Vec<u32>>,
    latents: Vec<u16>,
    keys: Vec<u32>,
}

impl<'a> Engine<'a> {
    fn new(of: &'a Scored, tile_rows: usize) -> Self {
        let d = dims(&of.layer, tile_rows);
        let mut placed = Placed { held: Vec::new() };
        let pin = placed.pin(&of.layer, &d);
        let rows: Vec<Vec<f32>> = of.case.x.iter().map(|x| floats(x)).collect();
        let x = padded(rows.iter().map(Vec::as_slice), [ROWS, d.hidden]);
        Self {
            of,
            d,
            pin,
            _placed: placed,
            x: dev(&f32b(&x)),
            state: SparseState::new(&d).unwrap(),
            scratch: SparseScratch::new(&d).unwrap(),
            reuse: None,
            selected: Vec::new(),
            out: Vec::new(),
        }
    }

    /// `rows` of the input from `from`, launched at `pos0` into `out`.
    fn step(
        &mut self,
        (from, pos0, rows): (usize, usize, usize),
        out: &mut DeviceBuf,
    ) -> anyhow::Result<()> {
        assert!(rows * self.d.hidden * size_of::<f32>() <= out.len());
        let step = SparseStep {
            x: self
                .x
                .ptr()
                .cast::<f32>()
                .wrapping_add(from * self.d.hidden),
            pos0,
            rows,
            out: out.ptr_mut().cast(),
            reuse: self.reuse,
        };
        let on = (&mut self.state, &mut self.scratch);
        // SAFETY: the pin was placed at `d`'s widths, and `x` and `out` hold the rows.
        unsafe { forward(&self.pin, &self.d, on, step) }
    }

    /// One pass over the input rows from `from`, at the next position.
    fn pass(&mut self, from: usize, rows: usize) {
        let (hidden, pos0) = (self.d.hidden, self.state.len());
        let mut out = zeros(rows * hidden * size_of::<f32>());
        self.step((from, pos0, rows), &mut out).unwrap();
        let out = f32v(&back(&out));
        self.out
            .extend(out.chunks_exact(hidden).map(<[f32]>::to_vec));
        let blocks = u32v(&back(self.scratch.selected()));
        let budget = self.of.layer.budget;
        for (r, row) in blocks.chunks_exact(budget).take(rows).enumerate() {
            let n = budget.min((pos0 + r + 1) / GROUP);
            self.selected.push(row[..n].to_vec());
        }
    }

    /// The input rows from the next position on, in `tiles`.
    fn feed(&mut self, tiles: &[usize]) {
        for &rows in tiles {
            self.pass(self.state.len(), rows);
        }
    }

    /// Start over.
    fn reset(&mut self) {
        self.state.reset();
        (self.selected, self.out) = (Vec::new(), Vec::new());
    }

    /// Drop the rows from `len` on.
    fn cut(&mut self, len: usize) {
        self.state.truncate(len).unwrap();
        self.selected.truncate(len);
        self.out.truncate(len);
    }

    fn keys(&self) -> Vec<f32> {
        let blocks = self.state.len() / GROUP;
        f32v(&back(self.state.caches()[1]))[..blocks * self.d.sparse.index.head_dim].to_vec()
    }

    /// The run without the padding, in the reference's terms.
    fn run(&self) -> Run {
        let hidden = self.of.case.x[0].len();
        let rule = self.d.sparse.index.rule;
        let tokens = |(t, blocks): (usize, &Vec<u32>)| {
            let ids = blocks.iter().copied();
            rule.expand(t, ids).unwrap().tokens
        };
        Run {
            keys: self.keys(),
            selected: self.selected.iter().enumerate().map(tokens).collect(),
            heads: Vec::new(),
            out: self.out.iter().flat_map(|r| r[..hidden].to_vec()).collect(),
        }
    }

    fn left(&self) -> Left {
        let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let latents = u16v(&back(self.state.caches()[0]));
        Left {
            selected: self.selected.clone(),
            out: self.out.iter().map(bits).collect(),
            latents: latents[..self.state.len() * LATENT].to_vec(),
            keys: bits(&self.keys()),
        }
    }
}

#[test]
fn the_device_attends_as_the_reference_and_as_no_plant() {
    for s in scored() {
        let mut on = Engine::new(&s, ROWS);
        on.feed(&TILES);
        let got = on.run();
        let off = Off::of(&got, &s.want);
        println!("{}: {off:?}", s.case.name);
        assert_eq!(got.selected, s.want.selected, "{}: selection", s.case.name);
        assert!(off.passes(), "{}: {off:?}", s.case.name);
        for (plant, run) in s.planted() {
            let off = Off::of(&got, &run);
            assert!(!off.passes(), "{}: {plant:?} passes, {off:?}", s.case.name);
        }
    }
}

/// However the rows are cut, and however few a launch takes, the same bits are left.
#[test]
fn the_tiles_leave_no_trace() {
    let cuts: [&[usize]; 4] = [&TILES, &[13, 10, 6], &[6, 9, 8, 6], &[1; ROWS]];
    for s in scored() {
        let left = |tile_rows, tiles: &[usize]| {
            let mut on = Engine::new(&s, tile_rows);
            on.feed(tiles);
            assert_eq!(on.state.len(), ROWS);
            on.left()
        };
        let whole = left(ROWS, &[ROWS]);
        for tiles in cuts {
            assert!(left(ROWS, tiles) == whole, "{}: cut {tiles:?}", s.case.name);
        }
        assert!(left(5, &[ROWS]) == whole, "{}: five a launch", s.case.name);
    }
}

/// Rows that are dropped again, a closed block among them, leave no trace either.
#[test]
fn a_truncated_run_goes_on_as_a_fresh_one() {
    for s in scored() {
        let mut on = Engine::new(&s, ROWS);
        on.feed(&[ROWS]);
        let fresh = on.left();
        on.reset();
        on.feed(&[21]);
        on.pass(0, GROUP);
        assert_eq!(on.state.len() / GROUP, 6, "the dropped rows closed a block");
        on.cut(21);
        on.feed(&[1, 7]);
        assert!(on.left() == fresh, "{}", s.case.name);
    }
}

/// A verified step: `kept` of `rows` rows are the text's and the rest wrong ones. Every width, cut
/// and place in a block leaves the bits of one row at a time.
#[test]
fn a_step_with_rejected_rows_goes_on_as_rows_one_at_a_time() {
    let s = &scored()[0];
    let mut on = Engine::new(s, ROWS);
    on.feed(&[1; ROWS]);
    let ones = on.left();
    let steps = (2..=4).flat_map(|rows| (1..=rows).map(move |kept| (rows, kept)));
    for ((rows, kept), at) in steps.flat_map(|s| (16..16 + GROUP).map(move |at| (s, at))) {
        on.reset();
        on.feed(&[at, rows]);
        on.cut(at + kept);
        if kept < rows {
            // Wrong rows where the dropped ones were, dropped in turn.
            on.pass(0, rows - kept);
            on.cut(at + kept);
        }
        on.feed(&[1, ROWS - at - kept - 1]);
        assert!(on.left() == ones, "{kept} of {rows} rows kept at {at}");
    }
}

/// A row that reuses another's blocks attends exactly those, and one that closes a block scores the
/// index itself. Reusing changes the selection of some row, or this proves nothing.
#[test]
fn a_reused_selection_is_the_row_befores_until_a_block_closes() {
    let mut moved = 0;
    for s in scored() {
        let mut on = Engine::new(&s, ROWS);
        on.feed(&[1; ROWS]);
        let own = on.left();
        for at in 1..ROWS {
            on.reset();
            on.feed(&[at]);
            on.reuse = Some(at - 1);
            on.feed(&[1]);
            on.reuse = None;
            let got = on.left();
            let from = if (at + 1).is_multiple_of(GROUP) {
                at
            } else {
                at - 1
            };
            assert_eq!(
                got.selected[at], own.selected[from],
                "{} at {at}",
                s.case.name
            );
            let same = own.selected[at] == own.selected[from];
            assert!(
                !same || got.out[at] == own.out[at],
                "{} at {at}",
                s.case.name
            );
            moved += usize::from(!same && got.out[at] != own.out[at]);
        }
    }
    assert!(
        moved > 0,
        "no row's selection differs from the row before it"
    );
}

/// The byte counts the budget is charged from are the buffers'.
#[test]
fn a_layers_state_is_the_bytes_it_is_charged() {
    let all = scored();
    let on = Engine::new(&all[0], ROWS);
    let g = &on.d.sparse;
    let ring = 2 * GROUP * g.index.raw_width * size_of::<f32>();
    let held: usize = on.state.caches().iter().map(|b| b.len()).sum();
    assert_eq!(held + ring, g.state_bytes());
}

#[test]
fn a_misplaced_or_oversized_pass_is_refused() {
    let all = scored();
    let mut on = Engine::new(&all[0], ROWS);
    on.feed(&[ROWS - 1]);
    let mut out = zeros(2 * on.d.hidden * size_of::<f32>());
    for (pos0, rows, why) in [
        (ROWS - 2, 1, "cached rows"),
        (ROWS - 1, 0, "rows in a sparse attention pass"),
        (ROWS - 1, 2, "do not fit"),
    ] {
        let refused = on
            .step((0, pos0, rows), &mut out)
            .expect_err("the pass ran");
        assert!(refused.to_string().contains(why), "{refused}");
        assert_eq!(on.state.len(), ROWS - 1, "a refused pass appends nothing");
    }
}
