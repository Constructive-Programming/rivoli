//! GLM-5.3-Flash's feed-forward half through the shipped `MoeScratch`, its experts read from a
//! synthetic FP8 snapshot by the shipped pool.
//!
//! **Bit for bit against a host model.** Every stage has one that its own kernel suite holds
//! bitwise: `w8a8_qdq` (the quantiser), `serial_fold` (the fp8 dot), `tileq::silu_mul_bf16` over
//! clamped operands (the SwiGLU) and `BF16_WAVE` (the router). The rank fold is one f32 multiply
//! and one add a rank. So there is no tolerance, and each wrong model below must leave the device's
//! bits on the same rows.
//!
//! **Residency.** The same steps run over a pool that holds every expert, one of two batches (the
//! next batch loads while this one computes) and the smallest legal one, of one batch. All give the
//! same bits. The small pools must have split a submit between hits and misses, or the comparison
//! proved nothing.
//!
//! **Records.** The same steps from a packed copy of the snapshot give the raw pool's bits, from the
//! records themselves in a table launch and through the unpack slot in a tile. Two defects are
//! planted in the operands: another expert's record, and an unpack slot left as the expert before.
//!
//! **Reads ahead.** The same rows after a guess give the same bits: a right guess, one of another
//! row, one of another layer whose reads the next submit must keep and move, and one the pool has
//! no room for.
//!
//! The tiny vendored snapshot is not used: it holds four experts at a hidden width of one fp8 block
//! and its goldens have no activation quantisation.
//!
//! Needs the GPU lock and `--test-threads=1`.
#![cfg(feature = "rocm")]
// Tests: a refused launch or a failed readback is the failure being reported.
#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;

use common::{
    BF16_WAVE, DeviceBuf, Gemv, Lcg, assert_bits, back, dev, draws, f32b, f32v, glm53_dims,
    pool_under, rbf16, scratch_dir, serial_fold, u16b, w8a8_qdq, zeros,
};
use rivoli_artifact::format::copy::{stamp_revision, write_copy_layer};
use rivoli_artifact::format::{
    ExpertSet, FP8_NAMING, SafeWriter, Safetensors, SetDims, TensorData,
};
use rivoli_core::num::{Scoring, bf16_to_f32, f32_to_bf16, silu};
use rivoli_engine::glm53::geometry::{Dims, FP8_BLOCK};
use rivoli_engine::glm53::moe::run::{MoeScratch, Rows};
use rivoli_engine::glm53::moe::{Held, MoeExtents};
use rivoli_engine::glm53::weights::MoePin;
use rivoli_engine::resident::{Bf16Weight, Fp8Mlp, Fp8Weight};
use rivoli_engine::routed::{RoutedGeom, RoutedPool};
use rivoli_oracles::golden::bits_differ;
use rivoli_oracles::tileq::{self, Bf16, GateUp};
use std::ops::Range;

const HIDDEN: usize = 512;
const INTER: usize = 256;
const DENSE_INTER: usize = 384;
const EXPERTS: usize = 48;
const TOP_K: usize = 8;
const LAYERS: usize = 2;
/// Past `MLP_ROWS`, so an mlp takes two launches, and so does [`FAVOURITE`].
const ROWS: usize = 300;
/// The pool's batch: two rows' picks at most, so one or two rows take the table launch and a
/// tile takes several batches.
const BATCH: usize = 16;
/// The expert the bias puts into every row.
const FAVOURITE: usize = 5;

fn dims() -> Dims {
    let mut d = glm53_dims(4096, ROWS);
    // The widths alone are the test's; the clamp and the route scale stay the model's.
    (d.hidden, d.dense_inter) = (HIDDEN, DENSE_INTER);
    (d.moe.experts, d.moe.top_k, d.moe.inter) = (EXPERTS, TOP_K, INTER);
    d
}

/// One fp8 matrix on the host.
#[derive(Clone)]
struct Matrix {
    codes: Vec<u8>,
    scales: Vec<f32>,
    shape: [usize; 2],
}

impl Matrix {
    /// Every finite code, under tile scales that put a projection of unit rows around SwiGLU's
    /// clamp.
    fn draw(r: &mut Lcg, [o, i]: [usize; 2]) -> Self {
        let code = |v: f32| (((v + 1.0) * 128.0) as u32).min(255) as u8;
        let finite = |c: u8| if c & 0x7f == 0x7f { c - 1 } else { c };
        let codes = draws(r, o * i).into_iter().map(code).map(finite);
        let tiles = o.div_ceil(FP8_BLOCK) * i.div_ceil(FP8_BLOCK);
        let scales = draws(r, tiles).into_iter().map(|v| 0.003 * (1.5 + v));
        Self {
            codes: codes.collect(),
            scales: scales.collect(),
            shape: [o, i],
        }
    }

    /// `x`, already quantised, through the matrix.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let g = Gemv {
            m: 1,
            n_out: self.shape[0],
            k: self.shape[1],
            block: FP8_BLOCK,
        };
        serial_fold(x, &self.codes, &self.scales, g)
    }
}

/// An mlp on the host: gate, up, down.
#[derive(Clone)]
struct Mlp([Matrix; 3]);

impl Mlp {
    fn draw(r: &mut Lcg, inter: usize) -> Self {
        let shapes = [[inter, HIDDEN], [inter, HIDDEN], [HIDDEN, inter]];
        Self(shapes.map(|s| Matrix::draw(r, s)))
    }

    /// The mlp of one row that is already quantised, its SwiGLU clamped at `limit`.
    fn apply(&self, xq: &[f32], limit: f32) -> Vec<f32> {
        let [gate, up, down] = &self.0;
        let one = |(g, u): (f32, f32)| {
            let pair = GateUp {
                gate: Bf16::from_f32(g.min(limit)),
                up: Bf16::from_f32(u.clamp(-limit, limit)),
            };
            tileq::silu_mul_bf16(pair, silu).to_f32()
        };
        let h: Vec<f32> = gate
            .apply(xq)
            .into_iter()
            .zip(up.apply(xq))
            .map(one)
            .collect();
        down.apply(&w8a8_qdq(&h))
    }

    /// The mlp on the device, with the buffers that keep it there.
    fn upload(&self) -> (Fp8Mlp, Vec<DeviceBuf>) {
        let mut held = Vec::new();
        let [gate, up, down] = self.0.each_ref().map(|m| {
            let (codes, scales) = (dev(&m.codes), dev(&f32b(&m.scales)));
            let w = Fp8Weight {
                packed: codes.ptr(),
                scale: scales.ptr().cast(),
                block: FP8_BLOCK,
                o_dim: m.shape[0],
                i_dim: m.shape[1],
            };
            held.extend([codes, scales]);
            w
        });
        (Fp8Mlp { gate, up, down }, held)
    }
}

/// One wrong mixture, or the right one.
#[derive(Clone, Copy)]
struct Model<'a> {
    /// The router reads the quantised row.
    quantised_router: bool,
    /// The weights are taken from the biased scores.
    biased_weights: bool,
    scale: f32,
    limit: f32,
    /// The picks are summed in this order of ranks' experts: those named first, then the rest.
    first: &'a dyn Fn(usize) -> bool,
}

const RIGHT: Model<'static> = Model {
    quantised_router: false,
    biased_weights: false,
    scale: 2.5,
    limit: 10.0,
    first: &|_| true,
};

/// The host side: every expert of every layer, one router, bias and shared expert for all layers,
/// and the input rows, off the bf16 grid.
#[derive(Clone)]
struct World {
    experts: Vec<Mlp>,
    shared: Mlp,
    router: Vec<u16>,
    bias: Vec<f32>,
    x: Vec<f32>,
}

impl World {
    fn draw() -> Self {
        let mut r = Lcg(0x6153);
        let router = draws(&mut r, EXPERTS * HIDDEN).into_iter();
        let router = router.map(|v| f32_to_bf16(v * 0.2)).collect();
        let mut bias: Vec<f32> = draws(&mut r, EXPERTS).iter().map(|v| v * 0.3).collect();
        bias[FAVOURITE] = 2.0;
        Self {
            experts: (0..LAYERS * EXPERTS)
                .map(|_| Mlp::draw(&mut r, INTER))
                .collect(),
            shared: Mlp::draw(&mut r, INTER),
            router,
            bias,
            x: draws(&mut r, ROWS * HIDDEN),
        }
    }

    /// [`Self::draw`] with every expert code cut to its sign and three exponent bits: 4 bits of
    /// entropy, so a record is smaller than its slot in spite of 133 KB of decoder states.
    fn draw_packable() -> Self {
        let mut world = Self::draw();
        let matrices = world.experts.iter_mut().flat_map(|e| &mut e.0);
        matrices.for_each(|m| m.codes.iter_mut().for_each(|c| *c &= 0xf0));
        world
    }

    fn row(&self, r: usize) -> &[f32] {
        &self.x[r * HIDDEN..][..HIDDEN]
    }

    /// Put expert `with` of every layer in the favourite's place as well.
    fn replace_favourite(&mut self, with: usize) {
        for layer in self.experts.chunks_mut(EXPERTS) {
            layer[FAVOURITE] = layer[with].clone();
        }
    }

    /// A row's `(expert, weight)` in rank order.
    fn route(&self, x: &[f32], m: Model<'_>) -> Vec<(usize, f32)> {
        let score = |w: &[u16]| {
            let w: Vec<f32> = w.iter().map(|&b| bf16_to_f32(b)).collect();
            Scoring::Sigmoid.apply(BF16_WAVE.dot(x, &w))
        };
        let scores: Vec<f32> = self.router.chunks(HIDDEN).map(score).collect();
        let choice: Vec<f32> = scores.iter().zip(&self.bias).map(|(s, b)| s + b).collect();
        let mut ids: Vec<usize> = (0..EXPERTS).collect();
        ids.sort_by(|&a, &b| choice[b].total_cmp(&choice[a]).then(a.cmp(&b)));
        ids.truncate(TOP_K);
        let from = if m.biased_weights { &choice } else { &scores };
        let sum: f32 = ids.iter().map(|&e| from[e]).sum();
        ids.iter()
            .map(|&e| (e, from[e] * (m.scale / sum)))
            .collect()
    }

    /// The mixture's output for row `r` at `layer`.
    fn mixture(&self, layer: usize, r: usize, m: Model<'_>) -> Vec<f32> {
        let x = self.row(r);
        let xq = quantised(x);
        let picks = self.route(if m.quantised_router { &xq } else { x }, m);
        let (first, rest): (Vec<_>, Vec<_>) = picks.into_iter().partition(|&(e, _)| (m.first)(e));
        let mut out = self.shared.apply(&xq, m.limit);
        for (e, w) in first.into_iter().chain(rest) {
            let y = self.experts[layer * EXPERTS + e].apply(&xq, m.limit);
            out.iter_mut().zip(y).for_each(|(o, y)| *o += w * y);
        }
        out
    }

    /// Write the experts as an upstream shard: a layer's scales in one run an expert, then its
    /// weights, in name order.
    fn write(&self, dir: &str) {
        let mut shard = SafeWriter::new();
        let tensors = FP8_NAMING.tensors(HIDDEN, INTER);
        let parts =
            (self.experts.iter().enumerate()).flat_map(|(i, e)| [2, 0, 1].map(|p| (i, e, p)));
        for (scale, (i, expert, p)) in [true, false]
            .into_iter()
            .flat_map(|s| parts.clone().map(move |t| (s, t)))
        {
            let (name, dtype, shape) = &tensors[2 * p + usize::from(scale)];
            let m = &expert.0[p];
            let bytes = if scale {
                f32b(&m.scales)
            } else {
                m.codes.clone()
            };
            let name = format!("{}.{name}", base(i / EXPERTS, i % EXPERTS));
            shard.add(name, *dtype, TensorData::new(shape.to_vec(), bytes));
        }
        shard.write(&format!("{dir}/a.safetensors")).unwrap();
    }
}

fn base(layer: usize, expert: usize) -> String {
    format!("x.{layer}.{expert}")
}

/// A row as the fp8 matrices read it.
fn quantised(x: &[f32]) -> Vec<f32> {
    let x: Vec<f32> = x.iter().map(|&v| rbf16(v)).collect();
    w8a8_qdq(&x)
}

/// The world on disk, open: the set holds its files after their directory is gone.
struct Snapshot(ExpertSet);

impl Snapshot {
    fn write(world: &World, tag: &str) -> Self {
        Self::write_as(world, tag, Held::Raw)
    }

    /// The world's snapshot, or the packed copy of it.
    fn write_as(world: &World, tag: &str, held: Held) -> Self {
        let root = scratch_dir(tag);
        let dir = root.to_str().unwrap();
        world.write(dir);
        let st = Safetensors::open_dir(dir).unwrap();
        let dims = || SetDims::new(0..LAYERS, EXPERTS, HIDDEN, INTER);
        let mut set = ExpertSet::open_snapshot_as(&st, &base, &FP8_NAMING, dims()).unwrap();
        if held == Held::Records {
            let copy = format!("{dir}/copy");
            std::fs::create_dir(&copy).unwrap();
            std::fs::write(format!("{dir}/REVISION"), "abc123").unwrap();
            for layer in 0..LAYERS {
                write_copy_layer(&copy, &set, dims(), layer).unwrap();
            }
            stamp_revision(dir, &copy).unwrap();
            set = ExpertSet::open_copy(&copy, dir, &set, dims()).unwrap();
        }
        std::fs::remove_dir_all(&root).unwrap();
        Self(set)
    }

    /// A pool of `slots` experts.
    fn pool(&self, slots: usize) -> RoutedPool {
        self.pool_under("lru", slots)
    }

    fn pool_under(&self, policy: &str, slots: usize) -> RoutedPool {
        let geom = RoutedGeom::new(&self.0).unwrap();
        let budget = slots * geom.pool_stride();
        pool_under(policy, geom, (budget, BATCH))
    }
}

/// The device side: the resident weights, the input rows and the scratch.
struct Rig {
    pin: MoePin,
    x: DeviceBuf,
    scratch: MoeScratch,
    _held: Vec<DeviceBuf>,
}

impl Rig {
    fn new(world: &World) -> Self {
        Self::over(world, Held::Raw)
    }

    /// The rig for pools whose slots hold `held`.
    fn over(world: &World, held: Held) -> Self {
        let (shared, mut buffers) = world.shared.upload();
        let router = dev(&u16b(&world.router));
        let pin = MoePin {
            router: Bf16Weight {
                packed: router.ptr().cast(),
                o_dim: EXPERTS,
                i_dim: HIDDEN,
            },
            bias: world.bias.clone(),
            shared,
        };
        buffers.push(router);
        Self {
            pin,
            x: dev(&f32b(&world.x)),
            scratch: MoeScratch::new(&dims(), held).unwrap(),
            _held: buffers,
        }
    }

    /// `launch` over the input rows `rows`, read back.
    fn pass(
        &mut self,
        rows: Range<usize>,
        launch: impl FnOnce(&mut MoeScratch, &MoePin, Rows) -> anyhow::Result<()>,
    ) -> Vec<f32> {
        let mut out = zeros(rows.len() * HIDDEN * size_of::<f32>());
        let r = Rows {
            x: self.x.ptr().cast::<f32>().wrapping_add(rows.start * HIDDEN),
            n: rows.len(),
            out: out.ptr_mut().cast(),
        };
        launch(&mut self.scratch, &self.pin, r).expect("pass");
        f32v(&back(&out))
    }

    fn mixture(&mut self, pool: &mut RoutedPool, layer: usize, rows: Range<usize>) -> Vec<f32> {
        // SAFETY: `pass` hands over live rows and joins the device before they drop.
        self.pass(rows, |s, pin, r| unsafe {
            s.forward((pin, layer), pool, r)
        })
    }
}

/// `(layer, rows)`: single rows and a pair (table launches), three rows (too many experts for a
/// batch), tiles, and rows seen again.
const STEPS: [(usize, Range<usize>); 9] = [
    (0, 0..1),
    (0, 1..2),
    (1, 0..1),
    (0, 2..4),
    (0, 4..7),
    (1, 0..40),
    (1, 7..8),
    (0, 0..ROWS),
    (0, 1..2),
];

/// Every step twice over a pool of `slots`, the second round on a warm pool. Returns the outputs,
/// the misses of the second round, and how many passes had both hits and misses, table launches
/// and tiles apart.
fn play(rig: &mut Rig, disk: &Snapshot, slots: usize) -> (Vec<Vec<f32>>, u64, [usize; 2]) {
    let mut pool = disk.pool(slots);
    let (mut outs, mut mixed, mut cold) = (Vec::new(), [0; 2], 0);
    for round in 0..2 {
        if round == 1 {
            cold = pool.misses();
        }
        for (layer, rows) in STEPS {
            let before = (pool.hits(), pool.misses());
            let tile = usize::from(rows.len() > 2);
            outs.push(rig.mixture(&mut pool, layer, rows));
            let both = pool.hits() > before.0 && pool.misses() > before.1;
            mixed[tile] += usize::from(both);
        }
    }
    (outs, pool.misses() - cold, mixed)
}

#[test]
fn the_output_does_not_depend_on_what_the_pool_holds() {
    let world = World::draw();
    let disk = Snapshot::write(&world, "glm53-moe-pools");
    let mut rig = Rig::new(&world);
    let all = play_whole(&mut rig, &disk);
    small_pools_give(&all, &mut rig, &disk);
    assert_bits(&world.x, &f32v(&back(&rig.x)), "the input rows");
}

/// [`play`] over a pool of every expert, whose second round must not miss.
fn play_whole(rig: &mut Rig, disk: &Snapshot) -> Vec<Vec<f32>> {
    let (all, warm, _) = play(rig, disk, LAYERS * EXPERTS);
    assert_eq!(warm, 0, "a pool of every expert missed on its second round");
    assert!(
        all.iter().flatten().any(|&v| v != 0.0),
        "nothing was written"
    );
    all
}

/// [`play`] over a pool of one batch and of two gives `all`, with misses in both kinds of pass.
fn small_pools_give(all: &[Vec<f32>], rig: &mut Rig, disk: &Snapshot) {
    for (slots, ahead) in [(BATCH, false), (2 * BATCH, true)] {
        assert_eq!(disk.pool(slots).holds_two(BATCH), ahead, "{slots} slots");
        let (got, warm, mixed) = play(rig, disk, slots);
        println!("{slots} slots: {warm} warm misses, {mixed:?} passes with hits and misses");
        assert!(
            warm > 0 && mixed.iter().all(|&m| m > 0),
            "{slots}: {mixed:?}"
        );
        all_bits(all, &got, &format!("{slots} slots"));
    }
}

/// A pool filled up front with the first experts it has room for counts no access for them, evicts
/// them for the ones it lacks, and gives the whole pool's bits.
#[test]
fn a_pool_filled_in_table_order_evicts_and_keeps_the_bits() {
    let world = World::draw();
    let disk = Snapshot::write(&world, "glm53-moe-filled");
    let mut rig = Rig::new(&world);
    let all = play_whole(&mut rig, &disk);
    for policy in ["lru", "2q", "arc"] {
        let mut pool = disk.pool_under(policy, 2 * BATCH);
        assert_eq!(pool.preload_fitting().unwrap(), 2 * BATCH, "{policy}");
        assert_eq!(pool.hits() + pool.misses(), 0, "{policy}: counted a fill");
        let filled = (0..2 * BATCH).filter(|&e| pool.resident(0, e)).count();
        assert_eq!(filled, 2 * BATCH, "{policy}: not the first experts");
        let passes = STEPS.iter().cloned();
        let got: Vec<_> = passes.map(|(l, r)| rig.mixture(&mut pool, l, r)).collect();
        all_bits(&all[..STEPS.len()], &got, policy);
        assert!(pool.hits() > 0 && pool.misses() > 0, "{policy}: one-sided");
        let kept = (0..2 * BATCH).filter(|&e| pool.resident(0, e)).count();
        assert!(kept < filled, "{policy}: a filled expert was never evicted");
    }
}

/// A pool of records gives the raw pool's bits at every size, and the two planted defects do not.
/// Every row picks [`FAVOURITE`], so each defect must reach every pass it is about.
#[test]
fn a_packed_copy_gives_the_raw_pools_bits() {
    let world = World::draw_packable();
    let raw = Snapshot::write(&world, "glm53-moe-raw");
    let packed = Snapshot::write_as(&world, "glm53-moe-packed", Held::Records);
    assert!(packed.pool(BATCH).is_fused_rans() && !raw.pool(BATCH).is_fused_rans());
    let want = play_whole(&mut Rig::new(&world), &raw);
    let mut rig = Rig::over(&world, Held::Records);
    let got = play_whole(&mut rig, &packed);
    all_bits(&want, &got, "records");
    small_pools_give(&want, &mut rig, &packed);

    // Another expert's record in the favourite's place, table and tile alike.
    let mut swapped = world.clone();
    swapped.replace_favourite(FAVOURITE + 1);
    let disk = Snapshot::write_as(&swapped, "glm53-moe-swapped", Held::Records);
    let (bad, ..) = play(&mut rig, &disk, 2 * BATCH);
    leaves(&want, &bad, "another expert's record", |_| true);

    // The unpack slot as the expert before the favourite left it, which only a tile reads.
    let mut stale = world.clone();
    stale.replace_favourite(FAVOURITE - 1);
    let disk = Snapshot::write(&stale, "glm53-moe-stale");
    let (bad, ..) = play(&mut Rig::new(&world), &disk, 2 * BATCH);
    leaves(&got, &bad, "a stale unpack slot", |rows| rows > 2);
}

/// What stands for a row when its layer is guessed, by the step.
type Guess = fn(usize, Range<usize>) -> (usize, Range<usize>);

/// Rounds over the rows of both layers, `width` a step, each step after `guess`'s reads and at once,
/// so they are in flight. Returns the outputs.
fn play_ahead(
    rig: &mut Rig,
    pool: &mut RoutedPool,
    (width, guess): (usize, Option<Guess>),
) -> Vec<Vec<f32>> {
    let mut outs = Vec::new();
    for step in 0..120 {
        let (layer, at) = (step % LAYERS, step * 7 % (ROWS - width));
        let rows = at..at + width;
        if let Some(guess) = guess {
            let (layer, rows) = guess(layer, rows.clone());
            let r = Rows {
                x: rig.x.ptr().cast::<f32>().wrapping_add(rows.start * HIDDEN),
                n: rows.len(),
                out: std::ptr::null_mut(),
            };
            let n = r.n;
            // SAFETY: live rows, and the pass before has joined the device.
            unsafe { rig.scratch.score(&rig.pin, r) }.unwrap();
            rig.scratch.read_ahead((&rig.pin, layer), pool, n).unwrap();
        }
        outs.push(rig.mixture(pool, layer, rows));
    }
    outs
}

/// A guess moves reads and nothing else. Of a right one every read is used and is still one miss;
/// of a wrong one the slots stay the reads' own while the pass admits its experts around them; a
/// tile's batches find reads of another width in flight; and a pool of one batch, which has no room
/// to guess in, reads nothing.
#[test]
fn a_guess_does_not_change_the_bits() {
    let world = World::draw_packable();
    let narrow: &[(&str, usize, Guess)] = &[
        ("right", 3 * BATCH, |l, rows| (l, rows)),
        ("another row", 3 * BATCH, |l, r| {
            (l, ROWS - r.end..ROWS - r.start)
        }),
        ("another layer", 2 * BATCH + 8, |l, rows| (1 - l, rows)),
        ("no room", BATCH, |l, rows| (l, rows)),
    ];
    let tile: &[(&str, usize, Guess)] = &[("part of a tile", 3 * BATCH, |l, r| {
        (l, r.start..r.start + 2)
    })];
    let mut moved = 0;
    for held in [Held::Raw, Held::Records] {
        let disk = Snapshot::write_as(&world, "glm53-moe-ahead", held);
        let mut rig = Rig::over(&world, held);
        for (width, guesses) in [(1, narrow), (2, narrow), (24, tile)] {
            let mut stock = disk.pool(LAYERS * EXPERTS);
            let want = play_ahead(&mut rig, &mut stock, (width, None));
            assert_eq!(stock.read_ahead_counts(), [0, 0]);
            for &(name, slots, guess) in guesses {
                // The shipped default, which may evict a slot admitted moments ago.
                let mut pool = disk.pool_under("2q", slots);
                let got = play_ahead(&mut rig, &mut pool, (width, Some(guess)));
                let what = format!("{held:?}, {width} rows, {name}");
                all_bits(&want, &got, &what);
                moved += counted(&pool, name, &what);
            }
        }
    }
    // How many depends on when the reads land.
    assert!(moved > 0, "no slot moved with its read in flight");
}

/// The pool's counts after [`play_ahead`] under the guess `name`. Returns the slots moved in flight.
fn counted(pool: &RoutedPool, name: &str, what: &str) -> u64 {
    let ([started, used], moved) = (pool.read_ahead_counts(), pool.moved_in_flight());
    println!("{what}: {started} read ahead, {used} used, {moved} moved in flight");
    assert!(pool.misses() >= used, "{what}: a used read is a miss");
    match name {
        "right" => assert!(
            started > 0 && used == started,
            "{what}: {used} of {started}"
        ),
        "no room" => assert_eq!(started, 0, "{what}"),
        "part of a tile" => assert!(used > 0, "{what}: {used} of {started}"),
        _ => assert!(started > used, "{what}: {used} of {started}"),
    }
    moved
}

/// Every pass of `got` has the bits of `want`'s.
fn all_bits(want: &[Vec<f32>], got: &[Vec<f32>], what: &str) {
    assert_eq!(want.len(), got.len(), "{what}: passes");
    for (i, (want, got)) in want.iter().zip(got).enumerate() {
        assert_bits(want, got, &format!("{what}, pass {i}"));
    }
}

/// The planted run `bad` must differ from `good` in every pass whose row count `sees` the defect.
fn leaves(good: &[Vec<f32>], bad: &[Vec<f32>], defect: &str, sees: fn(usize) -> bool) {
    let passes = good.iter().zip(bad).filter(|(g, _)| sees(g.len() / HIDDEN));
    let differ: Vec<usize> = passes.map(|(good, bad)| bits_differ(good, bad)).collect();
    println!("RED {defect}: {differ:?} words a pass");
    assert!(
        !differ.is_empty() && differ.iter().all(|&n| n > 0),
        "cannot see: {defect}"
    );
}

/// A scratch built for raw slots refuses a pool of records, whose bytes it would read as weights.
#[test]
fn a_scratch_of_the_other_kind_refuses_the_pool() {
    let world = World::draw_packable();
    let disk = Snapshot::write_as(&world, "glm53-moe-kind", Held::Records);
    let (mut rig, mut pool) = (Rig::new(&world), disk.pool(BATCH));
    let mut out = zeros(HIDDEN * size_of::<f32>());
    let rows = Rows {
        x: rig.x.ptr().cast(),
        n: 1,
        out: out.ptr_mut().cast(),
    };
    // SAFETY: one live row in and one out.
    let refused = unsafe { rig.scratch.forward((&rig.pin, 0), &mut pool, rows) };
    let err = refused
        .expect_err("a pool of records over a raw scratch")
        .to_string();
    assert!(err.contains("whether a slot holds a record"), "{err}");
}

#[test]
fn a_tile_is_its_rows_one_at_a_time() {
    let world = World::draw();
    let disk = Snapshot::write(&world, "glm53-moe-rows");
    let mut rig = Rig::new(&world);
    let mut pool = disk.pool(LAYERS * EXPERTS);
    let tile = rig.mixture(&mut pool, 0, 0..ROWS);
    for (r, want) in tile.chunks(HIDDEN).enumerate() {
        let one = rig.mixture(&mut pool, 0, r..r + 1);
        assert_bits(want, &one, &format!("row {r}"));
    }
    // A verified step's widths, over a pool of one batch: its rows take turns in it.
    let mut pool = disk.pool(BATCH);
    for rows in [0..2, 2..5, 5..9] {
        let step = rig.mixture(&mut pool, 0, rows.clone());
        let want = &tile[rows.start * HIDDEN..rows.end * HIDDEN];
        assert_bits(want, &step, &format!("rows {rows:?} in one step"));
    }
}

/// The device against the host model, and every wrong model against the device. The order plant
/// sums what the smallest pool held first, on a pass that had both hits and misses.
#[test]
fn the_mixture_is_the_host_model_and_no_wrong_one() {
    let world = World::draw();
    let disk = Snapshot::write(&world, "glm53-moe-host");
    let mut rig = Rig::new(&world);
    let mut pool = disk.pool(BATCH);
    rig.mixture(&mut pool, 0, 0..1);
    let held: Vec<bool> = (0..EXPERTS).map(|e| pool.resident(0, e)).collect();
    let before = (pool.hits(), pool.misses());
    let got = rig.mixture(&mut pool, 0, 1..2);
    let split = (pool.hits() - before.0, pool.misses() - before.1);
    assert!(split.0 > 0 && split.1 > 0, "hits and misses: {split:?}");
    assert_bits(&world.mixture(0, 1, RIGHT), &got, "row 1");
    let first = |e: usize| held[e];
    let plants = [
        (
            "hits summed before misses",
            Model {
                first: &first,
                ..RIGHT
            },
        ),
        (
            "the bias in the weights",
            Model {
                biased_weights: true,
                ..RIGHT
            },
        ),
        (
            "no route scale",
            Model {
                scale: 1.0,
                ..RIGHT
            },
        ),
        (
            "the router on the quantised row",
            Model {
                quantised_router: true,
                ..RIGHT
            },
        ),
        (
            "no clamp",
            Model {
                limit: f32::INFINITY,
                ..RIGHT
            },
        ),
    ];
    for (defect, model) in plants {
        let differ = bits_differ(&world.mixture(0, 1, model), &got);
        println!("RED {defect}: {differ} of {HIDDEN} words");
        assert!(differ > 0, "cannot see: {defect}");
    }
    let tile = rig.mixture(&mut pool, 1, 0..6);
    for (r, got) in tile.chunks(HIDDEN).enumerate() {
        assert_bits(&world.mixture(1, r, RIGHT), got, &format!("tile row {r}"));
    }
}

#[test]
fn a_dense_layer_is_the_host_model_row_by_row() {
    let world = World::draw();
    let mut rig = Rig::new(&world);
    let mlp = Mlp::draw(&mut Lcg(0xDE45), DENSE_INTER);
    let (w, _held) = mlp.upload();
    // SAFETY: `pass` hands over live rows and joins the device before they drop.
    let mut dense = |rows| rig.pass(rows, |s, _, r| unsafe { s.dense(w, r) });
    let tile = dense(0..ROWS);
    for r in [0, 1, 255, 256, ROWS - 1] {
        let got = &tile[r * HIDDEN..][..HIDDEN];
        assert_bits(&dense(r..r + 1), got, &format!("row {r} alone"));
        let xq = quantised(world.row(r));
        assert_bits(&mlp.apply(&xq, RIGHT.limit), got, &format!("row {r}"));
        let free = mlp.apply(&xq, f32::INFINITY);
        assert!(bits_differ(&free, got) > 0, "row {r} cannot see the clamp");
    }
}

#[test]
fn the_scratch_holds_the_bytes_the_budget_is_charged() {
    let d = dims();
    for held in [Held::Raw, Held::Records] {
        let bytes = MoeScratch::new(&d, held).unwrap().device_bytes();
        assert_eq!(bytes, MoeExtents::new(&d, held).bytes(), "{held:?}");
    }
}
