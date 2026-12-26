//! [`ExpertStream`] on the device: it needs the GPU lock and `--test-threads=1`.
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use super::*;
use crate::device::DeviceBuf;
use crate::moe_table::arith::{DeviceRows, expert_quantise};
use crate::routed::RoutedGeom;
use rivoli_artifact::format::{ExpertSet, FP8_NAMING, SafeWriter, SetDims};
use rivoli_backend::HashSpan;
use rivoli_backend::hip::launch_hash_rows;
use rivoli_core::routing::extend_union;
use std::io::Write as _;

#[path = "../../../tests/common/pool.rs"]
mod pool;

const HIDDEN: usize = 1024;
const INTER: usize = 512;
const EXPERTS: usize = 8;
const TOP_K: usize = 4;
/// Two rows of four picks, all distinct.
const PICKS: [usize; EXPERTS] = [6, 1, 4, 3, 0, 7, 2, 5];
const ROWS: usize = PICKS.len() / TOP_K;
const FOLD_BYTES: usize = 64 << 20;
const NEXT_BYTES: usize = 1 << 20;
/// Folds ahead of the quantisation: together they outlast the reads of a cold pool.
const FOLDS: usize = 2048;
/// Folds ahead of a step whose reads need only be placed before its launches run.
const DELAY: usize = 128;

/// Layers of the set. The first half are walked until the pool keeps them, then the others once.
const LAYERS: usize = 12;
const WARM: usize = LAYERS / 2;

/// Every layer's experts with finite codes under distinct scales, as an open snapshot.
fn experts() -> ExpertSet {
    let dir = pool::scratch_dir("expert-stream");
    let mut shard = SafeWriter::new();
    let mut seed = 0usize;
    for (l, e) in (0..LAYERS).flat_map(|l| (0..EXPERTS).map(move |e| (l, e))) {
        let base = format!("{l}.{e}");
        let tensors = FP8_NAMING.tensors(HIDDEN, INTER);
        shard.add_expert(&base, tensors, |_, name, shape| {
            seed += 1;
            let n: usize = shape.iter().product();
            if name.contains("scale") {
                let scale = |i| 1e-2 / (i + seed) as f32;
                as_le_bytes(&(0..n).map(scale).collect::<Vec<f32>>()).to_vec()
            } else {
                let code = |i: usize| ((i + 17 * seed) % 120) as u8;
                (0..n).map(code).collect()
            }
        });
    }
    let file = dir.join("a.safetensors");
    shard.write(file.to_str().unwrap()).unwrap();
    let st = rivoli_artifact::format::Safetensors::open_dir(dir.to_str().unwrap()).unwrap();
    let dims = SetDims::new(0..LAYERS, EXPERTS, HIDDEN, INTER);
    let set =
        ExpertSet::open_snapshot_as(&st, &|l, e| format!("{l}.{e}"), &FP8_NAMING, dims).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    set
}

/// An empty pool with room for two layers.
fn cold_pool(set: &ExpertSet) -> RoutedPool {
    let geom = RoutedGeom::new(set).expect("geometry");
    let budget = 2 * EXPERTS * geom.pool_stride();
    pool::lru_pool(geom, budget, EXPERTS)
}

/// A step's layer, its [`PICKS`]-many picks in rank order, and its guess of the layer after.
type Step<'a> = (usize, &'a [usize], &'a [usize]);

/// The buffers of a two-row step, and the delay ahead of its quantisation.
struct Rig {
    x: DeviceBuf,
    inner: DeviceBuf,
    down: DeviceBuf,
    ranks: DeviceBuf,
    fold: DeviceBuf,
    folded: DeviceBuf,
    next: DeviceBuf,
    stream: ExpertStream,
}

impl Rig {
    fn new() -> Self {
        let floats = |n: usize| DeviceBuf::new(n * size_of::<f32>()).expect("alloc");
        Self {
            x: floats(ROWS * HIDDEN),
            inner: floats(2 * PICKS.len() * INTER),
            down: floats(PICKS.len() * HIDDEN),
            ranks: floats(PICKS.len() * HIDDEN),
            fold: DeviceBuf::new(FOLD_BYTES).expect("alloc"),
            folded: DeviceBuf::new(size_of::<u64>()).expect("alloc"),
            next: DeviceBuf::new(NEXT_BYTES).expect("alloc"),
            stream: ExpertStream::new(PICKS.len()).expect("stream"),
        }
    }

    /// Quantise fresh rows on the null stream behind the delay, then run every pick: its rows at
    /// their ranks, and whether an expert was missing. A step that misses is refused unless its
    /// reads landed while the rows were still unfinished: any other order shows nothing.
    fn step(&mut self, pool: &mut RoutedPool) -> (Vec<u8>, bool) {
        let missed = self.step_of((0, &PICKS, &[]), FOLDS, pool);
        if missed {
            let probe = HipStream::miss().expect("stream");
            for &t in &self.stream.now.tickets {
                pool.wait_on(t, probe.raw()).expect("wait");
            }
            block_on(stream_signal(probe.raw()).expect("signal"));
            let MissLane { ready, ticket, .. } = &self.stream.miss;
            assert!(
                ready.completed() < *ticket,
                "SETUP: the rows were ready before the reads"
            );
        }
        (self.read(missed), missed)
    }

    fn read(&self, ranked: bool) -> Vec<u8> {
        let at = if ranked { &self.ranks } else { &self.down };
        at.copy_out().expect("readback")
    }

    /// Queue a step behind `folds` of delay. Whether an expert was missing, which is where [`Self::read`] finds the rows.
    fn step_of(
        &mut self,
        (layer, picks, next): Step<'_>,
        folds: usize,
        pool: &mut RoutedPool,
    ) -> bool {
        let x: Vec<f32> = (0..ROWS * HIDDEN)
            .map(|i| ((i * 7919 % 1009) as f32 - 504.0) * 0.0137)
            .collect();
        self.x.copy_in_at(0, as_le_bytes(&x)).expect("upload");
        let span = HashSpan {
            n: FOLD_BYTES / size_of::<f32>(),
            stride: 1,
            i_base: 0,
        };
        let rows = DeviceRows::fp8(self.x.ptr_mut(), [ROWS, HIDDEN]);
        let io = TableIo {
            x: self.x.ptr().cast(),
            inner: self.inner.ptr_mut(),
            down: self.down.ptr_mut(),
            ranks: self.ranks.ptr_mut().cast(),
            dims: (HIDDEN, INTER),
            top_k: TOP_K,
            arith: ExpertArith::AmaxDivBf16,
        };
        let mut union = Vec::new();
        extend_union(&mut union, picks.iter().copied());
        let picks = (picks, &union[..]);
        // SAFETY: every buffer has the step's shape, and the readback below joins the device
        // before any of them is used again; the fold's value is never read.
        let out = unsafe {
            for _ in 0..folds {
                let out = self.folded.ptr_mut().cast();
                launch_hash_rows(self.fold.ptr().cast(), span, out, NULL_STREAM).expect("fold");
            }
            expert_quantise(io.arith, rows).expect("quantise");
            let src = Source {
                next,
                ..Source::untraced(pool, layer)
            };
            self.stream
                .table(src, picks, (io, expert_mlp))
                .expect("table")
        };
        std::ptr::eq(out, io.ranks)
    }

    /// How many missing picks of the step just queued no longer sit in the slot its launches read.
    fn moved_misses(&self, (layer, picks): (usize, &[usize]), pool: &RoutedPool) -> usize {
        let (mut union, mut slots) = (Vec::new(), Vec::new());
        extend_union(&mut union, picks.iter().copied());
        pool.reslot(layer, &union, &mut slots).expect("resident");
        let now = self.stream.now.slots.iter().zip(&self.stream.now.tickets);
        let moved = |((was, t), is): &((&ExpertSlot, &Ticket), &ExpertSlot)| {
            !t.is_resident() && was.gate.packed != is.gate.packed
        };
        now.zip(&slots).filter(moved).count()
    }

    /// Where a caller's next upload goes, too large for the runtime to write directly.
    fn upload(&mut self) {
        let bytes = vec![1; NEXT_BYTES];
        self.next.copy_in_at(0, &bytes).expect("upload");
    }
}

/// A missing expert reads its row as the null stream leaves it, however late that is: a step on a
/// cold pool, and on one that holds half the picks, equals the same step on a resident one, bit for
/// bit.
#[test]
fn a_missing_pick_waits_for_the_rows_queued_before_it() {
    let set = experts();
    let mut rig = Rig::new();
    for held in [0, EXPERTS / 2] {
        let mut pool = cold_pool(&set);
        let warm_up = (0, &PICKS[..held], &[][..]);
        pool.submit_batch(warm_up, &[], &mut ResolvedBatch::default())
            .expect("submit");
        let (late, missed) = rig.step(&mut pool);
        assert!(missed, "{held} held: nothing was missing");
        let hits = rig.stream.now.tickets.iter().filter(|t| t.is_resident());
        assert_eq!(hits.count(), held, "experts resident before the step");
        let (warm, missed) = rig.step(&mut pool);
        assert!(!missed, "{held} held: the second step missed");
        assert!(warm.chunks(4).all(|v| v != [0; 4]), "a pick wrote nothing");
        let differ = late.chunks(4).zip(warm.chunks(4)).filter(|(a, b)| a != b);
        assert_eq!(
            differ.count(),
            0,
            "{held} held: f32 values differ from the resident step"
        );
    }
}

/// The reads of a step land although the caller's next upload is queued behind the step. Without the
/// host's wait both stop for ever, so a deadline ends the process.
#[test]
fn an_upload_behind_a_step_that_misses_does_not_stop_its_reads() {
    let (done, deadline) = std::sync::mpsc::channel::<()>();
    let watch = std::thread::spawn(move || {
        let waited = deadline.recv_timeout(std::time::Duration::from_secs(30));
        if waited == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
            // Past the harness's capture, and without the runtime's exit handlers, which would hang.
            let _ = writeln!(std::io::stderr(), "DEADLOCK: the step's reads never landed");
            std::process::abort();
        }
    });
    let set = experts();
    let mut rig = Rig::new();
    for _ in 0..50 {
        let mut pool = cold_pool(&set);
        assert!(
            rig.step_of((0, &PICKS, &[]), 0, &mut pool),
            "the cold pool held an expert"
        );
        rig.upload();
    }
    drop(done);
    watch.join().expect("watchdog");
}

/// Layer `l`'s two rows of four picks: distinct in a row, and six in all.
fn draw(l: usize) -> [usize; PICKS.len()] {
    let stride = [1, 3][l % 2];
    std::array::from_fn(|i| (l + i / TOP_K * 2 + i % TOP_K * stride) % EXPERTS)
}

/// A step keeps the experts its launches read while the next layer's reads take slots of a full
/// pool: every step of a walk over the layers equals the same step on a pool that holds them all.
/// Behind the delay the launches run long after those reads were placed; without it a slot may move
/// before its own read lands. Once the pool keeps the warm layers' experts, the first to go are the
/// newest: the step's own. Each step runs twice, so that it also reads an expert that moved.
#[test]
fn reads_for_the_next_layer_leave_a_running_step_its_experts() {
    let set = experts();
    let open = |slots: usize| {
        let geom = RoutedGeom::new(&set).expect("geometry");
        let room = (slots * geom.pool_stride(), EXPERTS);
        let mut pool = pool::pool_reading(Some(64), "2q", geom, room);
        pool.preload_fitting().expect("preload");
        pool
    };
    let (mut all, mut rig) = (open(LAYERS * EXPERTS), Rig::new());
    let (mut moved, mut own_moved) = (0, 0);
    for (slots, folds) in [(34, DELAY), (38, DELAY), (34, 0), (38, 0)] {
        let mut tight = open(slots);
        let walk = (0..6 * WARM).map(|step| step % WARM).chain(WARM..LAYERS);
        let mut differ = Vec::new();
        for (step, l) in walk.enumerate() {
            let (picks, guess) = (draw(l), draw(l + 1));
            let next = if l + 1 < LAYERS { &guess[..TOP_K] } else { &[] };
            assert!(
                !rig.step_of((l, &picks, &[]), 0, &mut all),
                "the full pool missed"
            );
            let want = rig.read(false);
            let missed = rig.step_of((l, &picks, next), folds, &mut tight);
            let kept = picks.iter().all(|&e| tight.resident(l, e));
            assert!(kept, "an expert of the running step was evicted");
            own_moved += rig.moved_misses((l, &picks), &tight);
            let first = rig.read(missed);
            let listed = rig.step_of((l, &picks, &[]), 0, &mut tight);
            assert!(
                listed || !missed || next.is_empty(),
                "a read of the running step was not listed as in flight"
            );
            let again = rig.read(listed);
            let off = |got: &[u8]| {
                let pairs = want.chunks(4).zip(got.chunks(4));
                pairs.filter(|(a, b)| a != b).count()
            };
            differ.extend([off(&first), off(&again)].map(|n| (step, n)));
        }
        differ.retain(|&(_, n)| n > 0);
        let [started, used] = tight.read_ahead_counts();
        println!(
            "{slots} slots: {started} read ahead, {used} used, {} moved",
            tight.relocs()
        );
        assert!(
            differ.is_empty(),
            "{slots} slots: (step, f32 values that differ): {differ:?}"
        );
        assert!(started > 0 && used > 0, "SETUP: nothing was read ahead");
        moved += tight.moved_in_flight();
    }
    assert!(moved > 0, "SETUP: no slot moved with its read in flight");
    assert!(
        own_moved > 0,
        "SETUP: no missing expert of a running step moved"
    );
}
