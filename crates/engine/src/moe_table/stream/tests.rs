//! [`ExpertStream`] on the device: it needs the GPU lock and `--test-threads=1`.
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use super::*;
use crate::device::DeviceBuf;
use crate::moe_table::arith::{DeviceRows, expert_quantise};
use crate::routed::RoutedGeom;
use rivoli_artifact::format::{ExpertSet, FP8_NAMING, SafeWriter, SetDims, TensorData};
use rivoli_backend::HashSpan;
use rivoli_backend::hip::launch_hash_rows;
use std::io::Write as _;

#[path = "../../../tests/common/pool.rs"]
mod pool;

const HIDDEN: usize = 256;
const INTER: usize = 128;
const EXPERTS: usize = 8;
const TOP_K: usize = 4;
/// Two rows of four picks, all distinct.
const PICKS: [usize; EXPERTS] = [6, 1, 4, 3, 0, 7, 2, 5];
const ROWS: usize = PICKS.len() / TOP_K;
const FOLD_BYTES: usize = 64 << 20;
const NEXT_BYTES: usize = 1 << 20;
/// Folds ahead of the quantisation: together they outlast the reads of a cold pool.
const FOLDS: usize = 2048;

/// One layer of experts with finite codes under distinct scales, as an open snapshot.
fn experts() -> ExpertSet {
    let dir = pool::scratch_dir("expert-stream");
    let mut shard = SafeWriter::new();
    let mut seed = 0usize;
    for e in 0..EXPERTS {
        for (name, dtype, shape) in FP8_NAMING.tensors(HIDDEN, INTER) {
            seed += 1;
            let n: usize = shape.iter().product();
            let bytes = if name.contains("scale") {
                let scale = |i| 1e-2 / (i + seed) as f32;
                as_le_bytes(&(0..n).map(scale).collect::<Vec<f32>>()).to_vec()
            } else {
                let code = |i: usize| ((i + 17 * seed) % 120) as u8;
                (0..n).map(code).collect()
            };
            shard.add(format!("{e}.{name}"), dtype, TensorData::new(shape.to_vec(), bytes));
        }
    }
    let file = dir.join("a.safetensors");
    shard.write(file.to_str().unwrap()).unwrap();
    let st = rivoli_artifact::format::Safetensors::open_dir(dir.to_str().unwrap()).unwrap();
    let dims = SetDims::new(0..1, EXPERTS, HIDDEN, INTER);
    let set = ExpertSet::open_snapshot_as(&st, &|_, e| e.to_string(), &FP8_NAMING, dims).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    set
}

/// An empty pool with room for every expert twice.
fn cold_pool(set: &ExpertSet) -> RoutedPool {
    let geom = RoutedGeom::new(set).expect("geometry");
    let budget = 2 * EXPERTS * geom.pool_stride();
    pool::lru_pool(geom, budget, EXPERTS)
}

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
        self.step_behind(FOLDS, pool)
    }

    /// [`Self::step`] behind `folds` of delay. Without any, a step that misses is followed by an
    /// upload instead, and nothing is asked of the reads' order.
    fn step_behind(&mut self, folds: usize, pool: &mut RoutedPool) -> (Vec<u8>, bool) {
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
        let picks = (&PICKS[..], &PICKS[..]);
        // SAFETY: every buffer has the step's shape, and the readback below joins the device
        // before any of them is used again; the fold's value is never read.
        let out = unsafe {
            for _ in 0..folds {
                let out = self.folded.ptr_mut().cast();
                launch_hash_rows(self.fold.ptr().cast(), span, out, NULL_STREAM).expect("fold");
            }
            expert_quantise(io.arith, rows).expect("quantise");
            let src = Source::untraced(pool, 0);
            self.stream.table(src, picks, (io, expert_mlp)).expect("table")
        };
        let missed = std::ptr::eq(out, io.ranks);
        if missed && folds > 0 {
            let probe = HipStream::miss().expect("stream");
            for &t in &self.stream.now.tickets {
                pool.wait_on(t, probe.raw()).expect("wait");
            }
            block_on(stream_signal(probe.raw()).expect("signal"));
            let MissLane { ready, ticket, .. } = &self.stream.miss;
            assert!(ready.completed() < *ticket, "SETUP: the rows were ready before the reads");
        } else if missed {
            // Where a caller's next upload goes, too large for the runtime to write directly.
            let bytes = vec![1; NEXT_BYTES];
            self.next.copy_in_at(0, &bytes).expect("upload");
        }
        let at = if missed { &self.ranks } else { &self.down };
        (at.copy_out().expect("readback"), missed)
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
        pool.submit_batch(warm_up, &[], &mut ResolvedBatch::default()).expect("submit");
        let (late, missed) = rig.step(&mut pool);
        assert!(missed, "{held} held: nothing was missing");
        let hits = rig.stream.now.tickets.iter().filter(|t| t.is_resident());
        assert_eq!(hits.count(), held, "experts resident before the step");
        let (warm, missed) = rig.step(&mut pool);
        assert!(!missed, "{held} held: the second step missed");
        assert!(warm.chunks(4).all(|v| v != [0; 4]), "a pick wrote nothing");
        let differ = late.chunks(4).zip(warm.chunks(4)).filter(|(a, b)| a != b);
        assert_eq!(differ.count(), 0, "{held} held: f32 values differ from the resident step");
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
        let (_, missed) = rig.step_behind(0, &mut cold_pool(&set));
        assert!(missed, "the cold pool held an expert");
    }
    drop(done);
    watch.join().expect("watchdog");
}
