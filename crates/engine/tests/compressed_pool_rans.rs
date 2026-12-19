//! Compressed-in-RAM routed pool: a synthetic v3 rANS `.mxfp8` artifact whose experts stay
//! compressed in the pool, decode on demand into the layer scratch, and decode byte-identically
//! after eviction and relocation.
//!
//! Run on the device under `flock /var/run/sys-gpu.lock`, single-threaded (`--test-threads=1`).
#![cfg(feature = "rocm")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use rivoli_artifact::format::{
    BlockCodec, CompressedLayerSpec, ExpertHeader, ExpertSet, LayerDims, MXFP8_MAGIC, RoutedFmt,
    SetDims, write_rans_expert_layer,
};
use rivoli_artifact::quant::ExpertBlocks;
use rivoli_backend::{HashSpan, Stream, device_sync, launch_hash_rows};
use rivoli_core::cache::TwoQSplit;
use rivoli_core::hash::xor_fold;
use rivoli_engine::device::DeviceBuf;
use rivoli_engine::fetch::asyncfetch::FetchFolds;
use rivoli_engine::fetch::stream::ALIGN;
use rivoli_engine::routed::{PoolCfg, ResolvedBatch, RoutedGeom, RoutedPool, Selection};

const HIDDEN: usize = 256;
const INTER: usize = 128;
const EXPERTS: usize = 6;
const MAX_BATCH: usize = 2;
const ARENA_SLOTS: usize = 5;

fn scratch_dir(tag: &str) -> std::path::PathBuf {
    let root = std::path::Path::new("/var/cache/rivoli/scratch");
    assert!(root.is_dir(), "missing O_DIRECT-capable scratch root");
    let dir = root.join(format!("rans-pool-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Deterministic, compressible per-expert byte (17 symbols, so rANS shrinks the block).
fn payload_byte(expert: usize, i: usize) -> u8 {
    ((i % 17 + expert * 5) % 256) as u8
}

fn payload(expert: usize, len: usize) -> Vec<u8> {
    (0..len).map(|i| payload_byte(expert, i)).collect()
}

fn ref_hash(raw: &[u8]) -> u64 {
    let floats: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
        .collect();
    xor_fold(&floats)
}

fn submit(pool: &mut RoutedPool, experts: &[usize], out: &mut ResolvedBatch) {
    pool.submit(
        Selection {
            layer: 0,
            experts,
            fold: FetchFolds::OFF,
        },
        &[],
        out,
    )
    .expect("submit batch");
}

/// One submit plus its ticket-gated hash comparison.
struct Check<'a> {
    consumer: &'a Stream,
    refs: &'a [u64],
    hasher: &'a mut DeviceBuf,
    raw_len: usize,
}

impl Check<'_> {
    fn round(&mut self, pool: &mut RoutedPool, experts: &[usize], out: &mut ResolvedBatch) {
        submit(pool, experts, out);
        assert_eq!(
            (out.slots.len(), out.tickets.len()),
            (experts.len(), experts.len())
        );
        self.hasher
            .copy_in_at(0, &vec![0u8; 8 * experts.len()])
            .expect("zero hash out");
        for (i, &e) in experts.iter().enumerate() {
            let t = out.tickets[i];
            if !t.is_resident() {
                pool.wait_on(t, self.consumer.raw()).expect("enqueue wait");
            }
            // SAFETY: `gate.packed` is offset 0 of the decoded scratch slot; `hasher` owns
            // `8 * MAX_BATCH` bytes and `i < MAX_BATCH`.
            unsafe {
                launch_hash_rows(
                    out.slots[i].gate.packed as *const f32,
                    HashSpan {
                        n: self.raw_len / 4,
                        stride: 1,
                        i_base: 0,
                    },
                    (self.hasher.ptr_mut() as *mut u64).add(i),
                    self.consumer.raw(),
                )
            }
            .unwrap_or_else(|err| panic!("hash launch for expert {e} failed: {err}"));
        }
        device_sync().expect("sync consumer");
        let mut got = vec![0u8; 8 * experts.len()];
        self.hasher.copy_out_into(&mut got).expect("read hashes");
        for (i, &e) in experts.iter().enumerate() {
            let h = u64::from_le_bytes(got[i * 8..i * 8 + 8].try_into().expect("8 bytes"));
            assert_eq!(
                h, self.refs[e],
                "expert {e} (batch position {i}) decoded bytes differ from uncompressed reference"
            );
        }
    }
}

struct Fixture {
    dir: std::path::PathBuf,
    /// Keeps `L00.mxfp8`'s file descriptor open while `pool` holds its raw `fd`.
    _set: ExpertSet,
    raw_len: usize,
    refs: Vec<u64>,
    pool: RoutedPool,
}

fn write_fixture_set(dir_str: &str, stride: usize, raw_len: usize) -> ExpertSet {
    let blocks = ExpertBlocks {
        stride,
        bytes: raw_len,
        count: EXPERTS,
    };
    let path = format!("{dir_str}/L00.mxfp8");
    let dims = LayerDims {
        layer: 0,
        n_experts: EXPERTS,
        expert_in: HIDDEN,
        moe_inter: INTER,
        stride,
    };
    let header = ExpertHeader::new_v3(MXFP8_MAGIC, dims);
    let stats = write_rans_expert_layer(
        CompressedLayerSpec::default_level(&path, header, blocks),
        |e, slot| {
            for (i, b) in slot.iter_mut().enumerate() {
                *b = payload_byte(e, i);
            }
            Ok(())
        },
    )
    .expect("write v3 rANS layer");
    assert_eq!((stats.compressed_blocks, stats.raw_blocks), (EXPERTS, 0));
    ExpertSet::open_routed(
        dir_str,
        RoutedFmt::MxFp8,
        SetDims::new(0..1, EXPERTS, HIDDEN, INTER),
    )
    .expect("open rANS set")
}

fn build_fixture() -> Fixture {
    let dir = scratch_dir("core");
    let dir_str = dir.to_str().expect("scratch path is UTF-8");
    let (stride, raw_len) = RoutedFmt::MxFp8.geometry(HIDDEN, INTER);
    let set = write_fixture_set(dir_str, stride, raw_len);
    let (mut refs, mut pool_stride) = (Vec::with_capacity(EXPERTS), 0usize);
    for e in 0..EXPERTS {
        let [spec] = set.read_regions(0, e).expect("read regions")[..] else {
            panic!("a layer file's expert {e} must be one region");
        };
        assert_eq!(spec.span.codec, BlockCodec::Rans, "expert {e} must be rANS");
        pool_stride = pool_stride.max(spec.span.len.next_multiple_of(ALIGN));
        let mut raw = vec![0u8; raw_len];
        set.read_expert_into(0, e, &mut raw).expect("cpu decode");
        assert_eq!(raw, payload(e, raw_len), "CPU decode mismatch e={e}");
        refs.push(ref_hash(&raw));
    }
    assert!(pool_stride < stride, "fixture must compress");
    let scratch_bytes = MAX_BATCH * stride;
    let budget = scratch_bytes + ARENA_SLOTS * pool_stride;
    assert!(budget / stride < ARENA_SLOTS);
    let geom = RoutedGeom::new(&set).expect("geometry");
    let pool = RoutedPool::new(
        PoolCfg {
            budget,
            top_k: 1,
            max_batch: MAX_BATCH,
            policy: "lru",
            two_q: TwoQSplit::default(),
            trace: None,
            arena_refresh: false,
            copy_via_cpu: false,
            fetch: geom
                .fetch_shape(MAX_BATCH)
                .charge(None)
                .expect("the batch's ring"),
        },
        geom,
    )
    .expect("compressed-in-RAM pool");
    assert_eq!(pool.budget(), (budget - scratch_bytes) & !(ALIGN - 1));
    assert_eq!(pool.budget() / pool_stride, ARENA_SLOTS);
    assert!(!pool.holds_two(MAX_BATCH));
    Fixture {
        dir,
        _set: set,
        raw_len,
        refs,
        pool,
    }
}

#[test]
fn compressed_pool_decodes_misses_hits_and_relocated_slots() {
    let Fixture {
        dir,
        _set,
        raw_len,
        refs,
        mut pool,
    } = build_fixture();

    let consumer = Stream::compute().expect("consumer stream");
    let mut hasher = DeviceBuf::new(8 * MAX_BATCH).expect("hash output");
    let mut out = ResolvedBatch::default();
    let mut check = Check {
        consumer: &consumer,
        refs: &refs,
        hasher: &mut hasher,
        raw_len,
    };

    // Misses: decoded from the fetch stream into scratch while the compressed records land.
    check.round(&mut pool, &[0, 1], &mut out);
    assert_eq!((pool.hits(), pool.misses()), (0, 2));

    // Cache hits: decoded from the resident compressed slots with zero extra NVMe reads.
    for _ in 0..2 {
        check.round(&mut pool, &[0, 1], &mut out);
    }
    assert_eq!((pool.hits(), pool.misses()), (4, 2));

    // Fill the remaining slots, then force one eviction followed by a hot admission that
    // compacts (relocates) the cold tier.
    check.round(&mut pool, &[2, 3], &mut out);
    check.round(&mut pool, &[4], &mut out);
    check.round(&mut pool, &[5], &mut out);
    assert_eq!((pool.hits(), pool.misses()), (4, 6));
    assert!(!pool.resident(0, 0), "admitting 5 must evict LRU expert 0");

    check.round(&mut pool, &[0], &mut out);
    assert_eq!((pool.hits(), pool.misses()), (4, 7));
    assert!(
        pool.relocs() > 0,
        "hot admission must compact the cold tier"
    );
    assert!(pool.resident(0, 4), "relocated expert 4 must stay resident");
    assert!(pool.resident(0, 2), "untouched expert 2 must stay resident");

    // Hits on both the relocated slot and its neighbour must decode byte-identically.
    check.round(&mut pool, &[4, 2], &mut out);
    assert_eq!(pool.misses(), 7, "both must be cache hits");
    assert_eq!(pool.hits(), 6);
    let _ = std::fs::remove_dir_all(&dir);
}
