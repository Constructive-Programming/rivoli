//! What a lookup would cost if DeepSeek-V4.1's Engram scale arrays were held rANS-coded in RAM
//! (D6's open half, `docs/investigations/standard-formats.md` §5), against today's row gather.
//!
//! **Today's path.** `EngramTables::prefetch_batch` (`src/v41/engram.rs`) spawns one host thread
//! per table at layer 0 (`forward.rs`, `pre_layer`); each reads its 24 rows per token with two
//! buffered `pread`s apiece (256 B of e4m3 values, 8 B of e8m0 scales; `EngramRows::read_row` in
//! `rivoli-artifact`), dequantizes on the host, and is joined at layer 1 or 14. Nothing is
//! resident: 48 rows, 96 reads and 12,672 useful bytes per token.
//!
//! **The compressed layout this prices.** The shipped launcher decodes WHOLE `RAN4` records: its
//! grid is the record's tile count and block `k` decodes tile `k` from 0, so one tile of a
//! multi-tile record cannot be decoded alone without a tile-base argument, which would be a new
//! launch site. A table whose lookups decode one tile must therefore hold every 256 KiB tile
//! (32,768 rows of scales) as its own one-tile record, and that is what this probe encodes. A
//! table's last tile is padded to the encoder's 128 B quad with 0x7F (e8m0 1.0).
//!
//! **The rows are real.** Each lookup is a hash id `EngramTables::hash_ids` derives for a decode
//! position of window 8's arm a1 (`standard-formats.md`'s 2026-12-20 worklog entry,
//! `gate-red-proofs.md` §38; ids from `/var/cache/rivoli/scratch/d6-step3/w8/ab-run/a1.raw`),
//! on both tables, through the snapshot's own compressed token map. The ids spread over 24
//! disjoint ~16M-row buckets per table, ~488 tiles each, so one token's 48 lookups should touch
//! 48 distinct tiles: no cache within a token can help. The deviceless test asserts that, checks
//! each of token 0's rows inside its decoded tile, and prints the tile hit distribution over the
//! run (what a decoded-tile cache across tokens could catch).
//!
//! **Cold, not warm.** Every token's tiles are a separate set of records, decoded once each in
//! (b); the 127 batches read ~210 MB of records and write ~1.6 GB, so no record is still in the
//! 32 MB last-level cache when it is decoded again. (a) decodes each token's first tile alone
//! before (b) runs, ~37 MB of traffic earlier. The baseline (c) runs FIRST, before this process
//! touches any scale page through the map, so its reads see what earlier processes left in the
//! page cache; it is today's path as the engine meets it, not a cold bound, and it does not
//! enter the verdict. Run the clean device arm before its plant, which reads every tile.
//!
//! **Pre-registered verdict (written 2026-12-21, before any device run)** on the median wall of
//! (b), one token's tiles back to back on one stream through the shipped launcher:
//! - VIABLE if it is at most **1,000 µs**, 0.8% of window 8's ~123 ms/token wall. Holding the
//!   scales coded (~0.74 GB at step 1's 12.05% sample ratio; the deviceless test prints this
//!   layout's own) instead of raw (6.14 GB) frees ~5.40 GB, about 287 slots of 18.8 MB. Window
//!   8's arm a1 held 5,618 pool + 347 secondary = 5,965 of 15,360 experts, missed 23.3 times a
//!   token and waited 33.7 ms on fetch, ~1.45 ms per miss. Under uniform routing 287 more slots
//!   remove 3.05% of the misses, 0.71 a token, about 1.0 ms. That is an upper estimate: the pool
//!   already holds the hot experts (90% hit rate at 39% residency), so marginal slots hold colder
//!   ones; fetch-wait is not linear in misses where the overlap hides them; and it rests on one
//!   128-token prompt.
//! - NOT VIABLE if it is at least **3,300 µs**, the most the scale reads cost today unpinned
//!   (§3.4's split-layout bench, D4): coded scales would then be slower than reading the raw
//!   scales from NVMe with no pin at all, before charging their ~0.74 GB (~40 slots).
//! - BORDERLINE between: cheaper than the unpinned reads, not paid for by the freed slots; only
//!   an engine A/B settles it.
//!
//! **Result 2026-12-21 (window 10, `gate-red-proofs.md` §39,
//! `/var/cache/rivoli/scratch/engram-probe/w/coordinator.log`): BORDERLINE at 2,683.9 µs.** (b) is
//! about 48 × (a) (59.7 µs event per tile), so launch serialization is the cost; the plant went red
//! at 94,227 of 262,144 bytes, first at 0, as the CPU plant predicted.
//!
//! What (b) leaves out, on both sides. Charged too much: only slot 0's 24 tiles are needed by
//! layer 1, while slot 1's could hide behind layers 1..13. Not charged: pulling the 8 B rows out
//! of the decoded tiles, the host thread that dequantizes today waiting on the device, and
//! contention with the layers it would overlap. And (b) is 48 serial one-block launches, so it
//! prices the shipped launcher, not the format: if (b)'s event time is near 48 × (a)'s, launch
//! serialization dominates, and a gather launcher (one grid over many records) would cost about
//! one tile's latency. That launcher does not exist and the verdict does not credit it.
//!
//! On demand, from a RELEASE build (`cargo build --release -p rivoli-engine --test
//! engram_tile_decode`): the host halves are timed too, and the dev profile's CPU decode measured
//! 4,260 µs per tile against release's 464 (2026-12-21). The CPU test makes no HIP call:
//! `RIVOLI_V41_ART=/var/db/rivoli/deepseek-v4.1-flash-1214
//! <target>/release/deps/engram_tile_decode-<hash> --ignored --test-threads=1 --nocapture
//! --exact engram_tile_inputs_are_adversarial`. On the device, through `run_arm` of
//! `tests/gpu-witness.sh`: the same binary and arguments, test `engram_tile_decode_vs_row_gather`.
#![cfg(feature = "rocm")]
// A test binary: a failed `expect` is the probe's failure report.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::time::Instant;

use rivoli_artifact::engram::{ENGRAM_LAYERS, HASH_COLS, LAYER_IDS, NUM_EMBEDDINGS, SCALE_BYTES};
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_artifact::rans::{RANS_QUAD_BYTES, RANS_TILE_BYTES, decode_block_into, encode_block};
use rivoli_backend::gpustream::HipStream;
use rivoli_engine::v41::engram::EngramTables;

mod common;
use common::rans::{Rec, mismatches, report, timed};
use common::{median, open_v41_snapshot};

/// Window 8's arm A: 29 prompt ids, then its 128 generated ids (the last never fed back).
const TOKENS: [u32; 157] = [
    13918, 4114, 16, 455, 3980, 294, 270, 115921, 3144, 387, 294, 270, 16561, 11707, 344, 1606, 14,
    305, 1473, 294, 436, 515, 3214, 4866, 1910, 16, 1999, 7226, 344, 260, 28443, 14, 260, 3676,
    294, 834, 3096, 734, 4008, 14, 305, 294, 270, 17759, 5516, 396, 20704, 436, 16, 455, 115921,
    509, 270, 16561, 1752, 515, 7379, 295, 223, 8491, 23, 14, 305, 1009, 1257, 80893, 515, 260,
    836, 9306, 84689, 16, 1166, 9026, 436, 3514, 793, 4641, 295, 223, 6917, 20, 14, 305, 793, 4053,
    4310, 1060, 16, 455, 4053, 734, 2329, 515, 990, 84689, 14, 305, 468, 9026, 436, 3514, 223,
    6432, 18, 16, 5715, 793, 4053, 14, 2658, 84689, 14, 4310, 270, 2411, 16, 455, 3096, 936, 260,
    1722, 294, 36824, 786, 24231, 14, 305, 260, 1722, 294, 11779, 270, 2900, 16, 983, 515, 1359,
    396, 1119, 14560, 1494, 3065, 436, 798, 1901, 411, 84689, 12333, 6599, 16, 660, 223, 5151, 19,
    14, 270,
];
const PROMPT_LEN: usize = 29;
/// The positions a decode step fed: the first generated id through the second-to-last.
const DECODED: std::ops::Range<usize> = PROMPT_LEN..TOKENS.len() - 1;

/// Pre-registered bounds on (b)'s median wall, µs; see the header.
const VIABLE_US: f64 = 1_000.0;
const NOT_VIABLE_US: f64 = 3_300.0;

/// Both tables' hash ids: per table, then per decoded position.
type Lookups = [Vec<[u64; HASH_COLS]>; ENGRAM_LAYERS];

/// One 256 KiB tile of one table's scale array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Tile {
    slot: usize,
    index: usize,
}

impl Tile {
    /// The tile holding row `id`'s scales.
    fn of(slot: usize, id: u64) -> Self {
        let index = id as usize * SCALE_BYTES / RANS_TILE_BYTES;
        Self { slot, index }
    }
}

/// The snapshot, its two Engram tables, and both tables' hash ids for every decoded position.
fn fixture() -> (Safetensors, EngramTables, Lookups) {
    let (dir, st) = open_v41_snapshot();
    let tables = EngramTables::open(&dir).expect("open Engram tables");
    let ids = std::array::from_fn(|slot| tables.hash_ids(slot, &TOKENS, DECODED));
    (st, tables, ids)
}

/// Each decoded position's distinct tiles, in first-lookup order.
fn token_tiles(ids: &Lookups) -> Vec<Vec<Tile>> {
    (0..DECODED.len())
        .map(|t| {
            let mut tiles: Vec<Tile> = Vec::with_capacity(ENGRAM_LAYERS * HASH_COLS);
            for (slot, per_token) in ids.iter().enumerate() {
                for &id in &per_token[t] {
                    let tile = Tile::of(slot, id);
                    if !tiles.contains(&tile) {
                        tiles.push(tile);
                    }
                }
            }
            tiles
        })
        .collect()
}

/// Both tables' whole scale arrays, mapped (a tile's pages are read when it is first sliced).
fn scale_arrays(st: &Safetensors) -> [&[u8]; ENGRAM_LAYERS] {
    std::array::from_fn(|slot| {
        let name = format!("layers.{}.engram.embed.scale", LAYER_IDS[slot]);
        let (bytes, shape) = st.typed(&name, Dtype::F8E8M0).expect(&name);
        assert_eq!(
            shape,
            [NUM_EMBEDDINGS[slot] as usize, SCALE_BYTES],
            "{name}"
        );
        bytes
    })
}

/// One tile's source bytes, the last tile padded to a whole quad with e8m0 1.0. A 0x00 byte is
/// refused here, for the CPU test's sake, as `Rec::new` refuses it for the device's.
fn tile_bytes(scales: &[u8], index: usize) -> Vec<u8> {
    let start = index * RANS_TILE_BYTES;
    let mut raw = scales[start..scales.len().min(start + RANS_TILE_BYTES)].to_vec();
    assert!(!raw.contains(&0), "tile {index}: a 0x00 scale byte");
    raw.resize(raw.len().next_multiple_of(RANS_QUAD_BYTES), 0x7F);
    raw
}

/// The plant's wrong tile: a whole one beside `index`. Never a table's last tile, the only short
/// one, whose padded length a whole tile's record would overrun.
fn neighbour(index: usize) -> usize {
    index.checked_sub(1).unwrap_or(1)
}

/// `index`'s source bytes and the one-tile record it is decoded from.
fn encoded(scales: &[u8], index: usize) -> (Vec<u8>, Vec<u8>) {
    let raw = tile_bytes(scales, index);
    let record = encode_block(&raw).expect("encode");
    (raw, record)
}

#[test]
#[ignore = "the 1214 snapshot, CPU only; see the header for the command"]
fn engram_tile_inputs_are_adversarial() {
    let (st, _, ids) = fixture();
    let per_token = token_tiles(&ids);
    tile_distribution(&per_token);
    cpu_round_trips(scale_arrays(&st), &ids, &per_token[0]);
}

/// Prints how the run's lookups fall on tiles and asserts no token's 48 share one.
fn tile_distribution(per_token: &[Vec<Tile>]) {
    let counts: Vec<usize> = per_token.iter().map(Vec::len).collect();
    let mut hits: BTreeMap<Tile, usize> = BTreeMap::new();
    let mut reused = 0usize;
    for tile in per_token.iter().flatten() {
        let n = hits.entry(*tile).or_default();
        reused += usize::from(*n > 0);
        *n += 1;
    }
    let lookups_n = DECODED.len() * ENGRAM_LAYERS * HASH_COLS;
    let mut by_hits: BTreeMap<usize, usize> = BTreeMap::new();
    hits.values()
        .for_each(|&n| *by_hits.entry(n).or_default() += 1);
    println!(
        "{} positions, {lookups_n} lookups: distinct tiles per token min {} max {}; {} distinct \
         tiles in the run; {reused} lookups ({:.1}%) hit a tile an earlier token touched; tiles \
         by hit count {by_hits:?}",
        counts.len(),
        counts.iter().min().unwrap(),
        counts.iter().max().unwrap(),
        hits.len(),
        reused as f64 * 100.0 / lookups_n as f64,
    );
    assert!(
        counts.iter().all(|&n| n == ENGRAM_LAYERS * HASH_COLS),
        "a token's lookups shared a tile: {counts:?}"
    );
}

/// Token 0's tiles on the CPU: byte-exact round trips, each looked-up row found at its offset in
/// its decoded tile, the ratio with the per-record overhead, and once the plant the device check
/// must also catch: a neighbouring tile's record.
fn cpu_round_trips(scales: [&[u8]; ENGRAM_LAYERS], ids: &Lookups, tiles: &[Tile]) {
    let (mut raw_n, mut enc_n, mut rows, mut us) = (0usize, 0usize, 0usize, Vec::new());
    let mut planted = None;
    for &tile in tiles {
        let (raw, record) = encoded(scales[tile.slot], tile.index);
        let mut got = vec![0u8; raw.len()];
        let t = Instant::now();
        decode_block_into(&record, &mut got).expect("cpu decode");
        us.push(t.elapsed().as_secs_f64() * 1e6);
        assert_eq!(mismatches(&got, &raw), None, "{tile:?}");
        rows += rows_found(&got, scales[tile.slot], &ids[tile.slot][0], tile);
        if planted.is_none() && raw.len() == RANS_TILE_BYTES {
            let (_, wrong) = encoded(scales[tile.slot], neighbour(tile.index));
            decode_block_into(&wrong, &mut got).expect("cpu decode");
            planted = Some(mismatches(&got, &raw).expect("the neighbouring tile must not match"));
        }
        (raw_n, enc_n) = (raw_n + raw.len(), enc_n + record.len());
    }
    assert_eq!(
        rows,
        ENGRAM_LAYERS * HASH_COLS,
        "token 0's rows found in its tiles"
    );
    let (bad, first) = planted.expect("no whole tile in token 0: the plant never ran");
    println!(
        "token 0: {} tiles, {rows} rows found, {raw_n} B raw, {enc_n} B as one-tile records \
         ({:.2}%), CPU decode median {:.1} µs per tile; plant red: {bad} of {RANS_TILE_BYTES} \
         bytes differ, first at {first}",
        tiles.len(),
        enc_n as f64 * 100.0 / raw_n as f64,
        median(us)
    );
}

/// How many of `row_ids` fall in `tile`, each asserted equal at its offset in the decoded `got`.
fn rows_found(got: &[u8], scales: &[u8], row_ids: &[u64; HASH_COLS], tile: Tile) -> usize {
    let inside = row_ids
        .iter()
        .filter(|&&id| Tile::of(tile.slot, id) == tile);
    inside
        .map(|&id| {
            let at = id as usize * SCALE_BYTES;
            let want = &scales[at..at + SCALE_BYTES];
            assert_eq!(
                &got[at % RANS_TILE_BYTES..][..SCALE_BYTES],
                want,
                "row {id}"
            );
        })
        .count()
}

/// Today's gather for one token: both tables' prefetch threads, spawned together and joined.
fn gather_us(tables: &EngramTables, ids: &Lookups, t: usize) -> f64 {
    let start = Instant::now();
    let handles: Vec<_> = (0..ENGRAM_LAYERS)
        .map(|slot| {
            tables
                .prefetch_batch(slot, vec![ids[slot][t]])
                .expect("spawn")
        })
        .collect();
    for h in handles {
        h.join().expect("prefetch thread").expect("gather");
    }
    start.elapsed().as_secs_f64() * 1e6
}

#[test]
#[ignore = "device + the 1214 snapshot; see the header for the command"]
fn engram_tile_decode_vs_row_gather() {
    let (st, tables, ids) = fixture();

    // (c) first: no scale page has been touched through the map yet.
    let gathers: Vec<f64> = (0..DECODED.len())
        .map(|t| gather_us(&tables, &ids, t))
        .collect();
    println!(
        "(c) today's gather, 48 rows per token: median of {} {:.1} µs",
        gathers.len(),
        median(gathers)
    );

    let scales = scale_arrays(&st);
    let mut per_token: Vec<Vec<Rec>> = token_tiles(&ids)
        .iter()
        .map(|tiles| {
            tiles
                .iter()
                .map(|&tile| {
                    let (raw, record) = encoded(scales[tile.slot], tile.index);
                    Rec::new(raw, &record, &format!("{tile:?}"))
                })
                .collect()
        })
        .collect();
    let reps = per_token.len() - 1;
    let s = HipStream::new().expect("stream");
    let mut tokens = per_token.iter_mut();
    report("(a) one tile, cold", reps, || {
        timed(&mut tokens.next().unwrap()[..1], &s)
    });
    let mut tokens = per_token.iter_mut();
    let wall = report("(b) one token's tiles back to back", reps, || {
        timed(tokens.next().unwrap(), &s)
    });
    let verdict = if wall <= VIABLE_US {
        "VIABLE"
    } else if wall >= NOT_VIABLE_US {
        "NOT VIABLE"
    } else {
        "BORDERLINE"
    };
    println!(
        "VERDICT {verdict}: (b) median wall {wall:.1} µs against {VIABLE_US} / {NOT_VIABLE_US} µs"
    );
}
