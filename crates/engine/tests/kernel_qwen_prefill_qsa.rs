//! **QSA prefill's launch-count reductions, scored bitwise against the paths they replace.**
//!
//! Two claims, one per test family:
//!
//! 1. `rope_split_half_tile` (ONE launch for a whole `[rows][heads][head_dim]` tile) is
//!    bit-identical to the per-head `rope_split_half_rows` loop it replaces in
//!    `QsaDeviceState::rope_tile_rows`, at every token and every head, for the shipped
//!    `head_dim = 256` / `rotary_dim = 64` shape and a ragged token stride.
//! 2. `DeviceIndexerLayer::select_blocks_for_tile` (ONE score launch per tile) selects exactly
//!    what the per-row `select_blocks_for_query` loop selects, including rows whose
//!    complete-block counts differ and the top-k's tie order.
//!
//! The red proofs plant the two defects the batching can introduce — a single position or head
//! offset for the whole grid, and one extent for every row — and assert the fixture can see
//! them; a plant that left the output unchanged would prove nothing.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]

mod common;
use common::{assert_bits, back, dev, f32b, f32v, fill, ok, u32v, zeros};
use rivoli_artifact::qwen_config::QwenConfig;
use rivoli_artifact::schema::parse_config;
use rivoli_backend::hip::{
    device_sync, launch_rope_split_half, launch_rope_split_half_rows, launch_rope_split_half_tile,
};
use rivoli_engine::device::DeviceBuf;
use rivoli_engine::qwen::indexer::{
    BlockSelect, DeviceIndexerLayer, IndexKeyRows, IndexerGeom, TileSelect,
};
use rivoli_engine::qwen::qsa::{QSA_TILE_ROWS_MAX, QsaGeom};

/// The null stream every launch here uses; the tile launchers refuse anything else.
const NULL: *mut std::ffi::c_void = std::ptr::null_mut();
/// The shipped QSA widths (`docs/reference/qwen-architecture.md` §3): 256-dim heads, first 64
/// rotated, and the same 64-of-128 partial rotary on the indexer.
const HEAD_DIM: usize = 256;
const ROTARY: usize = 64;
const THETA: f64 = 1e7;
const REAL_CONFIG_JSON: &str = include_str!("../../../docs/measurement/qwen-reference/config.json");
/// Tile heights that straddle the engine's 8-row chunk and the singletons.
const ROWS: [usize; 4] = [1, 2, 7, 8];
/// Head counts from the degenerate to well past the indexer's 4: `1` exercises the flat id's
/// `id % rows` alone, and `16` is a head count at the QSA width's order of magnitude.
const HEADS: [usize; 3] = [1, 4, 16];
/// `0` is the engine's exact `heads · head_dim` stride; `3` leaves a gap after the last head
/// that the kernel must never touch.
const GAPS: [usize; 2] = [0, 3];
/// A tile start at the sequence head and one that is neither a block nor a wave multiple.
const POS0: [usize; 2] = [0, 7];

/// One tile's RoPE operands. `row_len` is the stride between tokens in f32, so it is
/// `heads · head_dim` plus whatever gap the case asks for.
#[derive(Clone, Copy)]
struct TileSpec {
    heads: usize,
    head_dim: usize,
    rotary: usize,
    rows: usize,
    row_len: usize,
    pos0: usize,
}

fn tile_spec(rows: usize, heads: usize, gap: usize, pos0: usize) -> TileSpec {
    TileSpec {
        heads,
        head_dim: HEAD_DIM,
        rotary: ROTARY,
        rows,
        row_len: heads * HEAD_DIM + gap,
        pos0,
    }
}

/// A loop that examined zero cases is a FAILURE, not a skip, and the expected count is derived
/// from the case lists rather than remembered.
fn census(examined: usize, expected: usize, what: &str) {
    assert_eq!(examined, expected, "{what}: examined-case census");
    assert!(expected > 0, "{what}: zero cases in the census");
}

/// The fixture can SEE a defect: at least one element moved bits. A red proof whose plant
/// leaves the output unchanged is not evidence.
fn reddened(want: &[f32], got: &[f32], what: &str) {
    assert_eq!(want.len(), got.len(), "{what}: length");
    let moved = want
        .iter()
        .zip(got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(moved > 0, "{what}: the fixture cannot see this defect");
}

/// One `rope_split_half_tile` launch, in place, joined.
fn rope_tile(x: &[f32], s: TileSpec) -> Vec<f32> {
    let mut xb = dev(&f32b(x));
    ok(
        unsafe {
            launch_rope_split_half_tile(
                xb.ptr_mut().cast(),
                THETA,
                s.heads,
                s.head_dim,
                s.rows,
                s.row_len,
                s.pos0,
                s.rotary,
                NULL,
            )
        },
        "rope_split_half_tile",
    );
    f32v(&back(&xb))
}

/// Upload `x`, hand the tile base to `run`, and join: the buffer half both rope arms share.
fn rope_over_tile(x: &[f32], run: impl FnOnce(*mut f32)) -> Vec<f32> {
    let mut xb = dev(&f32b(x));
    run(xb.ptr_mut().cast());
    f32v(&back(&xb))
}

/// The path the tile launch replaces: one `rope_split_half_rows` per head, tokens batched
/// inside each head. That kernel is itself gated bitwise against the single-row kernel in
/// `kernel_qwen_prefill_ops.rs`, so reproducing it is the schedule requirement.
fn rope_rows_per_head(x: &[f32], s: TileSpec) -> Vec<f32> {
    rope_over_tile(x, |base| {
        for h in 0..s.heads {
            ok(
                unsafe {
                    launch_rope_split_half_rows(
                        base.add(h * s.head_dim),
                        s.rows,
                        s.row_len,
                        s.rotary,
                        s.pos0,
                        THETA,
                        NULL,
                    )
                },
                "rope_split_half_rows",
            );
        }
    })
}

/// The single-row kernel at every `(token, head)`: the pair rotation's own oracle, independent
/// of the batching in either direction.
fn rope_single_per_pair(x: &[f32], s: TileSpec) -> Vec<f32> {
    rope_over_tile(x, |base| {
        for t in 0..s.rows {
            for h in 0..s.heads {
                ok(
                    unsafe {
                        launch_rope_split_half(
                            base.add(t * s.row_len + h * s.head_dim),
                            1,
                            s.row_len,
                            s.rotary,
                            s.pos0 + t,
                            THETA,
                        )
                    },
                    "rope_split_half",
                );
            }
        }
    })
}

/// One tile case: the tile launch must reproduce the per-head rows path, and only
/// `[0, rotary_dim)` of each head may move — the partial-rotary tail and the stride gap after
/// the last head pass through untouched.
fn check_rope_tile_case(spec: TileSpec, gap: usize) {
    let x = fill(
        spec.rows * spec.row_len,
        0x71 + (spec.rows + spec.heads + spec.pos0) as u64,
        4.0,
    );
    let want = rope_rows_per_head(&x, spec);
    let got = rope_tile(&x, spec);
    assert_bits(
        &want,
        &got,
        &format!(
            "rope_split_half_tile rows={} heads={} gap={gap} pos0={}",
            spec.rows, spec.heads, spec.pos0
        ),
    );
    for t in 0..spec.rows {
        for h in 0..spec.heads {
            let at = t * spec.row_len + h * HEAD_DIM;
            assert_bits(
                &x[at + ROTARY..at + HEAD_DIM],
                &got[at + ROTARY..at + HEAD_DIM],
                "rope head tail passes through",
            );
        }
        if gap > 0 {
            let at = t * spec.row_len + spec.heads * HEAD_DIM;
            assert_bits(
                &x[at..at + gap],
                &got[at..at + gap],
                "rope stride gap passes through",
            );
        }
    }
}

/// The cartesian product of the case lists, one entry per tile case; the census derives its
/// expected count from those same lists.
fn rope_tile_cases() -> impl Iterator<Item = (TileSpec, usize)> {
    ROWS.into_iter().flat_map(|rows| {
        HEADS.into_iter().flat_map(move |heads| {
            GAPS.into_iter().flat_map(move |gap| {
                POS0.into_iter()
                    .map(move |pos0| (tile_spec(rows, heads, gap, pos0), gap))
            })
        })
    })
}

#[test]
fn rope_split_half_tile_matches_the_per_head_rows_path() {
    let mut examined = 0;
    for (spec, gap) in rope_tile_cases() {
        check_rope_tile_case(spec, gap);
        examined += 1;
    }
    census(
        examined,
        ROWS.len() * HEADS.len() * GAPS.len() * POS0.len(),
        "rope_split_half_tile",
    );
}

#[test]
fn rope_split_half_tile_matches_the_single_row_kernel_at_every_pair() {
    let (rows, heads) = (3, 4);
    let spec = tile_spec(rows, heads, 0, 11);
    let x = fill(rows * spec.row_len, 0x81, 4.0);
    let want = rope_single_per_pair(&x, spec);
    let got = rope_tile(&x, spec);
    assert_bits(&want, &got, "rope_split_half_tile vs single-row");
}

#[test]
fn rope_tile_wrong_position_head_and_dropped_token_redden() {
    let (rows, heads) = (4, 4);
    let spec = tile_spec(rows, heads, 0, 5);
    let x = fill(rows * spec.row_len, 0x82, 4.0);
    let want = rope_rows_per_head(&x, spec);
    // The whole tile rotated one token late: the shape of a position that forgot `pos0 + t`.
    let wrong_pos = rope_tile(&x, TileSpec { pos0: 6, ..spec });
    reddened(&want, &wrong_pos, "rope tile wrong position");
    // Only head 0 rotated: the shape of a per-head loop that stopped after its first turn.
    let wrong_heads = rope_tile(&x, TileSpec { heads: 1, ..spec });
    reddened(&want, &wrong_heads, "rope tile wrong head stride");
    // Only token 0 rotated: the shape of a flat id that dropped `id % rows`.
    let wrong_rows = rope_tile(&x, TileSpec { rows: 1, ..spec });
    reddened(&want, &wrong_rows, "rope tile dropped token");
    let got = rope_tile(&x, spec);
    assert_bits(&want, &got, "rope tile correct output");
}

fn indexer_geom() -> IndexerGeom {
    let parsed = parse_config::<QwenConfig>(REAL_CONFIG_JSON).expect("vendored config parses");
    QsaGeom::from_config(&parsed.text, 4096)
        .expect("QSA geom")
        .indexer
}

/// A fresh indexer layer holding `keys` (raw key rows at `k_width` each), joined before the
/// source buffer is dropped.
fn idx_layer(geom: IndexerGeom, keys: &[f32]) -> DeviceIndexerLayer {
    let mut layer = DeviceIndexerLayer::new(geom).expect("indexer layer");
    let rows = keys.len() / geom.k_width();
    let kb = dev(&f32b(keys));
    let w = dev(&f32b(&vec![1.0f32; geom.head_dim]));
    let _completed = ok(
        unsafe {
            layer.ingest_key_rows(IndexKeyRows {
                pos0: 0,
                rows,
                k_rows: kb.ptr().cast(),
                k_row_stride: geom.k_width(),
                k_norm_one_plus_w: w.ptr().cast(),
                stream: NULL,
            })
        },
        "ingest_key_rows",
    );
    ok(device_sync(), "device_sync");
    layer
}

/// A zeroed `rows · k` u32 slab for the selected block ids.
fn id_slab(rows: usize, k: usize) -> DeviceBuf {
    zeros(rows * k * size_of::<u32>())
}

/// One row's device selection into `blocks`; the caller owns the slab and the join.
fn select_one(
    layer: &mut DeviceIndexerLayer,
    pos: usize,
    q_row: *const f32,
    blocks: *mut u32,
) -> usize {
    ok(
        unsafe {
            layer.select_blocks_for_query(BlockSelect {
                pos,
                q_roped: q_row,
                blocks,
                stream: NULL,
            })
        },
        "select_blocks_for_query",
    )
}

/// The per-row selection path the tile launch replaces: query row `r` selects at
/// `positions[r]`. The caller names every row's position, so the differential
/// (`TILE_POS0 .. TILE_POS0 + rows`) and the tile-wide-extent red proof (one position repeated)
/// are the same call with a different list rather than two copies of the loop.
type RankedRows = (Vec<usize>, Vec<u32>);

fn rank_rows(
    layer: &mut DeviceIndexerLayer,
    geom: IndexerGeom,
    q: &DeviceBuf,
    positions: &[usize],
) -> RankedRows {
    let mut out = id_slab(positions.len(), geom.block_topk);
    let qp = q.ptr().cast::<f32>();
    let op = out.ptr_mut().cast::<u32>();
    let mut counts = Vec::with_capacity(positions.len());
    for (r, &pos) in positions.iter().enumerate() {
        counts.push(select_one(
            layer,
            pos,
            unsafe { qp.add(r * geom.q_width()) },
            unsafe { op.add(r * geom.block_topk) },
        ));
    }
    (counts, u32v(&back(&out)))
}

/// One `select_blocks_for_tile` launch over `span = (pos0, rows)`, in the same shape
/// [`rank_rows`] returns.
fn tile_blocks(
    layer: &mut DeviceIndexerLayer,
    geom: IndexerGeom,
    q: &DeviceBuf,
    span: (usize, usize),
) -> RankedRows {
    let (pos0, rows) = span;
    let mut out = id_slab(rows, geom.block_topk);
    let first = BlockSelect {
        pos: pos0,
        q_roped: q.ptr().cast(),
        blocks: out.ptr_mut().cast(),
        stream: NULL,
    };
    let counts = ok(
        unsafe { layer.select_blocks_for_tile(TileSelect { first, rows }) },
        "select_blocks_for_tile",
    );
    (counts, u32v(&back(&out)))
}

/// Two identical layers over `keys`, one run through each selection path on the same tile.
fn both_ways(
    geom: IndexerGeom,
    keys: &[f32],
    q: &DeviceBuf,
    rows: usize,
) -> (RankedRows, RankedRows) {
    let mut per = idx_layer(geom, keys);
    let mut tile = idx_layer(geom, keys);
    let positions: Vec<usize> = (TILE_POS0..TILE_POS0 + rows).collect();
    let a = rank_rows(&mut per, geom, q, &positions);
    let b = tile_blocks(&mut tile, geom, q, (TILE_POS0, rows));
    (a, b)
}

/// The shipped 512-row tile starts at `pos0 = 12` and ends exactly at the cached length,
/// crossing many complete-block boundaries. A single `n_comp` for every row is therefore a
/// genuinely different computation and the differential is not vacuous.
const INDEX_ROWS: usize = TILE_POS0 + QSA_TILE_ROWS_MAX;
const TILE_POS0: usize = 12;

#[test]
fn tile_scoring_matches_per_row_selection_with_differing_extents() {
    let geom = indexer_geom();
    let rows = QSA_TILE_ROWS_MAX;
    let keys = fill(INDEX_ROWS * geom.k_width(), 0x91, 4.0);
    let q = dev(&f32b(&fill(rows * geom.q_width(), 0x92, 4.0)));
    let ((counts_a, ids_a), (counts_b, ids_b)) = both_ways(geom, &keys, &q, rows);
    let want: Vec<usize> = (0..rows)
        .map(|r| geom.complete_blocks(TILE_POS0 + r + 1).min(geom.block_topk))
        .collect();
    assert_eq!(
        counts_a, want,
        "per-row counts must be the geometry's extents"
    );
    assert_eq!(counts_a, counts_b, "tile vs per-row counts");
    assert!(
        want.windows(2).any(|w| w[0] != w[1]),
        "the fixture must straddle a block boundary: counts {want:?}"
    );
    for (r, &c) in counts_a.iter().enumerate() {
        assert_eq!(
            &ids_a[r * geom.block_topk..r * geom.block_topk + c],
            &ids_b[r * geom.block_topk..r * geom.block_topk + c],
            "row {r} selection"
        );
    }
}

#[test]
fn tile_scoring_keeps_the_topk_tie_rule() {
    let geom = indexer_geom();
    let rows = QSA_TILE_ROWS_MAX;
    // Zero keys pool and rotate to zero block keys, so every score is `+0.0`: the whole tile
    // ties and the selection is decided by the tie rule alone.
    let keys = vec![0.0f32; INDEX_ROWS * geom.k_width()];
    let q = dev(&f32b(&fill(rows * geom.q_width(), 0x93, 4.0)));
    let ((counts_a, ids_a), (counts_b, ids_b)) = both_ways(geom, &keys, &q, rows);
    assert_eq!(counts_a, counts_b, "tie counts");
    assert_eq!(ids_a, ids_b, "tie ids");
    assert_eq!(
        &ids_a[..counts_a[0]],
        &[0u32, 1, 2],
        "tie rule: the lowest block ids, ascending"
    );
}

#[test]
fn a_tile_wide_extent_is_a_different_selection() {
    let geom = indexer_geom();
    let rows = QSA_TILE_ROWS_MAX;
    let keys = fill(INDEX_ROWS * geom.k_width(), 0x94, 4.0);
    let q = dev(&f32b(&fill(rows * geom.q_width(), 0x95, 4.0)));
    let mut layer = idx_layer(geom, &keys);
    let positions: Vec<usize> = (TILE_POS0..TILE_POS0 + rows).collect();
    let (correct, _) = rank_rows(&mut layer, geom, &q, &positions);
    // Every row ranked against the TILE's extent — the defect a batched top-k has if it reuses
    // `n_comp` for every row instead of each row's own complete-block count.
    let flat = rank_rows(&mut layer, geom, &q, &vec![TILE_POS0 + rows - 1; rows]);
    assert_ne!(
        correct, flat.0,
        "the fixture cannot see a tile-wide extent: both sides {correct:?}"
    );
}
