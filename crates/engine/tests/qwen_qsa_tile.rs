//! **`QsaDeviceState::step_tile` against sequential `step_token`, bit for bit.**
//!
//! The tile path batches the projections, the Q/gate split, the norms, the sigmoid gate and
//! `o_proj`, and streams the KV append and indexer ingest per row. This gate drives two
//! independent device states over the same activations — one with `step_token` per row (the
//! oracle decode uses), one with `step_tile` — and compares, after every tile:
//!
//! * the selected token ids and their order, and the dense flag, row for row;
//! * the gated attention bytes (before `o_proj`) row for row;
//! * the cached K and V bytes and the cache length;
//! * the `o_proj` output bytes.
//!
//! The partitions contain tiles of 1, 2, 7 and 8 rows and cross the indexer's block boundary
//! (ratio 4) and its dense ceiling (`budget + ratio - 1` = 11 tokens). A second case runs the
//! same comparison under the factor-4 YaRN schedule, whose block-key and query RoPE take the
//! host round-trip path.
//!
//! # Red proofs
//!
//! [`tile_gate_red_proofs`] plants the three defects the comparison must see — a dropped row
//! (one output row short), a reversed row order inside a tile, and a selection missing a token —
//! and asserts the fixture's own comparators go red on each. Every arm asserts a non-zero
//! examined count, so a fixture that silently compared nothing cannot pass.

#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use std::mem::size_of;

use rivoli_artifact::qwen_config::{QwenConfig, QwenTextConfig};
use rivoli_artifact::schema::parse_config;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{device_sync, launch_gqa_attend, launch_gqa_selected_attend};
use rivoli_core::num::f32_to_bf16;
use rivoli_engine::device::{DeviceBuf, as_le_bytes};
use rivoli_engine::qwen::indexer::TokenSelection;
use rivoli_engine::qwen::qsa::{
    QSA_TILE_ROWS_MAX, QsaDeviceState, QsaDeviceWeights, QsaGeom, QsaTileCall, QsaTokenIo,
};

const CONFIG: &str = include_str!("../../../docs/measurement/qwen-reference/config.json");

/// Tiny valid QSA config (4 Q heads, 2 KV heads, head_dim 32, indexer budget 8 at ratio 4 →
/// `block_topk = 2`, dense ceiling 11 tokens). `orig` is `max_position_embeddings`; a `max_ctx`
/// above it selects the YaRN schedule.
fn tiny_cfg(orig: usize) -> QwenTextConfig {
    let mut cfg = parse_config::<QwenConfig>(CONFIG)
        .expect("vendored Qwen config parses")
        .text;
    cfg.rope_parameters.mrope_section = vec![2, 1, 1];
    cfg.rope_parameters.rope_theta = 7.0;
    cfg.max_position_embeddings = orig;
    cfg.indexer_compress_ratio = 4;
    cfg.indexer_budget = 8;
    cfg.indexer_head_dim = 24;
    cfg.head_dim = 32;
    cfg.num_key_value_heads = 2;
    cfg.n_heads = 4;
    cfg.hidden = 96;
    cfg
}

/// Deterministic f32 draw in `[-0.5, 0.5)`, distinct per element (a full-period 64-bit LCG).
fn det(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed ^ 0xD1B5_4A32_D192_ED03;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5
        })
        .collect()
}

/// The pointer triple both step entry points take (the tile I/O is an alias of the token I/O).
fn token_io(x: *const f32, out: *mut f32) -> QsaTokenIo {
    QsaTokenIo {
        x_dev: x,
        out_dev: out,
        stream: NULL_STREAM,
    }
}

/// Resident weights for one QSA layer: the five projection matrices, bf16-rounded on the host
/// (the GEMM reads bf16), and the four norm vectors (`idx_k` pre-added to 1).
struct Fixture {
    weights: QsaDeviceWeights,
    _proj: Vec<DeviceBuf>,
    _norm: Vec<DeviceBuf>,
}

impl Fixture {
    fn new(geom: QsaGeom) -> Self {
        let hid = geom.hidden;
        let shapes = [
            (geom.q_proj_width(), hid),
            (geom.kv_width(), hid),
            (geom.kv_width(), hid),
            (hid, geom.out_width()),
            (geom.indexer.qk_width(), hid),
        ];
        let mut proj = Vec::with_capacity(shapes.len());
        for (i, &(n_out, n_in)) in shapes.iter().enumerate() {
            let bf: Vec<u16> = det(i as u64 + 7, n_out * n_in)
                .into_iter()
                .map(f32_to_bf16)
                .collect();
            let mut dev = DeviceBuf::new(size_of_val(bf.as_slice())).unwrap();
            dev.copy_in_at(0, as_le_bytes(&bf)).unwrap();
            proj.push(dev);
        }
        let norms = [
            det(31, geom.head_dim),
            det(32, geom.head_dim),
            det(33, geom.indexer.head_dim),
            det(34, geom.indexer.head_dim)
                .iter()
                .map(|&v| v + 1.0)
                .collect(),
        ];
        let mut norm = Vec::with_capacity(norms.len());
        for vals in &norms {
            let mut dev = DeviceBuf::new(size_of_val(vals.as_slice())).unwrap();
            dev.copy_in_at(0, as_le_bytes(vals)).unwrap();
            norm.push(dev);
        }
        let weights = QsaDeviceWeights {
            q_proj: proj[0].ptr().cast(),
            k_proj: proj[1].ptr().cast(),
            v_proj: proj[2].ptr().cast(),
            o_proj: proj[3].ptr().cast(),
            q_norm: norm[0].ptr().cast(),
            k_norm: norm[1].ptr().cast(),
            index_qk_proj: proj[4].ptr().cast(),
            idx_q_norm: norm[2].ptr().cast(),
            idx_k_norm_one_plus_w: norm[3].ptr().cast(),
        };
        Self {
            weights,
            _proj: proj,
            _norm: norm,
        }
    }
}

/// One `step_tile` call plus its join: the test's only route into the tile path.
struct TileCall<'a> {
    state: &'a mut QsaDeviceState,
    weights: QsaDeviceWeights,
    x: *const f32,
    out: *mut f32,
    pos: usize,
    rows: usize,
}

fn step_tile(call: TileCall<'_>) -> Vec<TokenSelection> {
    let io = token_io(call.x, call.out);
    let got = unsafe {
        call.state
            .step_tile(
                call.pos,
                call.rows,
                QsaTileCall {
                    weights: call.weights,
                    io,
                },
            )
            .unwrap()
    };
    device_sync().unwrap();
    got
}

/// What a comparison actually examined: rows per regime and bytes per observable.
struct Counts {
    dense: usize,
    sparse: usize,
    attn_bytes: usize,
    out_bytes: usize,
}

/// One differential run: the rows it covered and the counts it examined.
struct Examined {
    rows: usize,
    counts: Counts,
}

/// One tile's expected observables: its position, height, oracle selections and attention bytes.
struct TileCompare<'a> {
    pos: usize,
    rows: usize,
    sels: &'a [TokenSelection],
    attn: &'a [u8],
}

/// The two device states and their I/O buffers for one differential partition.
struct Differential {
    hid: usize,
    out_w: usize,
    row_bytes: usize,
    weights: QsaDeviceWeights,
    _fixture: Fixture,
    oracle: QsaDeviceState,
    tiled: QsaDeviceState,
    x_oracle: DeviceBuf,
    o_oracle: DeviceBuf,
    x_tiled: DeviceBuf,
    o_tiled: DeviceBuf,
}

impl Differential {
    fn new(geom: QsaGeom, seq: usize) -> Self {
        let hid = geom.hidden;
        let row_bytes = hid * size_of::<f32>();
        let xs = det(99, seq * hid);
        let fixture = Fixture::new(geom);
        let weights = fixture.weights;
        let mut x_oracle = DeviceBuf::new(seq * row_bytes).unwrap();
        let mut x_tiled = DeviceBuf::new(seq * row_bytes).unwrap();
        x_oracle.copy_in_at(0, as_le_bytes(&xs)).unwrap();
        x_tiled.copy_in_at(0, as_le_bytes(&xs)).unwrap();
        Self {
            hid,
            out_w: geom.out_width(),
            row_bytes,
            weights,
            _fixture: fixture,
            oracle: QsaDeviceState::new(geom).unwrap(),
            tiled: QsaDeviceState::new(geom).unwrap(),
            x_oracle,
            o_oracle: DeviceBuf::new(seq * row_bytes).unwrap(),
            x_tiled,
            o_tiled: DeviceBuf::new(seq * row_bytes).unwrap(),
        }
    }

    /// Oracle: one `step_token` per row, returning its selections and gated-attention bytes.
    fn oracle_tile(&mut self, pos: usize, rows: usize) -> (Vec<TokenSelection>, Vec<u8>) {
        let mut sels = Vec::with_capacity(rows);
        let mut attn = Vec::with_capacity(rows * self.out_w * size_of::<f32>());
        for r in 0..rows {
            let x = unsafe { self.x_oracle.ptr().cast::<f32>().add((pos + r) * self.hid) };
            let out = unsafe {
                self.o_oracle
                    .ptr_mut()
                    .cast::<f32>()
                    .add((pos + r) * self.hid)
            };
            let io = token_io(x, out);
            sels.push(unsafe { self.oracle.step_token(pos + r, self.weights, io).unwrap() });
            attn.extend_from_slice(&self.oracle.copy_last_token_attn().unwrap());
        }
        (sels, attn)
    }

    /// Tile path for one tile.
    fn tile(&mut self, pos: usize, rows: usize) -> Vec<TokenSelection> {
        let x = unsafe { self.x_tiled.ptr().cast::<f32>().add(pos * self.hid) };
        let out = unsafe { self.o_tiled.ptr_mut().cast::<f32>().add(pos * self.hid) };
        step_tile(TileCall {
            state: &mut self.tiled,
            weights: self.weights,
            x,
            out,
            pos,
            rows,
        })
    }

    /// Compare one tile's selections, attention, cache and output bytes.
    fn compare_tile(&self, tile: TileCompare<'_>, got: &[TokenSelection]) -> Counts {
        let (pos, rows) = (tile.pos, tile.rows);
        assert_eq!(
            got.len(),
            rows,
            "step_tile returned {} selections",
            got.len()
        );
        let mut dense = 0;
        let mut sparse = 0;
        for (r, selection) in got.iter().enumerate().take(rows) {
            assert_eq!(
                selection.tokens,
                tile.sels[r].tokens,
                "selected ids at pos {}",
                pos + r
            );
            assert_eq!(
                selection.is_dense,
                tile.sels[r].is_dense,
                "dense flag at pos {}",
                pos + r
            );
            dense += usize::from(selection.is_dense);
            sparse += usize::from(!selection.is_dense);
        }
        let got_attn = self.tiled.copy_last_tile_attn(rows).unwrap();
        assert_eq!(
            tile.attn, got_attn,
            "gated attention bytes at tile pos {pos}"
        );
        assert_eq!(
            self.oracle.cached_len(),
            self.tiled.cached_len(),
            "cache length after pos {}",
            pos + rows
        );
        let (k_oracle, v_oracle) = self.oracle.copy_cached_kv().unwrap();
        let (k_tiled, v_tiled) = self.tiled.copy_cached_kv().unwrap();
        assert_eq!(k_oracle, k_tiled, "K cache bytes after pos {}", pos + rows);
        assert_eq!(v_oracle, v_tiled, "V cache bytes after pos {}", pos + rows);
        let mut want_o = Vec::new();
        let mut got_o = Vec::new();
        self.o_oracle
            .copy_out_prefix(&mut want_o, (pos + rows) * self.row_bytes)
            .unwrap();
        self.o_tiled
            .copy_out_prefix(&mut got_o, (pos + rows) * self.row_bytes)
            .unwrap();
        assert_eq!(want_o, got_o, "o_proj bytes through pos {}", pos + rows);
        Counts {
            dense,
            sparse,
            attn_bytes: got_attn.len(),
            out_bytes: got_o.len(),
        }
    }

    /// Drive every tile of the partition and aggregate the examined counts.
    fn run(&mut self, tiles: &[usize]) -> Examined {
        let mut pos = 0;
        let mut total = Examined {
            rows: 0,
            counts: Counts {
                dense: 0,
                sparse: 0,
                attn_bytes: 0,
                out_bytes: 0,
            },
        };
        for &rows in tiles {
            assert!((1..=QSA_TILE_ROWS_MAX).contains(&rows));
            let (sels, attn) = self.oracle_tile(pos, rows);
            let got = self.tile(pos, rows);
            let counts = self.compare_tile(
                TileCompare {
                    pos,
                    rows,
                    sels: &sels,
                    attn: &attn,
                },
                &got,
            );
            total.counts.dense += counts.dense;
            total.counts.sparse += counts.sparse;
            total.counts.attn_bytes += counts.attn_bytes;
            total.counts.out_bytes += counts.out_bytes;
            pos += rows;
        }
        assert_eq!(pos, tiles.iter().sum::<usize>());
        total.rows = pos;
        total
    }
}

/// Run one partition and assert it actually crossed both regimes and compared something.
fn assert_partition(geom: QsaGeom, tiles: &[usize]) {
    let mut diff = Differential::new(geom, tiles.iter().sum());
    let ex = diff.run(tiles);
    assert_eq!(ex.rows, tiles.iter().sum::<usize>());
    assert!(ex.counts.dense > 0, "no dense row was examined");
    assert!(ex.counts.sparse > 0, "no sparse row was examined");
    assert!(
        ex.counts.attn_bytes > 0 && ex.counts.out_bytes > 0,
        "vacuous comparison"
    );
}

#[test]
fn tile_matches_sequential_across_dense_and_sparse() {
    let geom = QsaGeom::from_config(&tiny_cfg(64), 64).expect("tiny QSA geom");
    assert!(
        !geom.rope().is_yarn(),
        "this case must take the default RoPE"
    );
    // 1, 2, 7 and 8 rows; the 7- and 8-row tiles cross ratio-4 block boundaries and the
    // 8-row tile at pos 10 crosses the dense ceiling (visible 12 is sparse). The trailing
    // 1-row tiles sit in the sparse regime.
    assert_partition(geom, &[1, 2, 7, 8, 1, 1, 1, 1, 1, 1]);
    // A second partition puts the 7-row and 8-row tiles in the sparse regime.
    assert_partition(geom, &[8, 7, 8, 1]);
}

#[test]
fn tile_matches_sequential_under_yarn() {
    let geom = QsaGeom::from_config(&tiny_cfg(16), 32).expect("tiny YaRN QSA geom");
    assert!(
        geom.rope().is_yarn(),
        "this case must take the YaRN schedule"
    );
    assert_partition(geom, &[8, 8, 8]);
}

fn check_len(want: usize, got: usize) -> Result<(), String> {
    if want == got {
        Ok(())
    } else {
        Err(format!("row count differs: {want} vs {got}"))
    }
}

fn check_rows(want: &[u8], got: &[u8]) -> Result<(), String> {
    check_len(want.len(), got.len())?;
    match want.iter().zip(got).position(|(a, b)| a != b) {
        Some(at) => Err(format!("output bytes differ at byte {at}")),
        None => Ok(()),
    }
}

fn check_selections(want: &[TokenSelection], got: &[TokenSelection]) -> Result<(), String> {
    check_len(want.len(), got.len())?;
    for (i, (a, b)) in want.iter().zip(got).enumerate() {
        if a != b {
            return Err(format!("selection row {i} differs: {a:?} vs {b:?}"));
        }
    }
    Ok(())
}

/// Oracle outputs and selections for a whole sequence, for the red proofs.
fn oracle_sequence(
    geom: QsaGeom,
    weights: QsaDeviceWeights,
    xs: &[f32],
    seq: usize,
) -> (Vec<TokenSelection>, Vec<u8>) {
    let hid = geom.hidden;
    let row_bytes = hid * size_of::<f32>();
    let mut oracle = QsaDeviceState::new(geom).unwrap();
    let mut x = DeviceBuf::new(seq * row_bytes).unwrap();
    x.copy_in_at(0, as_le_bytes(xs)).unwrap();
    let mut o = DeviceBuf::new(seq * row_bytes).unwrap();
    let mut sels = Vec::with_capacity(seq);
    for p in 0..seq {
        let xi = unsafe { x.ptr().cast::<f32>().add(p * hid) };
        let oi = unsafe { o.ptr_mut().cast::<f32>().add(p * hid) };
        sels.push(unsafe { oracle.step_token(p, weights, token_io(xi, oi)).unwrap() });
    }
    device_sync().unwrap();
    let mut out = Vec::new();
    o.copy_out_prefix(&mut out, seq * row_bytes).unwrap();
    (sels, out)
}

/// A mutant tile run: the geometry, weights, activations, the `(pos0, rows)` tiles to drive, and
/// the number of output rows the run is expected to fill.
struct TileRun<'a> {
    geom: QsaGeom,
    weights: QsaDeviceWeights,
    xs: &'a [f32],
    tiles: &'a [(usize, usize)],
    out_rows: usize,
}

fn drive_tiles(run: TileRun<'_>) -> (QsaDeviceState, Vec<u8>) {
    let hid = run.geom.hidden;
    let row_bytes = hid * size_of::<f32>();
    let mut state = QsaDeviceState::new(run.geom).unwrap();
    let mut x = DeviceBuf::new(std::mem::size_of_val(run.xs)).unwrap();
    x.copy_in_at(0, as_le_bytes(run.xs)).unwrap();
    let mut out = DeviceBuf::new(run.out_rows * row_bytes).unwrap();
    for &(pos, rows) in run.tiles {
        let xi = unsafe { x.ptr().cast::<f32>().add(pos * hid) };
        let oi = unsafe { out.ptr_mut().cast::<f32>().add(pos * hid) };
        step_tile(TileCall {
            state: &mut state,
            weights: run.weights,
            x: xi,
            out: oi,
            pos,
            rows,
        });
    }
    let mut bytes = Vec::new();
    out.copy_out_prefix(&mut bytes, run.out_rows * row_bytes)
        .unwrap();
    (state, bytes)
}

/// The red-proof context: a sequence whose tile at `pos0` is the planted-defect target.
struct RedProof<'a> {
    geom: QsaGeom,
    weights: QsaDeviceWeights,
    xs: &'a [f32],
    hid: usize,
    seq: usize,
    pos0: usize,
    rows: usize,
}

impl RedProof<'_> {
    /// A tile that processes `rows - 1` rows leaves the final output row unwritten and the cache
    /// one row short; the comparator reddens on the row count.
    fn dropped_row(&self, want: &[u8]) {
        let tiles = [(0usize, 8), (8, self.pos0 - 8), (self.pos0, self.rows - 1)];
        let (state, got) = drive_tiles(TileRun {
            geom: self.geom,
            weights: self.weights,
            xs: self.xs,
            tiles: &tiles,
            out_rows: self.seq - 1,
        });
        assert_eq!(state.cached_len(), self.seq - 1);
        assert!(
            check_rows(want, &got).is_err(),
            "a dropped row must redden the output check"
        );
    }

    /// The target tile's activations are fed in reverse while positions stay consecutive, so
    /// every row is computed from the wrong activation; the output comparator reddens.
    fn reversed_rows(&self, want: &[u8]) {
        let mut rev_xs = self.xs.to_vec();
        for r in 0..self.rows {
            let src = (self.pos0 + self.rows - 1 - r) * self.hid;
            let dst = (self.pos0 + r) * self.hid;
            rev_xs[dst..dst + self.hid].copy_from_slice(&self.xs[src..src + self.hid]);
        }
        let tiles = [(0usize, 8), (8, self.pos0 - 8), (self.pos0, self.rows)];
        let (state, got) = drive_tiles(TileRun {
            geom: self.geom,
            weights: self.weights,
            xs: &rev_xs,
            tiles: &tiles,
            out_rows: self.seq,
        });
        assert_eq!(state.cached_len(), self.seq);
        assert!(
            check_rows(want, &got).is_err(),
            "a reversed row order must redden the output check"
        );
    }
}

/// A sparse row that drops its last attended token no longer matches the oracle's selection.
fn wrong_selection(want: &[TokenSelection], pos0: usize) {
    let mut bad = want.to_vec();
    bad[pos0].tokens.pop();
    assert_ne!(bad[pos0], want[pos0]);
    assert!(
        check_selections(want, &bad).is_err(),
        "a selection missing a token must redden the selection check"
    );
}

/// The oracle's outputs and selections for the tile at `pos0`, plus three planted defects that
/// the comparators above must reject.
#[test]
fn tile_gate_red_proofs() {
    let geom = QsaGeom::from_config(&tiny_cfg(64), 64).expect("tiny QSA geom");
    let (hid, rows) = (geom.hidden, 8usize);
    let pos0 = 11usize; // first sparse position (dense ceiling 11)
    assert!(
        pos0 >= 8 && rows >= 2,
        "red proof needs a full first tile and a droppable row"
    );
    let seq = pos0 + rows;
    let fx = Fixture::new(geom);
    let xs = det(4242, seq * hid);
    let (want_sels, want_out) = oracle_sequence(geom, fx.weights, &xs, seq);
    assert_eq!(want_sels.len(), seq);
    assert!(want_sels.iter().any(|s| !s.is_dense), "no sparse selection");

    // Positive control: identical inputs pass both comparators.
    assert!(check_rows(&want_out, &want_out).is_ok());
    assert!(check_selections(&want_sels, &want_sels).is_ok());

    let proof = RedProof {
        geom,
        weights: fx.weights,
        xs: &xs,
        hid,
        seq,
        pos0,
        rows,
    };
    proof.dropped_row(&want_out);
    proof.reversed_rows(&want_out);
    wrong_selection(&want_sels, pos0);
}

/// One direct launch: `rows` query rows from `pos0` on, each over its own selected blocks.
struct Selected {
    /// Query heads, K/V heads, head width.
    shape: [usize; 3],
    /// Rows, the position of the first, blocks selected a row.
    query: [usize; 3],
}

const RATIO: usize = 4;
const SCALE: f32 = 0.125;

fn upload(v: &[u8]) -> DeviceBuf {
    let mut b = DeviceBuf::new(v.len()).unwrap();
    b.copy_in_at(0, v).unwrap();
    b
}

impl Selected {
    /// Ascending blocks of the `complete` ones row `r` may read, chosen without a pattern the tiles share.
    fn blocks(&self, r: usize) -> Vec<u32> {
        let [_, pos0, topk] = self.query;
        let complete = (pos0 + r + 1) / RATIO;
        let mut by_key: Vec<(u32, u32)> = (0..complete as u32)
            .map(|b| ((b + 1).wrapping_mul(2_654_435_761 + 2 * r as u32), b))
            .collect();
        by_key.sort_unstable();
        by_key.truncate(topk);
        let mut ids: Vec<u32> = by_key.into_iter().map(|(_, b)| b).collect();
        ids.sort_unstable();
        ids
    }

    /// The cache positions row `r` reads: its blocks, then the causal tail.
    fn positions(&self, r: usize) -> Vec<usize> {
        let visible = self.query[1] + r + 1;
        let blocks = self.blocks(r);
        let covered = blocks
            .iter()
            .flat_map(|&b| b as usize * RATIO..(b as usize + 1) * RATIO);
        covered.chain(visible / RATIO * RATIO..visible).collect()
    }

    /// # Safety
    /// The `launch_gqa_selected_attend` contract, for `[q, k, v]`.
    unsafe fn launch(
        &self,
        [q, k, v]: [*const f32; 3],
        (blocks, out): (*const u32, *mut f32),
    ) -> anyhow::Result<()> {
        let ([hq, hkv, d], [rows, pos0, topk]) = (self.shape, self.query);
        unsafe {
            launch_gqa_selected_attend(
                q,
                k,
                v,
                blocks,
                hq,
                hkv,
                d,
                rows,
                pos0,
                RATIO,
                topk,
                SCALE,
                out,
                NULL_STREAM,
            )
        }
    }

    /// The attention output bytes against `launch_gqa_attend` over the same rows gathered.
    fn matches_the_gathered_launch(&self) {
        let ([hq, hkv, d], [rows, pos0, topk]) = (self.shape, self.query);
        let (slot, qrow) = (hkv * d, hq * d);
        let kv = (pos0 + rows) * slot;
        let (q, k, v) = (det(91, rows * qrow), det(92, kv), det(93, kv));
        let q_dev = upload(as_le_bytes(&q));
        let (k_dev, v_dev) = (upload(as_le_bytes(&k)), upload(as_le_bytes(&v)));
        let mut ids = vec![u32::MAX >> 8; rows * topk];
        let mut want = DeviceBuf::new(rows * qrow * 4).unwrap();
        let mut got = DeviceBuf::new(rows * qrow * 4).unwrap();
        for r in 0..rows {
            let blocks = self.blocks(r);
            ids[r * topk..][..blocks.len()].copy_from_slice(&blocks);
            let at = self.positions(r);
            let gather = |c: &[f32]| -> Vec<f32> {
                at.iter()
                    .flat_map(|&p| &c[p * slot..][..slot])
                    .copied()
                    .collect()
            };
            let (gk, gv) = (
                upload(as_le_bytes(&gather(&k))),
                upload(as_le_bytes(&gather(&v))),
            );
            unsafe {
                let (qr, out) = (q_dev.ptr().cast::<f32>(), want.ptr_mut().cast::<f32>());
                launch_gqa_attend(
                    qr.add(r * qrow),
                    gk.ptr().cast(),
                    gv.ptr().cast(),
                    hq,
                    hkv,
                    d,
                    1,
                    at.len() - 1,
                    0,
                    0,
                    SCALE,
                    out.add(r * qrow),
                    NULL_STREAM,
                )
                .unwrap();
            }
            device_sync().unwrap();
        }
        let ids_dev = upload(as_le_bytes(&ids));
        let kvq = [q_dev.ptr().cast(), k_dev.ptr().cast(), v_dev.ptr().cast()];
        let (ids, out) = (ids_dev.ptr().cast(), got.ptr_mut().cast());
        unsafe { self.launch(kvq, (ids, out)) }.unwrap();
        device_sync().unwrap();
        let (want, got) = (want.copy_out().unwrap(), got.copy_out().unwrap());
        let case = format!("{hq}/{hkv} heads of {d}, {rows} rows at {pos0}, top {topk}");
        assert!(want.iter().any(|&b| b != 0), "{case}: nothing attended");
        check_rows(&want, &got).unwrap_or_else(|e| panic!("{case}: {e}"));
    }
}

/// Direct launches equal the gather-then-attend sequence byte for byte. The engine's two shapes run
/// hundreds of tiles with 8 and 12 waves sharing each park; four rows from a multiple of the ratio
/// give every tail length, none included. A `d` of 96 does not divide the tile, and the last case
/// has fewer blocks than `topk`.
#[test]
fn indexed_attention_launch_matches_gathered_attention() {
    for (shape, query) in [
        ([1, 1, 256], [1, 14, 1]),
        ([16, 2, 256], [4, 2800, 512]),
        ([24, 2, 256], [4, 2800, 512]),
        ([16, 2, 96], [4, 400, 64]),
        ([16, 2, 256], [4, 40, 512]),
    ] {
        Selected { shape, query }.matches_the_gathered_launch();
    }
}

/// A head width the 16-byte loads do not tile, and more query heads to a K/V head than the LDS holds.
#[test]
fn indexed_attention_refuses_what_its_tiles_cannot_hold() {
    let mut b = DeviceBuf::new(1 << 16).unwrap();
    let p = b.ptr_mut().cast::<f32>();
    let launch = |hq: usize, d: usize| unsafe {
        let one = Selected {
            shape: [hq, 1, d],
            query: [1, 3, 1],
        };
        one.launch([p.cast_const(); 3], (p.cast(), p.add(1 << 13)))
    };
    common::assert_guards([
        (1002, "d 6", launch(1, 6)),
        (1004, "17 heads to one", launch(17, 4)),
    ]);
}
