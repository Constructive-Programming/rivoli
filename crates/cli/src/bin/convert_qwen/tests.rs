//! The converter's in-crate cells: the typed BF16 resident contract, resume reuse, the routed
//! scale-grid paths and their orientation refusal, and the writers' tensor conservation. Here
//! rather than in `crates/cli/tests/` because a binary's functions are reachable only from its own
//! unit tests, and the integration gates stop at the first shard read.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use super::ngram::reusable_ngram_shard;
use super::routed::{ScaleGrid, add_fp8_scaled, existing_routed_layer_matches_schema};
use super::*;
use rivoli_core::num::{bf16_to_f32, f32_to_bf16};
use std::path::PathBuf;

// The draft layer's cells, over the fixtures below.
#[path = "draft_tests.rs"]
mod draft_tests;

const SCALE_NAME: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
const NORM_NAME: &str = "model.language_model.layers.0.linear_attn.norm.weight";

/// Isolated scratch workspace that removes itself on drop, shared by every unit test below.
struct ScratchDir {
    root: PathBuf,
    out: PathBuf,
}

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("rivoli-convert-qwen-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let out = root.join("out");
        std::fs::create_dir_all(&out).expect("create scratch out dir");
        Self { root, out }
    }

    fn out_str(&self) -> &str {
        self.out.to_str().expect("utf-8 out path")
    }

    fn file(&self, name: &str) -> String {
        self.root
            .join(name)
            .to_str()
            .expect("utf-8 file path")
            .to_string()
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Write a safetensors fixture file from `(name, dtype, shape, bytes)` rows and reopen it.
fn write_and_open(path: &str, rows: &[(&str, Dtype, &[usize], &[u8])]) -> Safetensors {
    let mut w = SafeWriter::new();
    for &(name, dtype, shape, bytes) in rows {
        w.add(name, dtype, TensorData::new(shape.to_vec(), bytes));
    }
    w.write(path).expect("write fixture safetensors");
    Safetensors::open_file(path).expect("open fixture safetensors")
}

/// Run `write_resident` over `src` with `filter` and open the emitted `resident.safetensors`.
fn run_resident(
    ws: &ScratchDir,
    src: &Safetensors,
    filter: impl Fn(&str) -> bool,
) -> Result<Safetensors> {
    let (cfg, census) = (
        vendored_text::<FlashNext>(FLASH_NEXT_CONFIG),
        Census::of::<FlashNext>()?,
    );
    let plan = layer_zero_plan::<FlashNext>((&cfg, &census), "", ws.out_str());
    write_resident(src, &plan, &filter, "")?;
    Safetensors::open_file(
        ws.out
            .join("resident.safetensors")
            .to_str()
            .expect("utf-8 resident path"),
    )
}

fn assert_bf16_preserved(st: &Safetensors, name: &str, shape: &[usize], bytes: &[u8]) {
    assert!(
        st.typed(name, Dtype::F32).is_err(),
        "{name} must stay BF16, not widen to F32"
    );
    let (got_bytes, got_shape) = st.typed(name, Dtype::Bf16).expect("BF16 tensor");
    assert_eq!(got_shape, shape);
    assert_eq!(got_bytes, bytes);
}

fn assert_zero_ngram_scale_refused(ws: &ScratchDir) {
    let zero_bits = f32_to_bf16(0.0).to_le_bytes();
    let bad_src = write_and_open(
        &ws.file("bad_scale.safetensors"),
        &[(SCALE_NAME, Dtype::Bf16, &[1], &zero_bits)],
    );
    let err = run_resident(ws, &bad_src, |_| true)
        .err()
        .expect("zero NgramScale must be refused");
    assert!(
        err.to_string().contains("positive finite"),
        "unexpected refusal: {err:#}"
    );
}

fn stamp_manifest(dir: &str, fp: &str, layers: std::ops::Range<usize>) {
    std::fs::write(
        format!("{dir}/manifest.json"),
        serde_json::json!({
            "qwen_source": { "fingerprint": fp, "layers": [layers.start, layers.end] }
        })
        .to_string(),
    )
    .expect("write manifest");
}

fn assert_converted_expert_proj(
    ws: &ScratchDir,
    src: &Safetensors,
    base: &str,
    fp8_payload: &[u8],
) {
    let w_name = format!("{base}.weight");
    let s_name = format!("{base}.weight_scale_inv");
    let mut ew = SafeWriter::new();
    assert_eq!(
        add_fp8_scaled(&mut ew, src, (base, base), ScaleGrid::Bf16Widened)
            .expect("convert expert proj"),
        128 * 128
    );
    let exp_path = ws.out.join("L00.experts.safetensors");
    let exp_str = exp_path.to_str().expect("utf-8 experts path");
    ew.write(exp_str).expect("write experts");

    let exp = Safetensors::open_file(exp_str).expect("open experts");
    assert_eq!(exp.names(), vec![w_name.as_str(), s_name.as_str()]);
    let (got_w, got_w_sh) = exp.typed(&w_name, Dtype::F8E4M3).expect("fp8 weight");
    assert_eq!(got_w_sh, &[128, 128]);
    assert_eq!(got_w, fp8_payload);
    let (got_s, got_s_sh) = exp.typed(&s_name, Dtype::F32).expect("widened f32 scale");
    assert_eq!(got_s_sh, &[1, 1]);
    assert_eq!(
        got_s,
        bf16_to_f32(f32_to_bf16(1.5)).to_le_bytes().as_slice()
    );
    assert_eq!(got_w.len() + got_s.len(), 128 * 128 + 4);
}

/// **F7: BF16 typed loading contract — including `NgramScale` — stays BF16 without widening
/// to F32, and refuses non-BF16 or invalid-scale inputs.**
///
/// RED PROOF: widening `Role::Resident` or `Role::NgramScale` to `Dtype::F32` (or omitting the
/// `NgramScale` positivity check) fails the `Dtype::Bf16` assertions or lets a non-positive
/// scale pass `write_resident`.
#[test]
fn bf16_typed_loading_preserves_resident_and_ngram_scale_without_widening() {
    let ws = ScratchDir::new("bf16-contract");
    let scale_bits = f32_to_bf16(0.25).to_le_bytes();
    let norm_vals = [1.0f32, -0.5, 0.75, 2.0];
    let norm_full: Vec<u8> = (0..128)
        .flat_map(|i| f32_to_bf16(norm_vals[i % 4]).to_le_bytes())
        .collect();

    let src = write_and_open(
        &ws.file("src.safetensors"),
        &[
            (SCALE_NAME, Dtype::Bf16, &[1], &scale_bits),
            (NORM_NAME, Dtype::Bf16, &[128], &norm_full),
        ],
    );
    let res = run_resident(&ws, &src, |_| true).expect("write_resident must preserve BF16");
    assert_bf16_preserved(&res, SCALE_NAME, &[1], &scale_bits);
    assert_bf16_preserved(&res, NORM_NAME, &[128], &norm_full);
    let (got_scale_bytes, got_scale_shape) =
        res.typed(SCALE_NAME, Dtype::Bf16).expect("BF16 NgramScale");
    let decoded = decode_bf16_scalar(SCALE_NAME, got_scale_bytes, got_scale_shape)
        .expect("decode BF16 NgramScale");
    assert_eq!(decoded, bf16_to_f32(f32_to_bf16(0.25)));

    assert_zero_ngram_scale_refused(&ws);
}

/// Only the layers the manifest records for this source are reused. Checkpoint B converted for
/// layer 0 alone, over a directory that held all of A, leaves A's later layers on disk.
#[test]
fn only_the_layers_recorded_for_this_source_are_reused() {
    let ws = ScratchDir::new("recorded-layers");
    let root = ws.root.to_str().expect("utf-8 root path");
    let recorded = |fp: &str| {
        let fp = SourceFingerprint(fp.to_string());
        fp.recorded_layers(root).expect("read the manifest")
    };
    assert!(recorded("b").is_empty(), "no manifest");
    stamp_manifest(root, "b", 0..1);
    assert_eq!(recorded("b"), 0..1);
    assert!(recorded("a").is_empty(), "another source");
    std::fs::write(ws.root.join("manifest.json"), b"{").expect("truncate the manifest");
    assert!(recorded("b").is_empty(), "a truncated manifest");
}

/// A run on checkpoint B over checkpoint A's directory, killed half way, must not leave A's
/// manifest behind: the next run on A would reuse B's files.
#[test]
fn a_withdrawn_manifest_vouches_for_nothing() {
    let ws = ScratchDir::new("stale-manifest");
    let root = ws.root.to_str().expect("utf-8 root path");
    withdraw_manifest(root).expect("no manifest is not an error");
    stamp_manifest(root, "a", 0..2);
    withdraw_manifest(root).expect("set it aside");
    let a = SourceFingerprint("a".to_string());
    assert!(a.recorded_layers(root).expect("read").is_empty());
    assert!(ws.root.join("manifest.json.stale").exists());
}

/// An n-gram shard is reused only when it is a complete file of the expected row and shape.
///
/// RED PROOF: returning `true` when `std::fs::metadata(path).is_ok()` fails the wrong-schema
/// assertions below.
#[test]
fn an_ngram_shard_is_reused_only_with_the_complete_expected_schema() {
    let ws = ScratchDir::new("reuse-guard");
    let shard_str = ws.file("ngram.000.safetensors");
    let payload = vec![0x38u8; 4 * 160];
    let _ = write_and_open(
        &shard_str,
        &[("ngram.rows.0", Dtype::F8E4M3, &[4, 160], &payload)],
    );
    assert!(reusable_ngram_shard(&shard_str, 0, &[4, 160]));
    assert!(
        !reusable_ngram_shard(&shard_str, 0, &[8, 160]),
        "wrong row count must prevent reuse"
    );
    assert!(
        !reusable_ngram_shard(&shard_str, 4, &[4, 160]),
        "wrong starting row name must prevent reuse"
    );
    std::fs::write(&shard_str, b"not-a-safetensors").expect("corrupt file");
    assert!(
        !reusable_ngram_shard(&shard_str, 0, &[4, 160]),
        "corrupt output must prevent reuse"
    );
}

/// **F8 (in-crate real-safetensors conversion): exercises `add_fp8_scaled` and
/// `write_resident` on real safetensors files and verifies emitted names, dtypes, payload
/// bytes, and total size.**
///
/// RED PROOF: altering `add_fp8_scaled`'s BF16→F32 scale widening or dropping a tensor
/// from `write_resident` fails the exact dtype/byte/size assertions below.
#[test]
fn minimal_real_safetensors_conversion_emits_exact_names_dtypes_bytes_and_sizes() {
    let ws = ScratchDir::new("mini-convert");
    let base = "model.language_model.layers.0.mlp.experts.0.gate_proj";
    let w_name = format!("{base}.weight");
    let s_name = format!("{base}.weight_scale_inv");

    let fp8_payload: Vec<u8> = (0..128 * 128).map(|i| ((i * 7 + 3) % 240) as u8).collect();
    let bf16_scale = f32_to_bf16(1.5).to_le_bytes();
    let norm_payload: Vec<u8> = (0..128)
        .flat_map(|i| f32_to_bf16(0.5 + (i as f32) * 0.01).to_le_bytes())
        .collect();
    let ng_scale_bytes = f32_to_bf16(0.125).to_le_bytes();

    let src = write_and_open(
        &ws.file("mini_src.safetensors"),
        &[
            (&w_name, Dtype::F8E4M3, &[128, 128], &fp8_payload),
            (&s_name, Dtype::Bf16, &[1, 1], &bf16_scale),
            (NORM_NAME, Dtype::Bf16, &[128], &norm_payload),
            (SCALE_NAME, Dtype::Bf16, &[1], &ng_scale_bytes),
        ],
    );

    assert_converted_expert_proj(&ws, &src, base, &fp8_payload);

    let res =
        run_resident(&ws, &src, |n| n == NORM_NAME || n == SCALE_NAME).expect("write resident");
    assert_eq!(res.names(), vec![NORM_NAME, SCALE_NAME]);
    let (got_n, _) = res.typed(NORM_NAME, Dtype::Bf16).expect("resident norm");
    let (got_ng, _) = res.typed(SCALE_NAME, Dtype::Bf16).expect("ngram scale");
    assert_eq!(got_n, norm_payload.as_slice());
    assert_eq!(got_ng, ng_scale_bytes.as_slice());
    assert_eq!(got_n.len() + got_ng.len(), 128 * 2 + 2);
}

/// One projection's fixture: its base name, the grid's dtype and shape, the weight's shape.
struct GridRow {
    base: String,
    dtype: Dtype,
    grid: Vec<usize>,
    weight: [usize; 2],
}

impl GridRow {
    /// Every grid element is 0.5 in the row's own dtype. Only the two dtypes a member ships have a
    /// fixture spelling, so a row naming another is a fixture bug rather than a case.
    fn scale_bytes(&self) -> Vec<u8> {
        let cells = self.grid.iter().product::<usize>();
        match self.dtype {
            Dtype::Bf16 => f32_to_bf16(0.5).to_le_bytes().repeat(cells),
            Dtype::F32 => 0.5f32.to_le_bytes().repeat(cells),
            other => panic!("{}: no fixture grid in {other:?}", self.base),
        }
    }

    /// What the artifact's F32 grid holds for this row: the same 0.5s, widened or copied.
    fn emitted_grid(&self) -> Vec<u8> {
        0.5f32.to_le_bytes().repeat(self.grid.iter().product())
    }
}

/// A fixture tensor that owns its bytes: name, dtype, shape, payload.
type OwnedTensor = (String, Dtype, Vec<usize>, Vec<u8>);

/// Each row's fp8 weight followed by its scale grid. Every weight is filled with its own byte, so
/// two rows swapped are two rows seen.
fn grid_tensors(rows: &[GridRow]) -> Vec<OwnedTensor> {
    (0x38u8..)
        .zip(rows)
        .flat_map(|(fill, r)| {
            let fp8 = vec![fill; r.weight[0] * r.weight[1]];
            let weight = (
                format!("{}.weight", r.base),
                Dtype::F8E4M3,
                r.weight.to_vec(),
                fp8,
            );
            let scale = format!("{}.weight_scale_inv", r.base);
            [weight, (scale, r.dtype, r.grid.clone(), r.scale_bytes())]
        })
        .collect()
}

fn write_owned(path: &str, tensors: &[OwnedTensor]) -> Safetensors {
    let borrowed: Vec<(&str, Dtype, &[usize], &[u8])> = tensors
        .iter()
        .map(|(n, d, sh, b)| (n.as_str(), *d, sh.as_slice(), b.as_slice()))
        .collect();
    write_and_open(path, &borrowed)
}

fn grid_row(base: &str, dtype: Dtype, grid: &[usize]) -> GridRow {
    GridRow {
        base: base.to_string(),
        dtype,
        grid: grid.to_vec(),
        weight: [128, 256],
    }
}

/// One projection through `path`: the emitted F32 grid's bytes, or the refusal.
fn through(
    ws: &ScratchDir,
    src: &Safetensors,
    row: &GridRow,
    path: ScaleGrid,
) -> Result<Vec<u8>, String> {
    let mut w = SafeWriter::new();
    add_fp8_scaled(&mut w, src, (&row.base, &row.base), path).map_err(|e| format!("{e:#}"))?;
    let out = ws.file(&format!("{}.out.safetensors", row.base));
    w.write(&out).expect("write converted projection");
    let st = Safetensors::open_file(&out).expect("open converted projection");
    let (bytes, shape) = st
        .typed(&format!("{}.weight_scale_inv", row.base), Dtype::F32)
        .expect("the artifact's grid is F32");
    assert_eq!(
        shape,
        row.grid.as_slice(),
        "{}: the grid keeps its [out/128, in/128] shape",
        row.base
    );
    Ok(bytes.to_vec())
}

/// **Both members' grid paths, one function: BF16 widened, F32 copied, each orientation-checked,
/// and the transposed grid refused BY NAME.** The weight is `[128, 256]`, so its grid is `[1, 2]`
/// and the transpose `[2, 1]` is a different shape — the non-square case both members ship, which
/// is what makes the orientation visible to a shape check at all. A square grid is its own
/// transpose and must pass on shape alone.
///
/// RED PROOFS (planted): deleting the TRANSPOSED `ensure!` leaves the `[2, 1]` row refused by the
/// generic shape message, and the `contains("the TRANSPOSED orientation")` assertion reddens;
/// deleting `want == transposed ||` refuses the square row as its own transpose, and its `Ok`
/// assertion reddens.
#[test]
fn routed_grids_take_the_dtype_path_and_refuse_the_transposed_orientation() {
    let ws = ScratchDir::new("grid-paths");
    let rows = [
        grid_row("bf16", Dtype::Bf16, &[1, 2]),
        grid_row("f32", Dtype::F32, &[1, 2]),
        grid_row("transposed", Dtype::F32, &[2, 1]),
        grid_row("ragged", Dtype::F32, &[1, 3]),
        GridRow {
            weight: [128, 128],
            ..grid_row("square", Dtype::F32, &[1, 1])
        },
    ];
    let src = write_owned(&ws.file("grids.safetensors"), &grid_tensors(&rows));
    let [widened, copied, transposed, ragged, square] = &rows;
    let run = |row: &GridRow, path| through(&ws, &src, row, path);
    for (row, path) in [
        (widened, ScaleGrid::Bf16Widened),
        (copied, ScaleGrid::F32Verbatim),
        (square, ScaleGrid::F32Verbatim),
    ] {
        assert_eq!(run(row, path), Ok(row.emitted_grid()), "{}", row.base);
    }
    let refused = |row: &GridRow, path| run(row, path).expect_err("must be refused");
    let transposed = refused(transposed, ScaleGrid::F32Verbatim);
    assert!(
        transposed.contains("the TRANSPOSED orientation of the [1, 2] grid"),
        "{transposed}"
    );
    let ragged = refused(ragged, ScaleGrid::F32Verbatim);
    assert!(
        ragged.contains("implies a [out/128, in/128] grid of [1, 2]")
            && !ragged.contains("TRANSPOSED"),
        "a wrong grid that is not the transpose is refused as itself: {ragged}"
    );
    // The path's dtype is enforced by the read: a member table naming the wrong grid dtype
    // refuses on the first grid rather than reinterpreting its bytes.
    let wrong = refused(widened, ScaleGrid::F32Verbatim);
    assert!(wrong.contains("dtype Bf16, expected F32"), "{wrong}");
    let wrong = refused(copied, ScaleGrid::Bf16Widened);
    assert!(wrong.contains("dtype F32, expected Bf16"), "{wrong}");
}

/// **The scale path is the member table's `routed_scale`, and the manifest chain says which.**
///
/// RED PROOF (planted): `Dtype::F32 => Self::F32Verbatim` changed to `Self::Bf16Widened` reddens
/// the Qwen4-35B-A3B row, left `Bf16Widened`, right `F32Verbatim`.
#[test]
fn the_scale_path_and_its_chain_follow_the_member_table() {
    use rivoli_artifact::census::qwen::Table;
    let path = |t: &Table| ScaleGrid::of(t.routed_scale()).unwrap();
    assert_eq!(
        path(<FlashNext as CensusMember>::TABLE),
        ScaleGrid::Bf16Widened
    );
    assert_eq!(
        path(<Qwen4Moe as CensusMember>::TABLE),
        ScaleGrid::F32Verbatim
    );
    let other = format!("{:#}", ScaleGrid::of(Dtype::I64).unwrap_err());
    assert!(other.contains("no routed scale path for I64"), "{other}");
}

// The bin's unit tests cannot reach `crates/cli/tests/common`, so the vendored configs are
// compiled in here as well as there.
const FLASH_NEXT_CONFIG: &str =
    include_str!("../../../../../docs/measurement/qwen-reference/config.json");
const QWEN4_MOE_CONFIG: &str =
    include_str!("../../../../../docs/measurement/qwen4-35b-a3b-reference/config.json");
const SOURCE_SHARD: &str = "model-00001-of-00001.safetensors";

fn vendored_text<M: CensusMember>(config: &str) -> QwenTextConfig {
    rivoli_artifact::schema::parse_config::<QwenWrapper<M>>(config)
        .expect("the vendored config parses")
        .text
}

/// Layer 0 alone, through the member's own grid path: `ple_host_layer` refuses a host at 0, so no
/// n-gram shard is owed.
fn layer_zero_plan<'a, M: CensusMember>(
    (cfg, census): (&'a QwenTextConfig, &'a Census),
    src_dir: &'a str,
    out_dir: &'a str,
) -> ArtifactPlan<'a> {
    ArtifactPlan {
        cfg,
        census,
        grid: ScaleGrid::of(M::TABLE.routed_scale()).expect("the member's grid path"),
        range: 0..1,
        src_dir,
        out_dir,
    }
}

/// Layer 0 and the draft layer of a member's checkpoint at the member's REAL dimensions with two
/// experts each, plus one resident tensor of the decoder's and two of the draft layer's: the
/// smallest source `write_artifact` takes whole. Real dimensions because the
/// resident writer confronts every carried tensor's shape with its census row; two experts
/// because the routed writer's count comes from the config, which is set here.
struct WeightedSource {
    cfg: QwenTextConfig,
    dir: String,
    shard: String,
    /// What the shard holds, in index order: the decoder's routed tensors first.
    tensors: Vec<OwnedTensor>,
    /// How many of them are the decoder's routed ones.
    routed: TensorCount,
}

impl WeightedSource {
    fn names(&self) -> Vec<&str> {
        self.tensors.iter().map(|(n, ..)| n.as_str()).collect()
    }
}

fn weighted_source<M: CensusMember>(ws: &ScratchDir, config: &str) -> WeightedSource {
    let mut cfg = vendored_text::<M>(config);
    cfg.num_experts = 2;
    let (h, inter, dtype) = (cfg.hidden, cfg.moe_inter, M::TABLE.routed_scale());
    // The test's own projection list, independent of the writer's, is the oracle for "every
    // projection"; `down_proj` is the transpose of the other two.
    let projections = [
        ("gate_proj", inter, h),
        ("up_proj", inter, h),
        ("down_proj", h, inter),
    ];
    let rows: Vec<GridRow> = ["model.language_model.layers.0", "mtp.layers.0"]
        .into_iter()
        .flat_map(|layer| (0..cfg.num_experts).map(move |e| (layer, e)))
        .flat_map(|(layer, e)| {
            projections.map(|(proj, out, inp)| GridRow {
                base: format!("{layer}.mlp.experts.{e}.{proj}"),
                dtype,
                grid: vec![out.div_ceil(FP8_BLOCK), inp.div_ceil(FP8_BLOCK)],
                weight: [out, inp],
            })
        })
        .collect();
    let mut tensors = grid_tensors(&rows);
    let routed = TensorCount(tensors.len() / 2);
    for (name, value, len) in [
        (NORM_NAME, 1.0, 128),
        ("mtp.layers.0.self_attn.k_norm.weight", 2.0, 256),
        ("mtp.pre_fc_norm_embedding.weight", 3.0, h),
    ] {
        let norm = f32_to_bf16(value).to_le_bytes().repeat(len);
        tensors.push((name.to_string(), Dtype::Bf16, vec![len], norm));
    }

    let dir = ws.file("src");
    std::fs::create_dir_all(&dir).expect("create the source dir");
    let shard = format!("{dir}/{SOURCE_SHARD}");
    write_owned(&shard, &tensors);
    let weight_map: serde_json::Map<String, serde_json::Value> = tensors
        .iter()
        .map(|(n, ..)| (n.clone(), SOURCE_SHARD.into()))
        .collect();
    let index = serde_json::json!({ "metadata": { "total_size": 0 }, "weight_map": weight_map });
    std::fs::write(format!("{dir}/{INDEX}"), index.to_string()).expect("write the index");
    std::fs::write(format!("{dir}/config.json"), config).expect("write the config");
    WeightedSource {
        cfg,
        dir,
        shard,
        tensors,
        routed,
    }
}

fn layer_job<'a>(
    src: &'a Safetensors,
    source: &'a WeightedSource,
    out_dir: &'a str,
    can_reuse: bool,
) -> RoutedLayerWrite<'a> {
    RoutedLayerWrite {
        src,
        cfg: &source.cfg,
        layer: 0,
        out_dir,
        can_reuse,
        grid: ScaleGrid::F32Verbatim,
    }
}

/// **Every routed tensor in the source is in the written file, a fingerprint-matched complete
/// file is reused WITHOUT being rewritten, an over-full file is refused by the reuse schema and
/// rewritten, and a count one off the source in either direction is refused.** The counts are
/// read back from the written header, which is what [`ensure_conserved`] compares against the
/// index after the writers run.
///
/// The reuse half runs against a source holding nothing routed: a layer write that read it would
/// refuse on its first tensor, so an `Ok` there is the proof that nothing was rewritten.
///
/// RED PROOFS (planted, single-line substitutions):
/// - routed.rs `w.add(format!("{written_as}.weight_scale_inv"), Dtype::F32, scale);` deleted (a
///   writer step that drops every grid) reddens the fresh assertion, left `TensorCount(6)`,
///   right `TensorCount(12)`;
/// - routed.rs `if TensorCount(existing.names().len()) != routed_layer_tensors(cfg) {` → `== …`
///   reddens "a complete layer file passes the reuse schema";
/// - the same line → `if TensorCount(existing.names().len().min(routed_layer_tensors(cfg).0)) !=
///   routed_layer_tensors(cfg) {` (an over-full file read as complete) reddens "an over-full layer
///   file fails the reuse schema";
/// - routed.rs `self.can_reuse && existing_routed_layer_matches_schema(path, self.cfg, self.layer)`
///   → `self.can_reuse && path.is_empty() && existing_routed_layer_matches_schema(path, self.cfg,
///   self.layer)` reddens "a fingerprint-matched complete file is reused";
/// - convert_qwen.rs `emitted == consumed,` → `emitted.0 >= consumed.0,` reddens the "over" row
///   (one tensor more than the source).
#[test]
fn every_routed_projection_is_written_counted_and_reused_without_a_rewrite() {
    let ws = ScratchDir::new("routed-count");
    let source = weighted_source::<Qwen4Moe>(&ws, QWEN4_MOE_CONFIG);
    let src = Safetensors::open_file(&source.shard).expect("open the source shard");
    let bare = write_and_open(
        &ws.file("bare.safetensors"),
        &[(NORM_NAME, Dtype::Bf16, &[128], &[0u8; 256])],
    );
    let fresh = write_routed_layer(&layer_job(&src, &source, ws.out_str(), false))
        .expect("write the layer");
    assert_eq!(
        fresh, source.routed,
        "the written file holds every routed tensor the source does"
    );

    let resumed = layer_job(&bare, &source, ws.out_str(), true);
    let path = resumed.path();
    assert!(
        existing_routed_layer_matches_schema(&path, &source.cfg, 0),
        "a complete layer file passes the reuse schema"
    );
    assert!(
        resumed.should_reuse(&path),
        "a fingerprint-matched complete file is reused"
    );
    assert!(
        !layer_job(&bare, &source, ws.out_str(), false).should_reuse(&path),
        "without the fingerprint it is not"
    );
    let reused = write_routed_layer(&resumed).expect("reused, so the bare source is never read");
    assert_eq!(reused, source.routed, "a reused file counts what it holds");

    // The source shard is every routed tensor plus the resident and draft ones: an over-full layer file
    // whose every projection would pass on its own.
    std::fs::copy(&source.shard, &path).expect("plant an over-full layer file");
    assert!(
        !existing_routed_layer_matches_schema(&path, &source.cfg, 0),
        "an over-full layer file fails the reuse schema"
    );
    let rewritten = write_routed_layer(&layer_job(&src, &source, ws.out_str(), true))
        .expect("the refused file is rewritten from the source");
    assert_eq!(
        rewritten, source.routed,
        "the rewritten file holds the routed set and nothing else"
    );

    ensure_conserved(source.routed, fresh).expect("a complete layer is conserved");
    for (emitted, side) in [
        (TensorCount(fresh.0 - 1), "short"),
        (TensorCount(fresh.0 + 1), "over"),
    ] {
        let err = format!(
            "{:#}",
            ensure_conserved(source.routed, emitted).unwrap_err()
        );
        assert!(err.contains("in scope for this run"), "{side}: {err}");
    }
}

/// `write_artifact` over one member's layer 0: it converts whole, its provenance names the
/// member's grid path, and an index that declares a tensor no writer carries, or omits one a
/// writer did, is refused by the conservation check rather than written.
fn artifact_cell<M: CensusMember>(tag: &str, config: &str, chain: &str) {
    let ws = ScratchDir::new(tag);
    let source = weighted_source::<M>(&ws, config);
    let census = Census::of::<M>().expect("the member's census");
    let plan = layer_zero_plan::<M>((&source.cfg, &census), &source.dir, ws.out_str());
    let names = source.names();
    let block = write_artifact(&plan, &names).expect("a complete layer converts");
    assert_eq!(block["chain"].as_str(), Some(plan.grid.chain()));
    assert!(plan.grid.chain().contains(chain), "{}", plan.grid.chain());

    let mut undeclared = names.clone();
    undeclared.push("model.language_model.layers.0.linear_attn.A_log");
    for (index, why) in [
        (undeclared, "a declared in-scope tensor no writer carried"),
        (
            names[1..].to_vec(),
            "a written tensor the index does not declare",
        ),
    ] {
        let err = format!("{:#}", write_artifact(&plan, &index).unwrap_err());
        assert!(err.contains("in scope for this run"), "{why}: {err}");
    }
}

/// RED PROOF (planted): `plan.grid.chain()` in `provenance` changed to
/// `ScaleGrid::F32Verbatim.chain()` reddens this cell's chain assertion; `emitted == consumed,`
/// changed to `true,` reddens both refusal rows here and in the Qwen4-35B-A3B cell.
#[test]
fn a_flash_next_layer_converts_whole_and_its_provenance_names_the_widening() {
    artifact_cell::<FlashNext>(
        "artifact-flash-next",
        FLASH_NEXT_CONFIG,
        "bf16 scale grids widened to f32",
    );
}

/// RED PROOF (planted): `plan.grid.chain()` in `provenance` changed to
/// `ScaleGrid::Bf16Widened.chain()` reddens this cell's chain assertion.
#[test]
fn a_qwen4_moe_layer_converts_whole_and_its_provenance_names_the_copy() {
    artifact_cell::<Qwen4Moe>(
        "artifact-qwen4-moe",
        QWEN4_MOE_CONFIG,
        "f32 scale grids copied",
    );
}

/// A run rewrites a layer file the manifest does not record for this source, and keeps the one it
/// does. The file's last byte is flipped first: the schema still passes, so only the record tells
/// the two apart, and the flip shows which happened.
///
/// RED PROOFS (planted): `self.reusable.contains(&layer)` changed to `layer < usize::MAX && !self.reusable.is_empty()`
/// reddens the row of the other layer; `withdraw_manifest(plan.out_dir)?` removed reddens the
/// last assertion.
#[test]
fn a_run_rewrites_the_layers_its_manifest_does_not_record() {
    let ws = ScratchDir::new("artifact-reuse");
    let source = weighted_source::<Qwen4Moe>(&ws, QWEN4_MOE_CONFIG);
    let census = Census::of::<Qwen4Moe>().expect("the member's census");
    let out = ws.out_str();
    let plan = layer_zero_plan::<Qwen4Moe>((&source.cfg, &census), &source.dir, out);
    let names = source.names();
    let block = write_artifact(&plan, &names).expect("a complete layer converts");
    let own = block["fingerprint"].as_str().expect("a fingerprint");
    let path = format!("{out}/L00.experts.safetensors");
    let written = std::fs::read(&path).expect("read the layer file");
    let mut foreign = written.clone();
    *foreign.last_mut().expect("a payload") ^= 1;

    for (fp, layers, want) in [
        (own, 0..1, &foreign),
        (own, 1..2, &written),
        ("another source", 0..1, &written),
    ] {
        std::fs::write(&path, &foreign).expect("plant the foreign file");
        stamp_manifest(out, fp, layers.clone());
        write_artifact(&plan, &names).expect("convert again");
        let kept = std::fs::read(&path).expect("read the layer file");
        assert!(&kept == want, "{fp}, layers {layers:?} recorded");
    }
    assert!(!std::fs::exists(format!("{out}/manifest.json")).expect("look for the manifest"));
}

/// Two uploads with one config and one index are told apart by their shards.
#[test]
fn a_fingerprint_covers_the_shards_and_not_only_the_index() {
    let ws = ScratchDir::new("fingerprint");
    let source = weighted_source::<Qwen4Moe>(&ws, QWEN4_MOE_CONFIG);
    let print = || {
        SourceFingerprint::compute(&source.dir)
            .expect("fingerprint")
            .0
    };
    let first = print();
    assert_eq!(first, print(), "an untouched source");
    let shard = std::fs::File::options()
        .write(true)
        .open(&source.shard)
        .expect("open the shard");
    shard
        .set_modified(std::time::SystemTime::UNIX_EPOCH)
        .expect("set the shard's time");
    assert_ne!(
        first,
        print(),
        "a shard of the same size written at another time"
    );
}
