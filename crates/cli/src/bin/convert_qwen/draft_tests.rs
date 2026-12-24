//! The draft layer's cells: `mtp.*` reaches `drafter/`, renumbered and otherwise untouched, or the
//! run refuses.

use super::*;

/// The tensors of `<out>/<file>`: name, dtype, shape and bytes, in name order.
fn written(ws: &ScratchDir, file: &str) -> Vec<OwnedTensor> {
    let path = format!("{}/{file}", ws.out_str());
    let st = Safetensors::open_file(&path).expect("open a written file");
    let tensor = |name: &str| {
        let (bytes, dtype, shape) = st.raw(name).expect("a listed tensor");
        (name.to_string(), dtype, shape.to_vec(), bytes.to_vec())
    };
    st.names().into_iter().map(tensor).collect()
}

/// What `drafter/` owes for a source: every `mtp.*` tensor, layer 0 of the draft stack renumbered
/// to `layer`, the grids (all 0.5) as F32. Split into the experts' file and the rest, in name order.
fn owed(source: &WeightedSource, layer: usize) -> (Vec<OwnedTensor>, Vec<OwnedTensor>) {
    let prefix = format!("model.language_model.layers.{layer}.");
    let mut all: Vec<OwnedTensor> = source
        .tensors
        .iter()
        .filter(|(name, ..)| name.starts_with("mtp."))
        .map(|(name, dtype, shape, bytes)| {
            let out = name.replace("mtp.layers.0.", &prefix);
            if name.ends_with(".weight_scale_inv") {
                let grid = 0.5f32.to_le_bytes().repeat(shape.iter().product());
                return (out, Dtype::F32, shape.clone(), grid);
            }
            (out, *dtype, shape.clone(), bytes.clone())
        })
        .collect();
    all.sort_by(|a, b| a.0.cmp(&b.0));
    all.into_iter().partition(|(n, ..)| n.contains(".experts."))
}

/// Convert `source`'s layer 0, and with it the draft layer.
fn convert_draft<M: CensusMember>(
    ws: &ScratchDir,
    source: &WeightedSource,
) -> Result<serde_json::Value> {
    let census = Census::of::<M>()?;
    let plan = layer_zero_plan::<M>((&source.cfg, &census), &source.dir, ws.out_str());
    write_artifact(&plan, &source.names())
}

/// `assert!` and not `assert_eq!` on the tensors: a failure would print megabytes of payload.
fn assert_tensors(got: &[OwnedTensor], want: &[OwnedTensor], file: &str) {
    let names = |ts: &[OwnedTensor]| ts.iter().map(|t| t.0.clone()).collect::<Vec<_>>();
    assert_eq!(names(got), names(want), "{file}: tensor names");
    for (g, w) in got.iter().zip(want) {
        assert_eq!((g.1, &g.2), (w.1, &w.2), "{file}: {} dtype and shape", w.0);
        assert!(g.3 == w.3, "{file}: {} bytes", w.0);
    }
}

fn drafter_cell<M: CensusMember>(tag: &str, config: &str, layer: usize) {
    let ws = ScratchDir::new(tag);
    let source = weighted_source::<M>(&ws, config);
    let block = convert_draft::<M>(&ws, &source).expect("the source converts");
    let (experts, resident) = owed(&source, layer);
    assert_eq!(
        (experts.len(), resident.len()),
        (12, 2),
        "the fixture's draft layer"
    );
    assert_eq!(block["draft_layer"].as_u64(), Some(layer as u64));
    for (file, want) in [
        (format!("drafter/L{layer}.experts.safetensors"), experts),
        ("drafter/resident.safetensors".to_string(), resident),
    ] {
        assert_tensors(&written(&ws, &file), &want, &file);
    }
    let decoder = written(&ws, "resident.safetensors");
    assert_eq!(decoder.len(), 1, "the decoder's own resident set");
    assert_eq!(decoder[0].0, NORM_NAME);
}

/// The BF16 grids are widened, as the decoder's are.
#[test]
fn a_flash_next_draft_layer_is_written_as_layer_48() {
    drafter_cell::<FlashNext>("draft-flash-next", FLASH_NEXT_CONFIG, 48);
}

/// RED PROOFS (planted 2026-12-24):
/// - `layer_prefix(cfg.n_layers) + tail` → `layer_prefix(cfg.n_layers - 1) + tail` reddens
///   "drafter/L40.experts.safetensors: tensor names", left `…layers.39.…`, right `…layers.40.…`;
/// - routed.rs, each projection written under the other expert's name, reddens
///   "drafter/L40.experts.safetensors: … bytes".
#[test]
fn a_qwen4_moe_draft_layer_is_written_as_layer_40() {
    drafter_cell::<Qwen4Moe>("draft-qwen4-moe", QWEN4_MOE_CONFIG, 40);
}

/// A draft tensor the shard lacks is refused, an expert's by its name and any other by the count;
/// both are in the index, so only the writers can see it.
///
/// RED PROOF (planted 2026-12-24): `emitted == consumed,` → `true,` converts the source without
/// `mtp.pre_fc_norm_embedding.weight`, and the `unwrap_err` reddens.
#[test]
fn a_missing_draft_tensor_is_refused() {
    for (missing, refusal) in [
        (
            "mtp.layers.0.mlp.experts.1.up_proj.weight",
            "mtp.layers.0.mlp.experts.1.up_proj.weight",
        ),
        ("mtp.pre_fc_norm_embedding.weight", "in scope for this run"),
    ] {
        let ws = ScratchDir::new("draft-missing");
        let source = weighted_source::<Qwen4Moe>(&ws, QWEN4_MOE_CONFIG);
        let mut held = source.tensors.clone();
        held.retain(|(name, ..)| name != missing);
        assert_eq!(held.len() + 1, source.tensors.len(), "{missing} was there");
        write_owned(&source.shard, &held);
        let err = convert_draft::<Qwen4Moe>(&ws, &source).unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains(refusal), "{missing}: {err}");
    }
}

/// A checkpoint that declares no draft layer writes no `drafter/`.
#[test]
fn a_checkpoint_without_a_draft_layer_writes_no_drafter() {
    let ws = ScratchDir::new("draft-none");
    let mut source = weighted_source::<Qwen4Moe>(&ws, QWEN4_MOE_CONFIG);
    source.cfg.mtp_num_hidden_layers = 0;
    let block = convert_draft::<Qwen4Moe>(&ws, &source).expect("it converts");
    assert!(block["draft_layer"].is_null());
    assert!(!ws.out.join("drafter").exists());
}

/// The draft layer's experts are reused only when the manifest records them and a range that
/// reaches the decoder's end; a manifest from before the draft layer was written records none.
///
/// RED PROOF (planted 2026-12-24): the recorded end extended whenever a draft layer is recorded
/// reddens the third row, left `0..13`, right `0..12`.
#[test]
fn the_draft_layer_is_reused_only_when_recorded_with_the_last_layer() {
    let ws = ScratchDir::new("draft-recorded");
    let fingerprint = SourceFingerprint("a".to_string());
    for (layers, draft, want) in [
        ([0, 40], Some(40), 0..41),
        ([0, 40], None, 0..40),
        ([0, 12], Some(40), 0..12),
    ] {
        let doc = serde_json::json!({
            "qwen_source": { "fingerprint": "a", "layers": layers, "draft_layer": draft }
        });
        std::fs::write(ws.out.join("manifest.json"), doc.to_string()).expect("write manifest");
        let got = fingerprint.recorded_layers(ws.out_str()).expect("read it");
        assert_eq!(got, want, "layers {layers:?}, draft {draft:?}");
    }
}
