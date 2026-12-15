//! The routed-expert step: one fp8 projection copied with its widened scale grid, and the
//! per-layer expert shard writer with its resume-reuse schema check.

use super::RoutedLayerWrite;
use anyhow::{Result, ensure};
use rivoli_artifact::format::{Dtype, SafeWriter, Safetensors, TensorData};
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_artifact::qwen_config::QwenTextConfig;

/// One routed expert projection: the fp8 weight verbatim, its BF16 grid widened to F32.
///
/// **The grid is derived from THIS weight's shape, per projection.** `[out/128, in/128]` is [20,
/// 5] for `down_proj` and [5, 20] for `gate_proj`/`up_proj`, and a grid read at the wrong
/// orientation is a legal index into a legal array: every tile takes another tile's scale, over
/// 80.5 GB of expert weight, with no NaN, no length error and no dtype mismatch. The census
/// makes the same check family-wide before anything is read; this makes it per tensor, because
/// the census is a claim about the pinned revision and this is a claim about the bytes in hand.
///
/// The names are `<base>.weight` / `<base>.weight_scale_inv` — the source's own spelling, which
/// is also what `SafeWriter::add_fp8_pair` writes for every other model, so nothing downstream
/// has to learn a fifth convention. `copy_fp8` is not used because it requires an F32 scale in
/// the SOURCE and this checkpoint's is BF16.
pub(super) fn add_fp8_bf16_scaled<'a>(
    w: &mut SafeWriter<'a>,
    src: &'a Safetensors,
    base: &str,
) -> Result<usize> {
    let wname = format!("{base}.weight");
    let sname = format!("{base}.weight_scale_inv");
    let (bytes, shape) = src.typed(&wname, Dtype::F8E4M3)?;
    ensure!(shape.len() == 2, "{wname}: shape {shape:?} is not 2-D");
    let grid = src.shape(&sname)?;
    let want: Vec<usize> = shape.iter().map(|d| d.div_ceil(FP8_BLOCK)).collect();
    ensure!(
        grid == want.as_slice(),
        "{sname} is {grid:?} but its weight {shape:?} implies a [out/{FP8_BLOCK}, \
         in/{FP8_BLOCK}] grid of {want:?}. A transposed grid gives every 128x128 tile a \
         different tile's scale, which no length, dtype or NaN check downstream can see"
    );
    // The weight BORROWS the source mmap (this is the path 112.5 GiB rides); only the grid
    // materializes, at 4 B per tile.
    w.add(wname, Dtype::F8E4M3, TensorData::new(shape.to_vec(), bytes));
    w.add_widened(src, &sname)?;
    Ok(shape.iter().product::<usize>())
}

/// Expected weight and widened-scale shapes for one routed expert projection.
struct ProjectionSpec {
    name: &'static str,
    weight_shape: [usize; 2],
    scale_shape: [usize; 2],
}

impl ProjectionSpec {
    fn new(name: &'static str, out_dim: usize, in_dim: usize) -> Self {
        Self {
            name,
            weight_shape: [out_dim, in_dim],
            scale_shape: [out_dim.div_ceil(FP8_BLOCK), in_dim.div_ceil(FP8_BLOCK)],
        }
    }
}

fn routed_projection_specs(cfg: &QwenTextConfig) -> [ProjectionSpec; 3] {
    let (h, inter) = (cfg.hidden, cfg.moe_inter);
    [
        ProjectionSpec::new("gate_proj", inter, h),
        ProjectionSpec::new("up_proj", inter, h),
        ProjectionSpec::new("down_proj", h, inter),
    ]
}

/// Check one routed expert projection in an existing layer shard for exact dtypes and shapes.
fn projection_matches_schema(
    existing: &Safetensors,
    layer: usize,
    expert: usize,
    spec: &ProjectionSpec,
) -> bool {
    let base = format!(
        "model.language_model.layers.{layer}.mlp.experts.{expert}.{}",
        spec.name
    );
    let weight_ok = existing
        .typed(&format!("{base}.weight"), Dtype::F8E4M3)
        .is_ok_and(|(_, shape)| shape == spec.weight_shape);
    let scale_ok = existing
        .typed(&format!("{base}.weight_scale_inv"), Dtype::F32)
        .is_ok_and(|(_, shape)| shape == spec.scale_shape);
    weight_ok && scale_ok
}

/// Verify an existing `L{layer:02}.experts.safetensors` carries every expected routed weight and
/// widened F32 scale grid with exact dtypes and shapes before allowing resume reuse.
fn existing_routed_layer_matches_schema(path: &str, cfg: &QwenTextConfig, layer: usize) -> bool {
    let Ok(existing) = Safetensors::open_file(path) else {
        return false;
    };
    let want_tensors = cfg.num_experts * 3 * 2;
    if existing.names().len() != want_tensors {
        return false;
    }
    let specs = routed_projection_specs(cfg);
    (0..cfg.num_experts).all(|expert| {
        specs
            .iter()
            .all(|spec| projection_matches_schema(&existing, layer, expert, spec))
    })
}

impl RoutedLayerWrite<'_> {
    fn path(&self) -> String {
        format!("{}/L{:02}.experts.safetensors", self.out_dir, self.layer)
    }

    /// Reuse decision: requires both a fingerprint-matched manifest (`can_reuse`) and a complete,
    /// schema-valid existing shard on disk.
    fn should_reuse(&self, path: &str) -> bool {
        self.can_reuse && existing_routed_layer_matches_schema(path, self.cfg, self.layer)
    }

    /// Write execution: stream every expert projection into a fresh layer shard.
    fn write_fresh(&self, path: &str) -> Result<()> {
        let mut w = SafeWriter::new();
        let mut weights = 0usize;
        for e in 0..self.cfg.num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let base = format!(
                    "model.language_model.layers.{}.mlp.experts.{e}.{proj}",
                    self.layer
                );
                weights += add_fp8_bf16_scaled(&mut w, self.src, &base)?;
            }
        }
        // A guard that can actually fire: the loop above is driven by `num_experts` from the
        // config, and the census has already confronted that count against the index — so a zero
        // here means the config and the census agreed on a count of nothing, which is the one way
        // both checks pass and the layer is empty.
        ensure!(
            weights > 0,
            "layer {} produced no expert weights at num_experts {}",
            self.layer,
            self.cfg.num_experts
        );
        w.write(path)?;
        eprintln!(
            "convert_qwen: wrote {path} — {} experts x 3 projections, {weights} fp8 weights",
            self.cfg.num_experts
        );
        Ok(())
    }
}

/// Step 1: one file per layer, holding that layer's 512 experts x 3 projections.
///
/// Reused on resume ONLY when `out_dir/manifest.json` carries this source's fingerprint AND the
/// existing file opens with every expected expert weight/scale tensor, dtype, and shape intact.
pub(super) fn write_routed_layer(job: &RoutedLayerWrite<'_>) -> Result<()> {
    let path = job.path();
    if job.should_reuse(&path) {
        eprintln!("convert_qwen: {path} verified against source fingerprint & schema — reused");
        return Ok(());
    }
    job.write_fresh(&path)
}
