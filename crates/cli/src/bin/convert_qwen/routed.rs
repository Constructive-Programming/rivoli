//! The routed-expert step: one fp8 projection copied with its scale grid carried as F32, and the
//! per-layer expert shard writer with its resume-reuse schema check.

use super::{
    DRAFT_DIR, DRAFT_PREFIX, RoutedLayerWrite, TOOL, TensorCount, artifact_name, layer_prefix,
};
use anyhow::{Result, bail, ensure};
use rivoli_artifact::format::{Dtype, SafeWriter, Safetensors, TensorData, widen_bf16};
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_artifact::qwen_config::QwenTextConfig;

/// How a member's routed `weight_scale_inv` grids reach the artifact, which always holds them as
/// F32 (the dtype `projection_matches_schema` and the engine read). Chosen from the member's
/// census table (`Table::routed_scale`), the fact the census already holds every grid row to, so
/// the dtype is stated once: BF16 grids are widened, F32 grids are copied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScaleGrid {
    Bf16Widened,
    F32Verbatim,
}

impl ScaleGrid {
    pub(super) fn of(dtype: Dtype) -> Result<Self> {
        Ok(match dtype {
            Dtype::Bf16 => Self::Bf16Widened,
            Dtype::F32 => Self::F32Verbatim,
            other => bail!(
                "no routed scale path for {other:?} grids: the artifact's grid is F32, reached \
                 from BF16 by widening or from F32 by copy, and any other source dtype would be a \
                 conversion this tool has never been shown to get right"
            ),
        })
    }

    /// The manifest's `qwen_source.chain`, from the same value that picked the path.
    pub(super) fn chain(self) -> &'static str {
        match self {
            Self::Bf16Widened => "fp8->fp8 (copy; bf16 scale grids widened to f32)",
            Self::F32Verbatim => "fp8->fp8 (copy; f32 scale grids copied)",
        }
    }

    /// The grid `name` as the F32 the artifact holds. The source grid's dtype is checked by the
    /// read itself (`Safetensors::typed` refuses another), so a member table that named the wrong
    /// dtype refuses on the first grid.
    fn read<'a>(self, src: &'a Safetensors, name: &str) -> Result<TensorData<'a>> {
        Ok(match self {
            Self::Bf16Widened => {
                let (bytes, shape) = src.typed(name, Dtype::Bf16)?;
                TensorData::new(shape.to_vec(), widen_bf16(bytes))
            }
            Self::F32Verbatim => {
                let (bytes, shape) = src.typed(name, Dtype::F32)?;
                TensorData::new(shape.to_vec(), bytes)
            }
        })
    }
}

/// **The grid is `[ceil(out/128), ceil(in/128)]` of THIS weight, per projection**, and the
/// transposed orientation is refused by name. A grid read at the wrong orientation is a legal
/// index into a legal array: every tile takes another tile's scale, with no NaN, no length error
/// and no dtype mismatch. The census makes the same check family-wide before anything is read;
/// this makes it per tensor, because the census is a claim about the pinned revision and this is
/// a claim about the bytes in hand.
///
/// A SQUARE grid is its own transpose, so no shape check can see its orientation: it passes here
/// on shape alone, and its direction is witnessed only by dequantising against a bf16 twin. Both
/// members' grids are non-square (`[5,20]`/`[20,5]`, `[4,16]`/`[16,4]`), which is what makes the
/// transposed refusal reachable for them.
fn ensure_grid_orientation(name: &str, grid: &[usize], weight: &[usize]) -> Result<()> {
    let want: Vec<usize> = weight.iter().map(|d| d.div_ceil(FP8_BLOCK)).collect();
    let transposed: Vec<usize> = want.iter().rev().copied().collect();
    ensure!(
        want == transposed || grid != transposed.as_slice(),
        "{name} is {grid:?}, the TRANSPOSED orientation of the {want:?} grid its weight \
         {weight:?} implies at [out/{FP8_BLOCK}, in/{FP8_BLOCK}]: every 128x128 tile would take \
         a different tile's scale, which no length, dtype or NaN check downstream can see"
    );
    ensure!(
        grid == want.as_slice(),
        "{name} is {grid:?} but its weight {weight:?} implies a [out/{FP8_BLOCK}, \
         in/{FP8_BLOCK}] grid of {want:?}"
    );
    Ok(())
}

/// One routed expert projection: the fp8 weight verbatim, its grid through `grid`'s path.
///
/// The names are `<base>.weight` / `<base>.weight_scale_inv` — the source's own spelling, which
/// is also what `SafeWriter::add_fp8_pair` writes for every other model, so nothing downstream
/// has to learn a fifth convention. `written_as` is `base` for a decoder layer and the renumbered
/// one for the draft layer ([`artifact_name`]). `copy_fp8` is not used because it cannot take a BF16 grid,
/// and one path for both members is what keeps the orientation check in one place.
pub(super) fn add_fp8_scaled<'a>(
    w: &mut SafeWriter<'a>,
    src: &'a Safetensors,
    (base, written_as): (&str, &str),
    grid: ScaleGrid,
) -> Result<usize> {
    let wname = format!("{base}.weight");
    let sname = format!("{base}.weight_scale_inv");
    let (bytes, shape) = src.typed(&wname, Dtype::F8E4M3)?;
    ensure!(shape.len() == 2, "{wname}: shape {shape:?} is not 2-D");
    ensure_grid_orientation(&sname, src.shape(&sname)?, shape)?;
    // The weight BORROWS the source mmap (this is the path the expert bytes ride); only a
    // widened grid materializes, at 4 B per tile.
    let weight = TensorData::new(shape.to_vec(), bytes);
    w.add(format!("{written_as}.weight"), Dtype::F8E4M3, weight);
    let scale = grid.read(src, &sname)?;
    w.add(format!("{written_as}.weight_scale_inv"), Dtype::F32, scale);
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

/// One projection's name, less its `.weight` or `.weight_scale_inv`, under a layer's prefix.
fn projection_base(prefix: &str, expert: usize, spec: &ProjectionSpec) -> String {
    format!("{prefix}mlp.experts.{expert}.{}", spec.name)
}

/// Check one routed expert projection in an existing layer shard for exact dtypes and shapes.
fn projection_matches_schema(
    existing: &Safetensors,
    layer: usize,
    expert: usize,
    spec: &ProjectionSpec,
) -> bool {
    let base = projection_base(&layer_prefix(layer), expert, spec);
    let weight_ok = existing
        .typed(&format!("{base}.weight"), Dtype::F8E4M3)
        .is_ok_and(|(_, shape)| shape == spec.weight_shape);
    let scale_ok = existing
        .typed(&format!("{base}.weight_scale_inv"), Dtype::F32)
        .is_ok_and(|(_, shape)| shape == spec.scale_shape);
    weight_ok && scale_ok
}

/// A routed projection is two tensors on disk: the fp8 weight and its F32 grid.
const TENSORS_PER_PROJECTION: usize = 2;

/// The tensors one layer's expert file must hold for a resume to accept it.
fn routed_layer_tensors(cfg: &QwenTextConfig) -> TensorCount {
    TensorCount(cfg.num_experts * routed_projection_specs(cfg).len() * TENSORS_PER_PROJECTION)
}

/// Verify an existing `L{layer:02}.experts.safetensors` carries every expected routed weight and
/// F32 scale grid with exact dtypes and shapes before allowing resume reuse.
pub(super) fn existing_routed_layer_matches_schema(
    path: &str,
    cfg: &QwenTextConfig,
    layer: usize,
) -> bool {
    let Ok(existing) = Safetensors::open_file(path) else {
        return false;
    };
    if TensorCount(existing.names().len()) != routed_layer_tensors(cfg) {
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
    /// The layer's prefix in the source and the directory its file goes to, under the artifact's.
    /// The layer past the decoder's last is the draft layer ([`super::draft_layer`]).
    fn home(&self) -> (String, &'static str) {
        match self.layer < self.cfg.n_layers {
            true => (layer_prefix(self.layer), ""),
            false => (DRAFT_PREFIX.to_string(), DRAFT_DIR),
        }
    }

    pub(super) fn path(&self) -> String {
        let (_, dir) = self.home();
        format!(
            "{}/{dir}L{:02}.experts.safetensors",
            self.out_dir, self.layer
        )
    }

    /// Reuse decision: requires both a fingerprint-matched manifest (`can_reuse`) and a complete,
    /// schema-valid existing shard on disk.
    pub(super) fn should_reuse(&self, path: &str) -> bool {
        self.can_reuse && existing_routed_layer_matches_schema(path, self.cfg, self.layer)
    }

    /// Write execution: stream every expert projection into a fresh layer shard. The projections
    /// are the reuse schema's own list, so what is written and what a resume accepts cannot
    /// name different sets. The count returned is read back from the written header, not
    /// tallied beside the writes, so a tensor the writer never received is missing from the
    /// sum the run's conservation check compares against the index.
    fn write_fresh(&self, path: &str) -> Result<TensorCount> {
        let mut w = SafeWriter::new();
        let mut weights = 0usize;
        let (prefix, _) = self.home();
        for e in 0..self.cfg.num_experts {
            for spec in routed_projection_specs(self.cfg) {
                let base = projection_base(&prefix, e, &spec);
                let names = (base.as_str(), &*artifact_name(self.cfg, &base));
                weights += add_fp8_scaled(&mut w, self.src, names, self.grid)?;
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
        let tensors = TensorCount::held_in(path)?;
        eprintln!(
            "{TOOL}: wrote {path} — {} experts, {tensors}, {weights} fp8 weights",
            self.cfg.num_experts
        );
        Ok(tensors)
    }
}

/// Step 1: one file per layer, holding that layer's experts x 3 projections; the tensors it holds.
///
/// Reused on resume ONLY when `out_dir/manifest.json` carries this source's fingerprint AND the
/// existing file opens with every expected expert weight/scale tensor, dtype, and shape intact.
pub(super) fn write_routed_layer(job: &RoutedLayerWrite<'_>) -> Result<TensorCount> {
    let path = job.path();
    if job.should_reuse(&path) {
        eprintln!("{TOOL}: {path} verified against source fingerprint & schema — reused");
        return TensorCount::held_in(&path);
    }
    job.write_fresh(&path)
}
