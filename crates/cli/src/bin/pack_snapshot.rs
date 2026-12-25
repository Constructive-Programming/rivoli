//! `pack_snapshot` — write the compressed copy of an upstream snapshot's routed experts
//! (`rivoli_artifact::format::copy`): one layer file per layer, each expert one record, plus the
//! snapshot's `REVISION`, which `open_copy` refuses to open against any other snapshot. DeepSeek
//! V4.1 (FP4) gets v5 `L{ll}.f4` files, each record its rANS-coded scale run followed by its
//! weight run verbatim (`standard-formats.md` §5 D6 arm C); GLM-5.3-Flash (FP8) gets v6
//! `L{ll}.fp8` files, each record the whole expert as fused rANS.
//!
//! `--size-only` prints the copy's exact on-disk size over the range and writes nothing: for FP4
//! it encodes only the scale heads, so it costs the scales' reads; for FP8 it encodes whole
//! experts, so it reads every weight byte. `--verify` reads every written expert back through the
//! copy and byte-compares it against the snapshot's slot image; `--verify-only` does that without
//! writing.

use anyhow::{Context, Result, bail, ensure};
use rivoli::convert::{RepackFlags, compare_blocks};
use rivoli_artifact::format::copy::{
    check_copy_target, copy_layer_bytes, stamp_revision, write_copy_layer,
};
use rivoli_artifact::format::{ExpertSet, Safetensors, SetDims};
use rivoli_artifact::glm53_config::Glm53Config;
use rivoli_artifact::schema::arch_of_artifact;
use rivoli_artifact::v41_config::V41Config;
use rivoli_core::legality::Arch;
use std::ops::Range;

// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(clap::Parser)]
#[command(
    name = "pack_snapshot",
    about = "Write the compressed copy of a DeepSeek V4.1 or GLM-5.3-Flash snapshot's routed experts (one read per miss)"
)]
struct Args {
    /// The snapshot directory: config.json, REVISION and the safetensors shards.
    #[arg(value_name = "SNAPSHOT_DIR")]
    src_dir: String,

    /// Directory the copy's L{ll}.f4 or L{ll}.fp8 files and REVISION go to (must differ from the snapshot).
    out_dir: String,

    /// Print the exact bytes the copy of the range occupies on disk, and write nothing. For an
    /// FP8 snapshot this encodes whole experts, so it reads every weight byte.
    #[arg(long, conflicts_with_all = ["verify", "verify_only"])]
    size_only: bool,

    #[command(flatten)]
    flags: RepackFlags,
}

/// What the copy is read against: the snapshot's config, and the revision the copy records.
const AUX: &[&str] = &["config.json", "REVISION"];

fn main() -> Result<()> {
    rivoli::convert::run("pack_snapshot", AUX, |a: &Args, _| pack(a))
}

/// What a snapshot's copy is made from: its routed layers and expert dims, and the opener that
/// reads those experts in place.
struct Model {
    layers: Range<usize>,
    experts: usize,
    expert_in: usize,
    moe_inter: usize,
    open: fn(&Safetensors, SetDims) -> Result<ExpertSet>,
}

impl Model {
    fn load(dir: &str) -> Result<Self> {
        Ok(match arch_of_artifact(dir)? {
            Arch::V41 => {
                let cfg = V41Config::load(dir)?;
                let t = cfg.text();
                Self {
                    layers: 0..t.num_hidden_layers,
                    experts: t.n_routed_experts,
                    expert_in: t.hidden_size,
                    moe_inter: t.moe_intermediate_size,
                    open: ExpertSet::open_v4_snapshot,
                }
            }
            Arch::Glm5Next => {
                let t = Glm53Config::load(dir)?.text;
                Self {
                    // The draft layer's too: one copy serves runs with and without `--mtp`.
                    layers: t.first_k_dense_replace..t.stored_layers(),
                    experts: t.n_routed_experts,
                    expert_in: t.hidden_size,
                    moe_inter: t.moe_intermediate_size,
                    open: ExpertSet::open_fp8_snapshot,
                }
            }
            other => bail!(
                "pack_snapshot copies a DeepSeek V4.1 or GLM-5.3-Flash snapshot, not {other:?}"
            ),
        })
    }

    fn dims(&self, layers: Range<usize>) -> SetDims {
        SetDims::new(layers, self.experts, self.expert_in, self.moe_inter)
    }
}

fn pack(a: &Args) -> Result<()> {
    let model = Model::load(&a.src_dir)?;
    let all = model.layers.clone();
    let layers = a.flags.range.layers(all.clone())?;
    let st = Safetensors::open_dir(&a.src_dir)?;
    let snap = (model.open)(&st, model.dims(all))?;
    let d = model.dims(layers.clone());
    if a.size_only {
        let mut total = 0;
        for l in layers.clone() {
            let bytes = copy_layer_bytes(&snap, d, l)?;
            println!("L{l:02}: {bytes} B");
            total += bytes;
        }
        println!("copy of layers {layers:?}: {total} B");
        return Ok(());
    }
    let check = &a.flags.check;
    if check.write() {
        write(a, &snap, d)?;
    }
    if check.verify() {
        verify(a, &snap, d)?;
    }
    Ok(())
}

/// The copy's layer files over `d`'s range into an empty directory or one holding a copy of this
/// revision, then its `REVISION` — last, so an interrupted run leaves a directory `open_copy`
/// refuses rather than one it opens with layers missing.
fn write(a: &Args, snap: &ExpertSet, d: SetDims) -> Result<()> {
    check_copy_target(&a.src_dir, &a.out_dir)?;
    std::fs::create_dir_all(&a.out_dir).with_context(|| format!("create {}", a.out_dir))?;
    for l in d.layers()? {
        let stats = write_copy_layer(&a.out_dir, snap, d, l)?;
        println!("L{l:02}: {stats}");
    }
    stamp_revision(&a.src_dir, &a.out_dir)
}

/// Every expert of the range read through the copy, byte-compared against the snapshot's slot
/// image. The copy is a lossless repack, so the only correct count of differing experts is zero.
fn verify(a: &Args, snap: &ExpertSet, d: SetDims) -> Result<()> {
    let copy = ExpertSet::open_copy(&a.out_dir, &a.src_dir, snap, d)?;
    let (mut want, mut have) = (vec![0u8; snap.expert_slot()], vec![0u8; snap.expert_slot()]);
    let mut checked = 0usize;
    for l in d.layers()? {
        for e in 0..snap.n_experts() {
            snap.read_expert_into(l, e, &mut want)?;
            copy.read_expert_into(l, e, &mut have)?;
            compare_blocks(&format!("L{l:02}"), e, &want, &have)?;
            checked += 1;
        }
    }
    ensure!(checked > 0, "verify: the range held no experts");
    println!("verify: {checked} experts byte-identical to the snapshot");
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom
mod tests {
    use super::*;

    /// The shipped GLM-5.3-Flash config: the decoder's 42 routed layers and the draft layer, all
    /// by default and the draft layer alone when asked for.
    #[test]
    fn the_draft_layer_is_packed_too() {
        let docs = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/measurement");
        let dir = &format!("{docs}/glm53-flash-reference");
        let all = Model::load(dir).unwrap().layers;
        assert_eq!(all, 3..46);
        let argv = ["pack_snapshot", dir, "out", "--from", "45"];
        let a = <Args as clap::Parser>::try_parse_from(argv).unwrap();
        assert_eq!(a.flags.range.layers(all).unwrap(), 45..46);
    }
}
