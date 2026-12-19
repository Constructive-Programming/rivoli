//! `pack_snapshot` — write the rANS-head copy of a DeepSeek V4.1 snapshot's routed experts
//! (`standard-formats.md` §5 D6 arm C): one v5 `L{ll}.f4` per layer, each expert one record of
//! its rANS-coded scale run followed by its weight run verbatim, plus the snapshot's `REVISION`,
//! which `rivoli --expert-copy` refuses to open against any other snapshot.
//!
//! `--size-only` prints the copy's exact on-disk size over the range and writes nothing: it
//! encodes only the scale heads, so it costs the scales' reads, not the weights'. `--verify`
//! reads every written expert back through the copy and byte-compares it against the
//! snapshot's slot image; `--verify-only` does that without writing.

use anyhow::{Context, Result, ensure};
use rivoli::convert::RepackFlags;
use rivoli_artifact::format::copy::{copy_layer_bytes, write_copy_layer};
use rivoli_artifact::format::{ExpertSet, Safetensors, SetDims};
use rivoli_artifact::quant::v4_expert_base;
use rivoli_artifact::v41_config::V41Config;
use std::ops::Range;

// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(clap::Parser)]
#[command(
    name = "pack_snapshot",
    about = "Write the rANS-head copy of a DeepSeek V4.1 snapshot's routed experts (one read per miss)"
)]
struct Args {
    /// The V4.1 snapshot directory: config.json, REVISION and the safetensors shards.
    #[arg(value_name = "SNAPSHOT_DIR")]
    src_dir: String,

    /// Directory the copy's L{ll}.f4 files and REVISION go to (must differ from the snapshot).
    out_dir: String,

    /// Print the exact bytes the copy of the range occupies on disk, and write nothing.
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

fn pack(a: &Args) -> Result<()> {
    let cfg = V41Config::load(&a.src_dir)?;
    let t = cfg.text();
    let all = 0..t.num_hidden_layers;
    let layers = a.flags.range.layers(all.clone())?;
    let n = t.n_routed_experts;
    let dims = |r: Range<usize>| SetDims::new(r, n, t.hidden_size, t.moe_intermediate_size);
    let st = Safetensors::open_dir(&a.src_dir)?;
    let name = |l, e| v4_expert_base(l, e, n);
    let snap = ExpertSet::open_snapshot(&st, &name, dims(all))?;
    let d = dims(layers.clone());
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

/// The copy's layer files over `d`'s range, then its `REVISION` — last, so an interrupted run
/// leaves a directory `open_copy` refuses rather than one it opens with layers missing.
fn write(a: &Args, snap: &ExpertSet, d: SetDims) -> Result<()> {
    std::fs::create_dir_all(&a.out_dir).with_context(|| format!("create {}", a.out_dir))?;
    for l in d.layers()? {
        let s = write_copy_layer(&a.out_dir, snap, d, l)?;
        println!(
            "L{l:02}: {} of {} blocks compressed, {} B on disk for {} B raw",
            s.compressed_blocks,
            s.compressed_blocks + s.raw_blocks,
            s.disk_bytes,
            s.raw_bytes
        );
    }
    let from = format!("{}/REVISION", a.src_dir);
    std::fs::copy(&from, format!("{}/REVISION", a.out_dir))
        .with_context(|| format!("copy {from}"))?;
    Ok(())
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
            ensure!(
                want == have,
                "verify: expert ({l},{e}) differs from the snapshot"
            );
            checked += 1;
        }
    }
    ensure!(checked > 0, "verify: the range held no experts");
    println!("verify: {checked} experts byte-identical to the snapshot");
    Ok(())
}
