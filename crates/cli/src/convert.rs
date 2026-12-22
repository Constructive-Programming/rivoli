//! What every checkpoint converter binary shares: its entry ([`run`]), and the flattened flag
//! groups the converters carry ([`RangeFlags`], [`VerifyFlags`], [`RepackFlags`]).
//!
//! The converters' common skeleton is parse → refuse before writing → the model's own body →
//! finish. The refusals and the finish are [`ArtifactRun`]'s; this module owns the part that needs
//! a command line. A converter whose output directory is not an argument (the Glimmer drafter
//! writes into `<artifact_dir>/drafter`) runs the preflight itself.

use anyhow::{Context, Result};
use rivoli_artifact::format::RoutedRepack;
use rivoli_artifact::format::meta::ArtifactRun;
use rivoli_artifact::format::set::requested_layers;
use std::ops::Range;

/// Parse `A`, run [`ArtifactRun::preflight`] over its `src_dir` and `out_dir` arguments, then
/// call `body` with the parsed arguments and the checked run. The order is the contract: no
/// converter reaches its body, which opens the source shards, with an output directory that is
/// the source or with an aux file missing.
///
/// The two directories are read by argument id, so every converter's `Args` names them `src_dir`
/// and `out_dir` as `String`s (its `--help` text, and a `value_name` such as `FP8_DIR`, stay its
/// own). One that does not is refused here, at startup, before anything is read.
pub fn run<A: clap::Parser>(
    tool: &str,
    aux: &[&str],
    body: impl FnOnce(&A, ArtifactRun<'_>) -> Result<()>,
) -> Result<()> {
    let matches = A::command().get_matches();
    let args = A::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    let dir = |id: &str| {
        matches
            .try_get_one::<String>(id)
            .ok()
            .flatten()
            .map(String::as_str)
            .with_context(|| format!("{tool}: its command line names no `{id}` argument"))
    };
    body(
        &args,
        ArtifactRun::preflight(tool, dir("src_dir")?, dir("out_dir")?, aux)?,
    )
}

/// `--verify` / `--verify-only`, the read-back pair every routed-expert repacker carries. One
/// struct because the pair is one decision: `--verify-only` implies `--verify` and forbids every
/// write.
///
/// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(clap::Args)]
pub struct VerifyFlags {
    /// After writing, read every repacked file back and byte-compare it against the source
    /// tensors. The repack is a copy, so the only correct
    /// answer is zero differing bytes; anything else is a defect in the writer, not a quantization
    /// error.
    #[arg(long)]
    verify: bool,

    /// Verify and write NOTHING. Implies `--verify`.
    ///
    /// `--verify` alone is a flag on a converter: it still rewrites `resident.safetensors` and
    /// `manifest.json` — scoped to `--from/--to` where the converter takes them — so aiming a
    /// narrow `--verify` at a whole artifact SILENTLY TRUNCATES it. Use this whenever the target
    /// is an artifact you want to keep, which, for a verification pass, is always.
    #[arg(long)]
    verify_only: bool,
}

impl VerifyFlags {
    /// `repack` with these flags' read-back policy: verify under either flag, write under
    /// neither `--verify-only`.
    pub fn apply<'a>(&self, repack: RoutedRepack<'a>) -> RoutedRepack<'a> {
        RoutedRepack {
            verify: self.verify(),
            write: self.write(),
            ..repack
        }
    }

    /// Whether to byte-compare what is (or was) written: `--verify-only` implies `--verify`.
    pub fn verify(&self) -> bool {
        self.verify || self.verify_only
    }

    /// Whether this run may write anything at all.
    pub fn write(&self) -> bool {
        !self.verify_only
    }

    /// True — after saying so — when the run must STOP once the layer files are checked.
    ///
    /// The stop is the point of the mode. The resident set and the manifest are unconditional
    /// writes scoped to the run's range, so a narrow `--verify` aimed at a whole artifact
    /// truncates its resident set and rewrites its manifest to claim the narrow range, orphaning
    /// every other layer file. Found by review 2026-08-05 before it ran: the old tree's
    /// `tests/refactor-gates/capture.sh` was about to do exactly that to the 146 GB
    /// `/var/db/rivoli/v4-f4-full`, and then decode the artifact it had just broken.
    pub fn stop_after_checks(&self, tool: &str) -> bool {
        if self.verify_only {
            eprintln!("{tool}: verify-only — resident set and manifest untouched");
        }
        self.verify_only
    }
}

/// A repacker's read-back verdict on one block: `Ok` when `got` is `want` byte for byte, else the
/// first differing offset — a lossless repack's only correct answer is zero differing bytes.
pub fn compare_blocks(label: &str, block: usize, want: &[u8], got: &[u8]) -> Result<()> {
    if want == got {
        return Ok(());
    }
    let offset = want
        .iter()
        .zip(got)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| want.len().min(got.len()));
    anyhow::bail!(
        "verify {label} block {block}: byte mismatch at offset {offset} \
         (source {} bytes, output {} bytes)",
        want.len(),
        got.len()
    );
}

/// `--from/--to`: the layer range of a converter whose default range is the whole model. One
/// flattened struct, so converters cannot drift in how a range is spelled, defaulted, or
/// refused.
///
/// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(clap::Args)]
pub struct RangeFlags {
    /// First layer to convert (default: the first layer this model converts). A layer outside
    /// the model is refused, never clamped.
    #[arg(long, value_name = "L")]
    pub from: Option<usize>,

    /// One past the last layer to convert (default: the whole model). The range is recorded in
    /// the manifest's provenance, so a partial artifact can never claim to be whole — and only
    /// the shards holding these layers are opened, which is what lets a convert run against a
    /// checkpoint that is still downloading.
    #[arg(long, value_name = "L")]
    pub to: Option<usize>,
}

impl RangeFlags {
    /// The layers this run converts: `--from` (default `allowed.start`) up to `--to` (default
    /// `allowed.end`), refused unless inside `allowed` — see [`requested_layers`].
    pub fn layers(&self, allowed: Range<usize>) -> Result<Range<usize>> {
        requested_layers(self.from.unwrap_or(allowed.start), self.to, allowed)
    }
}

/// The command line of a routed-expert repacker over a layer range: [`RangeFlags`] and
/// [`VerifyFlags`] together.
#[derive(clap::Args)]
pub struct RepackFlags {
    #[command(flatten)]
    pub range: RangeFlags,

    #[command(flatten)]
    pub check: VerifyFlags,
}
