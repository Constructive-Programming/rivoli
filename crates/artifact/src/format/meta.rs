//! `manifest.json`: the artifact's self-description, and the three things that read it.
//!
//! [`FormatMeta`] is the build's compiled-in parameters, refused at load if the artifact
//! disagrees; [`I4Source`] is provenance for an expert set that is otherwise
//! byte-indistinguishable on disk from one derived a different way; [`finish_artifact`] is
//! what publishes the file and the tokenizer beside it. Three sections of one document, and
//! the two atomic writers that publish it — [`write_json_atomic`] fsyncs where
//! [`super::layer`] deliberately does not, because a torn manifest bricks an artifact whose
//! expert set alone is ~365 GB while a torn layer file is regenerable.
//!
//! The `f4_source` section is NOT here: it is an input to opening the expert set rather than
//! a fact about the manifest, so it lives with its consumer in [`super::set`].

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::quant::{VQ_DIM, VQ_GROUP, VQ_INDEX_BITS, VQ_K};

/// The `format` section of `manifest.json` — everything the loader needs beyond
/// the HF config fields (which `ModelConfig` reads from the same file).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormatMeta {
    pub version: u32,
    pub vq_dim: usize,
    pub vq_k: usize,
    pub vq_index_bits: usize,
    pub vq_group: usize,
    /// fp8 `weight_scale_inv` tile size (128 for the GLM-5.2 checkpoint).
    pub fp8_block: usize,
}

impl FormatMeta {
    pub const VERSION: u32 = 1;

    /// The current build's parameters — what the converter stamps into the manifest.
    pub fn current(fp8_block: usize) -> Self {
        Self {
            version: Self::VERSION,
            vq_dim: VQ_DIM,
            vq_k: VQ_K,
            vq_index_bits: VQ_INDEX_BITS,
            vq_group: VQ_GROUP,
            fp8_block,
        }
    }

    /// The checkpoint's own `config.json`, with this build's `format` section stamped in —
    /// the manifest a converter publishes, before any per-tool provenance is added.
    ///
    /// One function because the contract it names is the one every converter that READS
    /// `config.json` honours (rather than re-serializing an already-parsed value, which is what
    /// `convert` does): *the manifest is the source config plus `format`*, so `<Arch>Config::load`
    /// reads the artifact exactly as it read the source and `arch::from_manifest_str` finds the
    /// same discriminant.
    ///
    /// `FormatMeta::current` stamps the compiled-in VQ parameters even on an artifact that has
    /// no VQ tensors. That is inert rather than a lie: [`Self::load`] compares them against the
    /// same constants, so they always agree, and a "nullable VQ section" turned out to be work
    /// nothing needed. `fp8_block` is inert the same way on a bf16 Glimmer artifact — and
    /// LOAD-BEARING on an `--fp8` one, where `add_quantized_fp8` writes grids at exactly this
    /// block and the Glimmer pin reads the stamp back as the block it dequantizes with (M11).
    /// Stamped from the same constant the quantizer is handed, so the two cannot disagree here.
    ///
    /// > **CORRECTED 2026-08-16, by review, before the sentence could be relied on.** This
    /// > ended "the load-side check is for an artifact written by a DIFFERENT build", which
    /// > reads as if [`Self::load`] compares `fp8_block` against this build's constant. **It
    /// > does not** — it checks only that the stamped value is a positive power of two, because
    /// > the block is a property of the ARTIFACT and a different one is a legitimate artifact,
    /// > not a stale one. That reading matters: a pin that "knew" the block from the constant
    /// > instead of the stamp is exactly the defect `gate-red-proofs.md` §5b plants and proves
    /// > red, so a comment implying the two are cross-checked would license it.
    ///
    /// > **AND THE VQ CLAUSE IS NOT INERT ON A LOAD PATH, as of M11.** `Self::load` REFUSES on
    /// > a VQ-parameter mismatch, and `glimmer::geometry::ProjFmt::sniff` now calls it on every
    /// > fp8 Glimmer open. So a future change to `VQ_DIM`/`VQ_K`/`VQ_INDEX_BITS`/`VQ_GROUP`
    /// > would refuse a perfectly good Glimmer artifact — which has no VQ tensors at all — for
    /// > a reason that has nothing to do with Glimmer. Nothing to fix today (no such change is
    /// > planned, and the failure is loud and named); recorded because "inert" was written
    /// > when nothing but `bin/convert`'s own artifacts reached this function.
    pub fn manifest_from_config(
        src_dir: impl AsRef<Path>,
        fp8_block: usize,
    ) -> Result<serde_json::Value> {
        let path = src_dir.as_ref().join("config.json");
        let mut manifest: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("read {}", path.display()))?,
        )
        .with_context(|| format!("parse {}", path.display()))?;
        manifest["format"] = serde_json::to_value(Self::current(fp8_block))?;
        Ok(manifest)
    }

    /// Read `<dir>/manifest.json`'s `format` section and check it matches this build
    /// (VQ params are compiled into the kernels, so a mismatch is unrunnable).
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("manifest.json");
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)
            .with_context(|| format!("parse {}", path.display()))?;
        let m: FormatMeta = serde_json::from_value(v["format"].clone())
            .context("manifest.json missing/invalid `format` section")?;
        ensure!(
            m.version == Self::VERSION,
            "artifact format v{} != build v{}",
            m.version,
            Self::VERSION
        );
        ensure!(
            m.vq_dim == VQ_DIM
                && m.vq_k == VQ_K
                && m.vq_index_bits == VQ_INDEX_BITS
                && m.vq_group == VQ_GROUP,
            "artifact VQ params differ from the compiled-in kernel params"
        );
        // The fp8 GEMV kernels index the block scale with a SHIFT (`blk_shift`), so a
        // non-power-of-two tile is unrunnable. The kernel launchers reject it too (arg
        // guard 1003); catching it here turns a mid-decode HIP error into a startup
        // message that names the offending value.
        ensure!(
            m.fp8_block > 0 && m.fp8_block.is_power_of_two(),
            "artifact fp8_block ({}) must be a power of two",
            m.fp8_block
        );
        Ok(m)
    }
}

/// The two directories an artifact finish reads and writes — one value because the pair
/// travels together and swapping them is a plausible, silent call-site error.
#[derive(Clone, Copy)]
pub struct ArtifactDirs<'a> {
    pub out: &'a str,
    pub src: &'a str,
}

/// One converter run's two ends: which tool writes, into where, and the aux list that is
/// checked FIRST ([`Self::preflight`]) and copied LAST ([`Self::finish`]).
///
/// **One value because the aux list is what drifts when it is spelled twice.** [`require_aux`]
/// and [`finish_artifact`] must see the same slice; a run that holds one slice cannot hand them
/// different ones. Both drifts were live when this landed (2026-12-10): `convert_v4` passed its
/// list to `finish_artifact` and never to `require_aux`, so a missing tokenizer refused only after
/// the whole convert, and `convert_glimmer` pre-checked a hand-kept two-of-four subset — the
/// "checked but not copied, or copied but not checked" shape [`require_aux`]'s doc forbids.
///
/// `non_exhaustive` so no other crate can build one by literal: [`Self::preflight`] is the only
/// way in.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct ArtifactRun<'a> {
    pub tool: &'a str,
    pub dirs: ArtifactDirs<'a>,
    pub aux: &'a [&'a str],
}

impl<'a> ArtifactRun<'a> {
    /// The refusals every converter owes before a weight is read, cheapest and most dangerous
    /// first: a `src` that does not resolve, or an `out` that is the `src` — a SIGBUS mid-write
    /// rather than an error ([`super::SafeWriter::refuse_writing_into_source`]) — and a missing
    /// aux file, which would otherwise surface at [`Self::finish`], hours later. The only
    /// constructor, so holding an `ArtifactRun` is holding the proof that these refusals ran. `src` before `out`, the order
    /// every converter's command line takes them in.
    pub fn preflight(
        tool: &'a str,
        src: &'a str,
        out: &'a str,
        aux: &'a [&'a str],
    ) -> Result<Self> {
        let dirs = ArtifactDirs { out, src };
        super::SafeWriter::refuse_writing_into_source(&dirs)?;
        require_aux(src, aux)?;
        Ok(Self { tool, dirs, aux })
    }

    /// [`finish_artifact`] with this run's tool, dirs and aux list.
    pub fn finish(&self, manifest: &serde_json::Value) -> Result<()> {
        finish_artifact(self.tool, self.dirs, manifest, self.aux)
    }

    /// The manifest most converters publish — the source `config.json`
    /// ([`FormatMeta::manifest_from_config`]) plus each `(key, block)` provenance stamp — then
    /// [`Self::finish`]. A stamp overwrites rather than merges: the converter rewrote the files
    /// the block describes on this run, so a prior claim is stale by construction.
    pub fn finish_from_config<const N: usize>(
        &self,
        fp8_block: usize,
        stamps: [(&str, serde_json::Value); N],
    ) -> Result<()> {
        let mut manifest = FormatMeta::manifest_from_config(self.dirs.src, fp8_block)?;
        for (key, block) in stamps {
            manifest[key] = block;
        }
        self.finish(&manifest)
    }
}

/// Refuse a converter's `aux` list against the SOURCE before any weight is read.
///
/// [`finish_artifact`] already refuses a missing aux file — this buys **when**. That function
/// is the last step of a convert, so without this the refusal lands after the whole weight
/// write, on a checkpoint that could have been rejected in milliseconds.
///
/// **That is not hypothetical, and it is why this moved out of `convert_glimmer`.** Kimi-K3's
/// list named `tokenizer.json`, which that checkpoint does not ship (it is tiktoken —
/// `docs/investigations/k3-first-checkpoint.md` §3). The bad name survived every gate because
/// the fixture wrote the file it named, and the real 1.3 TiB run would have refused at its
/// final step. `convert_glimmer` had carried this guard since 2026-08-16 and `convert_k3` had
/// not; a guard that lives in one converter protects one converter.
///
/// **Pass the SAME slice you pass [`finish_artifact`]** — a pre-check over a hand-maintained
/// subset is a second list to keep in step, and the drift it admits is precisely a name that
/// is checked but not copied, or copied but not checked.
pub fn require_aux(src_dir: impl AsRef<Path>, aux: &[&str]) -> Result<()> {
    let src_dir = src_dir.as_ref();
    for name in aux {
        anyhow::ensure!(
            src_dir.join(name).is_file(),
            "{name} is missing from {}. The artifact is not self-contained without it, \
             and finish_artifact would refuse it only at the END of the convert",
            src_dir.display()
        );
    }
    Ok(())
}

/// Copy `aux` (tokenizer and friends) into `out_dir`, then write `manifest.json` beside it, so the
/// artifact is self-contained. The last step of every converter.
///
/// > **CORRECTED 2026-08-16.** This doc block said "a missing aux file is a WARNING rather
/// > than an error … failing a multi-hour convert on its absence at the very end would be the
/// > worse trade", and it was wrong twice over. The code below `?`s the copy and `ensure!`s
/// > the result — absence has been a hard error in this tree since the shared function was
/// > fixed — and the block was attached to [`ArtifactDirs`] rather than to this function, so
/// > the false claim was invisible from here. `convert_glimmer`'s aux-list note already
/// > recorded the true behaviour, which is how the two came to disagree in writing.
/// >
/// > The trade it describes is real and is answered by [`require_aux`], not by a warning: run
/// > the same list against the source FIRST, and the multi-hour convert never starts.
///
/// A missing manifest is not survivable either, so that one propagates too.
pub fn finish_artifact(
    tool: &str,
    dirs: ArtifactDirs<'_>,
    manifest: &serde_json::Value,
    aux: &[&str],
) -> Result<()> {
    let ArtifactDirs {
        out: out_dir,
        src: src_dir,
    } = dirs;
    for name in aux {
        std::fs::copy(format!("{src_dir}/{name}"), format!("{out_dir}/{name}"))
            .with_context(|| format!("{tool}: copy {name} into the artifact"))?;
        // Gate the ARTIFACT, not the input: the copy above could succeed against a
        // just-deleted source or a full disk in ways whose error surfaces elsewhere, and
        // the old tree shipped a converter that exited 0 with no generation_config.json —
        // leaving the engine ZERO stop tokens, announced by one warn!, behind a 56-run
        // retraction. A structural absence is an error here, never a warning.
        anyhow::ensure!(
            std::fs::metadata(format!("{out_dir}/{name}")).is_ok_and(|m| m.len() > 0),
            "{tool}: {name} is missing or empty in the artifact after the copy"
        );
        eprintln!("{tool}: copied {name}");
    }
    // Last, so that a new directory with a manifest is a whole artifact.
    let path = format!("{out_dir}/manifest.json");
    std::fs::write(&path, serde_json::to_vec_pretty(manifest)?)
        .with_context(|| format!("write {path}"))
}

/// Provenance of the artifact's `.i4` expert set: which tool produced it, from what,
/// and over which layers. Absent on artifacts built before this field existed — and
/// that absence is itself the signal, since a `vq3_to_i4` set and an `fp8_to_i4` set are
/// otherwise byte-indistinguishable on disk, which is exactly how a bad `.i4` set
/// stayed invisible.
///
/// EVERY writer of `L{l}.i4` must call [`I4Source::stamp`]. A stale stamp is worse
/// than no stamp: the engine reports it as fact, so a tool that rewrites the set
/// without restamping turns an honest ambiguity into a confident lie.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct I4Source {
    /// Binary that wrote the set, e.g. `"fp8_to_i4"`.
    pub tool: String,
    /// Derivation chain, e.g. `"fp8->int4"` vs the older `"fp8->vq3->int4"`.
    pub chain: String,
    /// Path of the source the weights were derived from.
    pub src: String,
    /// Half-open layer range this provenance covers, `[from, to)`. A run that
    /// rebuilds only part of the set records only that part, so a mixed artifact
    /// never claims to be uniform.
    pub layers: [usize; 2],
    /// [`crate::quant::I4_GROUP`] the set was quantized at — weights per f32 scale
    /// along the input dim. Without it a G=128 set and a G=64 set are the same
    /// `tool`/`chain`/`src` triple, and the quality difference between them would be
    /// unattributable. `None` is an artifact predating group scales (per-row); such a
    /// set has a different `.i4` file size and is rejected by `ExpertSet::open`, so
    /// this is a diagnosis, not a load-time guard.
    #[serde(default)]
    pub group: Option<usize>,
}

impl I4Source {
    /// Read `<dir>/manifest.json`'s `i4_source` section. `Ok(None)` means "no
    /// manifest, or no such field" — an unstamped artifact, which is a reportable
    /// fact rather than an error. A field that is PRESENT but unparseable is an
    /// error: silently reporting it as "unstamped" would hide a real corruption.
    pub fn load(dir: impl AsRef<Path>) -> Result<Option<Self>> {
        let path = dir.as_ref().join("manifest.json");
        let Ok(text) = std::fs::read(&path) else {
            return Ok(None);
        };
        let v: serde_json::Value =
            serde_json::from_slice(&text).with_context(|| format!("parse {}", path.display()))?;
        let Some(f) = v.get("i4_source") else {
            return Ok(None);
        };
        Ok(Some(
            serde_json::from_value(f.clone()).context("manifest i4_source is malformed")?,
        ))
    }

    /// Everything a merge must match — this stamp minus its layer range. `group` belongs in
    /// it because merging a G=64 run into a G=128 run would claim one uniform set for two
    /// incompatible formats.
    fn derivation(&self) -> (&str, &str, &str, Option<usize>) {
        (&self.tool, &self.chain, &self.src, self.group)
    }

    /// Whether `prior` is the same derivation as this one over a range that touches it — the
    /// two facts a merge needs, asked one at a time so neither can be mistaken for the other.
    fn continues(&self, prior: &Self) -> bool {
        if prior.derivation() != self.derivation() {
            return false;
        }
        if prior.layers[0] > self.layers[1] {
            return false;
        }
        self.layers[0] <= prior.layers[1]
    }

    /// This stamp, widened to cover `prior` when the two are one contiguous claim — so a run
    /// resumed with `--from` still ends up claiming the whole set it rebuilt, rather than only
    /// its own final leg. Anything else REPLACES, which is what stops a rebuilt set from
    /// carrying a stale claim.
    fn merged_with(&self, prior: Option<Self>) -> Self {
        let Some(p) = prior.filter(|p| self.continues(p)) else {
            return self.clone();
        };
        Self {
            layers: [
                p.layers[0].min(self.layers[0]),
                p.layers[1].max(self.layers[1]),
            ],
            ..self.clone()
        }
    }

    /// Record this provenance in `<dir>/manifest.json`, merging with an existing stamp per
    /// [`Self::merged_with`] and publishing it per [`write_json_atomic`].
    pub fn stamp(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        let path = dir.join("manifest.json");
        let mut m: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("read {}", path.display()))?,
        )
        .with_context(|| format!("parse {}", path.display()))?;
        // An unreadable prior stamp is not an error HERE — we are replacing it. Only
        // the reader is strict, so a corrupt field can never be misreported as fact.
        m["i4_source"] = serde_json::to_value(self.merged_with(Self::load(dir).ok().flatten()))?;
        write_json_atomic(&path, &m)
    }
}

/// Publish a JSON document at `path` by tmp→fsync→rename.
///
/// The fsync is what separates this from [`super::layer::write_expert_layer`], which deliberately does not
/// pay one: a torn `manifest.json` bricks an artifact whose `.i4` set alone is ~365 GB, while
/// a torn layer file is regenerable.
fn write_json_atomic(path: &Path, doc: &serde_json::Value) -> Result<()> {
    use std::io::Write;
    // `.tmp` is APPENDED, not swapped in as an extension: `with_extension` would turn
    // `manifest.json` into `manifest.tmp`, and a crash would leave that stray file
    // shadowing nothing while the rename below expects the full suffixed name.
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    let mut f = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    f.write_all(&serde_json::to_vec_pretty(doc)?)?;
    f.sync_all()
        .with_context(|| format!("fsync {}", tmp.display()))?;
    drop(f);
    std::fs::rename(&tmp, path)
        .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))
}

#[cfg(test)]
mod tests {
    // The subject is a manifest a previous run wrote, so every arm here round-trips through a
    // real file rather than through the struct. Crate-wide `unwrap`/`expect` are `deny`; a
    // firing one IS the report.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::super::fixtures::tmpdir;
    use super::*;

    /// Provenance round-trips, a missing field reads as unstamped, a malformed one is
    /// an error (not silently "unstamped"), and a resumed run merges into one range.
    #[test]
    fn i4_source_round_trips_and_merges_adjoining_runs() {
        let dir = tmpdir("i4src_test");
        let mf = format!("{dir}/manifest.json");
        std::fs::write(&mf, br#"{"hidden_size":6144}"#).unwrap();
        assert!(I4Source::load(&dir).unwrap().is_none()); // no field yet

        let a = I4Source {
            tool: "fp8_to_i4".into(),
            chain: "fp8->int4".into(),
            src: "/src".into(),
            layers: [3, 40],
            group: Some(crate::quant::I4_GROUP),
        };
        a.stamp(&dir).unwrap();
        assert_eq!(I4Source::load(&dir).unwrap().as_ref(), Some(&a));
        // The stamp must not clobber the rest of the manifest.
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&mf).unwrap()).unwrap();
        assert_eq!(v["hidden_size"], 6144);

        // A resume picking up where the first run stopped claims the whole range.
        I4Source {
            layers: [40, 78],
            ..a.clone()
        }
        .stamp(&dir)
        .unwrap();
        assert_eq!(I4Source::load(&dir).unwrap().unwrap().layers, [3, 78]);

        // A different derivation replaces rather than merges — no stale claims.
        let b = I4Source {
            chain: "fp8->vq3->int4".into(),
            layers: [3, 78],
            ..a.clone()
        };
        b.stamp(&dir).unwrap();
        assert_eq!(I4Source::load(&dir).unwrap(), Some(b.clone()));

        // A different GROUP is a different derivation too: rebuilding the tail at
        // G=64 must not merge into a G=128 claim over the head, or the manifest would
        // describe one uniform set where two incompatible formats sit side by side.
        let c = I4Source {
            group: Some(64),
            layers: [40, 78],
            ..b.clone()
        };
        c.stamp(&dir).unwrap();
        assert_eq!(I4Source::load(&dir).unwrap(), Some(c));

        // An artifact stamped before group scales existed reads as group: None.
        std::fs::write(
            &mf,
            br#"{"i4_source":{"tool":"t","chain":"c","src":"/s","layers":[0,1]}}"#,
        )
        .unwrap();
        assert_eq!(I4Source::load(&dir).unwrap().unwrap().group, None);

        // Present-but-malformed is an error, never a silent "unstamped".
        std::fs::write(&mf, br#"{"i4_source":{"tool":"x"}}"#).unwrap();
        assert!(I4Source::load(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
