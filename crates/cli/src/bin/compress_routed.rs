//! `compress_routed` — rewrite a routed-expert artifact's v1 layer files as lossless
//! ExpertHeader v2 containers (one chunked-zstd record per expert block), copying the
//! non-layer artifact files alongside.
//!
//! `--verify` re-reads every written layer and byte-compares every block against the v1
//! source; `--verify-only` performs that check without writing anything.

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use rivoli::convert::VerifyFlags;
use rivoli_artifact::format::{
    CompressedLayerSpec, CompressedLayerStats, EXPERT_HEADER_BYTES, ExpertHeader, ExpertSet,
    LayerDims, RoutedFmt, SetDims, write_compressed_expert_layer,
};
use rivoli_artifact::quant::ExpertBlocks;
use rivoli_artifact::zstd::{DEFAULT_CHUNKS, DEFAULT_LEVEL};
use std::io::Read;
use std::path::{Path, PathBuf};

// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(Clone, Copy, clap::ValueEnum)]
enum CodecArg {
    Zstd,
    Rans,
    RansMxfp8,
}

#[derive(Parser)]
#[command(
    name = "compress_routed",
    about = "Compress a rivoli routed-expert artifact's v1 layer files to lossless v2 (zstd), v3 (GPU rANS), or v4 (fused MXFP8 rANS)"
)]
struct Args {
    /// Source artifact directory containing manifest.json and v1 L{ll}.{mxfp8|f4|vq3|nvfp4} files.
    src_dir: String,

    /// Output artifact directory to create/populate (must differ from src_dir).
    out_dir: String,

    /// Container codec: `zstd` (v2 CPU-decoded), `rans` (v3 GPU Wave32 rANS), or `rans-mxfp8` (v4 fused MXFP8 rANS).
    #[arg(long, value_enum, default_value_t = CodecArg::Zstd)]
    codec: CodecArg,

    #[command(flatten)]
    verify: VerifyFlags,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !same_directory(&args.src_dir, &args.out_dir)?,
        "compress_routed: src_dir and out_dir resolve to the same directory ({})",
        args.src_dir
    );
    let layers = discover_layers(&args.src_dir)?;
    if args.verify.write() {
        std::fs::create_dir_all(&args.out_dir)
            .with_context(|| format!("create out_dir {}", args.out_dir))?;
    }
    for file in layers {
        process_layer(&args, file)?;
    }
    if !args.verify.stop_after_checks("compress_routed") {
        copy_static_files(&args.src_dir, &args.out_dir)?;
    }
    Ok(())
}

/// One discovered routed-expert layer file.
#[derive(Clone, Copy)]
struct LayerFile {
    layer: usize,
    fmt: RoutedFmt,
}

impl LayerFile {
    fn path(self, dir: &str) -> String {
        format!("{dir}/L{:02}.{}", self.layer, self.fmt.ext())
    }
}

/// Everything a layer's write and verify halves share, resolved once from its source header.
#[derive(Clone, Copy)]
struct LayerPlan {
    file: LayerFile,
    dims: LayerDims,
    expert_bytes: usize,
}

impl LayerPlan {
    /// Routed experts plus the shared block where the format carries one.
    fn total_blocks(self) -> usize {
        self.dims.n_experts + usize::from(has_shared(self.file.fmt))
    }

    /// The v2/v3 header this layer is written with (the source header's magic and dims).
    fn out_header(self, codec: CodecArg) -> Result<ExpertHeader> {
        let fmt = self.file.fmt;
        let magic = fmt
            .magic()
            .with_context(|| format!(".{} carries no header magic", fmt.ext()))?;
        match codec {
            CodecArg::Zstd => ExpertHeader::new_v2(magic, self.dims, DEFAULT_CHUNKS),
            CodecArg::Rans => Ok(ExpertHeader::new_v3(magic, self.dims)),
            CodecArg::RansMxfp8 => {
                ensure!(
                    fmt == RoutedFmt::MxFp8,
                    "rans-mxfp8 codec requires .mxfp8 layers (got .{})",
                    fmt.ext()
                );
                Ok(ExpertHeader::new_v4(magic, self.dims))
            }
        }
    }

    fn label(self) -> String {
        format!("L{:02}.{}", self.file.layer, self.file.fmt.ext())
    }
}

/// True when `src` and `out` name the same directory, lexically or after resolving existing
/// paths. Canonicalization is what catches `src`, `./src`, and a symlink to `src`.
fn same_directory(src: &str, out: &str) -> Result<bool> {
    if trim_dir(src) == trim_dir(out) {
        return Ok(true);
    }
    let src_canon =
        std::fs::canonicalize(src).with_context(|| format!("src_dir {src} does not resolve"))?;
    let out_canon = std::fs::canonicalize(out).ok();
    Ok(out_canon.is_some_and(|resolved| resolved == src_canon))
}

fn trim_dir(path: &str) -> &str {
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() { "/" } else { trimmed }
}

/// Top-level regular files in `dir`, paired with their names.
fn regular_files(dir: &str) -> Result<Vec<(String, PathBuf)>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read_dir {dir}"))? {
        let entry = entry.with_context(|| format!("read entry in {dir}"))?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        files.push((name.to_owned(), entry.path()));
    }
    Ok(files)
}

/// The layer files to compress, sorted by `(layer, extension)`.
fn discover_layers(src_dir: &str) -> Result<Vec<LayerFile>> {
    let mut layers = Vec::new();
    let mut saw_i4 = false;
    for (name, _) in regular_files(src_dir)? {
        let Some((layer, ext)) = layer_name_parts(&name) else {
            continue;
        };
        if ext == "i4" {
            saw_i4 = true;
            continue;
        }
        if let Some(fmt) = routed_fmt(ext) {
            layers.push(LayerFile { layer, fmt });
        }
    }
    layers.sort_by_key(|f| (f.layer, f.fmt.ext()));
    if layers.is_empty() {
        if saw_i4 {
            bail!(
                "compress_routed: {src_dir} holds only headerless `.i4` layer files; `.i4` is \
                 not v2-capable — compress a header-carrying format \
                 (.mxfp8, .f4, .vq3, .nvfp4)"
            );
        }
        bail!("compress_routed: no routed layer files found in {src_dir}");
    }
    Ok(layers)
}

/// Split a canonical `L{ll}.{ext}` layer file name into its layer index and extension.
fn layer_name_parts(name: &str) -> Option<(usize, &str)> {
    let (stem, ext) = name.rsplit_once('.')?;
    let digits = stem.strip_prefix('L')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let layer: usize = digits.parse().ok()?;
    (stem == format!("L{layer:02}")).then_some((layer, ext))
}

fn routed_fmt(ext: &str) -> Option<RoutedFmt> {
    match ext {
        "mxfp8" => Some(RoutedFmt::MxFp8),
        "f4" => Some(RoutedFmt::F4),
        "vq3" => Some(RoutedFmt::Vq3),
        "nvfp4" => Some(RoutedFmt::Nvfp4),
        _ => None,
    }
}

fn is_layer_file_name(name: &str) -> bool {
    layer_name_parts(name).is_some_and(|(_, ext)| ext == "i4" || routed_fmt(ext).is_some())
}

/// Mirrors `RoutedFmt::has_shared`, which is crate-private in `rivoli-artifact`.
fn has_shared(fmt: RoutedFmt) -> bool {
    matches!(fmt, RoutedFmt::Vq3 | RoutedFmt::I4)
}

/// Parse the 40-byte little-endian header's geometry. Magic, version, stride and file length
/// are confronted when [`ExpertSet::open_routed`] opens the one-layer set.
fn read_header(path: &str) -> Result<LayerDims> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("open {path} for its header"))?;
    let mut raw = [0u8; EXPERT_HEADER_BYTES];
    file.read_exact(&mut raw)
        .with_context(|| format!("read {path} header"))?;
    let u32_at = |at: usize| -> Result<usize> {
        let bytes: [u8; 4] = raw[at..at + 4]
            .try_into()
            .context("expert header u32 field")?;
        usize::try_from(u32::from_le_bytes(bytes)).context("expert header u32 exceeds usize")
    };
    let stride_bytes: [u8; 8] = raw[24..32]
        .try_into()
        .context("expert header stride field")?;
    Ok(LayerDims {
        layer: u32_at(8)?,
        n_experts: u32_at(12)?,
        expert_in: u32_at(16)?,
        moe_inter: u32_at(20)?,
        stride: usize::try_from(u64::from_le_bytes(stride_bytes))
            .context("expert header stride exceeds usize")?,
    })
}

fn process_layer(args: &Args, file: LayerFile) -> Result<()> {
    let src_path = file.path(&args.src_dir);
    let dims = read_header(&src_path)?;
    ensure!(
        dims.layer == file.layer,
        "{src_path}: header layer {} disagrees with filename layer {}",
        dims.layer,
        file.layer
    );
    let set_dims = SetDims::new(
        file.layer..file.layer + 1,
        dims.n_experts,
        dims.expert_in,
        dims.moe_inter,
    );
    let src_set = ExpertSet::open_routed(&args.src_dir, file.fmt, set_dims)
        .with_context(|| format!("open source layer {src_path}"))?;
    let (_, expert_bytes) = file.fmt.geometry(dims.expert_in, dims.moe_inter);
    let plan = LayerPlan {
        file,
        dims,
        expert_bytes,
    };
    let out_path = file.path(&args.out_dir);
    if args.verify.write() {
        if Path::new(&out_path).exists() {
            eprintln!("compress_routed: {out_path} exists, reusing");
        } else {
            let stats = write_layer(&out_path, &plan, &src_set, args.codec)?;
            eprintln!(
                "compress_routed: wrote {out_path} — raw {} bytes, disk {} bytes ({:.1}%), \
                 {} compressed / {} raw blocks",
                stats.raw_bytes,
                stats.disk_bytes,
                ratio_percent(&stats),
                stats.compressed_blocks,
                stats.raw_blocks
            );
        }
    }
    if args.verify.verify() {
        let out_set = ExpertSet::open_routed(&args.out_dir, file.fmt, set_dims)
            .with_context(|| format!("open output layer {out_path}"))?;
        verify_layer(&src_set, &out_set, &plan)?;
    }
    Ok(())
}

fn ratio_percent(stats: &CompressedLayerStats) -> f64 {
    if stats.raw_bytes == 0 {
        return 0.0;
    }
    100.0 * stats.disk_bytes as f64 / stats.raw_bytes as f64
}

fn write_layer(
    path: &str,
    plan: &LayerPlan,
    src: &ExpertSet,
    codec: CodecArg,
) -> Result<CompressedLayerStats> {
    let header = plan.out_header(codec)?;
    let blocks = ExpertBlocks {
        stride: plan.dims.stride,
        bytes: plan.expert_bytes,
        count: plan.total_blocks(),
    };
    let fill = |block: usize, buf: &mut [u8]| read_block(src, plan, block, buf);
    let spec = CompressedLayerSpec {
        path,
        header,
        geometry: blocks,
        level: DEFAULT_LEVEL,
    };
    write_compressed_expert_layer(spec, fill).with_context(|| format!("write {path}"))
}

/// Read block `block` of `plan`'s layer from `set`: routed experts are `0..n_experts`, and
/// the shared block (where the format has one) is index `n_experts`.
fn read_block(set: &ExpertSet, plan: &LayerPlan, block: usize, dst: &mut [u8]) -> Result<()> {
    if block < plan.dims.n_experts {
        return set.read_expert_into(plan.file.layer, block, dst);
    }
    let shared = set.shared_block(plan.file.layer)?;
    ensure!(
        shared.len() == dst.len(),
        "shared block {} bytes != block size {} bytes",
        shared.len(),
        dst.len()
    );
    dst.copy_from_slice(&shared);
    Ok(())
}

fn verify_layer(src: &ExpertSet, out: &ExpertSet, plan: &LayerPlan) -> Result<()> {
    let label = plan.label();
    let mut want = vec![0u8; plan.expert_bytes];
    let mut got = vec![0u8; plan.expert_bytes];
    for block in 0..plan.total_blocks() {
        read_block(src, plan, block, &mut want)
            .with_context(|| format!("verify {label} block {block}: read source"))?;
        read_block(out, plan, block, &mut got)
            .with_context(|| format!("verify {label} block {block}: read output"))?;
        compare_blocks(&label, block, &want, &got)?;
    }
    eprintln!(
        "compress_routed: verified {label} — {} blocks, 0 bytes differ",
        plan.total_blocks()
    );
    Ok(())
}

fn compare_blocks(label: &str, block: usize, want: &[u8], got: &[u8]) -> Result<()> {
    if want == got {
        return Ok(());
    }
    let offset = want
        .iter()
        .zip(got)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| want.len().min(got.len()));
    bail!(
        "verify {label} block {block}: byte mismatch at offset {offset} \
         (source {} bytes, output {} bytes)",
        want.len(),
        got.len()
    );
}

/// Copy every top-level regular file that is neither a layer file nor a `.part` leftover into
/// `out_dir`, skipping files already present at the source's length.
fn copy_static_files(src_dir: &str, out_dir: &str) -> Result<()> {
    for (name, src) in regular_files(src_dir)? {
        if name.ends_with(".part") || is_layer_file_name(&name) {
            continue;
        }
        let dst = Path::new(out_dir).join(&name);
        let src_len = std::fs::metadata(&src)?.len();
        if std::fs::metadata(&dst).is_ok_and(|m| m.len() == src_len) {
            continue;
        }
        copy_file_atomic(&src, &dst)?;
    }
    Ok(())
}

fn copy_file_atomic(src: &Path, dst: &Path) -> Result<()> {
    let part = PathBuf::from(format!("{}.{}.part", dst.display(), std::process::id()));
    let copied = std::fs::copy(src, &part).and_then(|_| std::fs::rename(&part, dst));
    if let Err(err) = copied {
        let _ = std::fs::remove_file(&part);
        return Err(err).with_context(|| format!("copy {} -> {}", src.display(), dst.display()));
    }
    Ok(())
}
