//! The safetensors container, both directions: the writer that emits the resident
//! artifact, and the mmap'd name-indexed reader over one file or a whole shard set.
//!
//! **One module rather than two, and the tests are the argument.** A writer's real output is
//! an OFFSET TABLE, and the only way to assert one is to read it back — every writer test (in
//! `tensors/tests.rs`, a child of this module so it keeps the private access) writes with
//! [`SafeWriter`] and reads with [`Safetensors`], including the byte pins of the borrow paths
//! against the owning path and of `emit` against its direct methods. Splitting the halves
//! would have put each test in a file that cannot build its own fixture. They also share the
//! one type this format's correctness turns on, [`super::Dtype`]: the reader narrows to it
//! and refuses anything else, the writer names it per tensor, and an fp8 encoding slipping
//! past either end is silent, plausible, wrong output.

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Display;

use super::Dtype;

// ── safetensors reader (fp8 source shards + the resident artifact) ──────────────

/// One tensor as the writer holds it: name, dtype, shape, and its bytes.
///
/// The bytes are a `Cow` so a verbatim copy can **borrow the source mmap** rather than be
/// `to_vec()`'d into host RAM — see [`SafeWriter`] for why that decides whether a K3
/// conversion is possible at all.
type Tensor<'a> = (String, Dtype, Vec<usize>, Cow<'a, [u8]>);

/// A tensor's shape and its bytes — what [`SafeWriter::add`] stores under a name and a dtype.
///
/// One value rather than two parameters beside the name and dtype, so a payload's shape travels
/// with it: as `add_fp8_pair`'s four positional arguments (two shapes, two payloads of one type)
/// the weight's bytes could be paired with the scale's shape in a call that compiled. Swapping
/// the two whole pairs still compiles; that is what `add_fp8_pair`'s length check is for.
pub struct TensorData<'a> {
    shape: Vec<usize>,
    bytes: Cow<'a, [u8]>,
}

impl<'a> TensorData<'a> {
    pub fn new(shape: Vec<usize>, bytes: impl Into<Cow<'a, [u8]>>) -> Self {
        Self {
            shape,
            bytes: bytes.into(),
        }
    }
}

/// Minimal safetensors writer for the resident artifact — collects tensors, then serializes
/// `u64 header_len ‖ JSON header ‖ concatenated data`.
///
/// Each tensor's bytes are a `Cow`, so a verbatim copy **borrows the source mmap and costs no
/// host RAM**; only tensors a converter actually computes (a widened bf16→f32 norm, an
/// e8m0→f32 scale grid) are owned. That matters because the resident set is not always small:
/// GLM's is ~10 GiB and fitted in RAM, but **Kimi-K3's is ~113.5 GB** (108.81 of bf16 trunk
/// plus 4.70 of embed and lm_head) and does not, on a 128 GB box. Every large K3 tensor is a
/// verbatim copy, so host-RAM peak becomes the sum of the *converted* tensors.
///
/// The lifetime is the source [`Safetensors`]'s, so open the source before the writer — every
/// converter already does.
#[derive(Default)]
pub struct SafeWriter<'a> {
    tensors: Vec<Tensor<'a>>,
}

impl<'a> SafeWriter<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Every tensor added so far, in order: `(name, dtype, shape, bytes)` — what [`Self::write`]
    /// would put on disk, for a gate that compares a converter's output without writing it.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, Dtype, &[usize], &[u8])> {
        self.tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), &**b))
    }

    pub fn add(&mut self, name: impl Into<String>, dtype: Dtype, data: TensorData<'a>) {
        self.tensors
            .push((name.into(), dtype, data.shape, data.bytes));
    }

    /// Add an fp8 weight and its f32 block scale under this engine's two resident names,
    /// `<name>.weight` and `<name>.weight_scale_inv`. Both `copy_fp8` (GLM: the scale is
    /// already f32) and `copy_fp8_e8m0` (V4: it is an e8m0 byte) end here, so the pair can
    /// never be written under one convention by one converter and another by the other.
    fn add_fp8_pair(
        &mut self,
        name: &str,
        weight: TensorData<'a>,
        scale: TensorData<'a>,
    ) -> Result<()> {
        // Both payloads are now the same TYPE, where they used to be `&[u8]` and `Vec<u8>` —
        // so transposing them stopped being a compile error. These two checks put the barrier
        // back at add time: an fp8 weight is one byte per element and an f32 scale grid is
        // four, so a swap fails here rather than at load, a whole convert later.
        for (
            suffix,
            dtype,
            bpe,
            TensorData {
                shape,
                bytes: payload,
            },
        ) in [
            ("weight", Dtype::F8E4M3, 1usize, weight),
            ("weight_scale_inv", Dtype::F32, 4, scale),
        ] {
            let want = shape.iter().product::<usize>() * bpe;
            ensure!(
                payload.len() == want,
                "{name}.{suffix}: {} bytes for shape {shape:?} at {bpe} B/elem — want {want}. \
                 A weight/scale transposition looks exactly like this.",
                payload.len()
            );
            self.tensors
                .push((format!("{name}.{suffix}"), dtype, shape, payload));
        }
        Ok(())
    }

    /// Copy an fp8 tensor (`<name>.weight` F8E4M3 + `.weight_scale_inv` F32) from a
    /// reader verbatim — the resident attn/dense/indexer projections.
    pub fn copy_fp8(&mut self, src: &'a Safetensors, name: &str) -> Result<()> {
        let (w, shape) = src.typed(&format!("{name}.weight"), Dtype::F8E4M3)?;
        let (sc, ssh) = src.typed(&format!("{name}.weight_scale_inv"), Dtype::F32)?;
        // Both halves are already what the loader wants, so both borrow the mmap.
        self.add_fp8_pair(
            name,
            TensorData::new(shape.to_vec(), w),
            TensorData::new(ssh.to_vec(), sc),
        )
    }

    /// Copy a V4 fp8 tensor (`<name>.weight` F8E4M3 + `<name>.scale` **F8_E8M0**) into
    /// the resident set, widening only the SCALE: weight bytes verbatim, and each e8m0
    /// exponent byte to the f32 `<name>.weight_scale_inv` the resident path already reads.
    ///
    /// **Lossless, and provably so.** e8m0 is a bare exponent with value `2^(b-127)`; every
    /// b in 0..=254 is exactly representable in f32 (b=0 is 2^-127, an f32 subnormal but an
    /// exact one — 2^-149 is the smallest), and 0xFF is the format's NaN, which
    /// [`crate::quant::e8m0`] refuses rather than propagate into a whole block.
    /// So this is a re-encoding of the same numbers, not a requantization — which is the
    /// point: V4's attention is already fp8 at the 128×128 block size rivoli uses.
    ///
    /// The two conventions also AGREE on direction, which is the part that would be silent
    /// if it did not: `inference/kernel.py`'s `fp8_gemm` accumulates
    /// `C += C_local * scale_a * scale_b` (line 46) and `fp4_gemm` the same at line 509 —
    /// a multiplier, exactly as `quant::dequant_fp8_block` applies GLM's. Were V4's the
    /// reciprocal, every resident attention tensor would be off by `s²` with no error.
    ///
    /// The output is named `weight_scale_inv` rather than keeping the source's `.scale`
    /// because that is this engine's name for "the f32 block multiplier of an fp8 weight",
    /// and it is what `dequant_fp8` and `pin.rs` read. A tensor of a different dtype under
    /// the source's name would be the more confusing of the two.
    pub fn copy_fp8_e8m0(&mut self, src: &'a Safetensors, name: &str) -> Result<()> {
        self.copy_fp8_e8m0_block(src, name, crate::quant::FP8_BLOCK)
    }

    /// [`Self::copy_fp8_e8m0`] with the block size stated by the caller.
    ///
    /// **The block is a property of the CHECKPOINT, not of this engine.** V4-0731 quantizes
    /// at `[128, 128]` ([`crate::quant::FP8_BLOCK`]), but DeepSeek-V4.1-Flash declares
    /// `weight_block_size: [32, 32]` — `wq_a` is `[1280, 5120]` with a `[40, 160]` scale
    /// grid, which the 128-wide form would read as `[10, 40]` and refuse. Hard-coding one
    /// block here is exactly the "finite, fluent, wrong" class `v41-port.md` §3.4 names, so
    /// the size travels with the call; the scale-grid check below is what makes a wrong one
    /// a refusal instead of a mis-strided decode.
    pub fn copy_fp8_e8m0_block(
        &mut self,
        src: &'a Safetensors,
        name: &str,
        block: usize,
    ) -> Result<()> {
        let (w, shape) = src.typed(&format!("{name}.weight"), Dtype::F8E4M3)?;
        let (sc, ssh) = src.typed(&format!("{name}.scale"), Dtype::F8E8M0)?;
        ensure!(
            shape.len() == 2,
            "{name}.weight: shape {shape:?} is not 2-D"
        );
        let want = [shape[0].div_ceil(block), shape[1].div_ceil(block)];
        ensure!(
            ssh == want,
            "{name}.scale: shape {ssh:?} != {want:?} for a {shape:?} weight at block {block}"
        );
        let f32b = view::widen_e8m0(sc).with_context(|| format!("{name}.scale"))?;
        // The weight borrows; only the widened scale grid materializes.
        self.add_fp8_pair(
            name,
            TensorData::new(shape.to_vec(), w),
            TensorData::new(ssh.to_vec(), f32b),
        )
    }

    /// Quantize a BF16 tensor to fp8-e4m3 at `block` and add it as the `<name>.weight` +
    /// `<name>.weight_scale_inv` pair the resident fp8 path reads. `name` is the BASE, as
    /// [`Self::copy_fp8_e8m0`] takes it.
    ///
    /// **The only converter path in this tree that quantizes rather than copies**, and
    /// `quant::quantize_fp8_block`'s doc carries the whole argument for why: GLM, DeepSeek-V4 and
    /// Kimi-K3 all ship a publisher's quantization to copy, Muse Glimmer ships bf16 and nothing
    /// else, so the scale choice here is rivoli's and answers to a dNLL measurement rather than to
    /// an upstream.
    ///
    /// **Owned output, unlike [`Self::copy_verbatim`]'s borrow.** One byte per weight plus the
    /// grid, so quantizing the shipped Glimmer's 416 projections holds ~25.2 GB before [`Self::write`]
    /// runs. `ponytail:` accepted rather than engineered around — this is a one-off offline
    /// conversion on a 128 GB host, and it is the only reason a bf16 convert of the same model
    /// costs no host memory at all. Upgrade path if it ever binds: `write` gains a streaming mode
    /// that emits each payload as it is produced instead of collecting them first.
    pub fn add_quantized_fp8(
        &mut self,
        src: &'a Safetensors,
        base: &str,
        block: usize,
    ) -> Result<()> {
        let wname = format!("{base}.weight");
        let (raw, shape) = src.typed(&wname, Dtype::Bf16)?;
        ensure!(shape.len() == 2, "{wname}: shape {shape:?} is not 2-D");
        let w: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| rivoli_core::num::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let (packed, scale) = crate::quant::quantize_fp8_block(&w, [shape[0], shape[1]], block)
            .with_context(|| wname.clone())?;
        let sshape: Vec<usize> = shape.iter().map(|d| d.div_ceil(block)).collect();
        let sbytes: Vec<u8> = scale.iter().flat_map(|s| s.to_le_bytes()).collect();
        self.add_fp8_pair(
            base,
            TensorData::new(shape.to_vec(), packed),
            TensorData::new(sshape, sbytes),
        )
    }

    /// Copy a tensor verbatim — same dtype, same shape, same bytes. For the ones that are
    /// already what the loader wants (`attn_sink` and the `hc_*` tables are F32; `embed`
    /// and `head` stay BF16 because whether to requantize them is a QUALITY decision with
    /// a measurement attached, not a conversion detail to settle here).
    pub fn copy_verbatim(&mut self, src: &'a Safetensors, name: &str, dtype: Dtype) -> Result<()> {
        let (b, shape) = src.typed(name, dtype)?;
        // Borrowed, not copied: this is the path K3's 108.81 GB of bf16 trunk rides, and
        // `.to_vec()` here was what made a K3 conversion impossible on a 128 GB host.
        self.add(name, dtype, TensorData::new(shape.to_vec(), b));
        Ok(())
    }

    /// Add a bf16 tensor from a reader, widened to f32 (norms, router gate,
    /// weights_proj, k_norm — everything the loader reads as f32).
    pub fn add_widened(&mut self, src: &'a Safetensors, name: &str) -> Result<()> {
        let (bytes, shape) = src.typed(name, Dtype::Bf16)?;
        let f32b = view::widen_bf16(bytes);
        self.add(name, Dtype::F32, TensorData::new(shape.to_vec(), f32b));
        Ok(())
    }

    /// One source tensor through the path its [`Emit`] names.
    ///
    /// `name` is always the tensor whose SHAPE a converter's census declares — for the two fp8
    /// variants that is `<base>.weight`, and the base the pair is written under is derived here,
    /// so a census can confront every entry's shape against one name whatever its path.
    pub fn emit(&mut self, src: &'a Safetensors, name: &str, emit: Emit) -> Result<()> {
        let base = || {
            name.strip_suffix(".weight").with_context(|| {
                format!(
                    "{name}: an fp8 emit reads `<base>.weight`, and this name has no `.weight` tail"
                )
            })
        };
        match emit {
            Emit::Verbatim(dtype) => self.copy_verbatim(src, name, dtype),
            Emit::WidenToF32 => self.add_widened(src, name),
            Emit::Fp8E8m0(block) => self.copy_fp8_e8m0_block(src, base()?, block),
            Emit::QuantizeFp8(block) => self.add_quantized_fp8(src, base()?, block),
        }
    }

    /// A new writer holding every `(name, emit)` of `work`, in order, and the count of each
    /// path taken — the numbers a converter prints and checks its `--fp8` claim against.
    pub fn emit_all<'n>(
        src: &'a Safetensors,
        work: impl IntoIterator<Item = (&'n str, Emit)>,
    ) -> Result<(Self, EmitTally)> {
        let mut w = Self::new();
        let mut tally = EmitTally::default();
        for (name, emit) in work {
            w.emit(src, name, emit)?;
            tally.record(emit);
        }
        Ok((w, tally))
    }

    /// Refuse an output directory that IS the source directory, before anything is read.
    ///
    /// **This is [`Self::write`]'s hazard, which is why it lives here and not in a converter.**
    /// A borrowed payload is read at write time, not at `add` time, so the mapped shards are
    /// live while the output is being created; truncating a file another mapping still holds is
    /// a SIGBUS — a fatal signal, not an error — with the output left half-formed. `write`
    /// renames a sibling into place for exactly that reason, and this refuses the case that
    /// argument does not cover: an output whose *directory* is the source's, where a converter
    /// is about to create `resident.safetensors` (and, for the `.f4` models, `L{ll}.f4`) beside
    /// the shards it is reading.
    ///
    /// Compared through `canonicalize`, so `out/.`, a symlink and a relative path all resolve.
    /// A src_dir that does not resolve is refused by name: two unresolved paths compare equal,
    /// and would report a SIGBUS that cannot happen. An out_dir that does not resolve cannot be
    /// the source, so it passes; the converter's `create_dir_all` reports it if it cannot exist.
    ///
    /// Takes [`ArtifactDirs`] rather than two `&str`, for the reason that type already gives:
    /// the pair travels together and swapping them is a plausible, silent call-site error — and
    /// here a swap would refuse nothing while looking like it checked.
    pub fn refuse_writing_into_source(dirs: &super::meta::ArtifactDirs<'_>) -> Result<()> {
        let src = std::fs::canonicalize(dirs.src)
            .with_context(|| format!("src_dir {} does not resolve", dirs.src))?;
        ensure!(
            std::fs::canonicalize(dirs.out).ok() != Some(src),
            "out_dir and src_dir resolve to the same directory; the writer maps the source while \
             it writes, and overwriting a mapped shard is a SIGBUS rather than an error"
        );
        Ok(())
    }

    pub fn write(&self, path: &str) -> Result<()> {
        use std::io::Write;
        let mut hdr = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, payload) in &self.tensors {
            let begin = offset;
            offset += payload.len();
            hdr.insert(
                name.clone(),
                serde_json::json!({ "dtype": dtype.name(), "shape": shape, "data_offsets": [begin, offset] }),
            );
        }
        let hjson = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        // Write to a sibling and rename, for a reason the owning version did not have: a
        // borrowed payload is read HERE, not at `add` time, so `File::create(path)` on a path
        // that is also one of the mapped sources would truncate the mapping out from under
        // the very bytes about to be written — SIGBUS on the pages past the new EOF, a fatal
        // signal rather than an error, with the output left half-formed. `add_indexer --stash`
        // pointed at its own previous output is a plausible way to get there. The rename
        // keeps the old inode alive for any existing mmap and publishes all-or-nothing.
        let part = format!("{path}.{}.part", std::process::id());
        let file = std::fs::File::create(&part).with_context(|| format!("create {part}"))?;
        let mut f = std::io::BufWriter::new(file);
        f.write_all(&(hjson.len() as u64).to_le_bytes())?;
        f.write_all(&hjson)?;
        for (_, _, _, payload) in &self.tensors {
            f.write_all(payload)?;
        }
        f.flush()?;
        drop(f);
        std::fs::rename(&part, path).with_context(|| format!("rename {part} -> {path}"))
    }
}

/// What a resident writer does with one source tensor. Spelled out per tensor rather than
/// inferred from its dtype, because bf16 alone does not say which: a norm is widened (every
/// loader reads norms as f32) while `embed`/`head` stay bf16 on purpose.
///
/// > **FACTORED 2026-12-10.** `convert_v4` and `convert_v41` each declared this enum (two and
/// > three variants), while `convert_glimmer` and `convert_glimmer_drafter` hand-wrote the same
/// > widen / quantize / copy loop with their own tally. One enum, dispatched once, by
/// > [`SafeWriter::emit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Emit {
    /// Same dtype, same bytes — borrowed from the source mmap.
    Verbatim(Dtype),
    /// bf16 → f32, exactly.
    WidenToF32,
    /// F8_E4M3 weight + F8_E8M0 scale at this block, widened to the f32 `.weight_scale_inv`
    /// ([`SafeWriter::copy_fp8_e8m0_block`]).
    Fp8E8m0(usize),
    /// A bf16 weight quantized to fp8-e4m3 at this block ([`SafeWriter::add_quantized_fp8`]).
    QuantizeFp8(usize),
}

impl Emit {
    /// The policy for a bf16 checkpoint, which both Glimmer converters apply: widen what the
    /// loader reads as f32, quantize at [`crate::quant::FP8_BLOCK`] what `--fp8` selects, and
    /// copy the rest — asserted BF16 rather than "whatever it is", so an fp8 or 4-bit export
    /// refuses instead of being copied into an artifact that claims to be bf16. `widen` wins
    /// when both hold; both callers' predicates are disjoint, so the order decides nothing today.
    pub fn for_bf16(widen: bool, quantize_fp8: bool) -> Self {
        if widen {
            Self::WidenToF32
        } else if quantize_fp8 {
            Self::QuantizeFp8(crate::quant::FP8_BLOCK)
        } else {
            Self::Verbatim(Dtype::Bf16)
        }
    }
}

/// How many tensors took each [`Emit`] path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmitTally {
    pub verbatim: usize,
    pub widened: usize,
    /// fp8 pairs written, whether copied ([`Emit::Fp8E8m0`]) or quantized here.
    pub fp8: usize,
}

impl EmitTally {
    fn record(&mut self, emit: Emit) {
        match emit {
            Emit::Verbatim(_) => self.verbatim += 1,
            Emit::WidenToF32 => self.widened += 1,
            Emit::Fp8E8m0(_) | Emit::QuantizeFp8(_) => self.fp8 += 1,
        }
    }
}

/// Exact set equality between the tensor names a checkpoint HAS and the names its config
/// implies, both directions reported by name. A missing tensor is an incomplete checkpoint; an
/// extra one is a checkpoint the converter does not understand, and silently copying it puts
/// unaudited bytes in the artifact while silently dropping it puts a lie in the census.
///
/// The FIRST name of each side, with the counts, rather than both whole lists: V4.1's trunk is
/// 1,246 names, and a rename shows up as one of each.
pub fn ensure_same_names<T: Ord + Display>(
    what: &str,
    have: &BTreeSet<T>,
    want: &BTreeSet<T>,
) -> Result<()> {
    let report = |side: Vec<&T>| match side.first() {
        Some(x) => format!("{}, first {x}", side.len()),
        None => String::new(),
    };
    let missing = report(want.difference(have).collect());
    let extra = report(have.difference(want).collect());
    ensure!(
        missing.is_empty() && extra.is_empty(),
        "{what}: the checkpoint's tensor names are not the ones the config implies — absent: \
         [{missing}], unexpected: [{extra}]"
    );
    Ok(())
}

/// A checkpoint's `model.safetensors.index.json`: which shard holds each tensor, and the byte
/// total the publisher declares.
///
/// > **FACTORED 2026-12-10.** [`Safetensors::open_indexed`], `convert_qwen`, `convert_v41` and
/// > `convert_glimmer` each parsed this file by hand, four spellings of one read.
pub struct ShardIndex {
    path: String,
    /// `(tensor, shard file)`, in the index's own order (`serde_json`'s `preserve_order`).
    weight_map: Vec<(String, String)>,
    total_size: Option<u64>,
}

impl ShardIndex {
    pub fn read(dir: &str) -> Result<Self> {
        let path = format!("{dir}/model.safetensors.index.json");
        let doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("read {path}"))?)
                .with_context(|| format!("parse {path}"))?;
        let weight_map = doc["weight_map"]
            .as_object()
            .with_context(|| format!("{path}: no weight_map"))?
            .iter()
            .map(|(name, shard)| {
                let shard = shard
                    .as_str()
                    .with_context(|| format!("{path}: {name}'s shard is not a string"))?;
                Ok((name.clone(), shard.to_string()))
            })
            .collect::<Result<_>>()?;
        let total_size = doc["metadata"]["total_size"].as_u64();
        Ok(Self {
            path,
            weight_map,
            total_size,
        })
    }

    /// Every tensor name the index declares, in its own order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.weight_map.iter().map(|(name, _)| name.as_str())
    }

    /// `metadata.total_size`, refused when absent — the one number that closes a census against
    /// bytes rather than against a tensor count two renames could preserve.
    pub fn total_size(&self) -> Result<u64> {
        self.total_size
            .with_context(|| format!("{}: no metadata.total_size", self.path))
    }
}

/// One tensor's entry in the index: where its bytes are, and how to read them.
struct TensorDesc {
    shard: usize,
    begin: usize,
    len: usize,
    dtype: Dtype,
    shape: Vec<usize>,
}

/// Read-only mmap of one or more safetensors files, tensors indexed by name. Serves
/// the multi-shard fp8 source (converter) and the single resident file (loader).
pub struct Safetensors {
    mmaps: Vec<Mmap>,
    /// The file each mmap came from, so a reader that bypasses the mmap (the O_DIRECT expert
    /// stream, the Engram row reads) opens exactly the shard the index resolved.
    paths: Vec<std::path::PathBuf>,
    index: HashMap<String, TensorDesc>,
}

/// Where one tensor's bytes sit on disk: which of [`Safetensors::shard_path`]'s files, at what
/// absolute byte offset, and how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorLoc {
    pub shard: usize,
    pub begin: usize,
    pub len: usize,
}

impl Safetensors {
    /// mmap + index every `*.safetensors` under `dir` (sorted).
    pub fn open_dir(dir: &str) -> Result<Self> {
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .with_context(|| format!("read dir {dir}"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        ensure!(!paths.is_empty(), "no *.safetensors in {dir}");
        Self::open_files(&paths)
    }

    /// mmap + index one file.
    pub fn open_file(path: &str) -> Result<Self> {
        Self::open_files(std::slice::from_ref(&std::path::PathBuf::from(path)))
    }

    /// mmap + index a NAMED subset of a checkpoint's shards, resolved through its
    /// `model.safetensors.index.json`: every shard holding a tensor whose name `want`
    /// accepts, and no others.
    ///
    /// [`Self::open_dir`] takes the whole directory, which is wrong for a partial convert
    /// of a very large checkpoint for two reasons. It reads shards it will never touch —
    /// V4-Flash is 48 of them, one per layer — and, more sharply, it fails on ANY truncated
    /// shard. A checkpoint being fetched has truncated shards by definition, and refusing
    /// to convert layer 0 because layer 31 is still downloading is a self-inflicted stall.
    /// Selecting by name keeps the truncation check (a shard we DO need, still short, fails
    /// loudly and by name) while ignoring the ones we do not.
    pub fn open_indexed(dir: &str, want: impl Fn(&str) -> bool) -> Result<Self> {
        let index = ShardIndex::read(dir)?;
        let mut shards: Vec<&str> = index
            .weight_map
            .iter()
            .filter(|(name, _)| want(name))
            .map(|(_, shard)| shard.as_str())
            .collect();
        shards.sort_unstable();
        shards.dedup();
        ensure!(
            !shards.is_empty(),
            "{}: no tensor matched the requested selection",
            index.path
        );
        let paths: Vec<std::path::PathBuf> =
            shards.iter().map(|s| format!("{dir}/{s}").into()).collect();
        Self::open_files(&paths)
    }

    /// mmap + index the named files.
    pub fn open_files(paths: &[std::path::PathBuf]) -> Result<Self> {
        let mut mmaps = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for path in paths {
            let file = std::fs::File::open(path).with_context(|| format!("open {path:?}"))?;
            // SAFETY: read-only for the reader's lifetime.
            let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {path:?}"))?;
            // `read_metadata`, not `SafeTensors::deserialize`: the latter hands back
            // `TensorView`s BORROWING the buffer, and `Self` owns the mmaps — that is the
            // self-referential struct this offset index exists to avoid. `read_metadata`
            // returns the header length and owned offsets, which is exactly what `TensorDesc` wants.
            //
            // It subsumes both truncation checks this used to make by hand, and is stricter
            // than either: it requires `8 + header + data == file length` EXACTLY, where the
            // hand-rolled pair only asked that the last tensor end at or before EOF. It also
            // checks contiguity and that each tensor's byte extent matches its own
            // shape × dtype, per tensor, which nothing here did.
            //
            // Why that matters, kept from the hand-rolled version: a TRUNCATED shard — a
            // download still in flight, an interrupted copy — carries a complete header
            // describing data that is not there yet. Unchecked, the file opens, indexes
            // cleanly, and every read past the end panics on a slice range deep inside a
            // converter. Measured 2026-08-04: the V4-Flash checkpoint was being fetched while
            // this code was written, and 21 of its 48 shards were absent or partial at any
            // given moment. The crate's error names neither the file nor that diagnosis, so
            // both are added back here — a correct check with an unreadable message gets
            // misread as corruption.
            //
            // The context offers truncation as ONE cause and not the only one, because
            // `read_metadata` also rejects a malformed header — bad offsets, a shape that
            // disagrees with its own extent. Naming only truncation would send a reader
            // hunting a download that finished fine. The crate's own reason is appended by
            // anyhow after this line, and it is the half that says which.
            let (hlen, meta) = safetensors::SafeTensors::read_metadata(&mmap)
                .map_err(|e| anyhow::anyhow!("{e}"))
                .with_context(|| {
                    format!(
                        "{path:?}: not a readable safetensors ({} bytes) — truncated, still \
                         downloading, or a malformed header",
                        mmap.len()
                    )
                })?;
            let base = 8 + hlen;
            let shard = mmaps.len();
            for (name, t) in meta.tensors() {
                let dtype = Dtype::narrow(t.dtype)
                    .with_context(|| format!("unsupported dtype for {name}"))?;
                let (b, e) = t.data_offsets;
                index.insert(
                    name,
                    TensorDesc {
                        shard,
                        begin: base + b,
                        len: e - b,
                        dtype,
                        shape: t.shape.clone(),
                    },
                );
            }
            mmaps.push(mmap);
        }
        Ok(Self {
            mmaps,
            paths: paths.to_vec(),
            index,
        })
    }

    fn loc(&self, name: &str) -> Result<&TensorDesc> {
        self.index
            .get(name)
            .with_context(|| format!("tensor {name} not found"))
    }

    /// Bytes + dtype-check + shape of a tensor (fails loud on a dtype mismatch).
    pub fn typed(&self, name: &str, want: Dtype) -> Result<(&[u8], &[usize])> {
        let l = self.checked(name, want)?;
        Ok((&self.mmaps[l.shard][l.begin..l.begin + l.len], &l.shape))
    }

    /// Ask the kernel to read `range` of `name`'s bytes into the page cache, without waiting.
    pub fn will_need(&self, name: &str, range: std::ops::Range<usize>) -> Result<()> {
        let l = self.loc(name)?;
        ensure!(range.end <= l.len, "{name}: {range:?} of {} bytes", l.len);
        self.mmaps[l.shard]
            .advise_range(
                memmap2::Advice::WillNeed,
                l.begin + range.start,
                range.len(),
            )
            .with_context(|| format!("madvise {name}"))
    }

    /// [`Self::loc`], refusing a dtype other than `want`.
    fn checked(&self, name: &str, want: Dtype) -> Result<&TensorDesc> {
        let l = self.loc(name)?;
        ensure!(
            l.dtype == want,
            "{name}: dtype {:?}, expected {want:?}",
            l.dtype
        );
        Ok(l)
    }

    /// `name`'s file and absolute byte extent, dtype-checked like [`Self::typed`].
    pub fn locate(&self, name: &str, want: Dtype) -> Result<(TensorLoc, &[usize])> {
        let l = self.checked(name, want)?;
        let at = TensorLoc {
            shard: l.shard,
            begin: l.begin,
            len: l.len,
        };
        Ok((at, &l.shape))
    }

    /// The path of shard `i` as [`Self::locate`] numbers it.
    pub fn shard_path(&self, i: usize) -> Result<&std::path::Path> {
        self.paths
            .get(i)
            .map(std::path::PathBuf::as_path)
            .with_context(|| format!("shard {i} of {}", self.paths.len()))
    }

    /// Every shard's path, indexed as [`Self::locate`] numbers them.
    pub fn shard_paths(&self) -> &[std::path::PathBuf] {
        &self.paths
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.loc(name)?.shape)
    }

    /// Refuse a tensor whose shape is not the one the config implies. A converter that copies a
    /// tensor verbatim is the last place the two are ever compared: `[32768, 1280]` read as
    /// `[1280, 32768]` is the same byte count, and nothing downstream measures the difference.
    pub fn expect_shape(&self, name: &str, want: &[usize]) -> Result<()> {
        let got = self.shape(name)?;
        ensure!(
            got == want,
            "{name}: shape {got:?}, config implies {want:?}"
        );
        Ok(())
    }

    /// [`Self::expect_shape`] over a whole table of `(name, shape)`, stopping at the first
    /// disagreement.
    pub fn expect_shapes(
        &self,
        want: impl IntoIterator<Item = (String, Vec<usize>)>,
    ) -> Result<()> {
        want.into_iter()
            .try_for_each(|(name, shape)| self.expect_shape(&name, &shape))
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Every indexed tensor name, **sorted**.
    ///
    /// The sort is not cosmetic. `index` is a `HashMap`, so iteration order varies between runs;
    /// `SafeWriter` writes tensors in the order they were added, and a converter that enumerated
    /// in hash order would emit a byte-different `resident.safetensors` on every run from the
    /// same input — same tensors, same values, different layout. That defeats the one cheap check
    /// a repack has (`sha256` two runs and compare) and it would make a re-conversion look like a
    /// change. Sorted here rather than at each caller so there is no way to get it wrong.
    ///
    /// Added for `convert_k3`, whose resident pass is "copy everything that is not routed and not
    /// vision" — driven off what the checkpoint HAS rather than off a list of names this port
    /// believes in, because K3's trunk is entirely BF16 and later stages need tensors S1a does
    /// not read.
    pub fn names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.index.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }

    /// Bytes, dtype and shape, with **no dtype expectation** — for a verbatim copy.
    ///
    /// The only accessor here that does not check a dtype, and the only correct use is passing the
    /// bytes through unexamined. Anything that INTERPRETS them must use [`Self::typed`] and name
    /// the dtype it is about to assume; that check is what stopped an FNUZ fp8 tensor from being
    /// decoded as OCP e4m3 (see [`Dtype::narrow`]), and it is not one to route around.
    pub fn raw(&self, name: &str) -> Result<(&[u8], Dtype, &[usize])> {
        let l = self.loc(name)?;
        Ok((
            &self.mmaps[l.shard][l.begin..l.begin + l.len],
            l.dtype,
            &l.shape,
        ))
    }

    /// Dequantize a block-scaled fp8 projection (`<name>.weight` F8E4M3 +
    /// `<name>.weight_scale_inv` F32) to row-major f32 `[o_dim, i_dim]`. The one
    /// fp8-read used by both converters (`bin/convert` → `.vq3`, `bin/fp8_to_i4` →
    /// `.i4`), so the two cannot drift on the decode convention.
    ///
    /// Both shapes are checked here rather than trusted: `weight_scale_inv` is
    /// `[ceil(o/block), ceil(i/block)]` row-major, and a scale tensor of the wrong
    /// extent would otherwise mis-tile silently — a wrong-but-plausible dequant,
    /// which is far worse than a hard failure.
    pub fn dequant_fp8(&self, name: &str, shape: [usize; 2], block: usize) -> Result<Vec<f32>> {
        let [o_dim, i_dim] = shape;
        let (w, shape) = self.typed(&format!("{name}.weight"), Dtype::F8E4M3)?;
        ensure!(
            shape == [o_dim, i_dim],
            "{name}.weight: shape {shape:?} != [{o_dim},{i_dim}]"
        );
        let (sb, ssh) = self.typed(&format!("{name}.weight_scale_inv"), Dtype::F32)?;
        let want = [o_dim.div_ceil(block), i_dim.div_ceil(block)];
        ensure!(
            ssh == want,
            "{name}.weight_scale_inv: shape {ssh:?} != {want:?} (block {block})"
        );
        let scale = crate::quant::read_f32(sb);
        Ok(crate::quant::dequant_fp8_block(
            crate::quant::Fp8W {
                packed: w,
                scale: &scale,
                block,
            },
            [o_dim, i_dim],
        ))
    }
}

#[cfg(test)]
mod tests;
mod view;
pub use view::{widen_bf16, widen_e8m0};
