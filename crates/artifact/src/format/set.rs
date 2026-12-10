//! Opening a routed-expert set for DECODE: one O_DIRECT fd per layer, confronted with the
//! dims the caller believes in, and the read specs the streamer turns into NVMe DMA.
//!
//! The read half of what [`super::layer`] writes. Everything here is a check made once at
//! open, because at decode the bytes go from NVMe straight into a pool slot and the host
//! never looks at them — a set opened against a transposed `(expert_in, moe_inter)` streams
//! the wrong bytes for the rest of the run and nothing downstream can tell.
//!
//! [`f4_source`] and [`f4_layer_range`] are here rather than with the rest of
//! `manifest.json` ([`super::meta`]) because the range is not provenance: it is the input to
//! the [`SetDims`] two lines below, the loader's ONLY source for which layers exist, and a
//! `0..num_hidden_layers` guess is precisely wrong for the partial artifact it describes.
//! The producer travels with it for the reason its own doc gives — the two shapes must
//! agree, and one function between them is the cheapest way to guarantee that.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::os::fd::{AsRawFd, RawFd};

use super::header::{EXPERT_HEADER_BYTES, ExpertHeader, LayerDims, RoutedFmt};
use crate::quant::{VQ_DIM, VQ_K};

/// The dimensions an expert set is opened against. `n_layers` is EXCLUSIVE and is the
/// CALLER's bound, not the artifact's — the pin opens one layer past `cfg.n_layers` when
/// the MTP head has an expert file, and the V4 pin bounds it by the artifact's own
/// `f4_source` range ([`super::meta::f4_layer_range`]) rather than by `num_hidden_layers`.
///
/// A struct rather than five positional `usize`s, because nothing about a transposed
/// `(expert_in, moe_inter)` fails a check: the set opens, every length matches, and it streams
/// the wrong bytes. Five bare `usize`s in a row is the argument list that gets transposed.
#[derive(Clone, Copy)]
pub struct SetDims {
    /// First layer with a file, and one past the last — [`SetDims::new`] takes them as the
    /// `Range` they are and splits them here only to keep `SetDims` `Copy`. GLM's starts
    /// after the dense prefix and may run one past `cfg.n_layers` for the MTP head; V4's is
    /// the artifact's own `f4_source` range ([`super::meta::f4_layer_range`]), and V4 has no dense
    /// layers at all.
    pub first_layer: usize,
    pub n_layers: usize,
    pub n_experts: usize,
    pub expert_in: usize,
    pub moe_inter: usize,
}

impl SetDims {
    /// Build from the layer range and the expert-block dims.
    ///
    /// Positional, against the "named fields make a transposition visible" argument above —
    /// and the callers pass `cfg.hidden` for `expert_in` (`pin.rs`, `tests/f4_loading.rs`),
    /// correct for GLM and V4, where the two widths are one number. A K3 site written
    /// `SetDims::new(range, cfg.n_experts, cfg.hidden, cfg.moe_inter)` is exactly the
    /// substitution this struct exists to prevent, and nothing at the call site flags it.
    pub fn new(
        layers: std::ops::Range<usize>,
        n_experts: usize,
        expert_in: usize,
        moe_inter: usize,
    ) -> Self {
        Self {
            first_layer: layers.start,
            n_layers: layers.end,
            n_experts,
            expert_in,
            moe_inter,
        }
    }
}

/// The per-layer expert files, opened O_DIRECT — one type for every routed format
/// ([`RoutedFmt`]). Routed experts (`0..n_experts`) stream via [`ExpertSet::read_spec`];
/// where the format carries a shared block (`.vq3`/`.i4`, block `n_experts`) it is read
/// once for resident placement via [`ExpertSet::shared_block`]. An `.i4` block is
/// gate‖gate_scale‖up‖up_scale‖down‖down_scale; an `.f4` or `.mxfp8` block is w1‖w1_scale‖
/// w3‖w3_scale‖w2‖w2_scale, the same gate/up/down slot order (see
/// [`super::expert::F4Expert::spans`]). The two one-byte-scale formats differ only in the
/// packed span (`o·i/2` nibbles against `o·i` e4m3 bytes), which is why one descriptor type
/// (`MoeF4Situ`, six `*const u8`) serves both and the MAGIC says which.
pub struct ExpertSet {
    files: Vec<std::fs::File>, // O_DIRECT, index = layer - first_layer
    first_layer: usize,
    n_layers: usize,
    n_experts: usize,
    stride: usize,
    expert_bytes: usize,
    hbytes: usize, // block 0 starts at hbytes (aligned): VQ_ALIGN for .vq3/.f4, 0 for .i4
    /// Carried from [`RoutedFmt::has_shared`] so [`Self::shared_block`] and the length
    /// check in [`Self::open_routed`] can never disagree about whether block `n_experts`
    /// exists.
    has_shared: bool,
    /// Which format these blocks are, and where its six projections sit inside one — both
    /// resolved at open, from the same [`RoutedFmt`] that sized the file, so a tier cannot
    /// be built against another format's layout ([`RoutedFmt::slot_offsets`]).
    fmt: RoutedFmt,
    slot_offsets: [usize; 6],
}

impl ExpertSet {
    /// Open the routed expert set in one format. See [`RoutedFmt`] — extension,
    /// block-start offset, header magic, block count and block geometry are all read
    /// from it.
    ///
    /// ONE opener rather than one per format, because those are the entire difference and
    /// the pin chooses between them at RUNTIME — separate entry points meant writing the
    /// identical dimension list once each, and nothing about a transposed
    /// `(expert_in, moe_inter)` fails a length check: every set opens and streams the wrong
    /// bytes.
    pub fn open_routed(dir: &str, fmt: RoutedFmt, d: SetDims) -> Result<Self> {
        let SetDims {
            first_layer,
            n_layers,
            n_experts,
            expert_in,
            moe_inter,
        } = d;
        // Refused rather than left to underflow: `n_layers - first_layer` below is a
        // `usize` subtraction, so an inverted range panicked inside `Vec::with_capacity`
        // instead of naming the range. `SetDims` splits the `Range` into two fields to stay
        // `Copy`, and nothing on the way in rejects an inverted one.
        ensure!(
            first_layer <= n_layers,
            "layer range [{first_layer}, {n_layers}) is inverted"
        );
        let (stride, expert_bytes) = fmt.geometry(expert_in, moe_inter);
        let mut files = Vec::with_capacity(n_layers - first_layer);
        for layer in first_layer..n_layers {
            files.push(open_layer(
                dir,
                fmt,
                LayerDims {
                    layer,
                    n_experts,
                    expert_in,
                    moe_inter,
                    stride,
                },
            )?);
        }
        Ok(Self {
            files,
            first_layer,
            n_layers,
            n_experts,
            stride,
            expert_bytes,
            hbytes: fmt.hbytes(),
            has_shared: fmt.has_shared(),
            fmt,
            slot_offsets: fmt.slot_offsets(expert_in, moe_inter),
        })
    }

    /// Which routed format this set holds.
    pub fn fmt(&self) -> RoutedFmt {
        self.fmt
    }

    /// The six projection offsets inside one of this set's expert blocks
    /// ([`RoutedFmt::slot_offsets`]).
    pub fn slot_offsets(&self) -> [usize; 6] {
        self.slot_offsets
    }

    /// The layer range this set holds, absolute ids, end-exclusive.
    pub fn layers(&self) -> std::ops::Range<usize> {
        self.first_layer..self.n_layers
    }

    /// Routed experts per layer. Excludes the shared block where the format has one.
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    /// The int3-VQ set, for a caller whose format is not a runtime choice —
    /// `tests/artifact.rs` opens the shipped `.vq3` this way. The engine's own format IS a
    /// runtime choice, so it goes through [`ExpertSet::open_routed`] directly.
    ///
    /// Took the six dimensions loose until 2026-08-15, when the list was replaced by the
    /// [`SetDims`] it was building anyway. Naming each dimension at the call site is what
    /// [`SetDims::new`] is for and it still reads the same there; restating the list a second
    /// time here bought nothing and made this the longest argument list in the file.
    pub fn open_vq3(dir: &str, d: SetDims) -> Result<Self> {
        Self::open_routed(dir, RoutedFmt::Vq3, d)
    }

    /// Cold-read spec for a routed expert: `(fd, begin, useful_len)`, `begin` aligned.
    ///
    /// **Known-thin coverage on the GLM side, recorded 2026-08-05 and deliberately not
    /// fixed here.** `begin` is a function of the EXPERT only, so the layer→file mapping
    /// `files[layer - first_layer]` is observable solely through which fd comes back — and
    /// `tests/artifact.rs` calls `read_spec(dense_layers, 0)` and nothing else, so a wrong
    /// mapping survives it. `tests/f4_loading.rs`'s non-zero-start case is the one test that
    /// pins this, by resolving each fd through `/proc/self/fd` and asserting the FILENAME.
    /// That instrument was arrived at the hard way: two injected wrong mappings passed a
    /// distinct-fds check and an offset check first, because `layer % files.len()` is
    /// *identical* to `layer - first_layer` for a 3-layer artifact. Widening it to the GLM
    /// set is a GLM-side change and belongs to whoever owns `tests/artifact.rs`.
    pub fn read_spec(&self, layer: usize, expert: usize) -> Result<(RawFd, usize, usize)> {
        ensure!(
            (self.first_layer..self.n_layers).contains(&layer),
            "layer {layer} out of MoE range"
        );
        ensure!(
            expert < self.n_experts,
            "expert {expert} >= {}",
            self.n_experts
        );
        let fd = self.files[layer - self.first_layer].as_raw_fd();
        Ok((fd, self.hbytes + expert * self.stride, self.expert_bytes))
    }

    /// Read the shared expert's block (index `n_experts`) for resident placement, via a
    /// one-time buffered aligned pread.
    ///
    /// Refuses on a format that has no such block. That refusal is **not** redundant with
    /// the EOF the read would otherwise hit: an `.f4` ends at exactly
    /// `hbytes + n_experts·stride`, so `read_exact_at` there fails only by the accident of
    /// the file stopping where it does — an `.f4` with any trailing bytes would return
    /// garbage and call it a shared expert. The check is on the FORMAT, which is the fact.
    pub fn shared_block(&self, layer: usize) -> Result<Vec<u8>> {
        use std::os::unix::fs::FileExt;
        ensure!(
            self.has_shared,
            "this expert set has no shared block: it holds {} routed experts and stops \
             there. The `.{}` format's shared expert, where the model has one at all, is a \
             resident tensor — in `resident.safetensors`, not in the layer file",
            self.n_experts,
            self.fmt.ext()
        );
        ensure!(
            (self.first_layer..self.n_layers).contains(&layer),
            "layer {layer} out of MoE range"
        );
        let off = self.hbytes + self.n_experts * self.stride;
        // O_DIRECT needs aligned buffer+offset+len; read the full aligned stride.
        let f = &self.files[layer - self.first_layer];
        let mut aligned = vec![0u8; self.stride];
        f.read_exact_at(&mut aligned, off as u64)
            .with_context(|| format!("read shared block layer {layer}"))?;
        aligned.truncate(self.expert_bytes);
        Ok(aligned)
    }

    pub fn expert_slot(&self) -> usize {
        self.stride
    }
}

/// Open one layer file O_DIRECT and confront it with `want`: its LENGTH first, then — where
/// the format carries one ([`RoutedFmt::magic`]) — its 40-byte header.
fn open_layer(dir: &str, fmt: RoutedFmt, want: LayerDims) -> Result<std::fs::File> {
    let (layer, ext) = (want.layer, fmt.ext());
    let path = format!("{dir}/L{layer:02}.{ext}");
    let f = open_direct(&path).with_context(|| format!("open {path}"))?;
    let len = f.metadata()?.len() as usize;
    // Routed blocks, plus the shared one only where the format has one. Both terms come
    // from `fmt`, so the block count and `shared_block`'s refusal cannot disagree.
    let bytes = fmt.hbytes() + (want.n_experts + usize::from(fmt.has_shared())) * want.stride;
    ensure!(len == bytes, "{path}: {len} bytes, expected {bytes}");
    if fmt.magic().is_some() {
        check_layer_header(&path, fmt, want)?;
    }
    Ok(f)
}

/// Parse a layer file's 40-byte header and confront it with the dims the set is being opened
/// against. Headerless `.i4` never reaches here — see [`open_layer`].
fn check_layer_header(path: &str, fmt: RoutedFmt, want: LayerDims) -> Result<()> {
    // Header via a separate BUFFERED fd — the O_DIRECT one belongs to the streamer, and 40
    // bytes at offset 0 is neither length- nor buffer-aligned.
    //
    // Read EXACTLY the header. This was `std::fs::read(path)`, which pulls the WHOLE layer
    // file through the page cache to look at 40 bytes of it — and the cost was not small.
    // **Measured on the GLM arm 2026-08-05**, both binaries built before either ran and the
    // two alternated three times with no `cargo build` between them
    // (`tests/artifact.rs::artifact_reads_back` over `/var/db/rivoli/glm52-vq3-full`, 76
    // `.vq3` layers, medians):
    //
    //     std::fs::read   180.1 s   298.49 GB read from the block device
    //     40-byte pread     0.038 s   0.48 MB
    //
    // ~4700x, and it is startup on EVERY run — a one-time cost amortizes against nothing. V4
    // pays the same shape at 43 x 3,422,556,160 = 147 GB. A pre-existing defect in shipped
    // GLM code that the `.f4` reader walked into, not one `.f4` introduced.
    let mut raw = [0u8; EXPERT_HEADER_BYTES];
    let mut hf =
        std::fs::File::open(path).with_context(|| format!("open {path} for its header"))?;
    std::io::Read::read_exact(&mut hf, &mut raw).with_context(|| format!("read {path} header"))?;
    let h = ExpertHeader::from_bytes(&raw, fmt)?;
    let LayerDims {
        layer,
        n_experts,
        expert_in,
        moe_inter,
        stride,
    } = want;
    // `stride` is checked too, and it was not before. The converter writes the value it
    // INDEXED BLOCKS WITH (`ExpertHeader::new`'s doc says why it is passed rather than
    // re-derived) while `RoutedFmt::geometry` re-derives it here — so without this conjunct
    // the header's one non-redundant field had no reader, and a writer whose stride disagreed
    // with this build's would pass every check on a file of the right total length.
    ensure!(
        h.layer as usize == layer
            && h.n_experts as usize == n_experts
            && h.expert_in as usize == expert_in
            && h.moe_inter as usize == moe_inter
            && h.stride as usize == stride,
        // `expert_in (hidden_size)` rather than bare `expert_in`: whoever reads this
        // is holding a config.json and an artifact, and `expert_in` is a name that
        // appears in neither. For GLM and V4 the value IS `hidden_size`; on K3 it
        // is `routed_expert_hidden_size`, which is why both are named.
        "{path}: header (layer {} experts {} expert_in {} moe_inter {} stride {}) \
         disagrees with config (layer {layer} experts {n_experts} \
         expert_in [hidden_size / routed_expert_hidden_size] {expert_in} \
         moe_inter [moe_intermediate_size] {moe_inter} stride {stride})",
        h.layer,
        h.n_experts,
        h.expert_in,
        h.moe_inter,
        h.stride
    );
    Ok(())
}

/// Open a file O_DIRECT (page-cache-bypassing NVMe DMA).
fn open_direct(path: &str) -> Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    Ok(std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)?)
}

/// Load the 3 per-projection codebooks from `<dir>/codebooks.f32` (gate, up, down),
/// each `VQ_K·VQ_DIM` f32, concatenated in that order.
pub fn load_codebooks(dir: &str) -> Result<[Vec<f32>; 3]> {
    let raw = crate::quant::read_f32(&std::fs::read(format!("{dir}/codebooks.f32"))?);
    ensure!(
        raw.len() == 3 * VQ_K * VQ_DIM,
        "codebooks.f32: {} f32, expected {}",
        raw.len(),
        3 * VQ_K * VQ_DIM
    );
    let n = VQ_K * VQ_DIM;
    Ok([
        raw[..n].to_vec(),
        raw[n..2 * n].to_vec(),
        raw[2 * n..].to_vec(),
    ])
}

/// The `f4_source` provenance block, written by every `.f4` converter (`convert_v4`,
/// `convert_k3` and — since 2026-11-25 — `convert_inkling`/`convert_inkling_small`) and read
/// by [`f4_layer_range`].
///
/// **Deliberately adjacent to its only reader.** `layers` is not decoration — `f4_layer_range` is
/// the loader's sole source for which layers an artifact holds, and treats the block's absence as
/// a hard error — so the producer and the consumer of this shape must agree, and the cheapest way
/// to guarantee that is one function between them. Factored 2026-08-11, when `convert_k3` became
/// the second producer; before that `convert_k3` omitted the block entirely and every artifact it
/// wrote was unopenable.
///
/// `tool` and `chain` are for a human reading a manifest six months later — two `.f4` sets built
/// from different checkpoints are byte-indistinguishable on disk. `src` is the checkpoint path.
///
/// `chain` is a literal at each producer rather than something a converter passes, because the
/// `.f4` REPACKERS' sources are the SAME encoding — OCP MX e2m1 nibbles with e8m0 group scales —
/// so both really are `fp4 -> fp4`, and `tool` already says which converter ran. (It became a
/// parameter of [`source_block`] only when `.mxfp8` joined, whose chain is `fp8->fp8`; the
/// per-format literal stayed.)
///
/// **CORRECTED 2026-11-25: two producers QUANTIZE, and both overwrite `chain`.** `--f4` on
/// `convert_inkling` (Mini's NVFP4/MXFP8 experts) and on `convert_inkling_small` (Small's
/// MXFP8 experts) route bf16/decoded weights through `quant::quantize_f4_row`, so their chain
/// is a measured lossy one rather than `fp4 -> fp4` — an artifact whose provenance claims a
/// bit-exact repack it did not perform is worse than one that says nothing. Same mechanism the
/// `.mxfp8` block's doc records for `convert_inkling --mxfp8`: the converter stamps its own
/// chain beside this block instead of widening this function for one caller's distinction.
pub fn f4_source(tool: &str, src_dir: &str, layers: std::ops::Range<usize>) -> serde_json::Value {
    source_block((tool, "fp4->fp4 (repack)"), src_dir.as_ref(), layers)
}

/// The `mxfp8_source` block — Inkling-2-Small's counterpart of [`f4_source`], written by
/// `convert_inkling_small` and read by [`mxfp8_layer_range`].
///
/// Same shape, same reasoning, same adjacency to its reader: `layers` is the loader's sole
/// source for which layers the artifact holds, and a Small convert is routinely PARTIAL —
/// the 619 GB checkpoint arrives 48 shards at a time and `--from`/`--to` exists precisely so
/// layer files can be built while the rest is still downloading.
///
/// `chain` is `fp8->fp8 (repack)` and a literal for [`f4_source`]'s reason: the source bytes
/// ARE MXFP8 (one e4m3 value per weight, one ue8m0 byte per 32 along the input dim — the
/// header shapes agree with the root config's `[1, 32]`, not with the `hf_quant_config`
/// group's declared `[32, 32]`), so nothing is fit or re-rounded on the way in.
///
/// **`convert_inkling --mxfp8` is the second producer and it OVERWRITES `chain`.** Inkling 2
/// Mini is mixed: layers 20..24 are already MXFP8 (the literal above is true for them) while
/// layers 0..20 are NVFP4 and are re-encoded — a per-artifact fact the one-string-per-format
/// literal cannot carry, so the converter stamps its own chain beside this block rather than
/// widening this function's signature for a distinction only one caller needs.
pub fn mxfp8_source(
    tool: &str,
    src_dir: &str,
    layers: std::ops::Range<usize>,
) -> serde_json::Value {
    source_block((tool, "fp8->fp8 (repack)"), src_dir.as_ref(), layers)
}

/// The `nvfp4_source` block — Inkling 2 Mini's vendor NVFP4 layers stored verbatim
/// (`convert_inkling --nvfp4`). Never the whole artifact: Mini's last four layers ship at MXFP8,
/// so this block always travels with an `mxfp8_source` or `f4_source` covering the rest, and
/// [`routed_layer_plan`] is what holds the two to tiling the layers exactly.
pub fn nvfp4_source(tool: &str, src: &str, layers: std::ops::Range<usize>) -> serde_json::Value {
    source_block((tool, NVFP4_CHAIN), src.as_ref(), layers)
}

/// The `nvfp4_source` chain: a row permutation and a tail, nothing fit or re-rounded.
const NVFP4_CHAIN: &str = "nvfp4->nvfp4 (repack: w13 rows de-interleaved, amax/denominator tail)";

/// The `qwen_source` block `convert_qwen` stamps. No engine loader reads it — that converter's
/// layer files are its own format — so it is provenance, kept in [`source_block`]'s shape so a
/// reader of any rivoli manifest finds the same four keys; `convert_qwen` adds a fifth, the source
/// `fingerprint` its own resume reads back before reusing a file. The experts are copied verbatim and
/// only the BF16 scale grids are widened, which is what the chain says.
pub fn qwen_source(src: &str, layers: std::ops::Range<usize>) -> serde_json::Value {
    source_block(
        (
            "convert_qwen",
            "fp8->fp8 (copy; bf16 scale grids widened to f32)",
        ),
        src.as_ref(),
        layers,
    )
}

/// The layer range a converter's `--from`/`--to` asked for, inside `allowed` — the layers this
/// model has that the converter can write, which starts above 0 when a dense prefix carries no
/// experts. `to` defaults to the end of `allowed`.
///
/// **Refused, not clamped:** `--to 999` silently converting every layer would look like it did
/// what was asked. One message for every converter, because the range is the same question in
/// each and `qwen_convert.rs` pins this wording whole.
pub fn requested_layers(
    from: usize,
    to: Option<usize>,
    allowed: std::ops::Range<usize>,
) -> Result<std::ops::Range<usize>> {
    let to = to.unwrap_or(allowed.end);
    ensure!(
        allowed.start <= from && from < to && to <= allowed.end,
        "layer range [{from}, {to}) is not inside this model's [{}, {})",
        allowed.start,
        allowed.end
    );
    Ok(from..to)
}

/// One `<fmt>_source` provenance block. The PRODUCER half of the shape [`source_layer_range`]
/// consumes, one function between them so the two cannot disagree — the property that made
/// [`f4_source`] worth factoring when `convert_k3` became the second `.f4` producer
/// (2026-08-11), and that paid for itself again when `.mxfp8` became the third format.
fn source_block(
    (tool, chain): (&str, &str),
    src_dir: &std::path::Path,
    layers: std::ops::Range<usize>,
) -> serde_json::Value {
    serde_json::json!({
        "tool": tool,
        "chain": chain,
        "src": src_dir,
        "layers": [layers.start, layers.end],
    })
}

/// The layer range an `.f4` artifact actually HOLDS, from `manifest.json`'s `f4_source`,
/// confronted with the model's own layer count.
///
/// **Read, never inferred from `num_hidden_layers`.** `convert_v4` deliberately does not
/// rewrite that field — its comment says why: every per-layer table in a V4 config
/// (`compress_ratios`, `num_hash_layers`) is indexed by the REAL layer id, so a 3-layer
/// artifact that renumbered itself as a 3-layer MODEL would mis-key all of them. A partial
/// artifact of a 43-layer model is therefore normal, and `/var/db/rivoli/v4-f4-l0-2` is
/// exactly that. Without this the loader walks to layer 3 and dies with
/// "tensor layers.3.attn_norm.weight not found", which reads like a corrupt checkpoint
/// rather than a partial artifact — the failure `convert_v4`'s own resident-set comment
/// predicts.
///
/// Absent or malformed is an ERROR, unlike [`I4Source::load`]'s `Ok(None)`: `.i4`
/// provenance diagnoses an artifact that loads either way, while this is the loader's only
/// source for **which layers exist**, and `0..n_layers` is precisely the wrong guess for
/// the partial artifact the field exists to describe. `to > n_layers` is a manifest whose
/// two halves were written by different runs; `from >= to` is an artifact holding nothing.
///
/// One function rather than a type with a `load` and a `range`: the two were only ever
/// called together, in that order, and the pair's only other caller was a test.
pub fn f4_layer_range(dir: &str, n_layers: usize) -> Result<std::ops::Range<usize>> {
    // EVERY converter that produces `.f4` is named, because the message is the first thing a
    // reader sees and "not a convert_v4 artifact" in front of a Kimi-K3 directory sends them
    // looking for the wrong bug. `convert_k3` shipped without this stamp for exactly one
    // commit, and this is the error it produced; the two Inkling members joined 2026-11-25,
    // when `--f4` became the format's first QUANTIZING producer.
    source_layer_range(
        std::path::Path::new(dir),
        (
            "f4_source",
            "convert_v4, convert_v41, convert_k3, convert_inkling, or convert_inkling_small",
        ),
        n_layers,
    )
}

/// Whether `dir` is an `.mxfp8` artifact at all — a cheap sniff the loader makes BEFORE it
/// commits to a backend, not a validation.
///
/// The question asked is exactly one: does `<dir>/manifest.json` parse and carry a top-level
/// `mxfp8_source` key? An absent manifest, an unreadable one and malformed JSON all answer
/// `false`, and the two wrong answers are deliberately not symmetric. A `false` sends the
/// loader down the bf16 container, which either loads (a Mini artifact built without
/// `--mxfp8`) or fails naming the tensor that is missing; a `true` on a directory that is
/// something else would commit the loader to layer files that are not there. Every real check
/// — the key's `layers`, the dims, each layer file's length and header — stays with
/// [`mxfp8_layer_range`] and [`ExpertSet::open_routed`], where a wrong answer is worth its cost.
///
/// One file read, once per engine open — `manifest.json` and nothing else.
pub fn has_mxfp8_source(dir: &str) -> bool {
    has_source_key(dir, "mxfp8_source")
}

/// Whether `dir` is an `.f4` artifact at all — the sniff the loader makes before it commits to
/// the FP4 backend, and the exact counterpart of [`has_mxfp8_source`].
///
/// The question asked is one: does `<dir>/manifest.json` parse and carry a top-level
/// `f4_source` key? The two formats are the same container at the same block size and differ
/// only in the packed width, so a sniff that asked anything less specific would commit the
/// loader to `.f4` layer files in a `.mxfp8` directory (or the reverse). As with `.mxfp8`, a
/// `false` is the safe answer: it sends the loader down the bf16 container, which either loads
/// or names the tensor that is missing, while every real check — the key's `layers`, the dims,
/// each layer file's length and header — stays with [`f4_layer_range`] and
/// [`ExpertSet::open_routed`].
pub fn has_f4_source(dir: &str) -> bool {
    has_source_key(dir, "f4_source")
}

/// Whether `dir` carries Inkling 2 Mini's native NVFP4 layers — the loader asks this FIRST,
/// because such an artifact also carries the `mxfp8_source` or `f4_source` block for its last
/// layers and would otherwise be taken for a single-format one.
pub fn has_nvfp4_source(dir: &str) -> bool {
    has_source_key(dir, "nvfp4_source")
}

/// The routed formats an artifact holds and the layers each covers, in layer order — read from
/// every `<fmt>_source` block present and held to TILING `0..n_layers` exactly (gate g2 of
/// `docs/investigations/inkling-nvfp4.md`).
///
/// A single-format artifact answers one entry over every layer. A gap would leave a layer with
/// no expert file (decode reads past the pool's table), and an overlap would be two runs'
/// half-built containers both claiming a layer; both are refused with the ranges named. Each
/// layer file's own header magic is checked at [`ExpertSet::open_routed`], so a block whose files
/// are another format's is refused there.
pub fn routed_layer_plan(
    dir: &str,
    n_layers: usize,
) -> Result<Vec<(RoutedFmt, std::ops::Range<usize>)>> {
    let path = std::path::Path::new(dir).join("manifest.json");
    let raw = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let v: serde_json::Value =
        serde_json::from_slice(&raw).with_context(|| format!("parse {}", path.display()))?;
    plan_of(&v, n_layers).with_context(|| format!("{}", path.display()))
}

/// [`routed_layer_plan`] over an already-parsed manifest.
fn plan_of(
    v: &serde_json::Value,
    n_layers: usize,
) -> Result<Vec<(RoutedFmt, std::ops::Range<usize>)>> {
    let mut plan = Vec::new();
    for fmt in [RoutedFmt::Nvfp4, RoutedFmt::MxFp8, RoutedFmt::F4] {
        let key = format!("{}_source", fmt.ext());
        if let Some(block) = v.get(&key) {
            let [from, to]: [usize; 2] = serde_json::from_value(block["layers"].clone())
                .with_context(|| format!("{key}.layers malformed"))?;
            ensure!(from < to, "{key}.layers [{from}, {to}) is empty");
            plan.push((fmt, from..to));
        }
    }
    ensure!(!plan.is_empty(), "no routed `<fmt>_source` block");
    plan.sort_by_key(|(_, r)| r.start);
    let mut next = 0;
    for (fmt, r) in &plan {
        ensure!(
            r.start == next,
            "the .{} block starts at layer {} where layer {next} was expected: the routed blocks \
             must tile [0, {n_layers}) with no gap or overlap ({plan:?})",
            fmt.ext(),
            r.start
        );
        next = r.end;
    }
    ensure!(
        next == n_layers,
        "the routed blocks end at layer {next}, not num_hidden_layers={n_layers} ({plan:?})"
    );
    Ok(plan)
}

/// Whether `<dir>/manifest.json` parses and carries a top-level `key` block — the one statement
/// [`has_mxfp8_source`] and [`has_f4_source`] both make, written once because the two formats
/// are told apart by the KEY alone and a second copy is how one of them gets a fix the other
/// does not.
///
/// An absent manifest, an unreadable one and malformed JSON all answer `false`.
fn has_source_key(dir: &str, key: &str) -> bool {
    let path = std::path::Path::new(dir).join("manifest.json");
    let Ok(raw) = std::fs::read(&path) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&raw).is_ok_and(|v| v.get(key).is_some())
}

/// The layer range an `.mxfp8` artifact holds, from `manifest.json`'s `mxfp8_source`.
///
/// [`f4_layer_range`]'s doc is the whole argument and it applies verbatim: read, never
/// inferred from `num_hidden_layers`, because a partial artifact of a 48-layer model is
/// normal — the Small checkpoint arrives 48 shards at a time and the converter exists to turn
/// them into layers as they land. Absent or malformed is an ERROR: this is the loader's only
/// source for which layers exist, and `0..48` is precisely the wrong guess for the artifact
/// the field describes.
///
/// Two producers are named, because [`mxfp8_source`] has two callers since 2026-11-25:
/// `convert_inkling_small` (every layer repacked) and `convert_inkling --mxfp8` (Mini's 20
/// NVFP4 layers quantized, its four native layers repacked).
pub fn mxfp8_layer_range(dir: &str, n_layers: usize) -> Result<std::ops::Range<usize>> {
    source_layer_range(
        std::path::Path::new(dir),
        (
            "mxfp8_source",
            "convert_inkling_small or convert_inkling --mxfp8",
        ),
        n_layers,
    )
}

/// Read `<key>.layers` out of `dir`'s `manifest.json` and confront it with the model's own
/// layer count.
///
/// The `<key>` and the producer names are parameters rather than two hand-written copies of
/// this walk, which is what the second format would have cost: the READ side of a provenance
/// block and its WRITE side ([`source_block`]) are one shape, and a copy is how one of them
/// gets a fix the other does not. Every `.f4`/`.mxfp8` artifact in existence was opened
/// through this function.
fn source_layer_range(
    dir: &std::path::Path,
    (key, producers): (&str, &str),
    n_layers: usize,
) -> Result<std::ops::Range<usize>> {
    /// Just the field the loader needs. `tool`/`chain`/`src` are provenance for a human;
    /// a field with no reader is how [`I4Source::group`] nearly became decoration.
    #[derive(Deserialize)]
    struct Source {
        layers: [usize; 2],
    }

    let path = dir.join("manifest.json");
    let path = path.display();
    let raw = std::fs::read(dir.join("manifest.json")).with_context(|| format!("read {path}"))?;
    let mut v: serde_json::Value =
        serde_json::from_slice(&raw).with_context(|| format!("parse {path}"))?;
    let f = v
        .get_mut(key)
        .map(serde_json::Value::take)
        .with_context(|| format!("{path} has no `{key}` — not a {producers} artifact"))?;
    let [from, to] = serde_json::from_value::<Source>(f)
        .with_context(|| format!("{path}: {key} malformed"))?
        .layers;
    ensure!(
        from < to && to <= n_layers,
        "{path}: {key}.layers [{from}, {to}) is not a non-empty range inside \
         [0, num_hidden_layers={n_layers})"
    );
    Ok(from..to)
}

#[cfg(test)]
mod tests {
    // One `manifest.json` per case, written to disk: the subject is a sniff over real JSON, so
    // a fixture that bypassed the parse would not exercise it. Crate-wide `unwrap`/`expect` are
    // `deny`; a firing one IS the report.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{RoutedFmt, has_f4_source, has_mxfp8_source, plan_of, requested_layers};

    /// Every edge of the range check: the default end, both floors, the empty range and the
    /// overshoot — each refusal naming the range it was asked for.
    #[test]
    fn a_requested_layer_range_is_refused_outside_the_model_never_clamped() {
        assert_eq!(requested_layers(0, None, 0..4).unwrap(), 0..4);
        assert_eq!(requested_layers(1, Some(3), 1..4).unwrap(), 1..3);
        for (from, to, want) in [
            (0, None, "[0, 4) is not inside this model's [1, 4)"),
            (3, Some(3), "[3, 3)"),
            (1, Some(5), "[1, 5)"),
        ] {
            let err = requested_layers(from, to, 1..4).unwrap_err().to_string();
            assert!(err.contains(want), "{err}");
        }
    }

    /// **g2: the routed blocks tile the layers exactly.** The native Mini plan and a single-format
    /// plan are accepted in layer order; a gap, an overlap, a short tiling and an empty manifest
    /// are each refused — every red here is a manifest a converter could plausibly write.
    #[test]
    fn the_routed_blocks_must_tile_every_layer() {
        let plan = |s: &str| plan_of(&serde_json::from_str(s).unwrap(), 24);
        let native =
            r#"{"mxfp8_source": {"layers": [20, 24]}, "nvfp4_source": {"layers": [0, 20]}}"#;
        assert_eq!(
            plan(native).unwrap(),
            vec![(RoutedFmt::Nvfp4, 0..20), (RoutedFmt::MxFp8, 20..24)]
        );
        assert_eq!(
            plan(r#"{"f4_source": {"layers": [0, 24]}}"#).unwrap(),
            vec![(RoutedFmt::F4, 0..24)]
        );
        for (bad, why) in [
            (
                r#"{"nvfp4_source": {"layers": [0, 19]}, "mxfp8_source": {"layers": [20, 24]}}"#,
                "starts at layer 20",
            ),
            (
                r#"{"nvfp4_source": {"layers": [0, 21]}, "mxfp8_source": {"layers": [20, 24]}}"#,
                "starts at layer 20",
            ),
            (
                r#"{"nvfp4_source": {"layers": [0, 20]}}"#,
                "end at layer 20",
            ),
            (
                r#"{"nvfp4_source": {"layers": [0, 24]}, "f4_source": {"layers": [0, 24]}}"#,
                "starts at layer 0",
            ),
            ("{}", "no routed"),
        ] {
            let err = format!("{:#}", plan(bad).unwrap_err());
            assert!(err.contains(why), "{bad}: {err}");
        }
    }

    /// **The two formats are told apart by the manifest KEY alone** — same block size, same
    /// scale encoding, different packed width — so an artifact of one must never answer `true`
    /// to the other's sniff. A missing, empty or malformed manifest answers `false` to both:
    /// the loader then falls back to the bf16 container, which either loads or names the
    /// tensor that is missing, while a false `true` would commit it to layer files that are
    /// not there.
    #[test]
    fn the_source_key_alone_tells_f4_from_mxfp8() {
        let dir = std::env::temp_dir().join("rivoli_has_source_key");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dir = dir.to_string_lossy().to_string();
        let write = |body: &str| std::fs::write(format!("{dir}/manifest.json"), body).unwrap();

        write(r#"{"f4_source": {"layers": [0, 3]}}"#);
        assert!(has_f4_source(&dir));
        assert!(
            !has_mxfp8_source(&dir),
            "an .f4 manifest answered the .mxfp8 sniff"
        );

        write(r#"{"mxfp8_source": {"layers": [0, 3]}}"#);
        assert!(has_mxfp8_source(&dir));
        assert!(
            !has_f4_source(&dir),
            "a .mxfp8 manifest answered the .f4 sniff"
        );

        for body in ["{}", "not json"] {
            write(body);
            assert!(
                !has_f4_source(&dir) && !has_mxfp8_source(&dir),
                "`{body}` was taken for a routed artifact"
            );
        }
        std::fs::remove_file(format!("{dir}/manifest.json")).unwrap();
        assert!(!has_f4_source(&dir) && !has_mxfp8_source(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
