//! **Gate g1 on the real native artifact** (`docs/investigations/inkling-nvfp4.md`, N1): the bytes
//! `convert_inkling --nvfp4` wrote ARE the vendor's bytes.
//!
//! - Every `.nvfp4` layer: each of its eight vendor tensors is hashed back out of the 128 blocks
//!   (`Nvfp4Layout::census_mismatches`, fnv1a64 over the whole tensor) and compared with the
//!   shard's own tensor — a hash, never a decode, so it holds even where a decoder is wrong. The
//!   red proofs of the comparison (a flipped scale byte, gate/up in the wrong parity, swapped amax
//!   tails, a disagreeing denominator) are standing fixtures in
//!   `crates/artifact/tests/nvfp4_container.rs`.
//! - Every `.mxfp8` layer: byte identity with the shard by `Mxfp8Layer`'s verify-only pass.
//! - The map's meaning on real bytes: layer 0 expert 0's block spans, decoded by the S2-gated
//!   `Nvfp4`, equal the vendor projections decoded and de-interleaved — what the hash cannot see.
//!
//! The layer split is read from the manifest through `routed_layer_plan`, the loader's own reader
//! (gate g2). Skips unless both the artifact and the shard are present; `RIVOLI_INKLING_REQUIRED`
//! makes their absence a failure.
//!
//! It also carries **S0 of `native-fp4-census.md`**: Small's own source checkpoint is censused
//! against that document's §1 table — 40 NVFP4 layers (0–39), 8 MXFP8 layers (40–47), every
//! dtype and shape — with the same skip policy on `SMALL_SRC`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::format::{
    Dtype, LayerInputs, LayerShape, Mxfp8Layer, RoutedFmt, Safetensors, mxfp8_expert_prefix,
    routed_layer_plan,
};
use rivoli_artifact::inkling_draws::{MINI_NVFP4, SMALL_NVFP4, SMALL_SRC, open_mini_shard};
use rivoli_artifact::quant::{
    NVFP4_TENSORS, Nvfp4Layout, VQ_ALIGN, check_e4m3_scales, nvfp4_expert_bytes,
    nvfp4_expert_stride,
};

const ART: &str = "/var/db/rivoli/inkling-2-mini-nvfp4-art";
const N_LAYERS: usize = 24;
const N_EXPERTS: usize = 128;
const L: Nvfp4Layout = MINI_NVFP4;

/// Small's checkpoint geometry (`config.json`, `native-fp4-census.md` §1): 48 layers, of which
/// 0–39 are NVFP4 and 40–47 MXFP8, and 384 routed experts each.
const SMALL_LAYERS: usize = 48;
const SMALL_NVFP4_LAYERS: usize = 40;
const SMALL_EXPERTS: usize = 384;

fn inputs() -> Option<Safetensors> {
    let shard = open_mini_shard().unwrap()?;
    if !present(ART, "NVFP4 census") {
        return None;
    }
    Some(shard)
}

/// The Inkling skip policy in one place: an absent path is a skip unless
/// `RIVOLI_INKLING_REQUIRED` demands the gate, in which case it is a failure.
fn present(path: &str, what: &str) -> bool {
    if std::path::Path::new(path).exists() {
        return true;
    }
    if std::env::var_os("RIVOLI_INKLING_REQUIRED").is_some() {
        panic!("{what} REQUIRED but {path} is absent");
    }
    eprintln!("skip {what}: {path} absent");
    false
}

/// Small's source through its index, restricted to the routed-expert tensors (every layer's
/// eight NVFP4 or four MXFP8 names) so no unrelated shard is opened. NONE when absent.
fn small_source() -> Option<Safetensors> {
    if !present(SMALL_SRC, "Small NVFP4 source census") {
        return None;
    }
    Some(Safetensors::open_indexed(SMALL_SRC, |name| name.contains(".mlp.experts.")).unwrap())
}

/// One tensor's dtype and exact shape — the census table's cell, checked by name.
fn cell(src: &Safetensors, name: &str, dtype: Dtype, shape: &[usize]) {
    let (_, got) = src.typed(name, dtype).unwrap();
    assert_eq!(got, shape, "{name}: shape");
}

/// §1's table for one NVFP4 layer: the eight vendor tensors, dtype and shape.
///
/// `w13` is `[E, 2·inter, hidden]` (two rows interleaved, hidden/2 packed bytes) and `w2` is
/// `[E, hidden, inter]`; scales carry one e4m3 per 16 values along the input dim.
fn nvfp4_layer(src: &Safetensors, layer: usize) {
    let (h, i, e) = (SMALL_NVFP4.hidden, SMALL_NVFP4.inter, SMALL_EXPERTS);
    let prefix = mxfp8_expert_prefix(layer);
    let cells: [(Dtype, Vec<usize>); 8] = [
        (Dtype::U8, vec![e, 2 * i, h / 2]),
        (Dtype::F8E4M3, vec![e, 2 * i, h / 16]),
        (Dtype::F32, vec![e]),
        (Dtype::F32, vec![1]),
        (Dtype::U8, vec![e, h, i / 2]),
        (Dtype::F8E4M3, vec![e, h, i / 16]),
        (Dtype::F32, vec![e]),
        (Dtype::F32, vec![1]),
    ];
    check_cells(
        src,
        &prefix,
        NVFP4_TENSORS
            .into_iter()
            .zip(cells)
            .map(|(s, (d, sh))| (s, d, sh)),
    );
}

fn check_cells(
    src: &Safetensors,
    prefix: &str,
    cells: impl IntoIterator<Item = (&'static str, Dtype, Vec<usize>)>,
) {
    for (suffix, dtype, shape) in cells {
        cell(src, &format!("{prefix}{suffix}"), dtype, &shape);
    }
}

/// §1's table for one MXFP8 layer: one e4m3 byte per weight and a ue8m0 exponent per 32.
fn mxfp8_layer(src: &Safetensors, layer: usize) {
    let (h, i, e) = (SMALL_NVFP4.hidden, SMALL_NVFP4.inter, SMALL_EXPERTS);
    let prefix = mxfp8_expert_prefix(layer);
    check_cells(
        src,
        &prefix,
        [
            ("w13_weight", Dtype::F8E4M3, vec![e, 2 * i, h]),
            ("w13_weight_scale", Dtype::U8, vec![e, 2 * i, h / 32]),
            ("w2_weight", Dtype::F8E4M3, vec![e, h, i]),
            ("w2_weight_scale", Dtype::U8, vec![e, h, i / 32]),
        ],
    );
}

/// **S0 of `native-fp4-census.md`: Small's source is the checkpoint §1 describes** — 40 NVFP4
/// layers (0–39) and 8 MXFP8 layers (40–47), `E = 384`, `hidden = 4608`, `inter = 2304`, every
/// dtype and shape as tabled. A planted dtype swap reddens the first cell that names it.
#[test]
fn the_small_source_matches_the_native_fp4_census() {
    let Some(src) = small_source() else {
        return;
    };
    for l in 0..SMALL_LAYERS {
        if l < SMALL_NVFP4_LAYERS {
            nvfp4_layer(&src, l);
        } else {
            mxfp8_layer(&src, l);
        }
    }
    // Count the split by the format's OWN signature dtype (NVFP4 stores e2m1 codes as U8, MXFP8
    // stores e4m3 weights), not by layer number: a layer converted the wrong way reddens here
    // even if the per-layer walk above used the same wrong branch on both ends.
    let of = |dtype: Dtype| {
        (0..SMALL_LAYERS)
            .filter(|&l| {
                src.typed(&format!("{}w13_weight", mxfp8_expert_prefix(l)), dtype)
                    .is_ok()
            })
            .count()
    };
    let (nv, mx) = (of(Dtype::U8), of(Dtype::F8E4M3));
    eprintln!("Small census: {nv} NVFP4 layers (0–39), {mx} MXFP8 layers (40–47)");
    assert_eq!(
        (nv, mx),
        (SMALL_NVFP4_LAYERS, SMALL_LAYERS - SMALL_NVFP4_LAYERS)
    );
}

/// The 128 blocks of one `.nvfp4` layer file, past its header.
fn blocks(layer: usize) -> (Vec<u8>, usize) {
    let raw = std::fs::read(format!("{ART}/L{layer:02}.nvfp4")).unwrap();
    let stride = nvfp4_expert_stride(L.hidden, L.inter);
    assert_eq!(
        raw.len(),
        VQ_ALIGN + N_EXPERTS * stride,
        "L{layer:02}.nvfp4 length"
    );
    (raw, stride)
}

#[test]
fn every_routed_layer_holds_the_vendor_bytes() {
    let Some(src) = inputs() else { return };
    let plan = routed_layer_plan(ART, N_LAYERS).unwrap();
    assert_eq!(
        plan.len(),
        2,
        "the native artifact is two formats: {plan:?}"
    );
    let (mut nv, mut mx) = (0, 0);
    for (fmt, layers) in plan {
        for l in layers {
            let prefix = mxfp8_expert_prefix(l);
            match fmt {
                RoutedFmt::Nvfp4 => {
                    let (raw, stride) = blocks(l);
                    let bytes = nvfp4_expert_bytes(L.hidden, L.inter);
                    let b: Vec<&[u8]> = (0..N_EXPERTS)
                        .map(|e| &raw[VQ_ALIGN + e * stride..][..bytes])
                        .collect();
                    let vendor: [&[u8]; 8] = core::array::from_fn(|t| {
                        src.raw(&format!("{prefix}{}", NVFP4_TENSORS[t])).unwrap().0
                    });
                    let bad = L.census_mismatches(&b, &vendor).unwrap();
                    assert!(
                        bad.is_empty(),
                        "L{l:02}.nvfp4 differs from the vendor in {bad:?}"
                    );
                    // Every vendor scale byte — which the hash census above proves equal to the
                    // on-disk bytes — is held to the codes the kernel's decode is scored on.
                    for t in (0..8).filter(|&t| Nvfp4Layout::is_scale(t)) {
                        check_e4m3_scales(vendor[t])
                            .unwrap_or_else(|e| panic!("L{l:02}.nvfp4: {e:#}"));
                    }
                    nv += 1;
                }
                RoutedFmt::MxFp8 => {
                    let inputs = LayerInputs {
                        tool: "inkling_nvfp4_census",
                        out_dir: ART,
                        src: &src,
                    };
                    let shape = LayerShape {
                        n_experts: N_EXPERTS,
                        expert_in: L.hidden,
                        moe_inter: L.inter,
                    };
                    Mxfp8Layer::new(inputs, l, shape)
                        .mode(false, true)
                        .run()
                        .unwrap();
                    mx += 1;
                }
                other => panic!("unexpected routed format {other:?} at layer {l}"),
            }
        }
    }
    eprintln!(
        "census: {nv} .nvfp4 layers hash to the vendor's tensors, {mx} .mxfp8 layers byte-identical"
    );
    assert_eq!((nv, mx), (20, 4), "examined layers");
}

/// Layer 0 expert 0, from the artifact's file: its spans decode to the vendor's projections.
#[test]
fn the_real_blocks_spans_decode_to_the_vendor_projections() {
    let Some(src) = inputs() else { return };
    let (raw, _) = blocks(0);
    let b = &raw[VQ_ALIGN..][..nvfp4_expert_bytes(L.hidden, L.inter)];
    let v = L
        .read_vendor_expert(&src, &mxfp8_expert_prefix(0), 0)
        .unwrap();
    assert_eq!(L.decode_block(b).unwrap(), L.decode_expert(&v).unwrap());
}
