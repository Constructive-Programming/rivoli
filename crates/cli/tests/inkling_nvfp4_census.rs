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

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::format::{
    LayerInputs, LayerShape, Mxfp8Layer, RoutedFmt, Safetensors, mxfp8_expert_prefix,
    routed_layer_plan,
};
use rivoli_artifact::inkling_draws::{MINI_NVFP4, open_mini_shard};
use rivoli_artifact::quant::{
    NVFP4_TENSORS, Nvfp4Layout, VQ_ALIGN, check_e4m3_scales, nvfp4_expert_bytes,
    nvfp4_expert_stride,
};

const ART: &str = "/var/db/rivoli/inkling-2-mini-nvfp4-art";
const N_LAYERS: usize = 24;
const N_EXPERTS: usize = 128;
const L: Nvfp4Layout = MINI_NVFP4;

fn inputs() -> Option<Safetensors> {
    let shard = open_mini_shard().unwrap()?;
    if std::fs::metadata(format!("{ART}/manifest.json")).is_err() {
        assert!(
            std::env::var_os("RIVOLI_INKLING_REQUIRED").is_none(),
            "NVFP4 census REQUIRED but {ART} is absent"
        );
        eprintln!("skip NVFP4 census: {ART} absent");
        return None;
    }
    Some(shard)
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
