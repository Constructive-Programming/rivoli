//! `compress_routed` end to end: a synthetic two-layer v1 `.mxfp8` artifact is compressed to
//! ExpertHeader v2, read back byte-for-byte, and a tampered payload is refused by
//! `--verify-only`.
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: a firing panic IS the report

mod common;

use rivoli_artifact::format::{
    EXPERT_HEADER_BYTES, ExpertFile, ExpertHeader, ExpertSet, FLAG_ZSTD, INDEX_ENTRY_BYTES,
    LayerDims, MXFP8_MAGIC, RoutedFmt, SetDims, write_expert_layer,
};
use rivoli_artifact::quant::{ExpertBlocks, mxfp8_expert_bytes, mxfp8_expert_stride};
use std::path::Path;

const BIN: common::ConvertBin = common::ConvertBin {
    exe: env!("CARGO_BIN_EXE_compress_routed"),
    tool: "compress_routed",
};

const LAYERS: [usize; 2] = [0, 1];
const N_EXPERTS: usize = 3;
const EXPERT_IN: usize = 64;
const MOE_INTER: usize = 32;
const V1_WINDOW: usize = 1 << 20;

fn layer_dims(layer: usize) -> LayerDims {
    LayerDims {
        layer,
        n_experts: N_EXPERTS,
        expert_in: EXPERT_IN,
        moe_inter: MOE_INTER,
        stride: mxfp8_expert_stride(EXPERT_IN, MOE_INTER),
    }
}

/// Experts 0 and 2 are patterned (zstd-compressible); expert 1 is a pseudo-random hash stream
/// that must fall back to a raw v2 block.
fn fill_block(layer: usize, expert: usize, slot: &mut [u8]) {
    if expert == 1 {
        let mut state = (layer as u64 + 1).wrapping_mul(0x9E37_79B9);
        for b in slot.iter_mut() {
            state = state.wrapping_add(1);
            *b = (rivoli_core::hash::fnv1a(&state.to_le_bytes()) >> 32) as u8;
        }
    } else {
        for (i, b) in slot.iter_mut().enumerate() {
            *b = (i % 37 + expert * 11 + layer * 5) as u8;
        }
    }
}

fn build_fixture(src: &Path) {
    std::fs::create_dir_all(src).unwrap();
    std::fs::write(src.join("manifest.json"), "{\"layers\": 2}").unwrap();
    std::fs::write(src.join("resident.safetensors"), b"resident-bytes").unwrap();
    std::fs::write(src.join("ignored.part"), b"leftover").unwrap();
    for layer in LAYERS {
        let dims = layer_dims(layer);
        let header = ExpertHeader::new(MXFP8_MAGIC, dims).to_bytes();
        let path = src.join(format!("L{layer:02}.mxfp8"));
        write_expert_layer(
            ExpertFile {
                path: path.to_str().unwrap(),
                header: &header,
            },
            ExpertBlocks {
                stride: dims.stride,
                bytes: mxfp8_expert_bytes(EXPERT_IN, MOE_INTER),
                count: N_EXPERTS,
            },
            V1_WINDOW,
            |expert, slot| {
                fill_block(layer, expert, slot);
                Ok(())
            },
        )
        .unwrap();
    }
}

/// Byte offset of the last byte of the first compressed block's payload: the chunked record's
/// final zstd frame checksum, so flipping it must fail decode.
fn first_zstd_payload_end(bytes: &[u8]) -> usize {
    for block in 0..N_EXPERTS {
        let entry = EXPERT_HEADER_BYTES + block * INDEX_ENTRY_BYTES;
        let flags = u32::from_le_bytes(bytes[entry + 12..entry + 16].try_into().unwrap());
        if flags != FLAG_ZSTD {
            continue;
        }
        let offset = u64::from_le_bytes(bytes[entry..entry + 8].try_into().unwrap()) as usize;
        let disk_len =
            u32::from_le_bytes(bytes[entry + 8..entry + 12].try_into().unwrap()) as usize;
        return offset + disk_len - 1;
    }
    panic!("fixture produced no compressed block");
}

fn assert_no_part_files(dir: &Path) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name();
        assert!(
            !name.to_string_lossy().ends_with(".part"),
            "leftover part file {}",
            name.to_string_lossy()
        );
    }
}

#[test]
fn compresses_v1_layers_and_verifies_them() {
    let (_root, src, out) = common::scratch_src_out("compress-routed");
    build_fixture(&src);
    let run = BIN.at(&src, &out);

    let log = run.convert(&["--verify"]);
    for layer in LAYERS {
        assert!(
            log.contains(&format!("L{layer:02}.mxfp8")),
            "per-layer report missing layer {layer}:\n{log}"
        );
    }
    for name in ["manifest.json", "resident.safetensors"] {
        assert_eq!(
            std::fs::read(src.join(name)).unwrap(),
            std::fs::read(out.join(name)).unwrap(),
            "{name} was not copied verbatim"
        );
    }
    assert!(!out.join("ignored.part").exists(), ".part input was copied");
    assert_no_part_files(&out);

    let expert_bytes = mxfp8_expert_bytes(EXPERT_IN, MOE_INTER);
    let (mut v1_buf, mut v2_buf) = (vec![0u8; expert_bytes], vec![0u8; expert_bytes]);
    for layer in LAYERS {
        let file = format!("L{layer:02}.mxfp8");
        let v1_len = std::fs::metadata(src.join(&file)).unwrap().len();
        let v2_len = std::fs::metadata(out.join(&file)).unwrap().len();
        assert!(
            v2_len < v1_len,
            "layer {layer}: v2 {v2_len} bytes is not smaller than v1 {v1_len} bytes"
        );
        let set_dims = SetDims::new(layer..layer + 1, N_EXPERTS, EXPERT_IN, MOE_INTER);
        let v1 = ExpertSet::open_routed(src.to_str().unwrap(), RoutedFmt::MxFp8, set_dims).unwrap();
        let v2 = ExpertSet::open_routed(out.to_str().unwrap(), RoutedFmt::MxFp8, set_dims).unwrap();
        assert!(v2.any_compressed(), "layer {layer}: no compressed v2 block");
        for expert in 0..N_EXPERTS {
            v1.read_expert_into(layer, expert, &mut v1_buf).unwrap();
            v2.read_expert_into(layer, expert, &mut v2_buf).unwrap();
            assert_eq!(
                v1_buf, v2_buf,
                "layer {layer} expert {expert} differs after compression"
            );
        }
    }

    run.convert(&["--verify-only"]);
}

#[test]
fn verify_only_refuses_a_flipped_payload_bit() {
    let (_root, src, out) = common::scratch_src_out("compress-routed-red");
    build_fixture(&src);
    let run = BIN.at(&src, &out);
    run.convert(&["--verify"]);

    let layer_path = out.join("L00.mxfp8");
    let mut bytes = std::fs::read(&layer_path).unwrap();
    let offset = first_zstd_payload_end(&bytes);
    bytes[offset] ^= 0x01;
    std::fs::write(&layer_path, bytes).unwrap();

    let checked = run.invoke(&["--verify-only"]);
    common::expect_refusal(&checked, "L00.mxfp8");
}

#[test]
fn refuses_same_source_and_output_directory() {
    let (_root, src, _out) = common::scratch_src_out("compress-routed-same");
    build_fixture(&src);
    BIN.at(&src, &src).refuses(&[], "same directory");
}

#[test]
fn refuses_a_directory_with_no_routed_layers() {
    let (_root, src, out) = common::scratch_src_out("compress-routed-empty");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("manifest.json"), "{}").unwrap();
    BIN.at(&src, &out).refuses(&[], "no routed layer files");
}

#[test]
fn refuses_a_headerless_i4_only_source() {
    let (_root, src, out) = common::scratch_src_out("compress-routed-i4");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("L00.i4"), b"headerless").unwrap();
    BIN.at(&src, &out).refuses(&[], "v2-capable");
}
