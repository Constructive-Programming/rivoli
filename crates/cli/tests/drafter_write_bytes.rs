//! **The drafter converter's write pass, pinned by bytes.** `drafter_convert.rs` gates the census
//! and the pairing refusals against the REAL configs, and so stops every run at the absent
//! ~5.5 GB `model.safetensors`: nothing there ever reaches the tensor pass. This file reaches it,
//! on a DFlash2 shrunk to hidden 256 (two fp8 blocks wide, so `--fp8` quantizes real grids), and
//! pins the whole `resident.safetensors` — header, data offsets and payload — in both arms.
//!
//! The pins were measured 2026-12-10 off the PRE-refactor binary (`convert_glimmer_drafter` at
//! 124cd11b, before its loop moved onto `SafeWriter::emit_all`), so they are the old bytes, not
//! the new code's opinion of itself. Red-proofed the same day by pointing `Emit::for_bf16`'s
//! widen arm at `Verbatim`: the bf16 arm reddened first (1,692,222 B against 1,703,538).
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: a firing panic IS the report

use rivoli_artifact::format::{Dtype, SafeWriter, TensorData};
use serde_json::json;

mod common;

/// The target's shipped config with ONE change, `hidden_size`: the three pairing checks read
/// only the width, the layer count and the vocabulary, and no target tensor is ever opened.
fn target_manifest() -> String {
    let real = include_str!("../../../docs/measurement/glimmer-reference/config.json");
    let mut cfg: serde_json::Value = serde_json::from_str(real).unwrap();
    cfg["text_config"]["hidden_size"] = json!(256);
    cfg.to_string()
}

/// The shipped DFlash2 layout at toy widths. `head_dim · heads` = 32 ≠ hidden, the trap the
/// target carries too; the conv group (16) divides hidden; `selector_rank` 8 keeps the codebooks
/// small.
fn drafter_config() -> serde_json::Value {
    json!({
        "architectures": ["DFlash2DraftModel"], "attention_bias": false, "attention_dropout": 0.0,
        "bos_token_id": 0, "is_causal": false,
        "dflash_config": { "block_size": 16, "conv_group_size": 16, "conv_kernel_size": 2,
            "final_logit_softcapping": 20.0, "mask_token_id": 60, "output_multiplier": 0.196,
            "selector_rank": 8, "selector_top_k": 4, "target_layer_ids": [1, 13] },
        "dtype": "bfloat16", "head_dim": 8, "hidden_size": 256, "intermediate_size": 384,
        "layer_types": ["sliding_attention", "sliding_attention"], "max_position_embeddings": 128,
        "model_type": "qwen3", "num_attention_heads": 4, "num_hidden_layers": 2,
        "num_key_value_heads": 2, "num_target_layers": 52, "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 1e4, "rope_type": "default"}, "sliding_window": 16,
        "vocab_size": 64
    })
}

/// Every census tensor, bf16 in [-1.5, 0.5) from one LCG stream — finite, normal, and different
/// per element, so a transposed or mis-offset payload cannot hash the same.
fn write_checkpoint(src: &std::path::Path) {
    let census = rivoli_artifact::drafter_config::DrafterModel::load(src.to_str().unwrap())
        .unwrap()
        .census();
    let mut seed = 0x9e37_79b9_u32;
    let mut w = SafeWriter::new();
    for (name, shape) in &census {
        let n: usize = shape.iter().product();
        let bytes: Vec<u8> = (0..n)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = f32::from_bits(0x3f80_0000 | (seed >> 9)) - 1.5;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        w.add(
            name.clone(),
            Dtype::Bf16,
            TensorData::new(shape.clone(), bytes),
        );
    }
    w.write(src.join("model.safetensors").to_str().unwrap())
        .unwrap();
}

#[test]
fn the_write_pass_is_byte_identical_to_its_pinned_output() {
    let (_root, src, out) = common::scratch_src_out("drafter-write-bytes");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("manifest.json"), target_manifest()).unwrap();
    std::fs::write(src.join("config.json"), drafter_config().to_string()).unwrap();
    write_checkpoint(&src);
    // (flags, length, FNV-1a) of `drafter/resident.safetensors`.
    for (flags, len, fnv) in [
        (&[][..], 1_703_538, 0x08ee_2460_96e2_0d29_u64),
        (&["--fp8"][..], 1_001_227, 0x0ef1_1db9_e467_e475),
    ] {
        let _ = std::fs::remove_dir_all(out.join("drafter"));
        let run = std::process::Command::new(env!("CARGO_BIN_EXE_convert_glimmer_drafter"))
            .arg(&src)
            .arg(&out)
            .args(flags)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{flags:?}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let bytes = std::fs::read(out.join("drafter/resident.safetensors")).unwrap();
        assert_eq!(
            (bytes.len(), rivoli_core::hash::fnv1a(&bytes)),
            (len, fnv),
            "{flags:?}: the drafter's resident bytes moved"
        );
    }
}
