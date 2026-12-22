//! The real-weight W8A8 golden (port doc §14 O4(a) case `real`, O5) as its two readers see it: the
//! anchor gate and, through `crates/engine/tests/w8a8/mod.rs`, the engine's suites.
//!
//! The model-level reference run fed 20 tokens of real text through the checkpoint and recorded
//! every operator tap of the two most-routed experts of two layers. The file stores the taps and
//! not the weights: it names the experts and stamps the sha256 of each weight and scale tensor,
//! and [`RealLayer::weights`] reads them from the source checkout, held to those stamps. So what
//! needs no weight (the quantiser, the SwiGLU, the weighting, the combine) is scored everywhere,
//! and the accumulators only where the checkout is.

use super::draws::{ExpertId, Proj, Weights};
use super::golden_read::{GoldenSet, ints, meta_json, read_member, unperturbed};
use super::w8a8_goldens::golden_bytes;
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_core::legality::Arch;
use rivoli_oracles::torchdraw::sha256_of;
use serde_json::Value;
use std::path::Path;

/// The golden, held by value to the member, the anchor and the checkpoint revision it was run on.
pub fn golden() -> GoldenSet {
    let g = read_member(Arch::Qwen4Moe, golden_bytes("real", "rows")).unwrap();
    let pairs = [
        ("member", "qwen4_moe"),
        ("anchor", "w8a8-real-rows"),
        (
            "model",
            "Qwen/Qwen4-35B-A3B-FP8 rev=96ea0a8503cae69ab63ba4710bce595e50d2998e",
        ),
    ];
    unperturbed(&g, "real rows", &pairs);
    g
}

/// One layer of the golden.
pub struct RealLayer {
    /// The prefix of its records, `L{layer}`.
    pub tap: String,
    layer: String,
    experts: Vec<i64>,
    sha256: Value,
}

impl RealLayer {
    /// The layers the golden's `real_rows` stamp names.
    pub fn all(g: &GoldenSet) -> Vec<Self> {
        let stamp = meta_json(g, "real_rows");
        let one = |(layer, s): (&String, &Value)| Self {
            tap: format!("L{layer}"),
            layer: layer.clone(),
            experts: serde_json::from_value(s["experts"].clone()).unwrap(),
            sha256: s["sha256"].clone(),
        };
        let layers: Vec<Self> = stamp.as_object().unwrap().iter().map(one).collect();
        assert!(!layers.is_empty(), "the real rows name no layer");
        layers
    }

    /// The expert of each routed row, as its place in [`Self::weights`].
    pub fn routes(&self, g: &GoldenSet) -> Vec<ExpertId> {
        let place = |e: &i64| self.experts.iter().position(|x| x == e);
        ints(g, &format!("{}.index", self.tap))
            .iter()
            .map(|e| ExpertId(place(e).expect("a stamped expert")))
            .collect()
    }

    /// `proj`'s weights of the stamped experts, in the stamp's order, from the checkout `dir`.
    pub fn weights(&self, dir: &Path, proj: Proj) -> Weights {
        // First-party fuses the checkpoint's gate and up rows into one projection, gate first.
        let (fused, parts): (&str, &[&str]) = match proj.name {
            "up" => ("gate_up_proj", &["gate_proj", "up_proj"]),
            _ => ("down_proj", &["down_proj"]),
        };
        let at = format!("model.language_model.layers.{}.mlp.experts.", self.layer);
        let dir = dir.to_str().expect("a UTF-8 checkout path");
        let shards = Safetensors::open_indexed(dir, |n| n.starts_with(&at)).unwrap();
        let read = |e: i64, suffix: &str, dtype: Dtype| -> Vec<u8> {
            let mut bytes = Vec::new();
            for part in parts {
                let name = format!("{at}{e}.{part}.{suffix}");
                bytes.extend_from_slice(shards.typed(&name, dtype).unwrap().0);
            }
            bytes
        };
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        for &e in &self.experts {
            let w = read(e, "weight", Dtype::F8E4M3);
            let s = read(e, "weight_scale_inv", Dtype::F32);
            self.hold_stamp(&format!("{e}.{fused}"), &w);
            self.hold_stamp(&format!("{e}.{fused}_scale_inv"), &s);
            codes.extend(w);
            let word = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
            scales.extend(s.chunks_exact(4).map(word));
        }
        Weights {
            codes,
            scales,
            proj,
        }
    }

    /// `bytes` are the tensor the reference run stamped as `name`.
    fn hold_stamp(&self, name: &str, bytes: &[u8]) {
        assert_eq!(
            Some(sha256_of(bytes).as_str()),
            self.sha256[name].as_str(),
            "{}: {name} against the reference run's stamp",
            self.tap
        );
    }
}
