//! Where each tensor of a DeepSeek-V4.1 snapshot goes when the engine reads the snapshot in
//! place, and how many bytes each resident tier needs for it. The trunk pin, the drafter pin
//! and the snapshot gate (`crates/cli/tests/v41_snapshot_equiv.rs`, which holds both against
//! the converters' output) all ask [`V41Home::of`], so the engine has one answer per name.

use anyhow::Result;

use crate::format::{Dtype, Safetensors};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V41Home {
    /// Read in place, never placed: a routed expert (streamed through the pool) or an Engram
    /// table (read a row at a time).
    InPlace,
    /// The trunk's resident tier.
    Trunk,
    /// The DSpark drafter's resident tier, on its own device.
    Drafter,
    /// The drafter's markov head: placed on the primary, beside the trunk's head.
    MarkovHead,
    /// The vision tower and its aligner and image embeddings: not loaded.
    Vision,
}

impl V41Home {
    /// The home of `name`. `.ffn.experts.` is the routed experts only: the shared expert is
    /// `.ffn.shared_experts.` and resident. A drafter layer's routed experts are in place too.
    pub fn of(name: &str) -> Self {
        let family = name.split_once('.').map_or(name, |(head, _)| head);
        if [".ffn.experts.", ".engram.embed."]
            .iter()
            .any(|p| name.contains(p))
        {
            Self::InPlace
        } else if family == "mtp" {
            if name.contains(".markov_head.") {
                Self::MarkovHead
            } else {
                Self::Drafter
            }
        } else if matches!(
            family,
            "vision" | "aligner" | "image_start" | "image_end" | "image_newline"
        ) {
            Self::Vision
        } else {
            Self::Trunk
        }
    }

    /// The bytes this tier's tensors take once placed, at the width the `Safetensors` views
    /// hand them over: bf16 widened to f32 except the bf16 `embed`/`head` (placed as stored),
    /// e8m0 scale grids widened to f32, everything else as stored.
    pub fn placed_bytes(self, st: &Safetensors) -> Result<usize> {
        st.names()
            .into_iter()
            .filter(|n| Self::of(n) == self)
            .map(|n| {
                let (bytes, dtype, _) = st.raw(n)?;
                let widened = match dtype {
                    Dtype::Bf16 if !matches!(n, "embed.weight" | "head.weight") => 2,
                    Dtype::F8E8M0 => 4,
                    _ => 1,
                };
                Ok(widened * bytes.len())
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)] // a test: a firing unwrap IS the report
    use super::*;
    use crate::format::fixtures::{tmpdir, write_open};
    use crate::format::tensors::{SafeWriter, TensorData};

    /// One name per family of 1214's index, including the ones that look like another's: a
    /// drafter's routed expert is read in place, a shared expert is resident, and
    /// `image_newline` has no dot.
    #[test]
    fn each_family_has_its_home() {
        use V41Home::*;
        let cases = [
            ("layers.3.ffn.experts.7.w1.weight", InPlace),
            ("mtp.0.ffn.experts.7.w1.scale", InPlace),
            ("layers.1.engram.embed.weight", InPlace),
            ("layers.3.ffn.shared_experts.w1.weight", Trunk),
            ("embed.weight", Trunk),
            ("mtp.0.main_proj.weight", Drafter),
            ("mtp.2.confidence_head.proj.weight", Drafter),
            ("mtp.2.markov_head.head.weight", MarkovHead),
            ("vision.blocks.0.attn.qkv.weight", Vision),
            ("aligner.proj.weight", Vision),
            ("image_newline", Vision),
        ];
        for (name, home) in cases {
            assert_eq!(V41Home::of(name), home, "{name}");
        }
    }

    /// A bf16 norm widens (2 elements, 8 B), the bf16 head does not (4 B), an e8m0 grid
    /// widens (1 B to 4), fp8 and f32 stay as stored; in-place tensors are not charged.
    #[test]
    fn placed_bytes_charge_each_tensor_at_its_placed_width() {
        let dir = tmpdir("v41_home");
        let path = format!("{dir}/h.safetensors");
        let mut w = SafeWriter::new();
        let mut add = |name: &str, dtype, n: usize| {
            w.add(
                name,
                dtype,
                TensorData::new(vec![n], vec![0; n * dtype_bytes(dtype)]),
            );
        };
        add("norm.weight", Dtype::Bf16, 2);
        add("head.weight", Dtype::Bf16, 2);
        add("layers.0.attn.wq.weight", Dtype::F8E4M3, 3);
        add("layers.0.attn.wq.scale", Dtype::F8E8M0, 1);
        add("layers.0.attn_norm.weight", Dtype::F32, 1);
        add("layers.0.ffn.experts.0.w1.weight", Dtype::F8E4M3, 64);
        let st = write_open(&w, &path);
        assert_eq!(V41Home::Trunk.placed_bytes(&st).unwrap(), 8 + 4 + 3 + 4 + 4);
    }

    fn dtype_bytes(d: Dtype) -> usize {
        match d {
            Dtype::Bf16 => 2,
            Dtype::F32 => 4,
            _ => 1,
        }
    }
}
