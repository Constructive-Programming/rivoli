//! Load-time views over an upstream checkpoint: the two exact widenings a converter used to
//! bake into `resident.safetensors`, applied when the engine reads the tensor instead.
//!
//! The engine's placers ask for "this tensor as f32" and "this fp8 weight's f32 scale grid".
//! A converted artifact already stores both as F32, so the view borrows; an upstream snapshot
//! stores norms as BF16 and fp8 scales as F8_E8M0 `<base>.scale`, so the view widens. Both
//! widenings are lossless (every bf16 and every e8m0 code but `0xff` is an exact f32), which is
//! what lets `docs/investigations/standard-formats.md` hold the direct path to bit-identical
//! outputs. The two leaves below are the SAME functions [`super::SafeWriter`] writes with, so a
//! snapshot read and a converted artifact cannot disagree on the arithmetic of one byte; what
//! `crates/cli/tests/v41_snapshot_equiv.rs` scores is everything around them (which tensor,
//! which path, which grid).

use anyhow::{Context, Result, bail};
use std::borrow::Cow;

use super::Safetensors;
use crate::format::Dtype;

/// bf16 little-endian bytes widened to f32 little-endian bytes, exactly.
pub fn widen_bf16(bytes: &[u8]) -> Vec<u8> {
    bytes
        .chunks_exact(2)
        .flat_map(|c| rivoli_core::num::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).to_le_bytes())
        .collect()
}

/// e8m0 exponent bytes widened to f32 little-endian bytes. Refuses `0xff`, the format's NaN,
/// through [`crate::quant::e8m0`].
pub fn widen_e8m0(bytes: &[u8]) -> Result<Vec<u8>> {
    Ok(bytes
        .iter()
        .map(|&b| crate::quant::e8m0(b).map(f32::to_le_bytes))
        .collect::<Result<Vec<_>>>()?
        .concat())
}

impl Safetensors {
    /// `name` as little-endian f32 bytes: borrowed when stored F32, widened from BF16.
    pub fn f32_bytes(&self, name: &str) -> Result<(Cow<'_, [u8]>, &[usize])> {
        let (bytes, dtype, shape) = self.raw(name)?;
        let out = match dtype {
            Dtype::F32 => Cow::Borrowed(bytes),
            Dtype::Bf16 => Cow::Owned(widen_bf16(bytes)),
            Dtype::U8 | Dtype::I8 | Dtype::I64 | Dtype::F8E4M3 | Dtype::F8E8M0 => {
                bail!("{name}: dtype {dtype:?}; an f32 placement reads F32, or BF16 widened")
            }
        };
        Ok((out, shape))
    }

    /// The f32 block-scale grid of the fp8 weight `<base>.weight`: a converted artifact's
    /// `<base>.weight_scale_inv` (F32, borrowed) or an upstream snapshot's `<base>.scale`
    /// (F8_E8M0, widened). The grid's extent is the caller's to check against the weight.
    pub fn fp8_scale_f32(&self, base: &str) -> Result<(Cow<'_, [u8]>, &[usize])> {
        let inv = format!("{base}.weight_scale_inv");
        if self.has(&inv) {
            let (b, s) = self.typed(&inv, Dtype::F32)?;
            return Ok((Cow::Borrowed(b), s));
        }
        let name = format!("{base}.scale");
        let (b, s) = self.typed(&name, Dtype::F8E8M0)?;
        Ok((Cow::Owned(widen_e8m0(b).context(name)?), s))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::super::super::fixtures::{tmpdir, write_open};
    use super::super::{SafeWriter, TensorData};
    use super::*;

    /// One file holding a bf16 norm, an f32 table and an upstream fp8 pair; the views must
    /// widen the first and the scale, borrow the second, and refuse an fp8 weight as f32.
    #[test]
    fn views_widen_bf16_and_e8m0_and_borrow_f32() {
        let dir = tmpdir("tensor_view");
        let path = format!("{dir}/v.safetensors");
        let mut w = SafeWriter::new();
        // bf16 1.0 = 0x3f80, -2.0 = 0xc000.
        w.add(
            "n",
            Dtype::Bf16,
            TensorData::new(vec![2], vec![0x80, 0x3f, 0x00, 0xc0]),
        );
        w.add(
            "t",
            Dtype::F32,
            TensorData::new(vec![1], 0.5f32.to_le_bytes().to_vec()),
        );
        w.add(
            "p.weight",
            Dtype::F8E4M3,
            TensorData::new(vec![1, 1], vec![0x38]),
        );
        // e8m0 126 = 2^-1.
        w.add(
            "p.scale",
            Dtype::F8E8M0,
            TensorData::new(vec![1, 1], vec![126]),
        );
        let st = write_open(&w, &path);
        let f = |b: &[u8]| crate::quant::read_f32(b);
        assert_eq!(f(&st.f32_bytes("n").unwrap().0), [1.0, -2.0]);
        assert!(matches!(st.f32_bytes("t").unwrap().0, Cow::Borrowed(_)));
        assert_eq!(f(&st.fp8_scale_f32("p").unwrap().0), [0.5]);
        assert!(st.f32_bytes("p.weight").is_err());
        assert!(widen_e8m0(&[0xff]).is_err(), "0xff is the e8m0 NaN");
    }
}
