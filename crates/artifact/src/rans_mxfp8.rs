//! Wave32 11-bit 4-state-ILP fused rANS codec (`FMX8`) for MXFP8 routed-expert blocks.
//!
//! The record and its passes are [`crate::rans_fused`]'s. Scales (`gate_scale`, `up_scale`,
//! `down_scale`) are stored raw so every wave indexes its row's ue8m0 scale directly. A row is
//! encoded in exact `dot_mxfp8` consumption order (16-byte chunks then 4-byte dwords) with 4
//! independent rANS states per lane so each step yields one `u32` weight quad.

use crate::quant::{mxfp8_expert_bytes, mxfp8_groups, mxfp8_slot_offsets};
use crate::rans_fused::{self, Fused, Slot};
use anyhow::Result;

pub use crate::rans_fused::wave_row_range;

/// Record header magic (`b"FMX8"` little-endian).
pub const FMX8_MAGIC: u32 = 0x3858_4D46;
/// Fixed record header bytes (8 `u32` fields).
pub const FMX8_HEADER_BYTES: usize = rans_fused::HEADER_BYTES;

const FMX8: Fused = Fused {
    name: "FMX8",
    magic: FMX8_MAGIC,
    chunked: true,
    slot: mxfp8_slot,
    refused: &[],
};

fn mxfp8_slot(expert_in: usize, moe_inter: usize) -> Slot {
    let gate_up = moe_inter * mxfp8_groups(expert_in);
    Slot {
        bytes: mxfp8_expert_bytes(expert_in, moe_inter),
        off: mxfp8_slot_offsets(expert_in, moe_inter),
        scale_len: [gate_up, gate_up, expert_in * mxfp8_groups(moe_inter)],
    }
}

/// Encode one raw `.mxfp8` expert block (`expert_in`, `moe_inter`) into a fused `FMX8` record.
///
/// Requires `expert_in` and `moe_inter` to be nonzero multiples of `128`.
pub fn encode_mxfp8_expert(raw: &[u8], expert_in: usize, moe_inter: usize) -> Result<Vec<u8>> {
    rans_fused::encode(&FMX8, raw, (expert_in, moe_inter))
}

/// Decode an `FMX8` record back into a raw `.mxfp8` expert block (CPU reference + verification).
pub fn decode_mxfp8_expert_into(record: &[u8], dst: &mut [u8]) -> Result<()> {
    rans_fused::decode(&FMX8, record, dst)
}

/// A synthetic MXFP8 expert block for the codec tests: LCG bytes masked to the low six bits,
/// so the rANS stage has something to compress.
#[cfg(test)]
pub(crate) fn test_expert(expert_in: usize, moe_inter: usize) -> Vec<u8> {
    let mut s = 0x1234_5678_9abc_def0u64;
    (0..mxfp8_expert_bytes(expert_in, moe_inter))
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 56) as u8) & 0x3F
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn fmx8_round_trips_small_expert_bit_exact() {
        let (expert_in, moe_inter) = (1024, 512);
        let raw = test_expert(expert_in, moe_inter);
        let raw_len = raw.len();
        let enc = encode_mxfp8_expert(&raw, expert_in, moe_inter).unwrap();
        assert!(
            enc.len() < raw.len(),
            "expected compression: {} vs {}",
            enc.len(),
            raw.len()
        );
        let mut dec = vec![0u8; raw_len];
        decode_mxfp8_expert_into(&enc, &mut dec).unwrap();
        assert_eq!(dec, raw);
    }

    /// The record bytes, pinned from the encoder as it stood before its core moved to
    /// [`crate::rans_fused`].
    #[test]
    fn fmx8_record_bytes_are_pinned() {
        let enc = encode_mxfp8_expert(&test_expert(1024, 512), 1024, 512).unwrap();
        let hex: String = Sha256::digest(&enc)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "a9894cca0f8100ed6df17c0f7fcc73b3e748e51eb771e274841602b3c05ad6fd"
        );
    }
}
