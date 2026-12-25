//! Fused rANS codec (`FFP8`) for block-128 FP8 (e4m3) routed-expert slots.
//!
//! The record and its passes are [`crate::rans_fused`]'s. The raw slot is the in-place
//! snapshot's (`fp8_slot`): three weight matrices and three f32 scale grids between zero padding.
//! A row is read by dwords only, lane `l` taking dwords `l, l + 32, l + 64, …`, one a step, and
//! pass 1 gives each step gate's quad and then up's.

use crate::format::expert::fp8_slot;
use crate::quant::FP8_BLOCK;
use crate::rans_fused::{self, Fused, Slot};
use anyhow::Result;

/// Record header magic (`b"FFP8"` little-endian).
pub const FFP8_MAGIC: u32 = 0x3850_4646;
/// Fixed record header bytes (8 `u32` fields).
pub const FFP8_HEADER_BYTES: usize = rans_fused::HEADER_BYTES;

const FFP8: Fused = Fused {
    name: "FFP8",
    magic: FFP8_MAGIC,
    chunked: false,
    slot: raw_slot,
    // e4m3's two NaNs: the fused kernels read them as +-480, the raw path as NaN.
    refused: &[0x7F, 0xFF],
};

fn raw_slot(expert_in: usize, moe_inter: usize) -> Slot {
    let (bytes, off) = fp8_slot(expert_in, moe_inter);
    let grid = expert_in.div_ceil(FP8_BLOCK) * moe_inter.div_ceil(FP8_BLOCK) * size_of::<f32>();
    Slot {
        bytes,
        off,
        scale_len: [grid; 3],
    }
}

/// Encode one raw FP8 expert slot (`expert_in`, `moe_inter`) into a fused `FFP8` record.
///
/// Requires dims that are nonzero multiples of `128`, zero padding in the slot and no NaN weight
/// (`0x7F`, `0xFF`).
pub fn encode_fp8_expert(raw: &[u8], expert_in: usize, moe_inter: usize) -> Result<Vec<u8>> {
    rans_fused::encode(&FFP8, raw, (expert_in, moe_inter))
}

/// Decode an `FFP8` record back into its raw slot, padding zeroed.
pub fn decode_fp8_expert_into(record: &[u8], dst: &mut [u8]) -> Result<()> {
    rans_fused::decode(&FFP8, record, dst)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::rans::le_u32;

    /// A synthetic slot: skewed LCG bytes in the six runs, zero padding between them.
    fn test_slot(expert_in: usize, moe_inter: usize) -> Vec<u8> {
        let slot = raw_slot(expert_in, moe_inter);
        let weight = expert_in * moe_inter;
        let [gs, us, ds] = slot.scale_len;
        let mut raw = vec![0u8; slot.bytes];
        let mut s = 0x1234_5678_9abc_def0u64;
        for (at, len) in slot
            .off
            .into_iter()
            .zip([weight, gs, weight, us, weight, ds])
        {
            for b in &mut raw[at..at + len] {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = ((s >> 56) as u8) & 0x3F;
            }
        }
        raw
    }

    fn round_trips(expert_in: usize, moe_inter: usize) -> Vec<u8> {
        let raw = test_slot(expert_in, moe_inter);
        let record = encode_fp8_expert(&raw, expert_in, moe_inter).unwrap();
        assert!(record.len() < raw.len(), "record did not shrink");
        let mut out = vec![0xAAu8; raw.len()];
        decode_fp8_expert_into(&record, &mut out).unwrap();
        assert!(out == raw, "decode differs from the raw slot");
        record
    }

    #[test]
    fn slots_round_trip_bit_exact_with_zero_padding() {
        round_trips(1024, 512);
        round_trips(1920, 640);
    }

    fn refused(record: &[u8]) -> bool {
        let mut out = vec![0u8; fp8_slot(1024, 512).0];
        decode_fp8_expert_into(record, &mut out).is_err()
    }

    #[test]
    fn truncated_and_extended_records_are_refused() {
        let mut record = round_trips(1024, 512);
        let len = record.len();
        for keep in [
            0,
            4,
            28,
            32,
            1000,
            len / 2,
            len - 512,
            len - 16,
            len - 4,
            len - 1,
        ] {
            assert!(refused(&record[..keep]), "kept {keep} of {len}");
        }
        record.extend_from_slice(&[0; 16]);
        assert!(refused(&record), "16 extra bytes accepted");
    }

    #[test]
    fn flipped_header_and_metadata_fields_are_refused() {
        let record = round_trips(1024, 512);
        let meta = le_u32(&record, 16).unwrap() as usize;
        let header = (0..8).flat_map(|i| [(4 * i, 0x01u8), (4 * i, 0x80)]);
        // A frequency, wave 0's first init state (below L), its stream offset.
        let body = [
            (meta, 0x01),
            (meta + 512 + 2, 0x01),
            (meta + 512 + 515, 0x80),
        ];
        let mut zeroed = record.clone();
        zeroed[meta + 512..meta + 516].fill(0);
        assert!(refused(&zeroed), "zero init state accepted");
        for (at, flip) in header.chain(body) {
            let mut bad = record.clone();
            bad[at] ^= flip;
            assert!(refused(&bad), "byte {at} ^ {flip:#x} accepted");
        }
        for dims in [[0u32, 512], [u32::MAX, u32::MAX], [1 << 20, 1 << 20]] {
            let mut bad = record.clone();
            bad[4..8].copy_from_slice(&dims[0].to_le_bytes());
            bad[8..12].copy_from_slice(&dims[1].to_le_bytes());
            assert!(refused(&bad), "dims {dims:?} accepted");
        }
    }

    /// A flipped state or stream byte can decode to other symbols with valid final states (the
    /// record carries no checksum), so only the absence of a panic is claimed here.
    #[test]
    fn a_flipped_byte_anywhere_does_not_panic() {
        let record = round_trips(1024, 512);
        for at in (0..record.len()).step_by(4099).chain(0..1024) {
            let mut bad = record.clone();
            bad[at] ^= 0xA5;
            refused(&bad);
        }
    }

    #[test]
    fn nan_weights_are_not_encoded() {
        let mut raw = test_slot(1024, 512);
        let off = fp8_slot(1024, 512).1;
        for (at, nan) in [(off[0], 0x7F), (off[2] + 9, 0xFF), (off[4], 0x7F)] {
            let was = raw[at];
            raw[at] = nan;
            let err = encode_fp8_expert(&raw, 1024, 512).unwrap_err().to_string();
            assert!(err.contains("cannot carry weight byte"), "{err}");
            raw[at] = was;
        }
    }

    #[test]
    fn nonzero_padding_and_wrong_dims_are_not_encoded() {
        let mut raw = test_slot(1024, 512);
        assert!(encode_fp8_expert(&raw, 1000, 512).is_err());
        assert!(encode_fp8_expert(&raw[4..], 1024, 512).is_err());
        // Both ends of the gap between the scale grids and the weights.
        let off = fp8_slot(1024, 512).1;
        for at in [3 * raw_slot(1024, 512).scale_len[0], off[4] - 1] {
            raw[at] = 1;
            let err = encode_fp8_expert(&raw, 1024, 512).unwrap_err().to_string();
            assert!(err.contains("nonzero padding"), "{err}");
            raw[at] = 0;
        }
    }

    /// One rANS step of one state, from the cumulative table and the `u16` stream.
    fn wire_symbol(x: &mut u32, cdf: &[u32], (words, wp): (&[u8], &mut usize)) -> u8 {
        let slot = *x % 2048;
        let sym = cdf.partition_point(|&c| c <= slot) - 1;
        *x = (cdf[sym + 1] - cdf[sym]) * (*x >> 11) + slot - cdf[sym];
        if *x < 1 << 16 {
            let word = u16::from_le_bytes([words[2 * *wp], words[2 * *wp + 1]]);
            *x = (*x << 16) | u32::from(word);
            *wp += 1;
        }
        sym as u8
    }

    /// The first gate row and first up row, decoded from the wire layout alone: each step `k`
    /// is gate's quad then up's, lane `l` holding columns `4 * (l + 32 * k)`.
    #[test]
    fn the_record_reads_a_row_by_dwords() {
        let (expert_in, moe_inter) = (1024, 512);
        let raw = test_slot(expert_in, moe_inter);
        let record = encode_fp8_expert(&raw, expert_in, moe_inter).unwrap();
        let meta = &record[le_u32(&record, 16).unwrap() as usize..];
        let words = &record[le_u32(&record, 24).unwrap() as usize..];
        let mut cdf = vec![0u32; 257];
        for sym in 0..256 {
            let f = u16::from_le_bytes([meta[2 * sym], meta[2 * sym + 1]]);
            cdf[sym + 1] = cdf[sym] + u32::from(f);
        }
        let mut state: Vec<u32> = (0..128)
            .map(|i| le_u32(meta, 512 + 4 * i).unwrap())
            .collect();
        let mut wp = le_u32(meta, 1024).unwrap() as usize;
        let off = fp8_slot(expert_in, moe_inter).1;
        for k in 0..expert_in / 128 {
            for mat in [off[0], off[2]] {
                for (i, x) in state.iter_mut().enumerate() {
                    let (byte, lane) = (i / 32, i % 32);
                    let want = raw[mat + 4 * (lane + 32 * k) + byte];
                    assert_eq!(wire_symbol(x, &cdf, (words, &mut wp)), want, "step {k}");
                }
            }
        }
    }
}
