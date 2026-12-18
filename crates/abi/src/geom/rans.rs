//! `rans_decode`'s geometry and the `RAN4` wire layout: Wave32 11-bit 4×-ILP tiled rANS
//! with wave-shared coalesced `u16` streams prefetched into per-wave LDS ring buffers.
//!
//! One workgroup per 256 KiB tile, 4 waves of 32 lanes (128 threads) per workgroup; each
//! thread maintains 4 independent 32-bit rANS states (`K = 4`) issuing 4 back-to-back LDS
//! lookups per quad and writing one coalesced `u32` (4 bytes) per quad. Each wave prefetches
//! its shared `u16` stream in coalesced 512-byte chunks (`u32x4` per lane, 16-byte aligned)
//! into a 512-u16 (1 KiB) per-wave LDS ring buffer.

use super::WAVE;

/// rANS probability precision: `M = 2^11 = 2048`.
pub const RANS_BITS: u32 = 11;
/// Frequency total (`1 << RANS_BITS`).
pub const RANS_M: u32 = 1 << RANS_BITS;
/// Renormalisation lower bound (`1 << 16`, the 16-bit stream word).
pub const RANS_L: u32 = 1 << 16;
/// Symbol alphabet size (one byte).
pub const RANS_SYMS: u32 = 256;
/// Independent interleaved rANS states per lane (4 bytes = 1 `u32` decoded in parallel).
pub const RANS_STATES_PER_LANE: u32 = 4;
/// Uncompressed bytes per tile.
pub const RANS_TILE_BYTES: u32 = 256 * 1024;
/// Waves of 32 lanes decoding one tile.
pub const RANS_WAVES_PER_TILE: u32 = 4;
/// Threads per workgroup: one workgroup per tile.
pub const RANS_BLOCK: u32 = WAVE * RANS_WAVES_PER_TILE;
/// One coalesced `u32` store per lane = 4 bytes × 32 lanes.
pub const RANS_QUAD_BYTES: u32 = WAVE * RANS_STATES_PER_LANE;
/// `RAN4` record header magic (`b"RAN4"` little-endian).
pub const RANS_RECORD_MAGIC: u32 = 0x5241_4E34;
/// Fixed record header bytes before the tile metadata table.
pub const RANS_RECORD_HEADER_BYTES: u32 = 16;
/// One wave's metadata: `4 * 32` `u32` init states (SoA: `init[k][lane]`) + `stream_off` + `n_quads`.
pub const RANS_WAVE_META_BYTES: u32 = WAVE * RANS_STATES_PER_LANE * 4 + 4 + 4;
/// One tile's metadata: `freqs[256]` (512 B) + `RANS_WAVES_PER_TILE * RANS_WAVE_META_BYTES`.
pub const RANS_TILE_META_BYTES: u32 = RANS_SYMS * 2 + RANS_WAVES_PER_TILE * RANS_WAVE_META_BYTES;

/// Dynamic LDS decode table: one packed entry per slot (`sym | freq << 8 | rem << 20`).
pub const RANS_LUT_BYTES: u32 = RANS_M * 4;
/// Byte offset of `s_freq[256]` (`u16`) after the LUT.
pub const RANS_FREQ_OFFSET_BYTES: u32 = RANS_LUT_BYTES;
/// Byte offset of `s_cdf[257]` (`u16`) after `s_freq`.
pub const RANS_CDF_OFFSET_BYTES: u32 = RANS_FREQ_OFFSET_BYTES + RANS_SYMS * 2;
/// Unrounded LDS bytes: LUT + frequencies + cumulative counts.
const RANS_LDS_USED_BYTES: u32 = RANS_CDF_OFFSET_BYTES + (RANS_SYMS + 1) * 2;
/// Per-wave LDS stream ring buffer: 512 `u16` words (1024 B) per wave, refilled in 256-u16
/// (512 B = 32 lanes × `[u32; 4]`) coalesced global loads.
pub const RANS_WAVE_STAGE_U16S: u32 = 512;
/// Byte offset of the per-wave LDS stream staging buffers (overlapping `s_freq`/`s_cdf` after `build_lut`).
pub const RANS_STAGE_OFFSET_BYTES: u32 = RANS_LUT_BYTES;
/// Total LDS bytes for LUT + per-wave staging buffers.
const RANS_STAGE_TOTAL_BYTES: u32 =
    RANS_STAGE_OFFSET_BYTES + RANS_WAVES_PER_TILE * RANS_WAVE_STAGE_U16S * 2;
/// Dynamic LDS allocation, rounded up to the 16-byte workgroup scratch alignment.
pub const RANS_LDS_BYTES: u32 = {
    let raw = if RANS_LDS_USED_BYTES > RANS_STAGE_TOTAL_BYTES {
        RANS_LDS_USED_BYTES
    } else {
        RANS_STAGE_TOTAL_BYTES
    };
    raw.div_ceil(16) * 16
};

const _: () = assert!(RANS_M == 2048);
const _: () = assert!(RANS_L == 65536);
const _: () = assert!(RANS_M.is_power_of_two());
const _: () = assert!(RANS_L.is_power_of_two());
const _: () = assert!(RANS_STATES_PER_LANE == 4);
const _: () = assert!(RANS_TILE_BYTES.is_power_of_two());
const _: () = assert!(RANS_WAVES_PER_TILE.is_power_of_two());
const _: () = assert!(RANS_QUAD_BYTES.is_power_of_two());
const _: () = assert!(RANS_TILE_META_BYTES == 2592);
const _: () = assert!(RANS_TILE_BYTES.is_multiple_of(RANS_QUAD_BYTES));
const _: () = assert!(RANS_TILE_BYTES.is_multiple_of(RANS_BLOCK));
const _: () = assert!(RANS_LDS_BYTES.is_multiple_of(16));
const _: () = assert!(RANS_LDS_BYTES == 12288);
