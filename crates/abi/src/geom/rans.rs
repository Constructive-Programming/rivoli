//! `rans_decode`'s geometry and the frozen `RAN3` wire layout: Wave32 12-bit tiled rANS.
//!
//! One workgroup per tile, four waves of 32 lanes per workgroup; each wave owns a contiguous
//! run of 128-byte quads and decodes it from its own rANS state with a shared LDS decode table.

use super::WAVE;

/// rANS probability precision: `M = 2^12 = 4096`.
pub const RANS_BITS: u32 = 12;
/// Frequency total (`1 << RANS_BITS`).
pub const RANS_M: u32 = 1 << RANS_BITS;
/// Renormalisation lower bound (`1 << 16`, the 16-bit stream word).
pub const RANS_L: u32 = 1 << 16;
/// Symbol alphabet size (one byte).
pub const RANS_SYMS: u32 = 256;
/// Uncompressed bytes per tile.
pub const RANS_TILE_BYTES: u32 = 256 * 1024;
/// Waves of 32 lanes decoding one tile.
pub const RANS_WAVES_PER_TILE: u32 = 4;
/// Threads per workgroup: one workgroup per tile.
pub const RANS_BLOCK: u32 = WAVE * RANS_WAVES_PER_TILE;
/// One coalesced `u32` store per lane = 4 bytes × 32 lanes.
pub const RANS_QUAD_BYTES: u32 = WAVE * 4;
/// `RAN3` record header magic (`b"RAN3"` little-endian).
pub const RANS_RECORD_MAGIC: u32 = 0x5241_4E33;
/// Fixed record header bytes before the tile metadata table.
pub const RANS_RECORD_HEADER_BYTES: u32 = 16;
/// One wave's metadata: 32 `u32` init states + `stream_off` + `n_quads`.
pub const RANS_WAVE_META_BYTES: u32 = WAVE * 4 + 4 + 4;
/// One tile's metadata: `freqs[256]` (512 B) + four `RANS_WAVE_META_BYTES`.
pub const RANS_TILE_META_BYTES: u32 = RANS_SYMS * 2 + RANS_WAVES_PER_TILE * RANS_WAVE_META_BYTES;

/// Dynamic LDS decode table: one packed entry per slot (`sym | freq << 8 | rem << 20`).
pub const RANS_LUT_BYTES: u32 = RANS_M * 4;
/// Byte offset of `s_freq[256]` (`u16`) after the LUT.
pub const RANS_FREQ_OFFSET_BYTES: u32 = RANS_LUT_BYTES;
/// Byte offset of `s_cdf[257]` (`u16`) after `s_freq`.
pub const RANS_CDF_OFFSET_BYTES: u32 = RANS_FREQ_OFFSET_BYTES + RANS_SYMS * 2;
/// Unrounded LDS bytes: LUT + frequencies + cumulative counts.
const RANS_LDS_USED_BYTES: u32 = RANS_CDF_OFFSET_BYTES + (RANS_SYMS + 1) * 2;
/// Dynamic LDS allocation, rounded up to the 16-byte workgroup scratch alignment.
pub const RANS_LDS_BYTES: u32 = RANS_LDS_USED_BYTES.div_ceil(16) * 16;

const _: () = assert!(RANS_M == 4096);
const _: () = assert!(RANS_L == 65536);
const _: () = assert!(RANS_M.is_power_of_two());
const _: () = assert!(RANS_L.is_power_of_two());
const _: () = assert!(RANS_TILE_BYTES.is_power_of_two());
const _: () = assert!(RANS_WAVES_PER_TILE.is_power_of_two());
const _: () = assert!(RANS_QUAD_BYTES.is_power_of_two());
const _: () = assert!(RANS_TILE_META_BYTES == 1056);
const _: () = assert!(RANS_TILE_BYTES.is_multiple_of(RANS_QUAD_BYTES));
const _: () = assert!(RANS_TILE_BYTES.is_multiple_of(RANS_BLOCK));
const _: () = assert!(RANS_LDS_BYTES.is_multiple_of(16));
const _: () = assert!(RANS_LDS_BYTES == 17424);
