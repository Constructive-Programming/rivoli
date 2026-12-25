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

// ── Fused MXFP8 MoE rANS (`FMX8` / `ExpertHeader v4`) ────────────────────────────────────

/// Fused MXFP8 rANS probability precision: `M = 2^11 = 2048` (halves LUT LDS vs 12-bit so
/// 7 WGs/CU = 28 waves/CU fit in 64 KiB LDS on `gfx1151`, at ~0.1–0.5% ratio cost).
pub const FMX8_BITS: u32 = 11;
/// Fused MXFP8 rANS frequency total (`1 << FMX8_BITS`).
pub const FMX8_M: u32 = 1 << FMX8_BITS;
/// Fused MXFP8 rANS record magic (`b"FMX8"` little-endian).
pub const FMX8_MAGIC: u32 = 0x3858_4D46;
/// Fused FP8 (e4m3, f32 scales per 128x128 block) rANS record magic (`b"FFP8"` little-endian).
/// The record is `FMX8`'s with the same geometry; its scale section is the slot's three f32
/// grids (gate, up, down) and a row is read by dwords only.
pub const FFP8_MAGIC: u32 = 0x3850_4646;
/// Number of workgroups (blocks) per expert per pass in a fused MXFP8 record.
pub const FMX8_GROUPS: u32 = 32;
/// Waves per workgroup in fused MXFP8 MoE (128 threads = 4 waves, matching `RANS_WAVES_PER_TILE`).
pub const FMX8_WAVES_PER_GROUP: u32 = 4;
/// Total independent waves per pass per expert (`FMX8_GROUPS * FMX8_WAVES_PER_GROUP = 128`).
pub const FMX8_WAVES_PER_PASS: u32 = FMX8_GROUPS * FMX8_WAVES_PER_GROUP;
/// Threads per workgroup for fused MXFP8 MoE kernels.
pub const FMX8_BLOCK: u32 = WAVE * FMX8_WAVES_PER_GROUP;
/// Independent rANS states per lane (4-state ILP: one step produces one 4-byte `u32` quad).
pub const FMX8_STATES_PER_LANE: u32 = 4;
/// Fixed header bytes at offset 0 of an `FMX8` record (8 `u32` fields).
pub const FMX8_HEADER_BYTES: u32 = 32;
/// Per-wave metadata bytes: `4 * 32` `u32` init states (512 B) + `stream_off: u32` (4 B).
pub const FMX8_WAVE_META_BYTES: u32 = FMX8_STATES_PER_LANE * WAVE * 4 + 4;
/// Per-pass metadata bytes: `freqs[256]` (512 B) + `FMX8_WAVES_PER_PASS * FMX8_WAVE_META_BYTES`.
pub const FMX8_PASS_META_BYTES: u32 = RANS_SYMS * 2 + FMX8_WAVES_PER_PASS * FMX8_WAVE_META_BYTES;
/// Dynamic LDS decode table for 11-bit fused rANS: `2048 * 4 = 8192` bytes.
pub const FMX8_LUT_BYTES: u32 = FMX8_M * 4;
/// Byte offset of `s_freq[256]` (`u16`) in LDS after the 11-bit LUT.
pub const FMX8_FREQ_OFFSET_BYTES: u32 = FMX8_LUT_BYTES;
/// Byte offset of `s_cdf[257]` (`u16`) in LDS after `s_freq`.
pub const FMX8_CDF_OFFSET_BYTES: u32 = FMX8_FREQ_OFFSET_BYTES + RANS_SYMS * 2;
/// Unrounded LDS bytes for LUT + freq/cdf during `build_lut_lds`.
const FMX8_LDS_USED_BYTES: u32 = FMX8_CDF_OFFSET_BYTES + (RANS_SYMS + 1) * 2;
/// Byte offset of the per-wave LDS stream ring buffers (overlapping `s_freq`/`s_cdf` after
/// `build_lut_lds`).
pub const FMX8_STAGE_OFFSET_BYTES: u32 = FMX8_LUT_BYTES;
/// Total LDS bytes for LUT + per-wave double-buffered stream rings (`8192 + 4 * 1024 = 12288` B,
/// fitting 5 WGs/CU = 20 waves/CU in 64 KiB LDS on `gfx1151`).
const FMX8_STAGE_TOTAL_BYTES: u32 =
    FMX8_STAGE_OFFSET_BYTES + FMX8_WAVES_PER_GROUP * RANS_WAVE_STAGE_U16S * 2;
/// Dynamic LDS allocation for fused MXFP8 rANS, 16-byte aligned (`12288` bytes).
pub const FMX8_LDS_BYTES: u32 = {
    let raw = if FMX8_LDS_USED_BYTES > FMX8_STAGE_TOTAL_BYTES {
        FMX8_LDS_USED_BYTES
    } else {
        FMX8_STAGE_TOTAL_BYTES
    };
    raw.div_ceil(16) * 16
};

const _: () = assert!(FMX8_M == 2048);
const _: () = assert!(FMX8_WAVES_PER_PASS == 128);
const _: () = assert!(FMX8_WAVE_META_BYTES == 516);
const _: () = assert!(FMX8_PASS_META_BYTES == 512 + 128 * 516);
const _: () = assert!(FMX8_LDS_BYTES == 12288);

// ── Fused FP8 rANS (`FFP8`): the `FMX8` geometry, other scales ───────────────────────────────

/// Weights per side of the square one `FFP8` f32 scale covers.
pub const FFP8_SCALE_TILE: u32 = 128;
/// Workgroups that unpack one record: `FMX8_GROUPS` for gate and up, then as many for down.
pub const FFP8_UNPACK_GROUPS: u32 = 2 * FMX8_GROUPS;
const _: () = assert!(FFP8_SCALE_TILE == WAVE * FMX8_STATES_PER_LANE);
