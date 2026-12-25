//! `rans_decode`'s argument block: the compressed `RAN4` record and its uncompressed output.

/// `rans_decode` — Wave32 11-bit 4×-ILP tiled rANS decode from `src` (compressed `RAN4` record)
/// into `dst` (`raw_len` bytes, multiple of 128).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RansDecode {
    pub src: *const u8,
    pub dst: *mut u8,
    pub raw_len: u32,
    pub n_tiles: u32,
}
const _: () = assert!(size_of::<RansDecode>() == 24);

/// The most experts one [`Fp8RansTable`] launch takes: a gate and an up each fill a raw table.
pub const FP8_RANS_TABLE_MAX: usize = crate::decode_ops::FP8_TABLE_MAX / 2;

/// `gemv_fp8_rans_table_gateup` and `gemv_fp8_rans_table_down` — `count` experts, each an `FFP8`
/// record of `[inter, hidden]` gate and up and `[hidden, inter]` down, with the activation row its
/// projection reads (`hidden` f32 for gate and up, `inter` for down).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fp8RansTable {
    pub record: [*const u8; FP8_RANS_TABLE_MAX],
    pub x: [*const f32; FP8_RANS_TABLE_MAX],
    pub out: *mut f32,
    pub count: u32,
    pub hidden: u32,
    pub inter: u32,
}
const _: () = assert!(size_of::<Fp8RansTable>() == 664);

/// `fp8_rans_unpack` — one `FFP8` record into a raw expert slot whose runs start at the byte
/// offsets `runs`: gate, gate scale, up, up scale, down, down scale.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fp8RansUnpack {
    pub record: *const u8,
    pub slot: *mut u8,
    pub runs: [u32; 6],
    pub hidden: u32,
    pub inter: u32,
}
const _: () = assert!(size_of::<Fp8RansUnpack>() == 48);
