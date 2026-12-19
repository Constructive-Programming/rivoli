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
