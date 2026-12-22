//! The vendored W8A8 operator goldens, listed once for every test binary that reads them: the
//! anchor gate (`w8a8_anchor.rs`, which holds each file to its `len` and `fnv` here and to the
//! sha256s of `w8a8_anchor/provenance.json`) and the engine's suites, through
//! `crates/engine/tests/w8a8/mod.rs`.
//!
//! Included with `#[path]` beside `golden_read.rs`, whose [`Vendored`] it names through the
//! including crate's `golden_read` module.

use super::golden_read::Vendored;

/// The anchor's two salts, which every golden file name carries.
pub const SALTS: [&str; 2] = ["w8a8-anchor-1", "w8a8-anchor-2"];

/// Arm w8a8-gold3-A's six files (2026-12-16), byte-identical to arm B's, and the real-weight rows
/// of the model-level arm A-replay (2026-12-22, `w8a8_real.rs`), captured once. `len` and `fnv`
/// recomputed from the copies in the tree; their sha256s, the witness verdict of each arm and
/// the repeat verdict are in `w8a8_anchor/provenance.json`, which `w8a8_anchor/fixture.rs` holds
/// to these bytes.
pub const GOLDENS: &[Vendored] = &[
    Vendored {
        name: "w8a8-anchor-decode-w8a8-anchor-1.bin",
        bytes: include_bytes!("../w8a8-anchor-decode-w8a8-anchor-1.bin"),
        len: 709_413,
        fnv: 0x18af_8b6d_bac5_ef26,
    },
    Vendored {
        name: "w8a8-anchor-decode-w8a8-anchor-2.bin",
        bytes: include_bytes!("../w8a8-anchor-decode-w8a8-anchor-2.bin"),
        len: 709_410,
        fnv: 0x98c1_2ccd_918b_8500,
    },
    Vendored {
        name: "w8a8-anchor-prefill-w8a8-anchor-1.bin",
        bytes: include_bytes!("../w8a8-anchor-prefill-w8a8-anchor-1.bin"),
        len: 3_496_103,
        fnv: 0x12f5_1da8_d1db_2b21,
    },
    Vendored {
        name: "w8a8-anchor-prefill-w8a8-anchor-2.bin",
        bytes: include_bytes!("../w8a8-anchor-prefill-w8a8-anchor-2.bin"),
        len: 3_496_100,
        fnv: 0xd44a_5bad_fd71_614f,
    },
    Vendored {
        name: "w8a8-anchor-real-rows.bin",
        bytes: include_bytes!("../w8a8-anchor-real-rows.bin"),
        len: 4_945_042,
        fnv: 0x4e7b_e8e0_0f0b_2a11,
    },
    Vendored {
        name: "w8a8-anchor-tables-w8a8-anchor-1.bin",
        bytes: include_bytes!("../w8a8-anchor-tables-w8a8-anchor-1.bin"),
        len: 2_978_986,
        fnv: 0xa49b_0668_a43d_1b70,
    },
    Vendored {
        name: "w8a8-anchor-tables-w8a8-anchor-2.bin",
        bytes: include_bytes!("../w8a8-anchor-tables-w8a8-anchor-2.bin"),
        len: 2_978_983,
        fnv: 0x847c_ad83_d068_ce35,
    },
];

/// The golden file of `kind` (`decode`, `prefill` or `tables`) and `salt`; the unsalted
/// real-weight file is kind `real`, "salt" `rows`.
pub fn golden_bytes(kind: &str, salt: &str) -> &'static [u8] {
    let name = format!("w8a8-anchor-{kind}-{salt}.bin");
    GOLDENS
        .iter()
        .find(|v| v.name == name)
        .unwrap_or_else(|| panic!("{name} is not in GOLDENS"))
        .bytes
}
