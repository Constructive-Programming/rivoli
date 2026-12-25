//! GLM-5.3-Flash's vendored bytes, one declaration for the three gates that read them.

use rivoli_artifact::census::Tsv;

/// The vendored `config.json`, pinned by FNV-1a in `glm53_pins.rs`.
pub const CONFIG: &str =
    include_str!("../../../../docs/measurement/glm53-flash-reference/config.json");

/// shard-file header-bytes header-sha256 header-fnv1a64 tensors file-bytes lfs-sha256.
pub const SHARDS: Tsv = Tsv::new(
    "docs/measurement/glm53-flash-reference/shard-headers.tsv",
    include_str!("../../../../docs/measurement/glm53-flash-reference/shard-headers.tsv"),
);
pub const SHARD_COLS: usize = 7;
