//! The legality table's vocabularies: the accepted spellings of the value-carrying flags and the
//! two lookups every parser, dump header and log line reads them through.

use super::{AttnKind, Mode};

/// `--mode`'s accepted spellings, in variant order. ONE table per vocabulary: the parser,
/// the `--dump-ids` header and any log line all read it, so the spelling a user types and
/// the spelling a dump file records cannot drift apart.
pub const MODES: [(&str, Mode); 3] = [
    ("int3-vq", Mode::Int3Vq),
    ("int4", Mode::Int4),
    ("hybrid", Mode::Hybrid),
];

/// `--attn`'s accepted spellings, in variant order. There is deliberately no `auto`: the
/// old tree's `auto` resolved to `dsa` when the artifact carried indexer weights, and
/// with only the dense path built it could resolve to exactly one thing — a value whose
/// whole purpose is to choose, that cannot choose, is a value that lies.
pub const ATTNS: [(&str, AttnKind); 4] = [
    ("dense", AttnKind::Dense),
    ("streaming", AttnKind::Streaming),
    ("dsa", AttnKind::Dsa),
    ("misa", AttnKind::Misa),
];

/// Resolve one spelling against a vocabulary table, or say what was accepted.
///
/// Generic rather than written per enum: two copies of `match s { "..." => Ok(..) }` share a
/// ~20-token prefix, the duplication `build.rs`'s jscpd gate forbids. The error is a `String`
/// because that is what clap's `value_parser` takes — which costs core no clap dependency.
pub fn parse_in<T: Copy>(table: &[(&'static str, T)], flag: &str, s: &str) -> Result<T, String> {
    table
        .iter()
        .find(|(name, _)| *name == s)
        .map(|(_, v)| *v)
        .ok_or_else(|| {
            let accepted: Vec<&str> = table.iter().map(|(name, _)| *name).collect();
            format!(
                "unknown {flag} value {s:?} (accepted: {})",
                accepted.join(" | ")
            )
        })
}

/// The spelling of a value, from the same table its parser reads.
///
/// The `"?"` fallback is unreachable (`vocabularies_round_trip` asserts every variant reachable
/// through [`Flag::ALL`](super::Flag::ALL) is in its table); it exists because a total function is cheaper than a
/// `Result` no caller could act on.
pub fn name_in<T: Copy + PartialEq>(table: &[(&'static str, T)], v: T) -> &'static str {
    table
        .iter()
        .find(|(_, t)| *t == v)
        .map_or("?", |(name, _)| *name)
}
