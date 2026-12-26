//! # rivoli-core — pure planning, no device, no formats, no features
//!
//! Everything here is a total function over plain data: residency partitioning,
//! arena geometry, cache policies, traversal spans, the (arch × flag) legality
//! table, the gate taxonomy, tolerances-with-provenance, and the Belady replay.
//! The engine crate is the interpreter that spends the values emitted here on a
//! device; nothing in this crate can name a stream, a pointer, or a weight format.
//!
//! The layering is load-bearing, not stylistic: `Fmt` lives in `rivoli-artifact`,
//! which this crate does not depend on, so a residency decision that selects
//! arithmetic — the old tree's hybrid defect, where `--max-mem` changed the output
//! text — cannot be expressed here at all.

pub mod arena;
pub mod cache;
pub mod hash;
pub mod hybrid;
pub mod legality;
pub mod num;
pub mod read_ahead;
pub mod residency;
pub mod routing;
pub mod secondary;
pub mod v41_schedule;
