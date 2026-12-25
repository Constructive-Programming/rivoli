//! GLM-5.3-Flash: linear attention and indexed sparse attention over hyper-connected residual
//! streams, with a streamed fp8 mixture read from the upstream snapshot in place.
//!
//! Every sublayer takes `rows` consecutive tokens, so a prefill tile and a decode step are one
//! path at two widths.

pub mod geometry;
pub mod linear;
pub mod moe;
pub mod snapshot;

rocm_mods!(engine, pin, project, sparse, weights);
