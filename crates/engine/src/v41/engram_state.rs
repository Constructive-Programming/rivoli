//! The Engram blocks' per-engine state: the two side tables, the device and host staging one
//! apply needs, the in-flight background prefetch, and the resident gate weights. Built in one
//! place so the engine allocates them as one value; [`super::engram`] stays the host-only row
//! fetch and dequant its header says it is.

use super::engram::EngramTables;
use super::geometry::Geom;
use crate::device::DeviceBuf;
use crate::v41::pin::V41Pin;
use anyhow::{Context, Result};
use rivoli_artifact::quant::read_f32;
use rivoli_core::v41_schedule::ENGRAM_LAYERS;

const ENGRAM_ROW_F32: usize =
    rivoli_artifact::engram::HASH_COLS * rivoli_artifact::engram::HEAD_DIM;

/// The Engram state of one engine, `max_m` rows wide.
pub(super) struct EngramState {
    pub(super) tables: EngramTables,
    pub(super) rows: DeviceBuf,
    pub(super) kv: DeviceBuf,
    pub(super) rows_host: Vec<f32>,
    pub(super) h_host: Vec<u8>,
    /// In-flight background prefetch of layers 1 and 14 Engram rows (launched at layer 0).
    pub(super) prefetch: [Option<std::thread::JoinHandle<Result<Vec<f32>>>>; 2],
    /// `q_weight · k_weight` resident on device (`[hc · dim]` f32 per Engram slot).
    pub(super) weight: Vec<DeviceBuf>,
}

impl EngramState {
    /// Open the side tables in `dir` and allocate staging for `max_m` rows.
    pub(super) fn new(dir: &str, pin: &V41Pin, geom: &Geom, max_m: usize) -> Result<Self> {
        let f32s = |n: usize| DeviceBuf::new(n * size_of::<f32>());
        Ok(Self {
            tables: EngramTables::open(dir)?,
            rows: f32s(max_m * ENGRAM_ROW_F32)?,
            kv: f32s(max_m * (geom.hc_dim() + geom.dim))?,
            rows_host: vec![0.0; max_m * ENGRAM_ROW_F32],
            h_host: Vec::new(),
            prefetch: [None, None],
            weight: engram_weights(pin, geom.hc_dim())?,
        })
    }
}

/// `q_weight · k_weight` per Engram slot, computed once at construction and uploaded to device
/// so `launch_engram_gate_f32` runs without host round-trips.
fn engram_weights(pin: &V41Pin, width: usize) -> Result<Vec<DeviceBuf>> {
    let mut out = Vec::with_capacity(ENGRAM_LAYERS.len());
    for &l in ENGRAM_LAYERS.iter() {
        let ew = pin
            .layer(l)?
            .engram
            .as_ref()
            .with_context(|| format!("Engram layer {l} has no block in this artifact"))?;
        let mut q = Vec::new();
        let mut k = Vec::new();
        // SAFETY: `q`/`k` are the pin's `[hc, dim]` f32 placements, outliving this call;
        // no kernel is in flight at construction.
        unsafe {
            DeviceBuf::copy_out_raw(ew.q.cast(), width * size_of::<f32>(), &mut q)?;
            DeviceBuf::copy_out_raw(ew.k.cast(), width * size_of::<f32>(), &mut k)?;
        }
        let prod: Vec<f32> = read_f32(&q)
            .iter()
            .zip(read_f32(&k).iter())
            .map(|(a, b)| a * b)
            .collect();
        let mut dev = DeviceBuf::new(width * size_of::<f32>())?;
        dev.copy_in_at(0, crate::device::as_le_bytes(&prod))?;
        out.push(dev);
    }
    Ok(out)
}
