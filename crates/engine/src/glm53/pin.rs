//! The resident set and the streamed experts of one open snapshot.

use super::geometry::{Dims, FP8_BLOCK};
use super::snapshot::{EMBED, FINAL_NORM, HEAD, open_experts, placed_bytes};
use super::weights::LayerPin;
use crate::resident::{Fp8Mlp, Fp8Weight, PinCfg};
use crate::routed::{ExpertSlot, ProjSlot};
use crate::seam::ExpertSource;
use crate::v4::f4_pin::{ModelNames, Opened, SnapshotDims, SnapshotPin};
use anyhow::{Result, ensure};
use rivoli_artifact::format::Safetensors;
use rivoli_artifact::glm53_config::Glm53TextConfig;

/// Token rows whose picks one submit carries: a wider pass submits its experts in groups of
/// [`RoutedPool::max_batch`](crate::routed::RoutedPool::max_batch). A second row
/// would double the fetch ring to 64 slots of 25 MB, which come out of the pinned experts.
const SUBMIT_ROWS: usize = 1;

/// The run a pin is opened for.
#[derive(Clone, Copy)]
pub struct PinSpec<'a> {
    pub cfg: &'a Glm53TextConfig,
    pub dims: &'a Dims,
    /// Bytes the engine allocates beside the weights and `dims`' state.
    pub scratch: usize,
}

/// The resident weights and the routed pool.
pub type Pin = SnapshotPin<LayerPin>;

impl Pin {
    /// Open the snapshot at `dir`, decide the partition under `pin.capacity`, place the resident
    /// set and open the pool. The state and the scratch are charged before an expert is pinned.
    /// One device: `pin.secondary_gpu` is not read.
    pub fn open(dir: &str, spec: PinSpec<'_>, pin: PinCfg<'_>) -> Result<Self> {
        let PinSpec {
            cfg,
            dims: d,
            scratch,
        } = spec;
        ensure!(
            matches!(pin.expert_source, ExpertSource::Snapshot),
            "GLM-5.3-Flash streams its experts from the snapshot only"
        );
        let st = Safetensors::open_dir(dir)?;
        let opened = Opened {
            set: open_experts(&st, d)?,
            resident: placed_bytes(d, &st)?,
            st,
        };
        let dims = SnapshotDims {
            label: "GLM-5.3-Flash",
            names: ModelNames {
                embed: EMBED,
                final_norm: FINAL_NORM,
                head: HEAD,
            },
            n_layers: d.layers,
            hidden: d.hidden,
            moe_inter: d.moe.inter,
            vocab: d.vocab,
            rms_norm_eps: d.norm_eps,
            top_k: d.moe.top_k,
            rows: SUBMIT_ROWS,
            fp8_block: FP8_BLOCK,
            state: d.state_bytes(cfg) + scratch,
        };
        let pin = PinCfg {
            secondary_gpu: false,
            ..pin
        };
        Self::assemble(opened, dims, pin, |mut from, n_layers| {
            (0..n_layers)
                .map(|l| LayerPin::place(&mut from, cfg, d, l))
                .collect()
        })
    }
}

/// A streamed expert's slot as the MLP its launchers take, every projection between `hidden` and
/// `inter`.
pub fn expert_mlp(slot: ExpertSlot, hidden: usize, inter: usize) -> Fp8Mlp {
    let weight = |p: ProjSlot, o_dim, i_dim| Fp8Weight {
        packed: p.packed,
        scale: p.scale.cast(),
        block: FP8_BLOCK,
        o_dim,
        i_dim,
    };
    Fp8Mlp {
        gate: weight(slot.gate, inter, hidden),
        up: weight(slot.up, inter, hidden),
        down: weight(slot.down, hidden, inter),
    }
}
