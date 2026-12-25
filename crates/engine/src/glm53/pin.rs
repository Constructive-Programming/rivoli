//! The resident set and the streamed experts of one open snapshot.

use super::geometry::{Dims, FP8_BLOCK};
use super::moe::TABLE_PICKS;
use super::snapshot::{EMBED, FINAL_NORM, HEAD, expert_dims, open_experts, placed_bytes};
use super::weights::LayerPin;
use crate::moe_table::record::Fp8Record;
use crate::resident::{Fp8Mlp, Fp8Weight, PinCfg};
use crate::routed::{ExpertSlot, ProjSlot};
use crate::seam::ExpertSource;
use crate::v4::f4_pin::{ModelNames, Opened, SnapshotDims, SnapshotPin};
use anyhow::{Result, bail, ensure};
use rivoli_artifact::format::{ExpertSet, Safetensors};
use rivoli_artifact::glm53_config::Glm53TextConfig;

/// The run a pin is opened for.
#[derive(Clone, Copy)]
pub struct PinSpec<'a> {
    pub cfg: &'a Glm53TextConfig,
    pub dims: &'a Dims,
    /// Token rows whose picks one submit carries, 1 to 4: a wider pass submits its experts in
    /// groups of [`RoutedPool::max_batch`](crate::routed::RoutedPool::max_batch). Every row adds
    /// slots to the fetch ring, which come out of the pinned experts.
    pub submit_rows: usize,
    /// Bytes the engine allocates beside the weights and `dims`' state.
    pub scratch: usize,
}

/// The resident weights and the routed pool.
pub type Pin = SnapshotPin<LayerPin>;

impl Pin {
    /// Open the snapshot at `dir`, decide the partition under `pin.capacity`, place the resident
    /// set and open the pool. The state and the scratch are charged before an expert is pinned.
    /// One device: `pin.secondary_gpu` is not read. A packed copy (`--expert-copy`) is opened
    /// against the snapshot, and the pool then holds its records.
    pub fn open(dir: &str, spec: PinSpec<'_>, pin: PinCfg<'_>) -> Result<Self> {
        let PinSpec {
            cfg,
            dims: d,
            submit_rows,
            scratch,
        } = spec;
        ensure!(
            (1..=TABLE_PICKS / d.moe.top_k).contains(&submit_rows),
            "{submit_rows} token rows in one submit, of a table launch of {TABLE_PICKS} picks"
        );
        let st = Safetensors::open_dir(dir)?;
        let snap = open_experts(&st, d)?;
        let set = match pin.expert_source {
            ExpertSource::Snapshot => snap,
            ExpertSource::Copy(copy) => ExpertSet::open_copy(copy, dir, &snap, expert_dims(d))?,
            ExpertSource::ScalesInRam => bail!("--scales-in-ram is not built for GLM-5.3-Flash"),
        };
        let opened = Opened {
            set,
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
            n_layers: d.held_layers(),
            hidden: d.hidden,
            moe_inter: d.moe.inter,
            vocab: d.vocab,
            rms_norm_eps: d.norm_eps,
            top_k: d.moe.top_k,
            rows: submit_rows,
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

/// A streamed expert's slot as the record a pool of a packed copy keeps in it.
pub fn expert_record(slot: ExpertSlot, hidden: usize, inter: usize) -> Fp8Record {
    Fp8Record {
        bytes: slot.base,
        hidden,
        inter,
    }
}
