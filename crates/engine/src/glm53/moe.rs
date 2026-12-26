//! The feed-forward half of a layer: the dense mlp of the first layers, and the routed mixture
//! whose experts stream through the pool.
//!
//! What a pass holds and how a row routes are arithmetic, so they are here and tested without a
//! device; [`run`] launches.

use super::geometry::{Dims, MoeGeom};
use crate::seam::ExpertSource;
use anyhow::Result;
use rivoli_artifact::format::RoutedFmt;
use rivoli_core::num::Scoring;
use rivoli_core::routing::{RoutePolicy, RouteScale, RowRouter, topk_into};

rocm_mods!(run);

/// The most rows one resident mlp or one expert takes per launch. It sizes the gate and up
/// buffers, which at a dense layer's inner width would otherwise take 200 MB for a full tile; the
/// fp8 kernels read a weight again every few rows, so a shorter launch costs no extra reads.
pub const MLP_ROWS: usize = 256;

/// The most `(row, rank)` picks one table launch carries: a step of four rows.
pub const TABLE_PICKS: usize = 32;

/// Experts a row's guess names, best first, for the reads ahead of its layer. Measured at a
/// 90 GiB budget, 160 greedy tokens, against no reads ahead: 4 decodes 7% faster (6% with drafts),
/// 6 decodes 5% faster (1% with drafts), 8 no faster. Of 4's reads 15% were for nothing, of the two
/// more at 6 another 36%, of the two after that 55%.
pub const GUESSED: usize = 4;

/// What the pool's slots hold, which is all the feed-forward half needs to know of the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    /// An expert's three matrices.
    Raw,
    /// An expert's compressed record, from a packed copy of the snapshot.
    Records,
}

impl Held {
    pub fn of(source: &ExpertSource) -> Self {
        match source {
            ExpertSource::Copy(_) => Self::Records,
            ExpertSource::Snapshot | ExpertSource::ScalesInRam => Self::Raw,
        }
    }
}

/// The device buffers of one pass, in f32.
#[derive(Clone, Copy, Debug)]
pub struct MoeExtents {
    /// `[rows][hidden]`: the quantised input.
    pub xq: usize,
    /// `[rows][experts]`.
    pub logits: usize,
    /// `[rows][hidden]`: the shared expert's output.
    pub shared: usize,
    /// `[rows][top_k][hidden]`: every pick's output at its rank, 268 MB at 2,048 rows.
    pub ranks: usize,
    /// `[MLP_ROWS][hidden]`: one expert's rows.
    pub gathered: usize,
    /// `[MLP_ROWS][the wider inner width]`, one for the gate and one for the up.
    pub inner: usize,
    /// `[2 · TABLE_PICKS][inter]`: a table launch's gates and ups.
    pub table_inner: usize,
    /// `[MLP_ROWS or TABLE_PICKS][hidden]`: outputs on their way to `ranks`.
    pub down: usize,
    /// One raw expert slot, the record of the expert a tile is on; none over raw slots.
    pub unpacked: usize,
}

impl MoeExtents {
    pub fn new(d: &Dims, held: Held) -> Self {
        let slot = RoutedFmt::Fp8.geometry(d.hidden, d.moe.inter).0;
        let (tile, picks) = (d.rows.min(MLP_ROWS), d.rows * d.moe.top_k);
        let table = picks.min(TABLE_PICKS);
        Self {
            xq: d.rows * d.hidden,
            logits: d.rows * d.moe.experts,
            shared: d.rows * d.hidden,
            ranks: picks * d.hidden,
            gathered: tile * d.hidden,
            inner: tile * d.dense_inter.max(d.moe.inter),
            table_inner: 2 * table * d.moe.inter,
            down: tile.max(table) * d.hidden,
            unpacked: match held {
                Held::Raw => 0,
                Held::Records => slot / size_of::<f32>(),
            },
        }
    }

    /// Device bytes of the whole scratch.
    pub const fn bytes(&self) -> usize {
        let rows = self.xq + self.logits + self.shared + self.ranks;
        let tiles = self.gathered + 2 * self.inner + self.table_inner + self.down + self.unpacked;
        (rows + tiles) * size_of::<f32>()
    }
}

/// A pass's picks, `[rows][top_k]` in rank order: the expert, and the weight of its output.
pub struct Routes {
    router: RowRouter,
    pub experts: Vec<usize>,
    pub weights: Vec<f32>,
}

impl Routes {
    pub fn new(g: MoeGeom) -> Self {
        let policy = RoutePolicy {
            top_k: g.top_k,
            scoring: Scoring::Sigmoid,
        };
        Self {
            router: RowRouter::new(g.experts, policy, RouteScale(g.route_scale)),
            experts: Vec::new(),
            weights: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.experts.clear();
        self.weights.clear();
    }

    /// Route one more row from its `[experts]` logits, little-endian f32.
    pub fn push(&mut self, logits: &[u8], bias: &[f32]) -> Result<()> {
        for (expert, weight) in self.router.route(logits, bias)? {
            self.experts.push(expert);
            self.weights.push(weight);
        }
        Ok(())
    }

    /// The [`GUESSED`] experts a row's logits put first. Drops the routes held.
    pub fn lead(&mut self, logits: &[u8], bias: &[f32]) -> Result<Vec<usize>> {
        self.clear();
        self.push(logits, bias)?;
        let mut lead = Vec::new();
        topk_into(self.choice(), GUESSED, &mut lead);
        Ok(lead)
    }

    /// The last row's scores with the bias added, what the pool's trace records.
    pub fn choice(&self) -> &[f32] {
        self.router.choice()
    }
}

/// Where pick `i` of a pass goes: `(row, rank)`.
pub fn place(i: usize, top_k: usize) -> (u32, u32) {
    ((i / top_k) as u32, (i % top_k) as u32)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom
mod tests {
    use super::*;
    use crate::glm53::geometry::tests::shipped;

    /// The scratch against the shapes written out: a decode step, and the widest tile, over raw slots
    /// and over records.
    #[test]
    fn the_scratch_is_its_shapes() {
        let cfg = shipped();
        let held = |rows, h| MoeExtents::new(&Dims::new(&cfg, 4096, rows).unwrap(), h).bytes();
        let bytes = |rows| held(rows, Held::Raw);
        let step = 4096 + 288 + 4096 + 8 * 4096 + 4096 + 2 * 12_288 + 16 * 2048 + 8 * 4096;
        assert_eq!(bytes(1), step * 4);
        let rows = 2048 * (4096 + 288 + 4096 + 8 * 4096);
        let tile = 256 * (4096 + 2 * 12_288 + 4096);
        assert_eq!(bytes(2048), (rows + tile + 64 * 2048) * 4);
        // A pool of records adds the one raw slot a tile unpacks into.
        for rows in [1, 2048] {
            assert_eq!(held(rows, Held::Records) - bytes(rows), 25_174_016);
        }
    }

    /// Four experts, two picks. The bias puts expert 0 first though it scores lowest, and its
    /// weight is still the score's.
    #[test]
    fn the_bias_moves_the_choice_and_not_the_weights() {
        let g = MoeGeom {
            experts: 4,
            top_k: 2,
            inter: 1,
            route_scale: 2.5,
        };
        // sigmoid: 1/4, 3/4, 1/2, 1/2.
        let logits: Vec<u8> = [-(3f32.ln()), 3f32.ln(), 0.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut routes = Routes::new(g);
        routes.push(&logits, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        routes.push(&logits, &[0.0; 4]).unwrap();
        // The tie of experts 2 and 3 goes to the lower id.
        assert_eq!(routes.experts, [0, 1, 1, 2]);
        let want = [0.625, 1.875, 1.5, 1.0];
        for (got, want) in routes.weights.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{got} against {want}");
        }
        assert_eq!(
            [0, 1, 2, 3].map(|i| place(i, 2)),
            [(0, 0), (0, 1), (1, 0), (1, 1)]
        );
        routes.clear();
        assert!(routes.experts.is_empty() && routes.weights.is_empty());
    }
}
