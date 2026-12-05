//! DeepSeek-V4.1's shared-attention schedule, as pure data.
//!
//! V4.1 replaces V4-0731's one-compressor-per-layer with four shared slots written in layer
//! order (`docs/investigations/v41-port.md` §3.3; the reference's `SharedAttentionRuntime`:
//! *"layers run in order and every source writes before its consumers read, so one slot each
//! is enough and nothing needs resetting between forwards"*). There is no per-layer table in
//! the reference — a consumer simply reads whatever the latest source left in the slot. That
//! makes the schedule a **max over the producer list**, and it is exactly why a reordered
//! layer loop is silent-wrong: it reads an empty or a stale cache and the text stays fluent.
//!
//! Four independent producer sets, none derivable from another:
//!
//! | slot | producers | consumers |
//! |---|---|---|
//! | `compress_kv` | the 4 KV sources | every ratio > 0 layer |
//! | `index_k` | the 4 KV sources (`owns_k`) | the 4 later index sources |
//! | `topk_idxs` | the 8 index sources | the layers between sources |
//! | `candidates` | layer 20 only | index sources above 20 |
//!
//! The module is data and total functions over it: it names no stream, pointer or format, so
//! the engine — which spends these values on the device — is the only place the state machine
//! can actually go wrong.

/// Text layers, `0..40`. The three DSpark draft layers (40–42) are a different loop and are
/// not scheduled here; their `compress_ratios` tail is `[0, 0, 0]`.
pub const TEXT_LAYERS: usize = 40;

/// The layers whose `Compressor` writes the shared compressed KV, in write order.
pub const KV_SOURCES: [usize; 4] = [2, 8, 14, 20];

/// The layers whose `Indexer` writes the shared index keys and publishes `topk_idxs`.
pub const INDEX_SOURCES: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];

/// The layers carrying an `Engram` block, in application order. The slot is the index into
/// this list (the reference's `layer_hash_index`).
pub const ENGRAM_LAYERS: [usize; 2] = [1, 14];

/// The only level-1 candidate-block producer.
pub const CANDIDATE_SOURCE: usize = 20;
/// Blocks layer 20 keeps per query row.
pub const CANDIDATE_TOPK_BLOCKS: usize = 2_048;
/// Positions per candidate block.
pub const CANDIDATE_BLOCK_SIZE: usize = 8;
/// Compressed positions the candidate mask spans: `topk_blocks · block_size`.
pub const CANDIDATE_POSITIONS: usize = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE;

/// `compress_ratios[0..40]`: 0 = pure sliding-window (layers 0–1), 2 = pair pooling
/// (2–19), 1 = per-token projection (20–39). The granularity change at layer 20 is why the
/// shared cache cannot be one shape for the whole stack.
const RATIOS: [u8; TEXT_LAYERS] = [
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, // 0–19
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 20–39
];

/// A text layer id, `0..TEXT_LAYERS`. A layer is never a bare `usize` in a schedule: the
/// producer lists are indexed by it and an id past the stack would silently wrap a table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LayerId(u8);

impl LayerId {
    /// `Some` for `id < TEXT_LAYERS`, `None` otherwise. Total: the refusal is a value.
    pub const fn new(id: usize) -> Option<Self> {
        if id < TEXT_LAYERS {
            Some(Self(id as u8))
        } else {
            None
        }
    }

    pub const fn get(self) -> usize {
        self.0 as usize
    }
}

/// One layer's whole schedule row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerPlan {
    /// The layer whose compressed KV this layer attends, or `None` when it owns its KV.
    pub kv_source: Option<LayerId>,
    /// The layer whose index selection this layer reuses, or `None` when there is no
    /// compressed path at all (ratio 0).
    pub index_source: Option<LayerId>,
    /// Whether this layer masks its level-2 scores with layer 20's candidate blocks.
    pub candidate_mask: bool,
    /// The Engram slot this layer applies (`0` at layer 1, `1` at layer 14).
    pub engram_slot: Option<u8>,
    /// Compressed-KV pooling ratio: `0` none, `2` pairs, `1` per token.
    pub compress_ratio: u8,
}

/// Every slot for one layer, in one value — the state-machine row a test pins.
pub fn plan(layer: LayerId) -> LayerPlan {
    LayerPlan {
        kv_source: kv_source_layer(layer),
        index_source: index_source_layer(layer),
        candidate_mask: uses_candidate_mask(layer),
        engram_slot: engram_slot(layer),
        compress_ratio: compress_ratio(layer),
    }
}

/// The KV source this layer reads: the most recent producer at or before it. `None` at
/// layers 0–1, which own their sliding-window KV and have no compressed path.
pub fn kv_source_layer(layer: LayerId) -> Option<LayerId> {
    latest_at_or_before(&KV_SOURCES, layer)
}

/// The index source this layer reads, by the same rule. Layers 24/28/32/36 are index
/// sources that do NOT own KV: they publish a selection but read layer 20's `k_cache`.
pub fn index_source_layer(layer: LayerId) -> Option<LayerId> {
    latest_at_or_before(&INDEX_SOURCES, layer)
}

/// The reference's `uses_candidates = 0 <= candidate_source_layer < layer_id`: layer 20
/// publishes the mask and does not consume it, and no layer below 20 may look at it.
pub fn uses_candidate_mask(layer: LayerId) -> bool {
    layer.get() > CANDIDATE_SOURCE
}

/// The Engram slot for this layer, or `None`. Slot order is `ENGRAM_LAYERS` order.
pub fn engram_slot(layer: LayerId) -> Option<u8> {
    ENGRAM_LAYERS
        .iter()
        .position(|&l| l == layer.get())
        .map(|slot| slot as u8)
}

/// `compress_ratios[layer]`. Infallible: [`LayerId`] cannot be past the table.
pub fn compress_ratio(layer: LayerId) -> u8 {
    RATIOS[layer.get()]
}

/// The last source at or before `layer`. The lists are strictly increasing, so the last
/// prefix element is the most recent writer — the one the shared slot holds.
fn latest_at_or_before(sources: &[usize], layer: LayerId) -> Option<LayerId> {
    sources
        .iter()
        .copied()
        .take_while(|&s| s <= layer.get())
        .last()
        .and_then(LayerId::new)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// The expected row for one layer, in `plan`'s field order. `None` for a slot means the
    /// field's own `None`; the numeric fields are the §3.3 tables written out.
    type Row = (usize, Option<usize>, Option<usize>, bool, Option<u8>, u8);

    /// Every layer 0..40, pinned against §3.3. This is the schedule's whole content; a
    /// function that drifted from the table reddens here and nowhere else.
    const EXPECTED: [Row; TEXT_LAYERS] = [
        (0, None, None, false, None, 0),
        (1, None, None, false, Some(0), 0),
        (2, Some(2), Some(2), false, None, 2),
        (3, Some(2), Some(2), false, None, 2),
        (4, Some(2), Some(2), false, None, 2),
        (5, Some(2), Some(2), false, None, 2),
        (6, Some(2), Some(2), false, None, 2),
        (7, Some(2), Some(2), false, None, 2),
        (8, Some(8), Some(8), false, None, 2),
        (9, Some(8), Some(8), false, None, 2),
        (10, Some(8), Some(8), false, None, 2),
        (11, Some(8), Some(8), false, None, 2),
        (12, Some(8), Some(8), false, None, 2),
        (13, Some(8), Some(8), false, None, 2),
        (14, Some(14), Some(14), false, Some(1), 2),
        (15, Some(14), Some(14), false, None, 2),
        (16, Some(14), Some(14), false, None, 2),
        (17, Some(14), Some(14), false, None, 2),
        (18, Some(14), Some(14), false, None, 2),
        (19, Some(14), Some(14), false, None, 2),
        (20, Some(20), Some(20), false, None, 1),
        (21, Some(20), Some(20), true, None, 1),
        (22, Some(20), Some(20), true, None, 1),
        (23, Some(20), Some(20), true, None, 1),
        (24, Some(20), Some(24), true, None, 1),
        (25, Some(20), Some(24), true, None, 1),
        (26, Some(20), Some(24), true, None, 1),
        (27, Some(20), Some(24), true, None, 1),
        (28, Some(20), Some(28), true, None, 1),
        (29, Some(20), Some(28), true, None, 1),
        (30, Some(20), Some(28), true, None, 1),
        (31, Some(20), Some(28), true, None, 1),
        (32, Some(20), Some(32), true, None, 1),
        (33, Some(20), Some(32), true, None, 1),
        (34, Some(20), Some(32), true, None, 1),
        (35, Some(20), Some(32), true, None, 1),
        (36, Some(20), Some(36), true, None, 1),
        (37, Some(20), Some(36), true, None, 1),
        (38, Some(20), Some(36), true, None, 1),
        (39, Some(20), Some(36), true, None, 1),
    ];

    #[test]
    fn every_layer_matches_the_port_docs_table() {
        for (id, kv, idx, cand, eng, ratio) in EXPECTED {
            let layer = LayerId::new(id).unwrap();
            let got = plan(layer);
            assert_eq!(got.kv_source.map(LayerId::get), kv, "layer {id} kv source");
            assert_eq!(got.index_source.map(LayerId::get), idx, "layer {id} index");
            assert_eq!(got.candidate_mask, cand, "layer {id} candidate mask");
            assert_eq!(got.engram_slot, eng, "layer {id} engram slot");
            assert_eq!(got.compress_ratio, ratio, "layer {id} ratio");
        }
    }

    #[test]
    fn the_plan_is_exactly_its_five_accessors() {
        for id in 0..TEXT_LAYERS {
            let layer = LayerId::new(id).unwrap();
            let p = plan(layer);
            assert_eq!(p.kv_source, kv_source_layer(layer));
            assert_eq!(p.index_source, index_source_layer(layer));
            assert_eq!(p.candidate_mask, uses_candidate_mask(layer));
            assert_eq!(p.engram_slot, engram_slot(layer));
            assert_eq!(p.compress_ratio, compress_ratio(layer));
        }
    }

    /// The one ordering invariant the runtime depends on: every consumer reads a producer
    /// that has already run. A reordered loop cannot be caught by a shape check, so the
    /// schedule states it as a property over all 40 layers.
    #[test]
    fn every_consumer_reads_a_producer_at_or_before_it() {
        for id in 0..TEXT_LAYERS {
            let layer = LayerId::new(id).unwrap();
            for source in [kv_source_layer(layer), index_source_layer(layer)]
                .into_iter()
                .flatten()
            {
                assert!(source <= layer, "layer {id} reads a later layer {source:?}");
            }
        }
    }

    /// The producer lists are strictly increasing and start after the ratio-0 head, so the
    /// "latest at or before" rule and the reference's single shared slot agree.
    #[test]
    fn the_source_lists_are_strictly_increasing_past_the_head() {
        for list in [&KV_SOURCES[..], &INDEX_SOURCES[..]] {
            assert!(list.windows(2).all(|w| w[0] < w[1]));
            assert!(list[0] > 1, "layers 0 and 1 own their KV");
            assert!(
                list.iter()
                    .all(|&l| compress_ratio(LayerId::new(l).unwrap()) > 0)
            );
        }
        // Every index source is either a KV source or reads one, and the four that are not
        // own no compressor — the trap §3.3 names.
        for &l in &INDEX_SOURCES {
            let layer = LayerId::new(l).unwrap();
            assert!(kv_source_layer(layer).is_some());
            if !KV_SOURCES.contains(&l) {
                assert_eq!(kv_source_layer(layer).map(LayerId::get), Some(20));
            }
        }
    }

    #[test]
    fn the_candidate_mask_starts_after_its_source() {
        for id in 0..=CANDIDATE_SOURCE {
            assert!(
                !uses_candidate_mask(LayerId::new(id).unwrap()),
                "layer {id}"
            );
        }
        for id in (CANDIDATE_SOURCE + 1)..TEXT_LAYERS {
            assert!(uses_candidate_mask(LayerId::new(id).unwrap()), "layer {id}");
        }
        assert_eq!(CANDIDATE_POSITIONS, 16_384);
    }

    #[test]
    fn engram_slots_are_layers_1_and_14() {
        assert_eq!(engram_slot(LayerId::new(1).unwrap()), Some(0));
        assert_eq!(engram_slot(LayerId::new(14).unwrap()), Some(1));
        let others: Vec<usize> = (0..TEXT_LAYERS)
            .filter(|&l| engram_slot(LayerId::new(l).unwrap()).is_none())
            .collect();
        assert_eq!(others.len(), TEXT_LAYERS - ENGRAM_LAYERS.len());
        assert!(!others.contains(&1) && !others.contains(&14));
    }

    #[test]
    fn the_ratio_changes_granularity_at_layer_20() {
        assert_eq!(compress_ratio(LayerId::new(19).unwrap()), 2);
        assert_eq!(compress_ratio(LayerId::new(20).unwrap()), 1);
        // A consumer's ratio equals its source's in every group, so `compress_len =
        // end_pos / ratio` stays consistent across the shared cache.
        for id in 0..TEXT_LAYERS {
            let layer = LayerId::new(id).unwrap();
            if let Some(source) = kv_source_layer(layer) {
                assert_eq!(compress_ratio(layer), compress_ratio(source), "layer {id}");
            }
        }
    }

    #[test]
    fn a_layer_id_past_the_stack_is_refused() {
        assert_eq!(LayerId::new(TEXT_LAYERS), None);
        assert_eq!(LayerId::new(usize::MAX), None);
        assert_eq!(LayerId::new(TEXT_LAYERS - 1).map(LayerId::get), Some(39));
    }
}
