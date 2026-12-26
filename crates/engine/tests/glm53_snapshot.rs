//! The upstream GLM-5.3-Flash snapshot as the engine reads it: which tensors it places and the
//! bytes they take, and the slot its routed experts stream into.
//!
//! The byte count is held to the vendored header census, the vendored tiny snapshot and, live
//! (`RIVOLI_GLM53_CKPT`), the checkpoint's own headers. On the device the tiny snapshot's
//! resident set is opened whole: the span it fills must be the count, and two tensors are read
//! back.

#![allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom

#[path = "../../artifact/tests/common/live.rs"]
mod live;

use rivoli_artifact::census::glm53::{FAMILIES, STATUS_VISION};
use rivoli_artifact::census::inkling::dtype_of;
use rivoli_artifact::census::{
    COL_BYTES_PER, COL_COUNT, COL_DTYPE, COL_EXAMPLE, COL_STATUS, COLS, Row,
};
use rivoli_artifact::format::{ExpertSet, RoutedFmt, Safetensors};
use rivoli_artifact::glm53_config::{Glm53Config, Glm53TextConfig};
use rivoli_engine::glm53::geometry::Dims;
use rivoli_engine::glm53::snapshot::{TRUNK, open_experts, placed_bytes, placed_len};
use std::path::Path;

const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../oracles/tests/glm53-flash-tiny/fp8-1"
);

const REFERENCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/measurement/glm53-flash-reference"
);

/// The decoder without its experts and router biases as stored, then what widening adds: the
/// hyper-connection matrices, the short convolutions, the norms with the pooling place tables.
const PLACED: usize = 15_225_945_080 + 70_778_880 + 6_684_672 + 816_128;

/// The census status of the draft layer's families.
const STATUS_DRAFT: &str = "EXCLUDED-v1-MTP";

/// Bytes of one routed expert as stored.
const EXPERT: usize = 6144 + 25_165_824;

/// What the draft layer adds: its 7,493,399,168 stored bytes without the 288 experts and the
/// router's bias, then what widening its norms and place table adds.
const DRAFT_PLACED: usize = 7_493_399_168 - 288 * EXPERT - 288 * 4 + 46_592;

/// Gate, gate scale, up, up scale, down, down scale in a shipped expert's slot, and its stride.
const SLOT: ([usize; 6], usize) = ([8_396_800, 2048, 16_785_408, 4096, 8192, 0], 25_174_016);

/// `dir`'s text config without the shipped pins, which refuse the tiny widths.
fn config(dir: &str) -> Glm53TextConfig {
    let json = std::fs::read_to_string(Path::new(dir).join("config.json")).unwrap();
    serde_json::from_str::<Glm53Config>(&json).unwrap().text
}

fn dims(cfg: &Glm53TextConfig) -> Dims {
    Dims::new(cfg, 256, 1).unwrap()
}

fn open(dir: &str) -> (Dims, Safetensors, ExpertSet) {
    let (dims, st) = (dims(&config(dir)), Safetensors::open_dir(dir).unwrap());
    let set = open_experts(&st, &dims).unwrap();
    (dims, st, set)
}

/// One family of the vendored census.
struct Family {
    status: String,
    /// The name of its first tensor.
    name: String,
    count: usize,
    /// Device bytes of all its tensors in the asked run.
    placed: usize,
}

fn families(dims: &Dims) -> Vec<Family> {
    let family = |row: &Row<'_>| {
        let dtype = dtype_of(row.str_at(COL_DTYPE).unwrap()).unwrap();
        let stored = row.u64_at(COL_BYTES_PER, "bytes").unwrap() as usize;
        let count = row.u64_at(COL_COUNT, "count").unwrap() as usize;
        let name = row.str_at(COL_EXAMPLE).unwrap().to_owned();
        Family {
            status: row.str_at(COL_STATUS).unwrap().to_owned(),
            count,
            placed: count * placed_len(dims, &name, dtype, stored),
            name,
        }
    };
    FAMILIES.rows(COLS).unwrap().iter().map(family).collect()
}

/// The draft layer is charged to a run that drafts and to no other, and the vision tower to none.
#[test]
fn the_placed_bytes_are_the_censuss_layers_at_their_device_widths() {
    let plain = dims(&config(REFERENCE));
    let placed = |dims: &Dims| {
        let all = families(dims);
        ["v1", STATUS_DRAFT, STATUS_VISION].map(|status| {
            let of = all.iter().filter(|f| f.status == status);
            of.map(|f| f.placed).sum::<usize>()
        })
    };
    assert_eq!(placed(&plain), [PLACED, 0, 0]);
    let drafting = plain.drafting(1).unwrap();
    assert_eq!(placed(&drafting), [PLACED, DRAFT_PLACED, 0]);
}

/// Each of the draft layer's 1,760 tensors is placed, streamed as one of its experts, or read on
/// the host.
#[test]
fn every_tensor_of_the_draft_layer_has_a_use() {
    let drafting = dims(&config(REFERENCE)).drafting(1).unwrap();
    let (mut placed, mut streamed, mut host) = (0, 0, Vec::new());
    for f in families(&drafting) {
        if f.status != STATUS_DRAFT {
            continue;
        }
        let rest = f.name.strip_prefix(TRUNK).unwrap();
        let rest = rest.strip_prefix("layers.45.").unwrap();
        match f.placed {
            0 if rest.starts_with("mlp.experts.") => streamed += f.count,
            0 => host.push((rest.to_owned(), f.count)),
            _ => placed += f.count,
        }
    }
    assert_eq!((placed, streamed), (31, 1728));
    let bias = "mlp.gate.e_score_correction_bias".to_owned();
    assert_eq!(host, [(bias, 1)]);
}

#[test]
fn the_tiny_snapshots_experts_open_at_the_formats_slot() {
    let (dims, _, set) = open(TINY);
    assert_eq!((set.layers(), set.n_experts()), (1..2, 4));
    assert_eq!(set.fmt(), RoutedFmt::Fp8);
    // Three one-tile scales from byte 0, then three 128 x 128 weights from the next block.
    assert_eq!(set.slot_offsets(), [20_480, 4, 36_864, 8, 4096, 0]);
    assert_eq!(
        set.expert_slot(),
        RoutedFmt::Fp8.geometry(dims.hidden, dims.moe.inter).0
    );
}

#[test]
fn the_live_snapshot_opens_at_the_shipped_slot_and_resident_size() {
    let hole = "the resident byte counts and all 12,384 experts' layouts";
    let Some(dir) = live::glm53_source("glm53 live snapshot layout", hole) else {
        return;
    };
    let dir = dir.to_str().unwrap();
    Glm53Config::load(dir).unwrap();
    let (dims, st, set) = open(dir);
    assert_eq!(placed_bytes(&dims, &st).unwrap(), PLACED);
    assert_eq!((set.layers(), set.n_experts()), (3..45, 288));
    assert_eq!((set.slot_offsets(), set.expert_slot()), SLOT);
    let runs = |l, e| -> Vec<_> {
        let regions = set.read_regions(l, e).unwrap();
        regions.iter().map(|r| (r.span.len, r.slot_off)).collect()
    };
    for (l, e) in [(3, 0), (44, 287)] {
        assert_eq!(runs(l, e), [(6144, 0), (25_165_824, 8192)]);
    }
    let drafting = dims.drafting(1).unwrap();
    let with = placed_bytes(&drafting, &st).unwrap();
    assert_eq!(with, PLACED + DRAFT_PLACED);
    let set = open_experts(&st, &drafting).unwrap();
    assert_eq!((set.layers(), set.slot_offsets()), (3..46, SLOT.0));
    println!("  glm53 snapshot: {PLACED} B placed, {with} B drafting, experts of one layout");
}

#[cfg(feature = "rocm")]
mod placed {
    use super::*;
    use rivoli_artifact::format::Dtype;
    use rivoli_engine::device::DeviceBuf;
    use rivoli_engine::glm53::pin::{Pin, PinSpec};
    use rivoli_engine::moe_table::stream::expert_mlp;
    use rivoli_engine::resident::{Fp8Weight, PinCfg};
    use rivoli_engine::routed::slot_at;

    /// Every projection of a shipped slot at its own offset and shape. No device.
    #[test]
    fn a_slot_is_an_mlp_at_the_shipped_offsets() {
        let (off, stride) = SLOT;
        let slot = vec![0u8; stride];
        let base = slot.as_ptr();
        // SAFETY: every offset lies inside the `stride` bytes `slot` owns.
        let mlp = expert_mlp(unsafe { slot_at(base, &off) }, 4096, 2048);
        let at = |w: Fp8Weight| {
            let packed = w.packed as usize - base as usize;
            let scale = w.scale as usize - base as usize;
            (packed, scale, w.o_dim, w.i_dim, w.block)
        };
        assert_eq!(at(mlp.gate), (off[0], off[1], 2048, 4096, 128));
        assert_eq!(at(mlp.up), (off[2], off[3], 2048, 4096, 128));
        assert_eq!(at(mlp.down), (off[4], off[5], 4096, 2048, 128));
    }

    fn open_pin(dims: &Dims, scratch: usize, capacity: usize) -> anyhow::Result<Pin> {
        let cfg = &config(TINY);
        let spec = PinSpec {
            cfg,
            dims,
            submit_rows: 1,
            scratch,
        };
        Pin::open(TINY, spec, PinCfg::stock(capacity))
    }

    /// The refusal comes before any allocation, so this one needs no device either.
    #[test]
    fn a_budget_below_the_floor_names_the_state() {
        let cfg = config(TINY);
        let (dims, scratch) = (dims(&cfg), 12_345);
        let opened = open_pin(&dims, scratch, 1 << 20);
        let err = format!("{:#}", opened.err().unwrap());
        let state = dims.state_bytes(&cfg) + scratch;
        for want in [
            "has 1048576 (GLM-5.3-Flash pin, --max-mem; ".to_owned(),
            format!("; {state} B of it the state and scratch at this --ctx)"),
        ] {
            assert!(err.contains(&want), "wanted {want:?}; got {err:?}");
        }
    }

    #[test]
    fn the_tiny_resident_set_fills_its_count_and_reads_back() {
        let (dims, st, _) = open(TINY);
        let pin = open_pin(&dims, 0, 1 << 30).unwrap();
        let read = |at: *const u8, len: usize| {
            let mut out = Vec::new();
            // SAFETY: `at` heads a placement of `len` bytes in the live tier, and nothing runs.
            unsafe { DeviceBuf::copy_out_raw(at, len, &mut out) }.unwrap();
            out
        };
        for (name, w) in [
            ("lm_head.weight", pin.head),
            ("model.language_model.embed_tokens.weight", pin.embed),
        ] {
            let (want, shape) = st.typed(name, Dtype::Bf16).unwrap();
            assert_eq!(shape, [w.o_dim, w.i_dim], "{name}");
            assert!(read(w.packed.cast(), want.len()) == want, "{name}");
        }
        // The embedding is placed first and the last layer's second norm last, each placement on
        // a 256-byte boundary.
        let last = pin.layer(pin.n_layers() - 1).unwrap().norm[1];
        let end = last as usize + dims.hidden * size_of::<f32>();
        let counted: usize = st
            .names()
            .into_iter()
            .map(|name| {
                let (bytes, dtype, _) = st.raw(name).unwrap();
                placed_len(&dims, name, dtype, bytes.len()).next_multiple_of(256)
            })
            .sum();
        assert_eq!(end - pin.embed.packed as usize, counted);
        assert_eq!(
            (pin.routed.max_batch(), pin.secondary_moe.is_none()),
            (2, true)
        );
    }
}
