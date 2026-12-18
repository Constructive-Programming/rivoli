//! The layout-equivalence gate for reading DeepSeek-V4.1-1214 IN PLACE: what the snapshot
//! loader's views return — the routed experts' regions, the Engram rows, the resident tensors'
//! f32 views — equals what the retiring converters (`convert_v41`, `convert_v41_dspark`) would
//! have written into their artifact, modulo the two exact widenings that now happen at load
//! (bf16 to f32, e8m0 to f32). `docs/investigations/standard-formats.md` §3.2 is the plan it
//! scores.
//!
//! **What it does not score: which view each engine placer calls.** [`loader_view`] is this
//! file's model of that, and the engine is rocm-only, so a placer that reads a tensor around
//! the views is invisible here. The GPU arms (`tests/smoke-v41.sh`) score the placers.
//!
//! On demand and deviceless — it reads ~45 GB of the snapshot and needs no GPU:
//!
//! ```text
//! RIVOLI_V41_ART=/swarm/storage/ai/rivoli/deepseek-v4.1-flash-1214 \
//!   CARGO_TARGET_DIR=/var/cache/rivoli/target/<checkout> \
//!   cargo test -p rivoli --no-default-features --test v41_snapshot_equiv \
//!   -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! `--test-threads=1` keeps the four parts from reading the snapshot at once; `--nocapture`
//! shows the examined counts every part prints. The variable is required: an unset one panics
//! rather than passing, because an `#[ignore]`d test is only ever run on purpose.
//!
//! **The oracles are the converters' own modules, frozen** under `v41_oracles/`:
//! `convert_v41`'s census, resident list and Engram row packer, `convert_v41_dspark`'s
//! resident list, and
//! [`F4Expert::agree`] over the routed repack's spans. The loader's side is
//! [`ExpertSet::open_snapshot`], [`EngramRows`], the `Safetensors` views and [`V41Home`]. One
//! seam is shared: the bf16 and e8m0 widening leaves were factored into
//! `format::tensors::view` and the converter calls them too, so the resident part also checks
//! every widened value against an independent bit formula ([`bf16_bits`], [`e8m0_bits`]).
//!
//! Every count is pinned: the region and e8m0 populations to the figures an independent script
//! measured from the shard headers (2026-12-14, `/var/cache/rivoli/scratch/stdfmt-loader/
//! regions.py` and `e8m0.py`), the sample and resident counts to this gate's first green run
//! (`docs/measurement/gate-red-proofs.md` §35) — so no part can pass by examining nothing, or
//! fewer. The resident tensors that are neither widened are the same mmap bytes on both sides:
//! that part is a census of names, shapes and dtypes, and the widened parts are the check.
//!
//! The routed part carries its own red proofs, run on every eighth sampled expert. A loader
//! plant: the scale region read one byte (and one block) EARLY through [`read_regions_into`]
//! must disagree on exactly the three scale spans and agree on the three weights (early, not
//! late, so a region ending at end-of-file still reads whole). A checker plant: gate's and
//! down's offsets exchanged — equal byte sizes, so no length check sees it — must disagree on
//! exactly gate and down and agree on up, which shows [`F4Expert::agree`] tells them apart.
#![allow(clippy::unwrap_used, clippy::expect_used)] // a gate: a firing unwrap IS the report

// Frozen, by convention and review (no hash pins them): these modules are what the converters
// computed, so an edit is only to keep them compiling, never to make them agree with a loader. Their writer halves ride along; nothing here calls `run`/`write`, so those items
// are dead in this crate by design.
#[allow(dead_code)]
#[path = "v41_oracles/census.rs"]
mod census;
#[allow(dead_code)]
#[path = "v41_oracles/dspark_resident.rs"]
mod dspark_resident;
#[allow(dead_code)]
#[path = "v41_oracles/engram.rs"]
mod engram;
#[allow(dead_code)]
#[path = "v41_oracles/resident.rs"]
mod resident;

use std::borrow::Cow;
use std::collections::BTreeSet;

use rivoli_artifact::engram::{EngramRows, HEAD_DIM, LAYER_IDS, NUM_EMBEDDINGS, ROW_BYTES};
use rivoli_artifact::format::{
    ALIGN, Dtype, ExpertSet, F4_NAMING_V4, F4Expert, SafeWriter, Safetensors, SetDims,
    read_regions_into, widen_e8m0,
};
use rivoli_artifact::quant::{v4_expert_base, v41_mtp_expert_base};
use rivoli_artifact::v41_config::{V41Config, V41TextConfig};
use rivoli_artifact::v41_home::V41Home;

/// The HuggingFace revision every pinned count below was measured on.
const REVISION: &str = "1589ebaad349c28fa53ee02584ff0b48c1728522";
/// 40 trunk layers × 384 experts + 3 drafter layers × 128.
const EXPERTS: usize = 15_744;
/// Every expert is two regions (its three scale grids, its three weight matrices).
const REGIONS: usize = 2 * EXPERTS;
/// Regions ending inside their shard's last 4 KiB — the reads whose aligned superset runs
/// past end-of-file.
const TAIL_REGIONS: usize = 43;
/// Experts owning such a region. [`sample`] seeds the sample with every one of them, so this
/// pin is what makes the tail cases a counted part of [`COMPARED`] rather than an assumed one.
const TAIL_OWNERS: usize = 43;
/// F8_E8M0 bytes per category: routed scale grids, the two Engram scale arrays, and the
/// resident fp8 scales (trunk 6,676,480 + drafter 551,424).
const E8M0_ROUTED: usize = 17_411_604_480;
const E8M0_ENGRAM: usize = 6_144_182_800;
const E8M0_RESIDENT: usize = 7_227_904;
/// Random experts and Engram rows drawn on top of the boundary cases.
const RANDOM_DRAWS: usize = 64;
/// Routed experts compared (first and last of every layer, every tail owner, the draws) and
/// plants judged, three on every eighth.
const COMPARED: usize = 192;
const JUDGED: usize = 72;
/// Resident tensors per family: widened bf16, widened e8m0, neither.
const TRUNK_RESIDENT: [usize; 3] = [232, 330, 692];
const DRAFTER_RESIDENT: [usize; 3] = [18, 25, 54];
/// Engram rows compared, and off-by-one reads that must not match (every id but each table's
/// last).
const ENGRAM_SAME: usize = 136;
const ENGRAM_SHIFTED: usize = 134;
/// Of those, the reads whose scale bytes differ too: the sample can tell a scale row read one
/// off from the right one, not only a value row.
const ENGRAM_SCALES_SHIFTED: usize = 126;

struct Snapshot {
    st: Safetensors,
    cfg: V41Config,
    dir: String,
}

fn snapshot() -> Snapshot {
    let dir = std::env::var("RIVOLI_V41_ART")
        .expect("RIVOLI_V41_ART must name the 1214 snapshot directory");
    let rev = std::fs::read_to_string(format!("{dir}/REVISION")).unwrap();
    assert_eq!(rev.trim(), REVISION, "{dir} is not the pinned revision");
    Snapshot {
        st: Safetensors::open_dir(&dir).unwrap(),
        cfg: V41Config::load(&dir).unwrap(),
        dir,
    }
}

/// splitmix64: a seeded, dependency-free draw, so a failure names a reproducible expert.
fn draw(state: &mut u64, below: usize) -> usize {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) % below as u64) as usize
}

/// One routed set as the engine opens it, with the names the converter read it under.
struct Family {
    label: &'static str,
    set: ExpertSet,
    base: Box<dyn Fn(usize, usize) -> String>,
}

fn families(st: &Safetensors, text: &V41TextConfig) -> Vec<Family> {
    let (h, i) = (text.hidden_size, text.moe_intermediate_size);
    let n = text.n_routed_experts;
    let trunk: Box<dyn Fn(usize, usize) -> String> = Box::new(move |l, e| v4_expert_base(l, e, n));
    let drafter: Box<dyn Fn(usize, usize) -> String> = Box::new(v41_mtp_expert_base);
    [
        ("trunk", trunk, text.num_hidden_layers, n),
        (
            "drafter",
            drafter,
            text.num_nextn_predict_layers,
            text.dspark_n_routed_experts,
        ),
    ]
    .into_iter()
    .map(|(label, base, layers, experts)| {
        let dims = SetDims::new(0..layers, experts, h, i);
        let set = ExpertSet::open_snapshot(st, &*base, dims).unwrap();
        Family { label, set, base }
    })
    .collect()
}

/// `(family, layer, expert)`, ordered so a sample prints in a stable order.
type Pick = (usize, usize, usize);

/// What the whole population's regions look like, and the experts owning a tail region.
#[derive(Default)]
struct RegionCensus {
    experts: usize,
    regions: usize,
    unaligned: usize,
    tail: usize,
    tail_owners: BTreeSet<Pick>,
}

/// Every expert of every family, layer-major.
fn population(fams: &[Family]) -> Vec<Pick> {
    fams.iter()
        .enumerate()
        .flat_map(|(f, fam)| {
            let n = fam.set.n_experts();
            fam.set
                .layers()
                .flat_map(move |l| (0..n).map(move |e| (f, l, e)))
        })
        .collect()
}

fn region_census(fams: &[Family]) -> RegionCensus {
    let mut c = RegionCensus::default();
    for (f, l, e) in population(fams) {
        c.experts += 1;
        for r in fams[f].set.read_regions(l, e).unwrap() {
            let shard = std::fs::metadata(format!("/proc/self/fd/{}", r.fd)).unwrap();
            c.regions += 1;
            c.unaligned += usize::from(!r.begin.is_multiple_of(ALIGN));
            if r.begin + r.len > shard.len() as usize - ALIGN {
                c.tail += 1;
                c.tail_owners.insert((f, l, e));
            }
        }
    }
    c
}

/// The first and last expert of every layer, every tail owner, and [`RANDOM_DRAWS`] seeded
/// draws over the whole population.
fn sample(fams: &[Family], census: &RegionCensus) -> BTreeSet<Pick> {
    let mut picks = census.tail_owners.clone();
    for (f, fam) in fams.iter().enumerate() {
        for l in fam.set.layers() {
            picks.insert((f, l, 0));
            picks.insert((f, l, fam.set.n_experts() - 1));
        }
    }
    let all = population(fams);
    let mut seed = 0x5EED_0214;
    for _ in 0..RANDOM_DRAWS {
        picks.insert(all[draw(&mut seed, all.len())]);
    }
    picks
}

const ALL: [bool; 6] = [true; 6];
/// A scale region read from the wrong place: weights intact, every scale grid wrong.
const SCALES_WRONG: [bool; 6] = [true, false, true, false, true, false];
/// Gate and down exchanged: up intact, both swapped projections wrong.
const GATE_DOWN_SWAPPED: [bool; 6] = [false, false, true, true, false, false];

/// The standing red proofs on one expert; returns how many plants were judged.
fn plants(fam: &Family, (l, e): (usize, usize), oracle: &F4Expert<'_>) -> usize {
    let at = fam.set.slot_offsets();
    let mut slot = vec![0u8; fam.set.expert_slot()];
    let mut staging = Vec::new();
    let regions = fam.set.read_regions(l, e).unwrap();
    read_regions_into(&regions, &mut slot, &mut staging).unwrap();
    let swapped = [at[4], at[5], at[2], at[3], at[0], at[1]];
    let verdict = oracle.agree(&slot, swapped).unwrap();
    assert_eq!(verdict, GATE_DOWN_SWAPPED, "{l}/{e} swap plant");
    let scales = regions
        .iter()
        .position(|r| (r.slot_off..r.slot_off + r.len).contains(&at[1]))
        .unwrap();
    for shift in [1, ALIGN] {
        let mut early = regions.clone();
        early[scales].begin -= shift;
        read_regions_into(&early, &mut slot, &mut staging).unwrap();
        let verdict = oracle.agree(&slot, at).unwrap();
        assert_eq!(verdict, SCALES_WRONG, "{l}/{e} -{shift} plant");
    }
    3
}

#[test]
#[ignore = "on-demand snapshot gate: set RIVOLI_V41_ART and run with --ignored"]
fn routed_experts_place_the_converters_bytes() {
    let snap = snapshot();
    let text = snap.cfg.text();
    let fams = families(&snap.st, text);
    let census = region_census(&fams);
    println!(
        "routed population: {} experts, {} regions, {} unaligned, {} ending in their shard's \
         last {ALIGN} B",
        census.experts, census.regions, census.unaligned, census.tail
    );
    assert_eq!(census.experts, EXPERTS);
    assert_eq!(census.regions, REGIONS);
    assert_eq!(
        census.unaligned, REGIONS,
        "every region starts off a block boundary"
    );
    assert_eq!(census.tail, TAIL_REGIONS);

    let (h, i) = (text.hidden_size, text.moe_intermediate_size);
    let picks = sample(&fams, &census);
    let (mut compared, mut judged) = (0usize, 0usize);
    let mut staging = Vec::new();
    for (k, &(f, l, e)) in picks.iter().enumerate() {
        let fam = &fams[f];
        let oracle = F4Expert {
            src: &snap.st,
            base: (fam.base)(l, e),
            expert_in: h,
            moe_inter: i,
            naming: &F4_NAMING_V4,
        };
        let mut slot = vec![0u8; fam.set.expert_slot()];
        read_regions_into(
            &fam.set.read_regions(l, e).unwrap(),
            &mut slot,
            &mut staging,
        )
        .unwrap();
        let verdict = oracle.agree(&slot, fam.set.slot_offsets()).unwrap();
        assert_eq!(verdict, ALL, "{} {}", fam.label, oracle.base);
        compared += 1;
        if k % 8 == 0 {
            judged += plants(fam, (l, e), &oracle);
        }
    }
    println!(
        "routed: {compared} experts identical per projection ({} tail owners), \
         {judged} plants judged",
        census.tail_owners.len()
    );
    assert_eq!(census.tail_owners.len(), TAIL_OWNERS);
    assert_eq!((compared, judged), (COMPARED, JUDGED));
}

/// An exact bf16 to f32 widening, by bits: independent of `view::widen_bf16`.
fn bf16_bits(b: &[u8]) -> Vec<u8> {
    b.chunks_exact(2)
        .flat_map(|c| (u32::from(u16::from_le_bytes([c[0], c[1]])) << 16).to_le_bytes())
        .collect()
}

/// An exact e8m0 to f32 widening, by bits: `2^(b-127)` is the exponent field `b`, except
/// `b = 0`, whose `2^-127` is the subnormal with only bit 22 set. Independent of `quant::e8m0`.
fn e8m0_bits(b: &[u8]) -> Vec<u8> {
    b.iter()
        .flat_map(|&x| {
            match x {
                0 => 1u32 << 22,
                x => u32::from(x) << 23,
            }
            .to_le_bytes()
        })
        .collect()
}

/// What the engine's placers read for one tensor the converter would have written: the f32
/// scale grid for a `.weight_scale_inv`, the f32 view for any other F32, else the bytes typed.
fn loader_view<'a>(st: &'a Safetensors, name: &str, dtype: Dtype) -> (Cow<'a, [u8]>, &'a [usize]) {
    if let Some(base) = name.strip_suffix(".weight_scale_inv") {
        return st.fp8_scale_f32(base).unwrap();
    }
    match dtype {
        Dtype::F32 => st.f32_bytes(name).unwrap(),
        other => {
            let (b, s) = st.typed(name, other).unwrap();
            (Cow::Borrowed(b), s)
        }
    }
}

/// The snapshot name a converter-written tensor was made from.
fn source_name(written: &str) -> String {
    written
        .strip_suffix(".weight_scale_inv")
        .map(|b| format!("{b}.scale"))
        .unwrap_or_else(|| written.to_string())
}

/// The engine's pins and the converter must agree on WHICH tensors a tier holds and on how
/// many bytes that is: the names [`V41Home::of`] sends to `home` equal the sources of what `w`
/// writes, and [`V41Home::placed_bytes`], which sizes the tier, is exactly what `w` writes. The
/// markov head is dropped from `w`'s side by the converter's own spelling, not by the
/// classifier under test: the drafter pin places it on the primary.
fn check_placement(st: &Safetensors, w: &SafeWriter<'_>, home: V41Home) -> usize {
    let written: Vec<_> = w
        .tensors()
        .filter(|(name, ..)| !name.contains(".markov_head."))
        .collect();
    let sources: BTreeSet<String> = written.iter().map(|(n, ..)| source_name(n)).collect();
    let homed: BTreeSet<String> = st
        .names()
        .into_iter()
        .filter(|n| V41Home::of(n) == home)
        .map(str::to_string)
        .collect();
    assert_eq!(
        homed, sources,
        "{home:?}: the pin's names are not the converter's"
    );
    let emitted: usize = written.iter().map(|(.., bytes)| bytes.len()).sum();
    let placed = home.placed_bytes(st).unwrap();
    assert_eq!(
        placed, emitted,
        "{home:?}: the tier is not sized to what it places"
    );
    placed
}

/// Every tensor `w` would write, against the loader's view of the same name; returns how many
/// were widened bf16, widened e8m0, and passed through.
fn score_resident(st: &Safetensors, w: &SafeWriter<'_>) -> [usize; 3] {
    let mut n = [0usize; 3];
    for (name, dtype, shape, bytes) in w.tensors() {
        let (got, got_shape) = loader_view(st, name, dtype);
        assert_eq!(got_shape, shape, "{name}: shape");
        assert!(
            *got == *bytes,
            "{name}: the loader's bytes differ from the converter's"
        );
        let (raw, src_dtype, _) = st.raw(&source_name(name)).unwrap();
        let path = match (dtype, src_dtype) {
            (Dtype::F32, Dtype::Bf16) => Some((0, bf16_bits(raw))),
            (Dtype::F32, Dtype::F8E8M0) => Some((1, e8m0_bits(raw))),
            _ => None,
        };
        match path {
            Some((k, exact)) => {
                assert!(
                    exact == *bytes,
                    "{name}: widening is not the exact bit formula"
                );
                n[k] += 1;
            }
            None => n[2] += 1,
        }
    }
    n
}

#[test]
#[ignore = "on-demand snapshot gate: set RIVOLI_V41_ART and run with --ignored"]
fn resident_views_equal_the_converters_emit() {
    let snap = snapshot();
    let text = snap.cfg.text();
    let c = census::build(&snap.dir, text).unwrap();
    let trunk = resident::build(&snap.st, &c.resident).unwrap();
    let drafter = dspark_resident::build(&snap.st, text).unwrap();
    let families = [
        ("trunk", &trunk, TRUNK_RESIDENT, V41Home::Trunk),
        ("drafter", &drafter, DRAFTER_RESIDENT, V41Home::Drafter),
    ];
    for (label, w, pinned, home) in families {
        let [bf16, e8m0, through] = score_resident(&snap.st, w);
        let placed = check_placement(&snap.st, w, home);
        println!(
            "resident {label}: {} tensors identical — {bf16} widened bf16, {e8m0} widened e8m0, \
             {through} passed through; the tier places {placed} B, as emitted",
            bf16 + e8m0 + through
        );
        assert_eq!([bf16, e8m0, through], pinned, "{label}");
        assert_eq!(bf16 + e8m0 + through, w.tensors().count());
    }
}

#[test]
#[ignore = "on-demand snapshot gate: set RIVOLI_V41_ART and run with --ignored"]
fn engram_rows_equal_the_converters_rows() {
    let snap = snapshot();
    let c = census::build(&snap.dir, snap.cfg.text()).unwrap();
    let tables: Vec<(u32, u64)> = c.engram.iter().map(|t| (t.layer as u32, t.rows)).collect();
    let pinned: Vec<(u32, u64)> = LAYER_IDS.into_iter().zip(NUM_EMBEDDINGS).collect();
    assert_eq!(
        tables, pinned,
        "the config's Engram tables are not the engine's constants"
    );
    let mut seed = 0x5EED_E46A;
    let (mut same, mut shifted, mut scales_shifted) = (0usize, 0usize, 0usize);
    for t in &c.engram {
        let oracle = engram::Table::open(&snap.st, t).unwrap();
        let rows = EngramRows::open(&snap.st, t.layer as u32, t.rows).unwrap();
        let n = t.rows as usize;
        let mut ids = vec![0, 1, n - 2, n - 1];
        ids.extend((0..RANDOM_DRAWS).map(|_| draw(&mut seed, n - 1)));
        let (mut want, mut got) = ([0u8; ROW_BYTES], [0u8; ROW_BYTES]);
        for id in ids {
            oracle.pack(id, 1, &mut want);
            rows.read_row(id as u64, &mut got).unwrap();
            assert_eq!(got, want, "layer {} row {id}", t.layer);
            same += 1;
            if id + 1 < n {
                rows.read_row(id as u64 + 1, &mut got).unwrap();
                assert_ne!(
                    got, want,
                    "layer {} row {id}: the next row also matched",
                    t.layer
                );
                shifted += 1;
                scales_shifted += usize::from(got[HEAD_DIM..] != want[HEAD_DIM..]);
            }
        }
    }
    println!(
        "engram: {same} rows identical, {shifted} off-by-one reads refused to match, \
         {scales_shifted} of them in the scales"
    );
    assert_eq!(
        (same, shifted, scales_shifted),
        (ENGRAM_SAME, ENGRAM_SHIFTED, ENGRAM_SCALES_SHIFTED)
    );
}

/// `0xff` is e8m0's NaN: the kernel decodes it but cannot refuse it.
fn nan_codes(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&b| b == 0xff).count()
}

#[test]
#[ignore = "on-demand snapshot gate: set RIVOLI_V41_ART and run with --ignored"]
fn no_e8m0_scale_is_nan() {
    let snap = snapshot();
    let mut examined = [0usize; 3];
    let mut nan = 0usize;
    let mut first_routed: Option<Vec<u8>> = None;
    for name in snap.st.names() {
        let (bytes, dtype, _) = snap.st.raw(name).unwrap();
        if dtype != Dtype::F8E8M0 {
            continue;
        }
        let k = if name.contains(".ffn.experts.") {
            first_routed.get_or_insert_with(|| bytes[..ALIGN].to_vec());
            0
        } else if name.contains(".engram.embed.") {
            1
        } else {
            2
        };
        examined[k] += bytes.len();
        nan += nan_codes(bytes);
    }
    println!(
        "e8m0: {} routed + {} Engram + {} resident bytes scanned, {nan} NaN codes",
        examined[0], examined[1], examined[2]
    );
    assert_eq!(examined, [E8M0_ROUTED, E8M0_ENGRAM, E8M0_RESIDENT]);
    assert_eq!(nan, 0);
    // The plant: a copy of a real scale run with one byte set to NaN reddens the scan, and the
    // load path's widening refuses it.
    let mut planted = first_routed.unwrap();
    assert_eq!(nan_codes(&planted), 0);
    widen_e8m0(&planted).unwrap();
    planted[17] = 0xff;
    assert_eq!(nan_codes(&planted), 1);
    assert!(widen_e8m0(&planted).is_err());
}
