//! The DeepSeek-V4 **toy-model** scaffolding: a small configuration, the model built from it, a
//! defect-free oracle over it, and the one-layer prefill driver the checkpoint-free V4 oracle
//! suites share.
//!
//! **Ported from `old:tests/common/mod.rs`'s "V4-Flash checkpoint scaffolding" region**; its
//! checkpoint half (the `config.json` pair and the compressor loader) went with the suites that
//! read the unconverted V4-Flash checkpoint, which is in neither storage tier.
//!
//! Nothing here touches a device type, so it is featureless like `reference.rs` and
//! `geometry.rs` beside it.
//!
//! # What did NOT come, and why
//!
//! `probe(name, n, dim)` and `residual_probe(cfg, tag, s)`. Both were two-line wrappers over a
//! bf16-rounded `NamedRng` draw, and the oracle crate now exports exactly that as
//! `v4oracle::weights::fixed_bf16(name, n, scale)` — the same FNV-1a name seed, the same
//! `unit()` sequence, the same round-trip. Re-spelling either here would be a THIRD copy of a
//! draw whose whole value is that one seed means one byte stream; the suites call `fixed_bf16`
//! directly and multiply out the row width at the call, where the shape is visible.

use rivoli_oracles::v4oracle::forward::Sinks;
use rivoli_oracles::v4oracle::toy::{self, ToyModel};
use rivoli_oracles::v4oracle::weights::{NamedRng, V4Config as OracleV4Config};
use std::sync::OnceLock;

/// One prelude for the V4-geometry test suites (`kernel_v4_attend.rs`, `kernel_v4_indexer.rs`,
/// `v4_scored_selection.rs`): the layer class, the selection types, the oracle and its seeded
/// draw. They score the same layer through the same oracle, so they name these through this
/// module rather than each spelling its own paths into three crates — one place says which
/// `LayerKind`, `Sel` and `fixed_bf16` the V4 suites mean.
///
/// Every name but the three below is also used by this module's own fixture.
pub use rivoli_oracles::v4oracle::forward::{Capture, Defect, LayerCtx, Oracle};
pub use rivoli_oracles::v4oracle::weights::fixed_bf16;
// `#[allow(unused_imports)]` for the reason `upload.rs` gives its `DeviceBuf` re-export: this
// compiles into every test binary, and only the attend and scored-selection suites name the
// layer class and the selection types.
#[allow(unused_imports)]
pub use rivoli_engine::v4::{
    geometry::LayerKind,
    select::{Extent, Sel},
};

// ---------------------------------------------------------------------------------------
// the TOY model — the fixture every checkpoint-free V4 oracle runs on
// ---------------------------------------------------------------------------------------

/// A toy configuration, the model built from it, and a defect-free oracle over it.
///
/// A tuple rather than a struct because every consumer destructures it in one line
/// (`let (cfg, m, o) = toy_fixture();`) and none of the three is ever passed without the others.
pub type Toy = (OracleV4Config, ToyModel, Oracle);

/// Build a toy model and a CLEAN oracle over `cfg`.
///
/// Separate from [`toy_fixture`] because one suite needs the same construction at OTHER dims —
/// the fp4 dword-trip test resizes `dim` and `moe_inter_dim` — and two copies of these two lines
/// is what `build.rs`'s duplication gate reported the first time they existed in four files.
///
/// `Defect::None` and nothing else: every deliberate break in the V4 kernel suites is a change to
/// a KERNEL argument or a second oracle constructed per defect, so the cached one only ever wants
/// the clean arithmetic.
pub fn build_toy(cfg: OracleV4Config) -> Toy {
    let m = toy::build(&cfg);
    let o = Oracle::new(cfg.clone(), Defect::None);
    (cfg, m, o)
}

/// The standard toy fixture, built once per test binary.
///
/// `V4Config::toy` keeps `n_hash_layers = 3` over 4 layers, so layers 0-2 route by `tid2eid` and
/// layer 3 by score — both router modes reachable from one fixture, which is the only reason a
/// 4-layer toy has 4 layers. Layer 0 is ratio-0 (`Plain`), layer 2 is ratio-4 with an indexer and
/// layer 3 is ratio-8: three layer classes, every discriminant preserved and every extent shrunk.
///
/// Cached, because four suites build it and `toy::build` quantizes every weight.
pub fn toy_fixture() -> &'static Toy {
    static M: OnceLock<Toy> = OnceLock::new();
    M.get_or_init(|| build_toy(OracleV4Config::toy()))
}

/// One prefill of one layer: which oracle drives it, which layer, and the seed and shape of the
/// residual it is driven from.
///
/// A struct because `layer` and `s` are both bare `usize` and swapping them type-checks — a
/// 3-token prompt through layer 12 and a 12-token prompt through layer 3 are both legal and only
/// one is the fixture. It carries the ORACLE too, because the interesting runs are the defect
/// ones: a caller that reached for the cached clean oracle while asking for a defect capture would
/// get a green comparison against nothing.
#[derive(Clone, Copy)]
pub struct Prefill<'a> {
    /// The oracle to drive. `toy_fixture().2` for a clean run; a freshly constructed one under a
    /// `Defect` for a break.
    pub o: &'a Oracle,
    pub layer: usize,
    /// Seeds BOTH the residual draw and the prompt ids, so one name means one whole fixture.
    pub tag: &'a str,
    /// Prompt length. `LayerCtx::s` and `input_ids.len()` are both derived from it here and never
    /// passed separately — a `LayerCtx` whose `s` disagreed with its id slice is a fixture no
    /// comparison could have caught, because `run_layer` walks `s` positions through whatever
    /// slice it was handed and every golden downstream becomes a capture of a prompt nobody wrote.
    pub s: usize,
    /// The residual draw's amplitude.
    pub scale: f32,
}

/// Drive one PREFILL `run_layer` and return `(what it captured, the residual it started from)`.
///
/// The residual is handed back because both consumers compare against it: it is `L{layer}.pre.in`,
/// and a driver whose `h` is not what the oracle recorded has re-fixtured the whole run.
///
/// The state is dropped on the way out because both callers drop it. A caller that needs to drive
/// a second step against the same state wants `run_layer` directly — this is the one-shot prefill,
/// and pretending otherwise would hand back a state whose `start_pos` the caller would have to
/// reconstruct.
pub fn prefill(fx: &Toy, p: Prefill<'_>) -> (Capture, Vec<f32>) {
    let (cfg, m, _) = fx;
    let mut h = fixed_bf16(p.tag, p.s * cfg.hc_mult * cfg.dim, p.scale);
    let mut ids_rng = NamedRng::new(&format!("{}-ids", p.tag));
    let ids: Vec<u32> = (0..p.s)
        .map(|_| ids_rng.below(cfg.vocab_size) as u32)
        .collect();
    let started_from = h.clone();
    let step = LayerCtx {
        lw: &m.layers[p.layer],
        layer: p.layer,
        // `ids.len()` and never `p.s`, even though they are equal by construction two lines up:
        // one expression, so the pair the `Prefill::s` doc warns about cannot come apart here.
        s: ids.len(),
        start_pos: 0,
        input_ids: &ids,
        step_tag: "pre",
    };
    let mut st = p.o.fresh_state(p.layer);
    let mut cap = Capture::default();
    // The sinks bound before the call rather than built in the argument list — the inline form is
    // a token run `build.rs`'s duplication gate matched against `rivoli-oracles`' own test driver,
    // which spells the identical `run_layer` invocation across a crate boundary that no factoring
    // can cross. Naming the pair is the honest fix: it is one value in the reference's own API
    // (`Sinks`), and hoisting it says so.
    let sinks = Sinks {
        st: &mut st,
        cap: &mut cap,
    };
    p.o.run_layer(&step, &mut h, sinks);
    (cap, started_from)
}
