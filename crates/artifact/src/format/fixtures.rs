//! Test fixtures more than one submodule needs, so the 2026-08-15 split did not turn one
//! helper into six copies — which `jscpd` would refuse anyway, and rightly: a scratch
//! directory that forgets its remove-then-create in ONE copy is a test silently inheriting
//! the last run's files.
//!
//! `pub(super)` rather than `pub`: reachable from every `format::*` test module and from
//! nothing else. Both items moved here verbatim from the single file's `mod tests`; the
//! visibility is the only edit.
#![allow(clippy::unwrap_used, clippy::expect_used)] // fixtures: a panic here IS the report

use super::Dtype;
use super::expert::{ExpertNaming, F4_NAMING_V4, F4Expert, FP8_NAMING};
use super::set::{ExpertSet, SetDims};
use super::tensors::{SafeWriter, Safetensors, TensorData};

/// A fresh, empty scratch directory for one test. Every test here needs one and each
/// had spelled out the same four lines; a shared helper also guarantees the
/// remove-then-create, which a test that only created would inherit stale files from.
pub(crate) fn tmpdir(tag: &str) -> String {
    let dir = std::env::temp_dir()
        .join(format!("rivoli_{tag}"))
        .to_string_lossy()
        .to_string();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Write `w` to `path` and open it back — the round trip every reader test starts from.
pub(crate) fn write_open(w: &SafeWriter, path: &str) -> Safetensors {
    w.write(path).unwrap();
    Safetensors::open_file(path).unwrap()
}

/// A tiny V4-shaped FP4 expert on disk. Dims are the smallest multiples of `F4_GROUP`
/// that give a projection more than one group, so a group-index error has somewhere to
/// show; `w1` and `w3` are given different content so a slot swap is not invisible.
pub(super) struct F4Fixture {
    pub(super) dir: String,
    pub(super) expert_in: usize,
    pub(super) moe_inter: usize,
    pub(super) naming: &'static ExpertNaming,
}

impl F4Fixture {
    pub(super) fn new(tag: &str) -> Self {
        Self::with_scale_byte(tag, None)
    }

    /// `poison = Some((slot, k, b))` overwrites projection `slot`'s scale byte `k` with
    /// `b` — the one-field perturbation the e8m0 cases below need, so the control and
    /// the break differ in exactly one byte and nothing else.
    pub(super) fn with_scale_byte(tag: &str, poison: Option<(usize, usize, u8)>) -> Self {
        Self::named(tag, poison, &F4_NAMING_V4)
    }

    /// **Parameterised over the naming table, because that is the only way `F4_NAMING_K3`
    /// is exercised through [`F4Expert::spans`] at all.** Added 2026-08-11 after review
    /// observed that every fixture here was V4-named, so K3's four names and two dtypes —
    /// the set `F4_NAMING_K3`'s doc says is "only correct as a SET" — would first be tested
    /// against the 1.42 TiB checkpoint. It immediately paid: the e8m0 refusal was naming a
    /// literal `.scale`, a tensor no K3 shard contains.
    pub(super) fn named(
        tag: &str,
        poison: Option<(usize, usize, u8)>,
        nm: &'static ExpertNaming,
    ) -> Self {
        let dir = tmpdir(&format!("f4_{tag}"));
        let (expert_in, moe_inter) = (64, 32);
        let mut w = SafeWriter::new();
        for (j, (name, dtype, shape)) in nm.tensors(expert_in, moe_inter).into_iter().enumerate() {
            // `name[1]` is '1' | '3' | '2', which keeps the three projections distinct —
            // in particular w1 != w3, which have identical shapes.
            let (slot, t) = (j / 2, usize::from(name.as_bytes()[1]));
            let n = shape[0] * shape[1];
            let bytes: Vec<u8> = if j % 2 == 0 {
                (0..n).map(|k| ((k * 7 + t) % 251) as u8).collect()
            } else {
                // 100..=149 — inside the band the SHIPPED artifact actually uses
                // (measured 2026-08-05 over all 9,261,023,232 of its scale bytes: 9 distinct
                // codes, 0x76..=0x7e), and in particular never 0xff. So the clean fixture
                // exercises the accept path rather than the reject one.
                let mut scale: Vec<u8> = (0..n).map(|k| (100 + (k + t) % 50) as u8).collect();
                if let Some((s, k, b)) = poison
                    && s == slot
                {
                    scale[k] = b;
                }
                scale
            };
            w.add(
                format!("e.{name}"),
                dtype,
                TensorData::new(shape.to_vec(), bytes),
            );
        }
        w.write(&format!("{dir}/e.safetensors")).unwrap();
        Self {
            dir,
            expert_in,
            moe_inter,
            naming: nm,
        }
    }

    pub(super) fn open(&self) -> Safetensors {
        Safetensors::open_file(&format!("{}/e.safetensors", self.dir)).unwrap()
    }

    pub(super) fn expert<'a>(&self, src: &'a Safetensors) -> F4Expert<'a> {
        F4Expert {
            src,
            base: "e".into(),
            expert_in: self.expert_in,
            moe_inter: self.moe_inter,
            // Whichever table WROTE the fixture — reading it back under the other one is a
            // different test (and would fail on the tensor name, not the dtype).
            naming: self.naming,
        }
    }
}

impl Drop for F4Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

// --- the upstream-snapshot fixture -------------------------------------------------------
//
// Laid out the way the upstream snapshot is: every expert's three scale grids in one shard, its
// three weight matrices in the other, in w1/w2/w3 order (not slot order), behind an odd-length
// filler so no region starts on a block boundary, the last one ending at end-of-file.

/// `(expert_in, moe_inter)`. An expert's scale run here is 3,072 B, NOT a whole O_DIRECT block,
/// so the weight run's slot offset exercises the snapshot layout's block rounding.
pub(crate) const DIMS: (usize, usize) = (256, 128);
/// Large enough that an expert's scale head (48 KiB) outweighs a `RAN4` record's fixed per-tile
/// cost, so a rANS-head record actually shrinks; [`DIMS`]' 4 KiB head did not.
pub(crate) const HEAD_DIMS: (usize, usize) = (1024, 512);
/// Upstream order inside each run: w1, w2, w3 — gate, DOWN, up.
pub(crate) const FILE_ORDER: [&str; 3] = ["w1", "w2", "w3"];

/// Deterministic, per-tensor-distinct bytes; scales stay inside the e8m0 band real
/// checkpoints use (never 0xff).
fn bytes(n: usize, seed: usize, scale: bool) -> Vec<u8> {
    (0..n)
        .map(|k| match scale {
            true => (100 + (k * 3 + seed) % 40) as u8,
            false => ((k * 7 + seed * 13) % 251) as u8,
        })
        .collect()
}

fn shape(proj: &str, (i, m): (usize, usize)) -> (usize, usize) {
    if proj == "w2" { (i, m) } else { (m, i) }
}

/// Write the two-shard snapshot fixture `format::regions`' tests describe: `scales.safetensors` (filler, then each expert's three scale grids) and
/// `weights.safetensors` (each expert's three weight matrices). `order[e]` is expert e's
/// within-run tensor order; `dims` is `(expert_in, moe_inter)`.
pub(crate) fn write_fixture(dir: &str, order: &[[&str; 3]], dims: (usize, usize)) {
    let mut sc = SafeWriter::new();
    sc.add(
        "filler",
        Dtype::U8,
        TensorData::new(vec![4099], vec![7u8; 4099]),
    );
    let mut wt = SafeWriter::new();
    for (e, ord) in order.iter().enumerate() {
        for (k, proj) in ord.iter().enumerate() {
            let (o, i) = shape(proj, dims);
            let seed = 10 * e + k + 1;
            sc.add(
                format!("x.0.{e}.{proj}.scale"),
                Dtype::F8E8M0,
                TensorData::new(vec![o, i / 32], bytes(o * i / 32, seed, true)),
            );
            wt.add(
                format!("x.0.{e}.{proj}.weight"),
                Dtype::I8,
                TensorData::new(vec![o, i / 2], bytes(o * i / 2, seed, false)),
            );
        }
    }
    sc.write(&format!("{dir}/a-scales.safetensors")).unwrap();
    wt.write(&format!("{dir}/b-weights.safetensors")).unwrap();
}

pub(crate) fn open_snapshot_fixture(st: &Safetensors, d: SetDims) -> anyhow::Result<ExpertSet> {
    let name = |l: usize, e: usize| format!("x.{l}.{e}");
    ExpertSet::open_snapshot(st, &name, d)
}

/// The one-layer set dims of `n_experts` fixture experts at `(expert_in, moe_inter)`.
pub(crate) fn fixture_dims(n_experts: usize, (i, m): (usize, usize)) -> SetDims {
    SetDims::new(0..1, n_experts, i, m)
}

/// `n_experts` uniform [`HEAD_DIMS`] fixture experts written under a fresh `tag` directory and
/// opened as a snapshot set: the directory and the set.
pub(crate) fn snapshot_fixture(tag: &str, n_experts: usize) -> (String, ExpertSet) {
    let dir = tmpdir(tag);
    write_fixture(&dir, &vec![FILE_ORDER; n_experts], HEAD_DIMS);
    let st = Safetensors::open_dir(&dir).unwrap();
    let set = open_snapshot_fixture(&st, fixture_dims(n_experts, HEAD_DIMS)).unwrap();
    (dir, set)
}

// --- the FP8 snapshot fixture --------------------------------------------------------------
//
// One shard holding every expert's three scale grids, then every expert's three weight
// matrices, each run in name order (down, gate, up), behind odd-length fillers.

/// `(expert_in, moe_inter)` in 128x128 tiles: 2 x 3, so a transposed grid has another shape.
pub(crate) const FP8_DIMS: (usize, usize) = (256, 384);

/// How the FP8 fixture departs from a well-formed snapshot.
#[derive(Default)]
pub(crate) struct Fp8Plant {
    /// Expert whose up projection sits in a second shard.
    pub(crate) split: Option<usize>,
    /// Tensor declared with another dtype.
    pub(crate) dtype: Option<(&'static str, Dtype)>,
    /// Tensor declared with its two dimensions exchanged.
    pub(crate) transposed: Option<&'static str>,
    /// Expert whose bytes no order-0 coder shrinks.
    pub(crate) noisy: Option<usize>,
}

/// `n` FP8 bytes, never a NaN weight (`0x7F`, `0xFF`): seven values, which code well below their size even beside a small slot's
/// record metadata,
/// or full-range noise that does not.
fn fp8_bytes(n: usize, seed: usize, noisy: bool) -> Vec<u8> {
    let mut x = seed as u32 ^ 0x9E37_79B9;
    (0..n)
        .map(|k| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            match (noisy, (x >> 24) as u8) {
                (false, _) => ((k * 7 + seed * 13) % 7) as u8,
                (true, 0x7F | 0xFF) => 0,
                (true, b) => b,
            }
        })
        .collect()
}

impl Fp8Plant {
    /// `(dtype, shape and bytes)` of the tensor `spec` names, content distinct per `seed`.
    pub(crate) fn tensor(
        &self,
        spec: &(String, Dtype, [usize; 2]),
        seed: usize,
    ) -> (Dtype, TensorData<'static>) {
        let (name, dtype, [o, i]) = (spec.0.as_str(), spec.1, spec.2);
        let dtype = match self.dtype {
            Some((n, other)) if n == name => other,
            _ => dtype,
        };
        let shape = match self.transposed {
            Some(n) if n == name => vec![i, o],
            _ => vec![o, i],
        };
        let width = if dtype == Dtype::F32 { 4 } else { 1 };
        (
            dtype,
            TensorData::new(
                shape,
                fp8_bytes(o * i * width, seed, self.noisy == Some(seed / 10)),
            ),
        )
    }
}

/// Write `n` FP8 experts `x.0.{e}` under `dir`.
pub(crate) fn write_fp8_fixture(dir: &str, n: usize, plant: &Fp8Plant) {
    let mut main = SafeWriter::new();
    let mut second = SafeWriter::new();
    let tensors = FP8_NAMING.tensors(FP8_DIMS.0, FP8_DIMS.1);
    // `tensors` is (gate, up, down) x (weight, scale); name order is down, gate, up.
    for (run, kind) in [1, 0].into_iter().enumerate() {
        main.add(
            format!("filler{run}"),
            Dtype::U8,
            TensorData::new(vec![4099], vec![7u8; 4099]),
        );
        for (e, proj) in (0..n).flat_map(|e| [2, 0, 1].map(|proj| (e, proj))) {
            let spec = &tensors[2 * proj + kind];
            let (dtype, data) = plant.tensor(spec, 10 * e + 2 * proj + kind);
            let shard = match plant.split == Some(e) && proj == 1 {
                true => &mut second,
                false => &mut main,
            };
            shard.add(format!("x.0.{e}.{}", spec.0), dtype, data);
        }
    }
    main.write(&format!("{dir}/a.safetensors")).unwrap();
    if plant.split.is_some() {
        second.write(&format!("{dir}/b.safetensors")).unwrap();
    }
}
