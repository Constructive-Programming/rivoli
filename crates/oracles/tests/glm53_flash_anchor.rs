//! **The vendored GLM-5.3-Flash anchor: its bytes, its snapshots, its tolerance table, and the
//! arithmetic that relates its own taps.** Deviceless; `docs/measurement/glm53-flash-reference/anchor.md`
//! is the record and `glm53-flash-anchor.sh` regenerates every file read here.
//!
//! One pin holds everything: the FNV below pins the tolerance table, the table pins each golden's
//! sha256, and each golden pins its snapshot's config and weights.
//!
//! No rivoli kernel is scored. The relation tests recompute one tap from others in Rust and must
//! agree within the table's tolerance; each also computes the wrong readings a port could make and
//! requires them to disagree, so a relation that could not fail is itself a failure.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use std::collections::BTreeSet;

use rivoli_artifact::census::glm53::{Summary, confront, expected};
use rivoli_artifact::format::tensors::Safetensors;
use rivoli_artifact::glm53_config::Glm53Config;
use rivoli_core::legality::Arch;
use serde_json::Value;
use sha2::{Digest, Sha256};

#[path = "common/golden_read.rs"]
mod golden_read;
#[path = "common/tolerance.rs"]
mod tolerance;

use golden_read::{
    GoldenSet, Vendored, draws_are_independent, float, ints, meta_json, names, object_keys,
    provenance, read_member, shape_of,
};
use tolerance::{Policy, Tol, rel_row, tolerances_leave_room};

const SHARD: &str = "model-00001-of-00001.safetensors";

const TABLE: Vendored = Vendored {
    name: "glm53-flash-anchor-tolerance.json",
    bytes: include_bytes!("glm53-flash-anchor-tolerance.json"),
    len: 22_540,
    fnv: 0x079d_c75b_719f_e1f3,
};

/// One vendored cell: a golden, and the tiny snapshot directory it was captured from.
struct Cell {
    name: &'static str,
    variant: &'static str,
    bytes: &'static [u8],
}

const CELLS: [Cell; 3] = [
    Cell {
        name: "bf16-1",
        variant: "bf16",
        bytes: include_bytes!("glm53-flash-anchor-bf16-1.bin"),
    },
    Cell {
        name: "bf16-2",
        variant: "bf16",
        bytes: include_bytes!("glm53-flash-anchor-bf16-2.bin"),
    },
    Cell {
        name: "fp8-1",
        variant: "fp8",
        bytes: include_bytes!("glm53-flash-anchor-fp8-1.bin"),
    },
];

impl Cell {
    fn directory(&self) -> String {
        let tests = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/glm53-flash-tiny");
        format!("{tests}/{}", self.name)
    }

    fn golden(&self) -> GoldenSet {
        read_member(Arch::Glm5Next, self.bytes).unwrap_or_else(|e| panic!("{}: {e:#}", self.name))
    }

    /// The snapshot through the loader the engine opens a checkpoint with.
    fn weights(&self) -> Safetensors {
        Safetensors::open_indexed(&self.directory(), |_| true).unwrap()
    }

    fn config(&self) -> Value {
        let path = format!("{}/config.json", self.directory());
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn table() -> Value {
    serde_json::from_slice(TABLE.bytes).unwrap()
}

// ---------------------------------------------------------------------------------------------
// Bytes, provenance, population.

#[test]
fn every_file_is_the_one_the_table_pins() {
    TABLE.check_bytes();
    let table = table();
    for cell in &CELLS {
        let file = format!("glm53-flash-anchor-{}.bin", cell.name);
        assert_eq!(table["goldens"][&file], sha256(cell.bytes), "{file}");
        let golden = cell.golden();
        for part in ["config.json", SHARD] {
            let bytes = std::fs::read(format!("{}/{part}", cell.directory())).unwrap();
            let pinned = golden.meta_get(&format!("{part}_sha256"));
            assert_eq!(pinned, Some(&*sha256(&bytes)), "{}: {part}", cell.name);
        }
    }
}

#[test]
fn every_golden_says_what_produced_it() {
    let table = table();
    for cell in &CELLS {
        let draw = cell.name.ends_with('2') as usize;
        let salt = table["salts"][cell.variant][draw].as_str().unwrap();
        provenance(
            &cell.golden(),
            salt,
            &[
                ("variant", cell.variant),
                ("transformers", "5.26.0"),
                ("torch", "2.13.0+cpu"),
                (
                    "modeling_sha256",
                    "ae1346cc65049a5e10707e3a4a8db6cc2a04f47c4d73d2ab4c56cdf9a29a7044",
                ),
                ("dtype", "float32"),
                ("attn_implementation", "eager"),
                ("experts_implementation", "eager"),
                (
                    "hub_kernels",
                    "none importable; the torch fallback is asserted per function",
                ),
            ],
        );
    }
}

#[test]
fn another_magic_and_a_truncated_file_are_refused() {
    let bytes = CELLS[0].bytes;
    let sibling = [b"RIVGMGLD", &bytes[8..]].concat();
    let refused = |bytes: &[u8]| {
        read_member(Arch::Glm5Next, bytes)
            .err()
            .map(|e| e.to_string())
            .unwrap()
    };
    assert!(refused(&sibling).contains("not a RIVG5GLD golden file"));
    assert!(refused(&bytes[..bytes.len() - 1]).contains("failed to fill whole buffer"));
}

/// The tap family of a capture name: `prefill.layers.1.kda.q` is `kda.q`.
fn family(name: &str) -> &str {
    let tap = name.split_once('.').unwrap().1;
    match tap.strip_prefix("layers.") {
        Some(rest) => rest.split_once('.').unwrap().1,
        None => tap,
    }
}

#[test]
fn every_run_and_every_measured_family_is_in_a_golden() {
    let table = table();
    let measured = object_keys(&table["families"], "families");
    for cell in &CELLS {
        let golden = cell.golden();
        let runs: BTreeSet<&str> = names(&golden)
            .map(|n| n.split_once('.').unwrap().0)
            .collect();
        let mut want = BTreeSet::from(["prefill"]);
        want.extend(["decode0", "decode1", "decode2"]);
        want.extend(["decode3", "decode4", "decode5"]);
        want.extend(["split_a0", "split_a1", "split_b0", "split_b1", "split_b2"]);
        assert_eq!(runs, want, "{}: runs", cell.name);
        let families: BTreeSet<&str> = names(&golden).map(family).collect();
        assert_eq!(families, measured, "{}: tap families", cell.name);
    }
}

#[test]
fn the_two_draws_are_two_draws() {
    let (one, two) = (CELLS[0].golden(), CELLS[1].golden());
    draws_are_independent(&one, &two, two.floats.len());
}

/// Dropping the tail, crossing the budget and closing a group mid-decode all need the lengths to be
/// what they are.
#[test]
fn the_runs_cross_the_budget_and_the_group_boundaries() {
    for cell in &CELLS {
        let (golden, text) = (cell.golden(), cell.config()["text_config"].clone());
        let size = |key: &str| text[key].as_u64().unwrap() as usize;
        let number = |key: &str| golden.meta_get(key).unwrap().parse::<usize>().unwrap();
        let (prompt, steps, group) = (number("prompt"), number("steps"), size("index_kpool"));
        assert!(prompt / group > size("index_topk") / group, "budget");
        assert_ne!(prompt % group, 0, "the prompt ends on a group");
        assert!((prompt + steps) / group >= prompt / group + 2, "decode");
        let splits = meta_json(&golden, "splits");
        let mut residues = BTreeSet::new();
        for (name, parts) in splits.as_object().unwrap() {
            let mut at = 0;
            for part in parts.as_array().unwrap() {
                at += part.as_u64().unwrap() as usize;
                residues.insert(at % group);
            }
            assert_eq!(at, prompt, "{name} covers the prompt");
        }
        assert_eq!(residues, (1..group).collect(), "{}", cell.name);
    }
}

// ---------------------------------------------------------------------------------------------
// Snapshots.

/// The typed config without `Glm53Config::parse`, whose pins rightly refuse tiny widths.
fn typed(config: Value) -> Glm53Config {
    serde_json::from_value(config).unwrap()
}

#[test]
fn the_fp8_snapshot_is_a_checkpoint_the_engine_census_accepts() {
    let (cell, weights) = (&CELLS[2], CELLS[2].weights());
    let header = |name| {
        let (_, dtype, shape) = weights.raw(name).unwrap();
        (name, dtype, shape)
    };
    let headers: Vec<_> = weights.names().into_iter().map(header).collect();
    let mut text = typed(cell.config()).text;
    let summary = confront(&text, headers.clone()).unwrap();
    let text_tensors = headers.len();
    assert_eq!(
        summary,
        Summary {
            text: text_tensors,
            vision: 0
        }
    );
    text.n_routed_experts += 1;
    assert!(confront(&text, headers).is_err(), "one expert too many");
}

/// The unquantised variant differs from upstream's layout only in storing the FP8 linears BF16.
#[test]
fn the_bf16_snapshots_have_the_census_names_and_shapes() {
    let mut config = CELLS[0].config();
    config["quantization_config"] = CELLS[2].config()["quantization_config"].clone();
    let want: Vec<(String, Vec<usize>)> = expected(&typed(config).text)
        .into_iter()
        .filter(|(name, _)| !name.ends_with(".weight_scale_inv"))
        .map(|(name, (_, shape))| (name, shape))
        .collect();
    for cell in &CELLS[..2] {
        let weights = cell.weights();
        let mut have: Vec<(String, Vec<usize>)> = weights
            .names()
            .into_iter()
            .map(|n| (n.to_owned(), weights.shape(n).unwrap().to_vec()))
            .collect();
        have.sort();
        assert_eq!(have, want, "{}", cell.name);
    }
}

// ---------------------------------------------------------------------------------------------
// The tolerance table.

/// A signal in the table; an infinite one (a changed shape or selection) is spelled `"inf"`.
fn signal(v: &Value) -> f32 {
    v.as_f64()
        .or_else(|| (v == "inf").then_some(f64::INFINITY))
        .unwrap_or_else(|| panic!("not a signal: {v}")) as f32
}

/// The families with a tolerance. A selection's floor is zero, so it is compared exactly and has no
/// ratio for the rule to judge.
fn rel_rows(table: &Value) -> Vec<Tol> {
    let families = table["families"].as_object().unwrap();
    let rel = |(name, row): (&String, &Value)| {
        let tolerance = row["policy"]["rel"].as_f64()?;
        let (floor, weakest) = (signal(&row["floor"]), signal(&row["weakest"]["signal"]));
        let name: &'static str = name.clone().leak();
        Some(rel_row(name, floor, weakest, tolerance as f32))
    };
    families.iter().filter_map(rel).collect()
}

#[test]
fn every_tolerance_follows_from_its_floor_and_its_weakest_defect() {
    let table = table();
    let rows = rel_rows(&table);
    tolerances_leave_room(&rows);
    let families = table["families"].as_object().unwrap();
    let exact: Vec<&String> = families
        .iter()
        .filter(|(_, row)| row["policy"] == "exact")
        .map(|(name, _)| name)
        .collect();
    assert_eq!(exact, ["indexer.selected"]);
    assert_eq!(families["indexer.selected"]["floor"], 0.0);
    let defended = object_keys(&table["defects"], "defects")
        .into_iter()
        .map(|d| table["defects"][d]["first"].as_str().unwrap())
        .collect::<BTreeSet<_>>();
    assert_eq!(rows.len() + exact.len(), defended.len(), "{defended:?}");
}

#[test]
fn every_defect_moved_its_first_tap_and_reached_the_logits_on_both_draws() {
    let table = table();
    let defects = table["defects"].as_object().unwrap();
    assert_eq!(defects.len(), 31);
    let logits_floor = signal(&table["families"]["logits"]["floor"]);
    for (name, row) in defects {
        let floor = signal(&table["families"][row["first"].as_str().unwrap()]["floor"]);
        let silent = !row["silent"].as_array().unwrap().is_empty();
        let draws = row["draws"].as_object().unwrap();
        assert_eq!(draws.len(), 2, "{name}");
        for (salt, draw) in draws {
            assert!(
                signal(&draw["first_signal"]) > 10.0 * floor,
                "{name} {salt}"
            );
            let loud = signal(&draw["logits"]) > 10.0 * logits_floor;
            assert_eq!(loud, !silent, "{name} {salt}: logits {}", draw["logits"]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Relations between taps.

/// One golden's taps of one layer in the prefill run, with the tolerances they are held to.
struct Layer<'g> {
    cell: &'g Cell,
    golden: &'g GoldenSet,
    layer: usize,
}

impl Layer<'_> {
    fn name(&self, tap: &str) -> String {
        format!("prefill.layers.{}.{tap}", self.layer)
    }

    fn get(&self, tap: &str) -> &[f32] {
        float(self.golden, &self.name(tap)).1
    }

    fn width(&self, tap: &str) -> usize {
        *shape_of(self.golden, &self.name(tap)).last().unwrap()
    }
}

/// `max|got - want| / max|want|`.
fn distance(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let worst = |v: &mut dyn Iterator<Item = f32>| v.fold(0.0f32, |a, b| a.max(b.abs()));
    let off = worst(&mut got.iter().zip(want).map(|(a, b)| a - b));
    off / worst(&mut want.iter().copied())
}

/// Holds `right` to the tap `want` within `tap`'s tolerance, and every wrong reading outside it.
fn hold(tap: &str, want: &[f32], right: &[f32], wrong: &[(&str, Vec<f32>)]) {
    let rows = rel_rows(&table());
    let row = rows.iter().find(|r| r.operator == tap).unwrap();
    let Policy::Rel(tolerance) = row.policy else {
        panic!("{tap} has no tolerance")
    };
    let off = distance(right, want);
    assert!(
        off <= tolerance,
        "{tap}: {off:e} off, tolerance {tolerance:e}"
    );
    for (reading, got) in wrong {
        let off = distance(got, want);
        assert!(off > tolerance, "{tap}: {reading} passes at {off:e}");
    }
}

/// Runs `check` on the prefill taps of layers 1 and 2 of the first draw: one DSA, one KDA, both sparse.
fn on_full_layers(check: impl Fn(&Layer)) {
    let golden = CELLS[0].golden();
    for layer in [1, 2] {
        check(&Layer {
            cell: &CELLS[0],
            golden: &golden,
            layer,
        });
    }
}

const STREAMS: usize = 4;

/// `streams[t, i] = post[t, i] * attn_out[t] + sum_j comb[t, j, i] * residual[t, j]`, for the position
/// of `(i, j)` in `comb` that `at` names.
fn mix_streams(l: &Layer, at: fn(usize, usize) -> usize) -> Vec<f32> {
    let (comb, post) = (l.get("attn_hc.comb"), l.get("attn_hc.post"));
    let (residual, out) = (l.get("attn_hc.hidden_streams"), l.get("attn.out"));
    let hidden = l.width("attn.out");
    let element = |k: usize| {
        let (t, i, h) = (k / hidden / STREAMS, k / hidden % STREAMS, k % hidden);
        let mixed = |j: usize| {
            comb[t * STREAMS * STREAMS + at(i, j)] * residual[(t * STREAMS + j) * hidden + h]
        };
        post[t * STREAMS + i] * out[t * hidden + h] + (0..STREAMS).map(mixed).sum::<f32>()
    };
    (0..residual.len()).map(element).collect()
}

#[test]
fn the_streams_mix_through_the_transposed_comb() {
    on_full_layers(|l| {
        let untransposed = mix_streams(l, |i, j| i * STREAMS + j);
        hold(
            "ffn_hc.hidden_streams",
            l.get("ffn_hc.hidden_streams"),
            &mix_streams(l, |i, j| j * STREAMS + i),
            &[("comb not transposed", untransposed)],
        );
    });
}

/// The last sinkhorn step divides by the sum over the first axis, so that sum is one and the other,
/// at twenty iterations of a sharp matrix, is not quite.
#[test]
fn the_comb_was_normalised_over_its_first_axis_last() {
    on_full_layers(|l| {
        let worst = |stride: usize, start: usize| {
            ["attn_hc.comb", "ffn_hc.comb"]
                .iter()
                .flat_map(|tap| l.get(tap).chunks(STREAMS * STREAMS))
                .flat_map(|m| (0..STREAMS).map(move |i| (m, i)))
                .map(|(m, i)| (0..STREAMS).map(|j| m[i * start + j * stride]).sum::<f32>())
                .fold(0.0f32, |a, sum| a.max((sum - 1.0).abs()))
        };
        let (first, second) = (worst(STREAMS, 1), worst(1, STREAMS));
        assert!(first < 5e-6, "first axis {first:e}");
        assert!(second > 100.0 * first, "second axis {second:e}");
    });
}

#[test]
fn the_streams_collapse_by_their_mean() {
    for cell in &CELLS {
        let golden = cell.golden();
        let layers = cell.config()["text_config"]["num_hidden_layers"]
            .as_u64()
            .unwrap();
        let streams = float(&golden, &format!("prefill.layers.{}.layer_out", layers - 1)).1;
        let (shape, want) = float(&golden, "prefill.hc_head");
        let (hidden, mut sum) = (shape[1], vec![0.0f32; want.len()]);
        for (k, x) in streams.iter().enumerate() {
            sum[k / hidden / STREAMS * hidden + k % hidden] += x;
        }
        let mean: Vec<f32> = sum.iter().map(|x| x / STREAMS as f32).collect();
        hold("hc_head", want, &mean, &[("sum", sum)]);
    }
}

/// Position `t`'s selection: the best `budget` closed groups by score, expanded and in rank order,
/// then the open group's tokens up to and including `t`; the rest is -1.
fn select(scores: &[f32], t: usize, budget: usize, tail: bool) -> BTreeSet<i64> {
    const GROUP: usize = 4;
    let closed = (t + 1) / GROUP;
    let mut ranked: Vec<usize> = (0..closed).collect();
    ranked.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    ranked.truncate(budget);
    let groups = ranked.iter().flat_map(|g| g * GROUP..(g + 1) * GROUP);
    let open = closed * GROUP..if tail { t + 1 } else { closed * GROUP };
    groups.chain(open).map(|i| i as i64).collect()
}

#[test]
fn the_selection_is_the_best_groups_and_the_open_one() {
    let golden = CELLS[0].golden();
    let l = Layer {
        cell: &CELLS[0],
        golden: &golden,
        layer: 1,
    };
    let (scores, groups) = (l.get("indexer.scores"), l.width("indexer.scores"));
    let tokens = scores.len() / groups;
    let selected = ints(&golden, &l.name("indexer.selected"));
    let want: Vec<BTreeSet<i64>> = selected
        .chunks(selected.len() / tokens)
        .map(|row| row.iter().copied().filter(|&i| i >= 0).collect())
        .collect();
    let read = |budget, tail| -> Vec<BTreeSet<i64>> {
        (0..tokens)
            .map(|t| select(&scores[t * groups..][..groups], t, budget, tail))
            .collect()
    };
    assert_eq!(read(4, true), want);
    for (reading, budget, tail) in [
        ("one group more", 5, true),
        ("one group less", 3, true),
        ("no tail", 4, false),
    ] {
        assert_ne!(read(budget, tail), want, "{reading}");
    }
}

fn top(k: usize, row: &[f32]) -> BTreeSet<i64> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    order[..k].iter().map(|&e| e as i64).collect()
}

/// `weights(gathered scores of the chosen experts)` for every token.
fn router_weights(l: &Layer, scores: &[f32], weigh: impl Fn(&[f32]) -> Vec<f32>) -> Vec<f32> {
    let (experts, k) = (l.width("router.choice"), l.width("router.weights"));
    let ids = ints(l.golden, &l.name("router.ids"));
    let row = |(t, ids): (usize, &[i64])| {
        let chosen: Vec<f32> = ids
            .iter()
            .map(|&e| scores[t * experts + e as usize])
            .collect();
        weigh(&chosen)
    };
    ids.chunks(k).enumerate().flat_map(row).collect()
}

#[test]
fn the_choice_bias_picks_the_experts_and_never_weighs_them() {
    on_full_layers(|l| {
        let name = format!(
            "model.language_model.layers.{}.mlp.gate.e_score_correction_bias",
            l.layer
        );
        let weights = l.cell.weights();
        let bias: Vec<f32> = weights
            .raw(&name)
            .unwrap()
            .0
            .as_chunks()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let sigmoid: Vec<f32> = l
            .get("router.logits")
            .iter()
            .map(|x| 1.0 / (1.0 + (-x).exp()))
            .collect();
        let choice: Vec<f32> = sigmoid
            .iter()
            .enumerate()
            .map(|(i, s)| s + bias[i % bias.len()])
            .collect();
        hold(
            "router.choice",
            l.get("router.choice"),
            &choice,
            &[("no bias", sigmoid.clone())],
        );

        let k = l.width("router.weights");
        let picked: Vec<BTreeSet<i64>> = ints(l.golden, &l.name("router.ids"))
            .chunks(k)
            .map(|ids| ids.iter().copied().collect())
            .collect();
        let by = |s: &[f32]| -> Vec<_> { s.chunks(bias.len()).map(|r| top(k, r)).collect() };
        assert_eq!(by(&choice), picked);
        assert_ne!(by(&sigmoid), picked, "the bias changes no choice");

        let scale = l.cell.config()["text_config"]["routed_scaling_factor"]
            .as_f64()
            .unwrap() as f32;
        let normalised = |v: &[f32]| {
            let sum: f32 = v.iter().sum();
            v.iter().map(|x| x / sum * scale).collect::<Vec<f32>>()
        };
        let scaled_first = |v: &[f32]| {
            let sum: f32 = v.iter().map(|x| x * scale).sum();
            v.iter().map(|x| x * scale / sum).collect::<Vec<f32>>()
        };
        hold(
            "router.weights",
            l.get("router.weights"),
            &router_weights(l, &sigmoid, normalised),
            &[
                (
                    "bias in the weights",
                    router_weights(l, &choice, normalised),
                ),
                (
                    "scaled before normalising",
                    router_weights(l, &sigmoid, scaled_first),
                ),
            ],
        );
    });
}

/// The gate is clamped above only and the up projection on both sides.
#[test]
fn the_swiglu_limit_is_one_sided_on_the_gate() {
    on_full_layers(|l| {
        let limit = l.cell.config()["text_config"]["swiglu_limit"]
            .as_f64()
            .unwrap() as f32;
        let bounds = |tap: &str| {
            let fold = |f: fn(f32, f32) -> f32| l.get(tap).iter().copied().reduce(f).unwrap();
            (fold(f32::min), fold(f32::max))
        };
        let (low, high) = bounds("moe.shared_gate");
        assert_eq!(high, limit);
        assert!(low < -limit, "no gate value below -{limit}: {low}");
        assert_eq!(bounds("moe.shared_up"), (-limit, limit));
    });
}
