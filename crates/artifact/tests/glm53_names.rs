//! GLM-5.3-Flash's name census: the config-driven expectation against the vendored family table
//! derived from the shard headers, the refusals, and (live, `RIVOLI_GLM53_CKPT`) the
//! checkpoint's own headers.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use common::glm53::{CONFIG, SHARD_COLS, SHARDS};
use rivoli_artifact::census::glm53::{FAMILIES, STATUS_VISION, Summary, confront, expected};
use rivoli_artifact::census::inkling::dtype_of;
use rivoli_artifact::census::qwen::collapse;
use rivoli_artifact::census::{
    COL_COUNT, COL_DTYPE, COL_EXAMPLE, COL_PATTERN, COL_SHAPE, COL_STATUS, COLS,
};
use rivoli_artifact::format::Dtype;
use rivoli_artifact::glm53_config::{Glm53Config, Glm53TextConfig};
use rivoli_artifact::schema::parse_config;
use std::collections::BTreeMap;

fn text() -> Glm53TextConfig {
    parse_config::<Glm53Config>(CONFIG).unwrap().text
}

type Entry = (String, Dtype, Vec<usize>);

/// A tensor family: collapsed name, dtype, shape. The MTP layer keeps its own rows.
fn family(name: &str, dtype: Dtype, shape: &[usize]) -> (String, String) {
    let name = name.replace(".layers.45.", ".layers.mtp.");
    (collapse(&name).0, format!("{dtype:?}{shape:?}"))
}

/// The TSV's rows: `(vision, pattern, example, dtype, shape, count)`.
fn table() -> Vec<(bool, String, String, Dtype, Vec<usize>, u64)> {
    let rows = FAMILIES.rows(COLS).unwrap();
    rows.iter()
        .map(|r| {
            let dims = r.dims_at(COL_SHAPE).unwrap();
            (
                r.str_at(COL_STATUS).unwrap() == STATUS_VISION,
                r.str_at(COL_PATTERN).unwrap().to_owned(),
                r.str_at(COL_EXAMPLE).unwrap().to_owned(),
                dtype_of(r.str_at(COL_DTYPE).unwrap()).unwrap(),
                dims.into_iter().map(|d| d as usize).collect(),
                r.u64_at(COL_COUNT, "count").unwrap(),
            )
        })
        .collect()
}

#[test]
fn the_generated_names_are_the_census_families_both_ways() {
    let mut generated = BTreeMap::new();
    for (name, (dtype, shape)) in expected(&text()) {
        *generated
            .entry(family(&name, dtype, &shape))
            .or_insert(0u64) += 1;
    }
    let mut vendored = BTreeMap::new();
    for (_, pattern, _, dtype, shape, count) in table().into_iter().filter(|r| !r.0) {
        *vendored
            .entry(family(&pattern, dtype, &shape))
            .or_insert(0u64) += count;
    }
    assert!(!vendored.is_empty(), "the table has no text row");
    let only = |a: &BTreeMap<_, _>, b: &BTreeMap<_, _>| -> Vec<String> {
        a.iter()
            .filter(|(k, v)| b.get(*k) != Some(*v))
            .map(|(k, v)| format!("{k:?} x{v}"))
            .collect()
    };
    let (generated_only, table_only) = (only(&generated, &vendored), only(&vendored, &generated));
    assert!(
        generated_only.is_empty() && table_only.is_empty(),
        "config-only families {generated_only:#?}\ntable-only families {table_only:#?}"
    );
    // Every row's example is a generated name, so the collapse hides no misplaced index.
    let want = expected(&text());
    for (_, _, example, dtype, shape, _) in table().into_iter().filter(|r| !r.0) {
        assert_eq!(want.get(&example), Some(&(dtype, shape)), "{example}");
    }
}

/// A header list as the checkpoint states one: the expectation plus the vision tower's names,
/// expanded from the table's rows.
fn headers() -> Vec<Entry> {
    let mut out: Vec<Entry> = expected(&text())
        .into_iter()
        .map(|(name, (dtype, shape))| (name, dtype, shape))
        .collect();
    for (_, pattern, _, dtype, shape, count) in table().into_iter().filter(|r| r.0) {
        out.extend((0..count).map(|i| {
            let name = pattern.replace("{B}", &i.to_string());
            (name, dtype, shape.clone())
        }));
    }
    out
}

fn confronted(headers: &[Entry]) -> anyhow::Result<Summary> {
    let borrowed = headers
        .iter()
        .map(|(name, dtype, shape)| (name.as_str(), *dtype, shape.as_slice()));
    confront(&text(), borrowed)
}

/// What the whole checkpoint examines: 76,108 tensors.
const WHOLE: Summary = Summary {
    text: 75_761,
    vision: 347,
};

const VICTIM: &str = "model.language_model.layers.3.mlp.experts.7.up_proj.weight";

#[test]
fn a_missing_unexpected_or_misshapen_tensor_is_refused_by_name() {
    let whole = headers();
    assert_eq!(confronted(&whole).unwrap(), WHOLE);
    let at = whole.iter().position(|e| e.0 == VICTIM).unwrap();
    let edited = |edit: &dyn Fn(&mut Vec<Entry>)| {
        let mut list = whole.clone();
        edit(&mut list);
        format!("{:#}", confronted(&list).unwrap_err())
    };
    let extra = |name: &str| (name.to_owned(), Dtype::Bf16, vec![1]);
    for (got, want) in [
        (
            edited(&|l| drop(l.remove(at))),
            format!("absent: [1, first {VICTIM}], unexpected: []"),
        ),
        (
            edited(&|l| l.push(extra("model.visual.extra.weight"))),
            "absent: [], unexpected: [1, first model.visual.extra.weight]".to_owned(),
        ),
        (
            edited(&|l| l[at].1 = Dtype::Bf16),
            format!("{VICTIM} is Bf16 [2048, 4096] where the config implies F8E4M3"),
        ),
        (
            edited(&|l| l[at].2 = vec![4096, 2048]),
            format!("{VICTIM} is F8E4M3 [4096, 2048] where"),
        ),
        (
            edited(&|l| l.push(l[at].clone())),
            format!("{VICTIM} is listed twice"),
        ),
    ] {
        assert!(got.contains(&want), "wanted {want:?}; got {got:?}");
    }
}

#[test]
fn the_live_shard_headers_confront_clean() {
    let hole = "the shard headers' tensor names, dtypes and shapes";
    let Some(src) = common::live::glm53_source("glm53 live name census", hole) else {
        return;
    };
    let mut entries: Vec<Entry> = Vec::new();
    // The shard population is the pinned digest's; `glm53_pins.rs` holds the source to it.
    let shards = SHARDS.rows(SHARD_COLS).unwrap();
    assert!(!shards.is_empty(), "no shard to read");
    for row in shards {
        let shard = row.str_at(0).unwrap();
        let header = common::pins::safetensors_header(&src.join(shard));
        for (name, info) in common::pins::header_tensors(&header) {
            let dtype = dtype_of(info["dtype"].as_str().unwrap()).unwrap();
            let shape = serde_json::from_value(info["shape"].clone()).unwrap();
            entries.push((name, dtype, shape));
        }
    }
    assert_eq!(confronted(&entries).unwrap(), WHOLE);
}
