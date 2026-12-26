//! **The scripts that produced the first-party W8A8 references are the ones in the tree.** Every
//! reference names its producer, inputs, package lock and Hub kernel list by sha256. The files
//! under `docs/measurement/qwen4-35b-a3b-reference/w8a8-capture/` are kept byte for byte as they
//! ran, so each stamp must be the hash of its file there. An edited script reddens here: the
//! numbers it is credited with are then another script's. GLM-5.3-Flash's own scripts are under
//! `docs/measurement/glm53-flash-reference/w8a8-capture/`; they import that model's by hash.
//!
//! No reference stamps the self-tests and their fixtures, the launchers or the two input makers, so
//! they are not held.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_oracles::torchdraw::sha256_of;
use serde_json::Value;
use std::path::{Path, PathBuf};

const LOCK: &str = "stack/t38-freeze.txt";
const KERNEL_LIST: &str = "stack/sha256-3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8.txt";
/// What every reference of the member names beside its own scripts.
const STACK: [(&str, &str); 2] = [(" lock_sha256=", LOCK), (" list_sha256=", KERNEL_LIST)];
const MODEL_DRIVER: &str = "t16/w8a8_model.py";
const MODEL_INPUTS: &str = "t16/inputs.json";
/// The member's `driver.py`, which GLM's driver imports.
const REFERENCE_DRIVER: &str = "t16/ref/driver.py";

const GLM_REFERENCES: &str = "tests/qwen-parity/glm53-flash";
const GLM_LOAD32: &str = "tests/glm53-reference-load32.ids";
/// What a GLM reference names. Paths are from the directory of [`hash_of`].
const GLM_STAMPS: [(&str, &str); 6] = [
    (
        " driver_sha256=",
        "../../glm53-flash-reference/w8a8-capture/driver.py",
    ),
    (
        " layer_major_sha256=",
        "../../glm53-flash-reference/w8a8-capture/layer_major.py",
    ),
    (
        " lock_sha256=",
        "../../glm53-flash-reference/w8a8-capture/stack/t38-tf5260-freeze.txt",
    ),
    (
        " shard-headers.tsv sha256=",
        "../../glm53-flash-reference/shard-headers.tsv",
    ),
    (" qwen4_driver_sha256=", REFERENCE_DRIVER),
    (" list_sha256=", KERNEL_LIST),
];

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn hash_of(script: &str) -> String {
    let dir = repo().join("docs/measurement/qwen4-35b-a3b-reference/w8a8-capture");
    sha256_of(&std::fs::read(dir.join(script)).expect(script))
}

fn with_stack<'a>(scripts: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    [scripts, &STACK].concat()
}

/// `text` carries `stamp` exactly once, followed by the hash of `script`.
fn assert_stamped(name: &str, text: &str, (stamp, script): (&str, &str)) {
    let found: Vec<&str> = text.split(stamp).skip(1).map(|t| &t[..64]).collect();
    assert_eq!(found, [hash_of(script)], "{name}: {stamp} is not {script}");
}

fn assert_reference_stamped(file: &Path, stamps: &[(&str, &str)]) {
    let text = std::fs::read_to_string(file).unwrap();
    for s in stamps {
        assert_stamped(&file.display().to_string(), &text, *s);
    }
}

/// Every reference in `dir` holds `stamps`. A missing reference is the parity gate's census to find.
fn assert_references_stamped(dir: &str, stamps: &[(&str, &str)]) {
    let files: Vec<PathBuf> = std::fs::read_dir(repo().join(dir))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert!(!files.is_empty(), "{dir}: no reference examined");
    for f in &files {
        assert_reference_stamped(f, stamps);
    }
    println!(
        "{dir}: {} references, {} stamps each",
        files.len(),
        stamps.len()
    );
}

#[test]
fn the_member_parity_references_name_the_vendored_scripts() {
    assert_references_stamped(
        "tests/qwen-parity/qwen4-moe",
        &with_stack(&[
            (" driver_sha256=", REFERENCE_DRIVER),
            (" base_driver_sha256=", MODEL_DRIVER),
            (" inputs_sha256=", "t16/ref/cells.json"),
        ]),
    );
}

#[test]
fn the_sibling_parity_references_name_the_vendored_script() {
    assert_references_stamped(
        "tests/qwen-parity/qwen-flash-next",
        &[(
            "generator=sib_w8a8_golden.py sha256=",
            "sib13/sib_w8a8_golden.py",
        )],
    );
}

#[test]
fn the_smoke_reference_names_the_vendored_scripts() {
    assert_reference_stamped(
        &repo().join("tests/qwen4-moe-reference-load32.ids"),
        &with_stack(&[
            (" driver_sha256=", MODEL_DRIVER),
            (" inputs_sha256=", MODEL_INPUTS),
        ]),
    );
}

#[test]
fn the_glm_references_name_the_vendored_scripts() {
    assert_references_stamped(GLM_REFERENCES, &GLM_STAMPS);
    assert_reference_stamped(&repo().join(GLM_LOAD32), &GLM_STAMPS);
}

/// `provenance.json` is held to the goldens' own stamps by `w8a8_anchor.rs`.
#[test]
fn the_operator_goldens_name_the_vendored_scripts() {
    let pin: Value = serde_json::from_str(include_str!("w8a8_anchor/provenance.json")).unwrap();
    let drivers = pin["driver_sha256"].as_object().unwrap();
    assert!(!drivers.is_empty(), "the pin names no driver");
    let named = drivers
        .iter()
        .map(|(file, sha)| (sha, format!("drivers/{file}")));
    let fixed = [
        ("/inputs_sha256", "drivers/w8a8_golden_inputs.json"),
        ("/venv_lock_sha256", LOCK),
        ("/kernel_list_sha256", KERNEL_LIST),
        ("/real_rows/driver_sha256", MODEL_DRIVER),
        ("/real_rows/inputs_sha256", MODEL_INPUTS),
    ];
    let fixed = fixed.map(|(at, script)| (pin.pointer(at).unwrap(), script.to_owned()));
    for (sha, script) in named.chain(fixed) {
        assert_eq!(sha.as_str(), Some(hash_of(&script).as_str()), "{script}");
    }
}
