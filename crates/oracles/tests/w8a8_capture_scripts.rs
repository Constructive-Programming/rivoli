//! **The scripts that produced the first-party W8A8 references are the ones in the tree.** Every
//! reference names its producer, inputs, package lock and Hub kernel list by sha256. The files
//! under `docs/measurement/qwen4-35b-a3b-reference/w8a8-capture/` are kept byte for byte as they
//! ran, so each stamp must be the hash of its file there. An edited script reddens here: the
//! numbers it is credited with are then another script's.
//!
//! No reference stamps the self-tests and their fixtures, the launchers or the two input makers, so
//! they are not held.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_oracles::torchdraw::sha256_of;
use serde_json::Value;
use std::path::{Path, PathBuf};

const LOCK: &str = "stack/t38-freeze.txt";
const KERNEL_LIST: &str = "stack/sha256-3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8.txt";
const MODEL_DRIVER: &str = "t16/w8a8_model.py";
const MODEL_INPUTS: &str = "t16/inputs.json";

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn hash_of(script: &str) -> String {
    let dir = repo().join("docs/measurement/qwen4-35b-a3b-reference/w8a8-capture");
    sha256_of(&std::fs::read(dir.join(script)).expect(script))
}

/// `text` carries `stamp` exactly once, followed by the hash of `script`.
fn assert_stamped(name: &str, text: &str, (stamp, script): (&str, &str)) {
    let found: Vec<&str> = text.split(stamp).skip(1).map(|t| &t[..64]).collect();
    assert_eq!(found, [hash_of(script)], "{name}: {stamp} is not {script}");
}

/// Every reference in `dir` holds `stamps`. A missing reference is the parity gate's census to find.
fn assert_references_stamped(dir: &str, stamps: &[(&str, &str)]) {
    let files: Vec<PathBuf> = std::fs::read_dir(repo().join(dir))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert!(!files.is_empty(), "{dir}: no reference examined");
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap();
        for s in stamps {
            assert_stamped(&f.display().to_string(), &text, *s);
        }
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
        &[
            (" driver_sha256=", "t16/ref/driver.py"),
            (" base_driver_sha256=", MODEL_DRIVER),
            (" inputs_sha256=", "t16/ref/cells.json"),
            (" lock_sha256=", LOCK),
            (" list_sha256=", KERNEL_LIST),
        ],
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
    let name = "tests/qwen4-moe-reference-load32.ids";
    let text = std::fs::read_to_string(repo().join(name)).unwrap();
    for s in [
        (" driver_sha256=", MODEL_DRIVER),
        (" inputs_sha256=", MODEL_INPUTS),
        (" lock_sha256=", LOCK),
        (" list_sha256=", KERNEL_LIST),
    ] {
        assert_stamped(name, &text, s);
    }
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
