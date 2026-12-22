//! **The vendored goldens are the pinned bytes, stamp the pinned inputs, the constructed rows they
//! carry and a green path gate, class every record, agree with themselves across cases, and match
//! the provenance pin beside them.** Golden-armed.

use super::draws::{self, SALTS};
use super::golden_read::{self, check_pinned_bytes, float, meta_json};
use super::pins::{PINS, pin};
use super::{
    DRAWS, FILES, GOLDENS, GoldenSet, ROW_SETS, bf16_tap, expected_names, golden, w8a8_real,
};
use rivoli_oracles::golden::bits_differ;
use rivoli_oracles::torchdraw::sha256_of;
use serde_json::Value;

#[test]
fn the_vendored_bytes_are_the_pinned_bytes() {
    check_pinned_bytes(GOLDENS);
    assert_eq!(GOLDENS.len(), expected_names().len(), "vendored files");
}

/// The provenance pin beside the bins (`provenance.json`): what the bins cannot carry.
fn provenance_pin() -> Value {
    serde_json::from_str(include_str!("provenance.json")).unwrap()
}

/// The GTT a capture arm may find in use before it starts: `tests/gpu-witness.sh`'s clean
/// threshold, 1 GiB.
const GTT_CLEAN_BYTES: u64 = 1 << 30;

/// The pin and the vendored bytes agree, each file by size and sha256, and the six operator
/// goldens are one run's: both capture arms rc 0 under a CLEAN contention witness with under
/// [`GTT_CLEAN_BYTES`] of GTT in use before the arm, the repeat 6 of 6 with none differing, the
/// launcher that ran them, and the stack stamps every golden carries equal to the pin's (O4(d)).
/// The real-weight file is another run's, held by [`pin_holds_the_real_rows`]. Every field outside
/// a `record` object is one of these checks; what sits in a `record` (narrative, wall clock,
/// post-arm GTT, the plant arms, the receipts) is a record for a reader, and nothing here reads
/// it.
#[test]
fn the_provenance_pin_describes_the_vendored_bytes_and_a_clean_witnessed_run() {
    let pin = provenance_pin();
    let keys: Vec<&str> = pin
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let checked = [
        "anchor",
        "arms",
        "capture",
        "driver_sha256",
        "files",
        "hub_commit",
        "inputs_sha256",
        "kernel_list_sha256",
        "member",
        "real_rows",
        "record",
        "repeat",
        "venv_lock_sha256",
    ];
    assert_eq!(
        keys, checked,
        "the pin's fields: each checked, or under record"
    );
    assert_eq!(
        pin["capture"]["launcher_sha256"].as_str(),
        Some(sha256_of(include_bytes!("../w8a8-anchor.sh")).as_str()),
        "the launcher in the tree is the pinned one"
    );
    pin_holds_the_files(&pin);
    pin_holds_two_clean_arms_that_repeat(&pin);
    pin_holds_the_real_rows(&pin);
    for salt in SALTS {
        for file in FILES {
            let g = golden(file, salt);
            for key in [
                "anchor",
                "member",
                "hub_commit",
                "kernel_list_sha256",
                "venv_lock_sha256",
                "inputs_sha256",
            ] {
                assert_eq!(g.meta_get(key), pin[key].as_str(), "{salt}/{file}: {key}");
            }
            assert_eq!(
                meta_json(&g, "driver_sha256"),
                pin["driver_sha256"],
                "{salt}/{file}"
            );
        }
    }
}

/// One row per vendored file, its size and sha256.
fn pin_holds_the_files(pin: &Value) {
    assert_eq!(
        pin["files"].as_object().unwrap().len(),
        GOLDENS.len(),
        "one row per file"
    );
    for v in GOLDENS {
        let row = &pin["files"][v.name];
        assert_eq!(
            row["bytes"].as_u64(),
            u64::try_from(v.len).ok(),
            "{}: bytes",
            v.name
        );
        assert_eq!(
            row["sha256"].as_str(),
            Some(sha256_of(v.bytes).as_str()),
            "{}",
            v.name
        );
    }
}

/// `arm`'s contention witness CLEAN, with under [`GTT_CLEAN_BYTES`] of GTT in use before the arm.
fn clean_witness(arm: &str, a: &Value) {
    assert_eq!(a["witness"].as_str(), Some("CLEAN"), "{arm}");
    let gtt = a["gtt_pre_arm_bytes"].as_u64().unwrap();
    assert!(
        gtt < GTT_CLEAN_BYTES,
        "{arm}: {gtt} B of GTT in use before the arm"
    );
}

/// The model-level run that wrote the real-weight golden: its witness, the stamps the file carries
/// for its arm, driver, inputs and full stamp file, a green path gate, and the kernel and lock of
/// the operator goldens, which that driver writes inside longer strings.
fn pin_holds_the_real_rows(pin: &Value) {
    let (g, real) = (w8a8_real::golden(), &pin["real_rows"]);
    clean_witness("real rows", real);
    for key in ["arm", "driver_sha256", "inputs_sha256", "stamp_sha256"] {
        let want = real[key].as_str();
        assert!(want.is_some(), "the pin has no real_rows.{key}");
        assert_eq!(g.meta_get(key), want, "real rows: {key}");
    }
    path_gate_is_green(&g);
    for (key, part) in [
        ("kernel", "hub_commit"),
        ("kernel", "kernel_list_sha256"),
        ("stack", "venv_lock_sha256"),
    ] {
        let (stamp, want) = (g.meta_get(key).unwrap(), pin[part].as_str().unwrap());
        assert!(stamp.contains(want), "real rows: {part} not in {stamp}");
    }
}

/// Both capture arms rc 0 under a [`clean_witness`]; the repeat over the
/// two of them 6 of 6 with none differing.
fn pin_holds_two_clean_arms_that_repeat(pin: &Value) {
    let arms = pin["arms"].as_object().unwrap();
    assert_eq!(arms.len(), 2, "two capture arms");
    for (arm, a) in arms {
        assert_eq!(a["rc"].as_u64(), Some(0), "{arm}");
        clean_witness(arm, a);
    }
    let r = &pin["repeat"];
    let counts = ["examined", "holds", "differing", "rc"].map(|k| r[k].as_u64());
    assert_eq!(
        counts,
        [Some(6), Some(6), Some(0), Some(0)],
        "repeat verdict"
    );
    let repeated: Vec<&str> = r["arms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a.as_str().unwrap())
        .collect();
    let captured: Vec<&str> = arms.keys().map(String::as_str).collect();
    assert_eq!(repeated, captured, "the repeat compared the two arms");
}

/// Every pinned input name in `g`'s `inputs` stamp carries the pinned sha256; returns the count.
fn stamped_pins(g: &GoldenSet, salt: &str, file: &str) -> usize {
    let case = if file == "tables" { "prefill" } else { file };
    let stamps = meta_json(g, "inputs");
    let mut matched = 0;
    for t in stamps.as_array().expect("a tensors manifest") {
        let name = t["name"].as_str().unwrap();
        if PINS.iter().any(|p| p.2 == name) {
            assert_eq!(
                t["sha256"].as_str(),
                Some(pin(salt, case, name)),
                "{salt}/{file}/{name}"
            );
            matched += 1;
        }
    }
    matched
}

#[test]
fn every_golden_stamps_the_pinned_inputs_and_a_green_path_gate() {
    for salt in SALTS {
        for file in FILES {
            let g = golden(file, salt);
            let matched = stamped_pins(&g, salt, file);
            assert_eq!(matched, 9, "{salt}/{file}: every pinned input name stamped");
            path_gate_is_green(&g);
        }
    }
}

/// Every path-gate check `g` stamps is GREEN; 7 and 10 may instead not apply.
fn path_gate_is_green(g: &GoldenSet) {
    let gate = meta_json(g, "path_gate");
    let checks = gate.as_object().unwrap();
    assert!(!checks.is_empty(), "the path gate stamps no check");
    for (check, status) in checks {
        let s = status.as_str().unwrap();
        assert!(
            s == "GREEN"
                || (s.starts_with("NOT APPLICABLE") && ["7", "10"].contains(&check.as_str())),
            "{check}: {s}"
        );
    }
}

/// The constructed rows (`adv.*`, `cancel.*`) are carried only by the tables golden, as records;
/// every golden of the salt stamps their sha256 in its `inputs` manifest, over the bf16 bit
/// patterns little-endian. Each stamp is re-hashed from the tables golden's own record.
#[test]
fn the_constructed_rows_are_the_rows_every_golden_stamps() {
    for salt in SALTS {
        let tables = golden("tables", salt);
        for file in FILES {
            let stamps = meta_json(&golden(file, salt), "inputs");
            let stamped: Vec<(&str, &str)> = stamps
                .as_array()
                .unwrap()
                .iter()
                .map(|t| (t["name"].as_str().unwrap(), t["sha256"].as_str().unwrap()))
                .filter(|(name, _)| ROW_SETS.contains(name))
                .collect();
            assert_eq!(
                stamped.len(),
                ROW_SETS.len(),
                "{salt}/{file}: one stamp per row set"
            );
            for (name, want) in stamped {
                let rows = bf16_tap(&tables, &format!("{name}.rows"));
                assert_eq!(
                    sha256_of(&draws::le_bf16(&rows)),
                    want,
                    "{salt}/{file}: {name}"
                );
            }
        }
    }
}

/// The gate's class of one record: the bytes' own, except the one-hot `qdq` taps. The bins
/// declare those `bitwise`, but the tap is a matmul output and is held to a measured bound
/// (`rules.rs`, `t0_every_one_hot_qdq_element_is_within_two_steps_below_code_times_scale`), so the
/// gate reads them as `bound`. Correcting the bytes would re-vendor them and void every red proof
/// measured against them; this override reddens if a re-vendor ever stops calling a `qdq` tap
/// `bitwise`, so it is removed then rather than outliving its reason.
fn gate_class<'c>(name: &str, declared: &'c str) -> &'c str {
    if name.split('.').any(|part| part == "qdq") {
        assert_eq!(
            declared, "bitwise",
            "{name}: the bins' qdq class moved; drop this override"
        );
        "bound"
    } else {
        declared
    }
}

#[test]
fn every_record_has_a_class_and_every_class_a_record() {
    let mut census = std::collections::BTreeMap::<String, usize>::new();
    let mut overridden = 0;
    let salted = SALTS
        .into_iter()
        .flat_map(|s| FILES.map(|f| (format!("{s}/{f}"), golden(f, s))));
    let real = ("real rows".to_owned(), w8a8_real::golden());
    for (who, g) in salted.chain([real]) {
        let classes = meta_json(&g, "record_classes");
        let classes = classes.as_object().unwrap();
        let mut names: Vec<&str> = golden_read::names(&g).collect();
        names.sort_unstable();
        let mut declared: Vec<&str> = classes.keys().map(String::as_str).collect();
        declared.sort_unstable();
        assert_eq!(names, declared, "{who}: records against record_classes");
        for (name, c) in classes {
            let class = gate_class(name, c.as_str().unwrap());
            *census.entry(class.to_owned()).or_default() += 1;
            overridden += usize::from(class != c.as_str().unwrap());
        }
    }
    let want = ["bitwise", "bound", "exact-under-measured-rule", "input"];
    assert_eq!(
        census.keys().map(String::as_str).collect::<Vec<_>>(),
        want,
        "the four classes, populated: {census:?}"
    );
    assert_eq!(
        overridden, 28,
        "12 qdq taps per salt and 4 of the real rows read as bound"
    );
}

#[test]
fn decode_is_the_first_token_of_prefill_bit_for_bit() {
    for salt in SALTS {
        let (d, p) = (golden("decode", salt), golden("prefill", salt));
        for draw in DRAWS {
            for tap in ["up.acc", "up.out", "h", "down.acc", "weighted", "out"] {
                let name = format!("{draw}.{tap}");
                let dv = float(&d, &name).1;
                assert_eq!(
                    bits_differ(dv, &float(&p, &name).1[..dv.len()]),
                    0,
                    "{salt}: {name}"
                );
            }
        }
    }
}
