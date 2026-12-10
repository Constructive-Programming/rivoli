//! The writer tests round-trip: each writes a file with one half of [`super`] and reads it with
//! the other, or hand-builds a header the reader must refuse. Crate-wide `unwrap`/`expect`
//! are `deny`; a firing one IS the report. Each scratch dir is cleared by `tmpdir` on the way
//! in, not on the way out, so a failing test leaves its files to be read.
#![allow(clippy::unwrap_used, clippy::expect_used)]
use super::super::fixtures::tmpdir;
use super::super::meta::ArtifactDirs;
use super::*;

/// A refusal's whole chain, as text; panics with `case` if the call succeeded.
fn refusal<T>(r: Result<T>, case: &str) -> String {
    format!("{:#}", r.err().expect(case))
}

#[test]
fn safewriter_roundtrips_through_reader() {
    let dir = tmpdir("fmt_test");
    let path = format!("{dir}/r.safetensors");
    let mut w = SafeWriter::new();
    let a: Vec<u8> = (0..48u8).collect(); // F32 [2,6]
    let b: Vec<u8> = (100..108u8).collect(); // I8 [2,4]
    w.add("a", Dtype::F32, TensorData::new(vec![2, 6], a.clone()));
    w.add("b", Dtype::I8, TensorData::new(vec![2, 4], b.clone()));
    w.write(&path).unwrap();

    let st = Safetensors::open_file(&path).unwrap();
    assert_eq!(st.shape("a").unwrap(), &[2, 6]);
    st.expect_shape("a", &[2, 6]).unwrap();
    let err = refusal(st.expect_shape("a", &[6, 2]), "transposed shape");
    assert!(
        err.contains("a: shape [2, 6], config implies [6, 2]"),
        "{err}"
    );
    let (bb, sh) = st.typed("b", Dtype::I8).unwrap();
    assert_eq!(bb, &b[..]);
    assert_eq!(sh, &[2, 4]);
    assert!(st.typed("a", Dtype::I8).is_err()); // dtype mismatch fails loud
    assert!(!st.has("missing"));
}

/// The borrowing copy paths must write byte-identical output to the owning one.
///
/// `SafeWriter` stopped `to_vec()`-ing verbatim tensors so a ~113.5 GB K3 resident set
/// could be written on a 128 GB host. That is pure plumbing and must be invisible in the
/// bytes: GLM's 675 GiB and V4's ~146 GiB of published artifacts are read back by offset,
/// so a shifted `data_offsets` or a reordered pair invalidates both with no error.
///
/// **What this catches, precisely** — worth stating because the obvious reading is wrong.
/// Both arms share one `write()`, so a *symmetric* offset bug shifts them equally and the
/// comparison alone would pass. It still reddens, but by a different route: the source is
/// re-opened through `Safetensors`, whose `read_metadata` demands
/// `8 + header + data == file length` and per-tensor extent agreement, so a malformed
/// writer fails at `open_file` before any comparison. What the *comparison* uniquely
/// catches is asymmetry between the borrowed and owned paths — a borrowed slice that
/// under-copies, a length read from the wrong arm, or the fp8 pair emitted in the other
/// order (the header is a map, but `data_offsets` follow insertion order, so a swap moves
/// bytes while leaving every name and shape intact).
///
/// Verified red on all three of those, and on a symmetric offset bug via the reader.
#[test]
fn borrowed_and_owned_payloads_write_the_same_bytes() {
    let dir = tmpdir("borrow_test");
    // One tensor per borrow path: `copy_verbatim` (K3's trunk rides this), `copy_fp8`
    // (both halves borrow), and `copy_fp8_e8m0` (MIXED — borrowed weight, owned widened
    // scale), which is what every V4 resident attention tensor rides.
    let src_path = format!("{dir}/src.safetensors");
    let bf16: Vec<u8> = (0..24u8).collect();
    let w8: Vec<u8> = (0..8u8).map(|b| b | 0x38).collect();
    let sc: Vec<u8> = (0..4u32)
        .flat_map(|i| (i as f32 + 1.0).to_le_bytes())
        .collect();
    // One e8m0 byte: `copy_fp8_e8m0` requires the grid to be ceil(shape/128) per dim,
    // so a [2,4] weight at block 128 takes exactly [1,1]. 129 = 2^2, and not the 0xFF NaN.
    let e8: Vec<u8> = vec![129];
    // A generic fn item fixes its `impl Into` type at first use: every payload here is `Vec<u8>`.
    let td = TensorData::new;
    let mut s = SafeWriter::new();
    s.add("t", Dtype::Bf16, td(vec![3, 4], bf16.clone()));
    s.add("p.weight", Dtype::F8E4M3, td(vec![2, 4], w8.clone()));
    s.add("p.weight_scale_inv", Dtype::F32, td(vec![1, 4], sc));
    s.add("q.weight", Dtype::F8E4M3, td(vec![2, 4], w8.clone()));
    s.add("q.scale", Dtype::F8E8M0, td(vec![1, 1], e8.clone()));
    s.write(&src_path).unwrap();
    let src = Safetensors::open_file(&src_path).unwrap();

    // Arm 1: the borrow paths.
    let borrowed = format!("{dir}/borrowed.safetensors");
    let mut b = SafeWriter::new();
    b.copy_verbatim(&src, "t", Dtype::Bf16).unwrap();
    b.copy_fp8(&src, "p").unwrap();
    b.copy_fp8_e8m0(&src, "q").unwrap();
    b.write(&borrowed).unwrap();

    // Arm 2: the same tensors, same order, through the owning entry point — including
    // the e8m0 grid widened by hand, so the mixed pair is compared and not just written.
    let owned = format!("{dir}/owned.safetensors");
    let widened: Vec<u8> = e8
        .iter()
        .flat_map(|&x| crate::quant::e8m0(x).unwrap().to_le_bytes())
        .collect();
    let mut o = SafeWriter::new();
    o.copy_verbatim(&src, "t", Dtype::Bf16).unwrap();
    o.copy_fp8(&src, "p").unwrap();
    o.add("q.weight", Dtype::F8E4M3, td(vec![2, 4], w8));
    o.add("q.weight_scale_inv", Dtype::F32, td(vec![1, 1], widened));
    o.write(&owned).unwrap();

    assert_eq!(
        std::fs::read(&borrowed).unwrap(),
        std::fs::read(&owned).unwrap(),
        "borrowing changed the bytes on disk"
    );
}

/// `dequant_fp8` must apply the right block scale to the right tile, and must
/// REJECT a `weight_scale_inv` of the wrong extent — a silently mis-tiled scale
/// grid is the failure this guard exists to prevent, and it produces plausible
/// weights rather than an obvious error.
#[test]
fn dequant_fp8_tiles_scales_and_rejects_bad_shapes() {
    let dir = tmpdir("deqfp8_test");
    let path = format!("{dir}/w.safetensors");
    // A [2,4] fp8 matrix with block=2 → a [1,2] scale grid: the left 2 columns
    // scale by 10, the right 2 by 100. A row/column-swapped tiling gives
    // different answers here, so this pins the orientation.
    let mut w = SafeWriter::new();
    w.add(
        "t.weight",
        Dtype::F8E4M3,
        TensorData::new(
            vec![2, 4],
            vec![0x38, 0x40, 0x38, 0xB8, 0xB8, 0x00, 0x40, 0x38], // 1,2,1,-1 / -1,0,2,1
        ),
    );
    w.add(
        "t.weight_scale_inv",
        Dtype::F32,
        TensorData::new(
            vec![1, 2],
            [10.0f32, 100.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
    );
    w.write(&path).unwrap();
    let st = Safetensors::open_file(&path).unwrap();

    let got = st.dequant_fp8("t", [2, 4], 2).unwrap();
    assert_eq!(
        got,
        vec![10.0, 20.0, 100.0, -100.0, -10.0, 0.0, 200.0, 100.0]
    );

    // Wrong declared dims, and a scale grid of the wrong extent, both fail loud.
    assert!(st.dequant_fp8("t", [4, 2], 2).is_err());
    assert!(st.dequant_fp8("t", [2, 4], 1).is_err()); // would want a [2,4] grid
}

/// A truncated shard — a download in flight, an interrupted copy — must be refused by
/// name, not indexed and then panicked on mid-read. Both the header's own extent and
/// the last tensor's are checked, because a file can be long enough for one and not
/// the other.
#[test]
fn a_truncated_shard_is_refused_rather_than_indexed() {
    let dir = tmpdir("trunc");
    let path = format!("{dir}/t.safetensors");
    let mut w = SafeWriter::new();
    w.add("t", Dtype::F32, TensorData::new(vec![4], vec![0u8; 16]));
    w.write(&path).unwrap();
    let whole = std::fs::read(&path).unwrap();
    Safetensors::open_file(&path).expect("the intact file must open");

    for cut in [whole.len() - 8, 4] {
        std::fs::write(&path, &whole[..cut]).unwrap();
        let err = refusal(Safetensors::open_file(&path), &format!("cut to {cut}"));
        assert!(
            err.contains("truncated") || err.contains("not a safetensors"),
            "cut to {cut}: {err}"
        );
    }
}

/// The reader stopped doing its own offset arithmetic on 2026-08-06 and the comment
/// there claims the `safetensors` crate checks strictly MORE. That is the kind of claim
/// this repo keeps finding to be false, so it is a test.
///
/// The three rejected headers are each the plausible-but-wrong case rather than garbage:
/// every one parses as JSON, names a real dtype, and is the right total length, so the
/// old hand-rolled reader indexed all three and would have handed out a mis-shaped or
/// mis-placed tensor. None of them was reachable by `--verify`, because a converter
/// compares bytes it laid out itself.
///
/// **The control arm is the point.** Without a well-formed file that must OPEN, three
/// `is_err()`s prove only that the reader rejects things — a reader that rejected
/// everything would pass. It also pins which property each arm violates: the control and
/// the first case differ in exactly one integer.
///
/// Each arm asserts the error it should get, not merely that there was one. Bare
/// `is_err()` on all three would stay green if a single coarse check started catching
/// everything — the arms would stop being three tests and nothing would say so. `shape`
/// must fail on the extent-vs-dtype rule and the other two on placement, and the two
/// placement arms name the tensor at fault, which is the only thing separating them.
#[test]
fn a_header_that_disagrees_with_its_own_shape_is_refused() {
    let dir = tmpdir("hdrmath");
    let path = format!("{dir}/t.safetensors");
    let write = |hdr: &str, data: usize| {
        let mut b = (hdr.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(hdr.as_bytes());
        b.resize(b.len() + data, 0u8);
        std::fs::write(&path, &b).unwrap();
    };

    write(
        r#"{"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
        16,
    );
    Safetensors::open_file(&path).expect("the well-formed control must open");

    for (why, hdr, data, want) in [
        (
            "shape says 8 f32 = 32 bytes but the extent is 16",
            r#"{"t":{"dtype":"F32","shape":[8],"data_offsets":[0,16]}}"#,
            16,
            "invalid shape, data type, or offset for tensor",
        ),
        (
            "the only tensor does not start at offset 0",
            r#"{"t":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}}"#,
            24,
            "invalid offset for tensor `t`",
        ),
        (
            "two tensors leave an 8-byte hole between them",
            r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[24,40]}}"#,
            40,
            "invalid offset for tensor `b`",
        ),
    ] {
        write(hdr, data);
        let err = refusal(Safetensors::open_file(&path), why);
        assert!(err.contains(want), "{why}: wanted {want:?}, got {err:?}");
    }
}

/// `SafeWriter::emit` is a dispatcher, so its whole claim is that it writes exactly what the
/// method it dispatches to writes — every converter's resident bytes ride it. One tensor per
/// variant, through `emit_all` and through the four direct calls, compared as whole files.
///
/// Red-proofed 2026-12-10 by pointing `emit`'s `Verbatim` arm at `add_widened`: the file
/// comparison reddened (`t` came out F32, 24 bytes where 12 were copied).
#[test]
fn emit_writes_the_bytes_its_direct_method_writes() {
    let dir = tmpdir("emit_test");
    let src_path = format!("{dir}/src.safetensors");
    let bf16 = |n: u8| (0..n).flat_map(|i| [i, 0x3f]).collect::<Vec<u8>>();
    let td = TensorData::new;
    let mut s = SafeWriter::new();
    s.add("t", Dtype::Bf16, td(vec![2, 3], bf16(6)));
    s.add("n.weight", Dtype::Bf16, td(vec![4], bf16(4)));
    s.add("q.weight", Dtype::F8E4M3, td(vec![2, 4], vec![0x38; 8]));
    s.add("q.scale", Dtype::F8E8M0, td(vec![1, 1], vec![129]));
    s.add("u.weight", Dtype::Bf16, td(vec![2, 4], bf16(8)));
    s.write(&src_path).unwrap();
    let src = Safetensors::open_file(&src_path).unwrap();

    let (w, tally) = SafeWriter::emit_all(
        &src,
        [
            ("t", Emit::Verbatim(Dtype::Bf16)),
            ("n.weight", Emit::WidenToF32),
            ("q.weight", Emit::Fp8E8m0(128)),
            ("u.weight", Emit::QuantizeFp8(128)),
        ],
    )
    .unwrap();
    let emitted = format!("{dir}/emitted.safetensors");
    w.write(&emitted).unwrap();

    let mut d = SafeWriter::new();
    d.copy_verbatim(&src, "t", Dtype::Bf16).unwrap();
    d.add_widened(&src, "n.weight").unwrap();
    d.copy_fp8_e8m0_block(&src, "q", 128).unwrap();
    d.add_quantized_fp8(&src, "u", 128).unwrap();
    let direct = format!("{dir}/direct.safetensors");
    d.write(&direct).unwrap();

    assert_eq!(
        std::fs::read(&emitted).unwrap(),
        std::fs::read(&direct).unwrap(),
        "emit changed the bytes on disk"
    );
    assert_eq!(
        tally,
        EmitTally {
            verbatim: 1,
            widened: 1,
            fp8: 2
        }
    );
    // An fp8 path names its `.weight`; a bare base is refused rather than read as a base.
    let err = refusal(d.emit(&src, "q", Emit::Fp8E8m0(128)), "bare fp8 base");
    assert!(err.contains("no `.weight` tail"), "{err}");
}

/// Both directions, by name, and equality passes — the control arm, without which two
/// `is_err()`s prove only that the check refuses things.
#[test]
fn ensure_same_names_reports_both_directions_by_name() {
    let set = |v: &[&'static str]| v.iter().copied().collect::<BTreeSet<&str>>();
    let want = set(&["a", "b", "c"]);
    ensure_same_names("fixture", &set(&["c", "b", "a"]), &want).unwrap();
    for (have, fragment) in [
        (set(&["a", "c"]), "absent: [1, first b], unexpected: []"),
        (
            set(&["a", "b", "c", "d"]),
            "absent: [], unexpected: [1, first d]",
        ),
        (
            set(&["a", "x", "y"]),
            "absent: [2, first b], unexpected: [2, first x]",
        ),
    ] {
        let err = refusal(ensure_same_names("fixture", &have, &want), fragment);
        assert!(err.contains(fragment), "wanted {fragment:?}, got {err:?}");
    }
}

/// The index reader keeps the file's order (`preserve_order`), reads the declared total, and
/// refuses a missing total only when asked for it — a Glimmer index carries none and is still
/// read for its names.
#[test]
fn shard_index_keeps_order_and_reads_the_total_on_demand() {
    let dir = tmpdir("shard_index");
    let ipath = format!("{dir}/model.safetensors.index.json");
    std::fs::write(
        &ipath,
        r#"{"metadata":{"total_size":40},"weight_map":{"z":"b.safetensors","a":"a.safetensors"}}"#,
    )
    .unwrap();
    let idx = ShardIndex::read(&dir).unwrap();
    assert_eq!(idx.names().collect::<Vec<_>>(), ["z", "a"]);
    assert_eq!(idx.total_size().unwrap(), 40);

    std::fs::write(&ipath, r#"{"weight_map":{"z":"b.safetensors"}}"#).unwrap();
    let err = refusal(ShardIndex::read(&dir).unwrap().total_size(), "no total");
    assert!(err.contains("no metadata.total_size"), "{err}");

    std::fs::write(&ipath, r#"{"weight_map":{"z":7}}"#).unwrap();
    let err = refusal(ShardIndex::read(&dir), "numeric shard");
    assert!(err.contains("z's shard is not a string"), "{err}");
}

/// The self-write guard refuses the source as its own output, and a missing source as missing.
#[test]
fn refuse_writing_into_source_names_a_missing_source_as_missing() {
    let dir = tmpdir("self_write");
    let (src, out, gone) = (
        format!("{dir}/src"),
        format!("{dir}/out"),
        format!("{dir}/gone"),
    );
    std::fs::create_dir_all(&src).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let dirs = |src, out| ArtifactDirs { src, out };
    SafeWriter::refuse_writing_into_source(&dirs(&src, &out)).unwrap();
    SafeWriter::refuse_writing_into_source(&dirs(&src, &gone)).unwrap();
    let same = format!("{src}/.");
    for (s, o, want) in [
        (&src, &same, "SIGBUS"),
        (&gone, &out, "does not resolve"),
        (&gone, &gone, "does not resolve"),
    ] {
        let err = refusal(SafeWriter::refuse_writing_into_source(&dirs(s, o)), want);
        assert!(
            err.contains(want),
            "src {s}, out {o}: wanted {want:?}, got {err:?}"
        );
    }
}
