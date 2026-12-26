//! Region math against the converter's own `.f4` block, on a two-shard fixture laid out the
//! way the upstream snapshot is: every expert's three scale grids in one shard, its three
//! weight matrices in the other, in w1/w2/w3 order (not slot order), behind an odd-length
//! filler so no region starts on a block boundary, the last one ending at end-of-file.
#![allow(clippy::unwrap_used, clippy::expect_used)]
use super::super::expert::{F4_NAMING_V4, F4Expert, FP8_NAMING};
use super::super::fixtures::{
    DIMS, FILE_ORDER, FP8_DIMS, Fp8Plant, fixture_dims, open_snapshot_fixture as open, tmpdir,
    write_fixture, write_fp8_fixture,
};
use super::super::{Dtype, SafeWriter};
use super::*;

/// The six projections read through the regions land where the six slot offsets say, and
/// hold exactly the bytes the converter's `.f4` block holds at ITS offsets — for both
/// experts, every region unaligned, the second expert's weight run ending at EOF.
#[test]
fn snapshot_regions_place_the_converters_projection_bytes() {
    let dir = tmpdir("regions_place");
    write_fixture(&dir, &[FILE_ORDER, FILE_ORDER], DIMS);
    let st = Safetensors::open_dir(&dir).unwrap();
    let set = open(&st, fixture_dims(2, DIMS)).unwrap();
    let mut unaligned = 0;
    let mut staging = Vec::new();
    for e in 0..2 {
        let regions = set.read_regions(0, e).unwrap();
        assert_eq!(regions.len(), 2, "scales and weights are two runs");
        unaligned += regions.iter().filter(|r| r.span.begin % ALIGN != 0).count();
        let mut slot = vec![0u8; set.expert_slot()];
        read_regions_into(&regions, &mut slot, &mut staging).unwrap();
        let oracle = F4Expert {
            src: &st,
            base: format!("x.0.{e}"),
            expert_in: DIMS.0,
            moe_inter: DIMS.1,
            naming: &F4_NAMING_V4,
        };
        let placed = oracle.agree(&slot, set.slot_offsets()).unwrap();
        assert_eq!(placed, [true; 6], "expert {e}: projections placed wrong");
    }
    assert_eq!(unaligned, 4, "every region starts off a block boundary");
    // The last region is the file's last bytes, so its aligned superset runs past EOF.
    let last = *set.read_regions(0, 1).unwrap().last().unwrap();
    let eof = std::fs::metadata(format!("{dir}/b-weights.safetensors"))
        .unwrap()
        .len() as usize;
    assert_eq!(last.span.begin + last.span.len, eof);
    let w = ReadWindow::of(last.span.begin, last.span.len);
    assert!(w.start + w.nbytes > eof);
}

/// A pool holds one slot layout. An expert whose tensors are ordered differently would need reads
/// that start inside a block of it: refused, by name, at open.
#[test]
fn a_set_with_two_slot_layouts_is_refused() {
    let dir = tmpdir("regions_mixed");
    write_fixture(&dir, &[FILE_ORDER, ["w1", "w3", "w2"]], DIMS);
    let st = Safetensors::open_dir(&dir).unwrap();
    let err = format!(
        "{:#}",
        open(&st, fixture_dims(2, DIMS))
            .err()
            .expect("mixed layouts open")
    );
    assert!(
        err.contains("x.0.1: a tensor run would land at byte"),
        "{err}"
    );
}

#[test]
fn read_window_covers_the_useful_bytes_from_an_aligned_start() {
    for len in [1usize, 4095, 4096, 4097, 19_000_000] {
        for begin in [0usize, 1, 4095, 4096, 100_003] {
            let w = ReadWindow::of(begin, len);
            assert_eq!(w.start % ALIGN, 0);
            assert_eq!(w.nbytes % ALIGN, 0);
            assert_eq!(w.start + w.sub, begin);
            assert!(w.sub + len <= w.nbytes, "len={len} begin={begin}");
            assert!(w.nbytes <= len.next_multiple_of(ALIGN) + ALIGN);
        }
    }
    // Hand-computed: 100_003 sits 1_699 bytes into the block at 98_304, and 100_013 rounds
    // up to 102_400.
    let w = ReadWindow::of(100_003, 10);
    assert_eq!((w.start, w.nbytes, w.sub), (98_304, 4096, 1_699));
    assert_eq!(ReadWindow::of(4096, 4097).nbytes, 8192);
}

fn region(slot_off: usize, len: usize) -> ReadRegion {
    ReadRegion {
        fd: -1,
        span: DiskSpan::raw(0, len),
        slot_off,
    }
}

/// The slot-fit rule passes adjacent block-aligned regions in any order, and refuses each of
/// the four ways a region can corrupt another: overlap, overrun, an unaligned offset, and a
/// raw span whose written length is not the extent checked.
#[test]
fn slot_fit_refuses_overlap_overrun_and_an_unaligned_offset() {
    let fits = [region(ALIGN, 100), region(0, ALIGN)];
    check_slot_fit(&fits, 2 * ALIGN).unwrap();
    let refused = [
        (
            "overlap",
            vec![region(0, ALIGN + 1), region(ALIGN, 10)],
            4 * ALIGN,
        ),
        (
            "overrun",
            vec![region(0, 10), region(ALIGN, ALIGN + 1)],
            2 * ALIGN,
        ),
        (
            "unaligned",
            vec![region(0, 10), region(ALIGN + 8, 10)],
            4 * ALIGN,
        ),
        (
            "raw lengths disagree",
            vec![ReadRegion {
                span: DiskSpan {
                    len: ALIGN + 1,
                    ..DiskSpan::raw(0, 10)
                },
                ..region(0, 10)
            }],
            4 * ALIGN,
        ),
    ];
    for (what, regions, stride) in refused {
        assert!(check_slot_fit(&regions, stride).is_err(), "{what} passed");
    }
}

/// Both read paths land the same bytes — an aligned region straight into an aligned slot
/// (staging untouched), and the same region at an unaligned slot address through staging —
/// and a region running past end-of-file is a short read on either.
#[test]
fn direct_and_staged_reads_land_the_same_bytes() {
    use std::os::fd::AsRawFd;
    let dir = tmpdir("regions_direct");
    let path = format!("{dir}/f");
    let data: Vec<u8> = (0..3 * ALIGN).map(|k| (k * 7 % 251) as u8).collect();
    std::fs::write(&path, &data).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let fd = file.as_raw_fd();
    let r = ReadRegion {
        fd,
        span: DiskSpan::raw(ALIGN, ALIGN + 5),
        slot_off: 0,
    };
    let mut backing = AlignedBuf::zeroed(2 * ALIGN + 1);
    let mut staging = Vec::new();
    for (shift, staged) in [(0, false), (1, true)] {
        let slot = &mut backing.as_mut_slice()[shift..shift + 2 * ALIGN];
        slot.fill(0);
        read_regions_into(&[r], slot, &mut staging).unwrap();
        assert_eq!(
            &slot[..r.span.len],
            &data[ALIGN..2 * ALIGN + 5],
            "shift {shift}"
        );
        assert_eq!(!staging.is_empty(), staged, "shift {shift}: wrong path");
        let past = ReadRegion {
            span: DiskSpan::raw(2 * ALIGN, ALIGN + 1),
            ..r
        };
        let err = read_regions_into(&[past], slot, &mut staging).unwrap_err();
        assert!(format!("{err}").contains("short read"), "{err}");
    }
}

/// Read experts `picks`, each `(layer, expert, tensor prefix)`, through the set's regions and
/// hold each of the six slot spans to the tensor's own view; returns how many were compared.
fn fp8_slots_agree(
    st: &Safetensors,
    set: &ExpertSet,
    (expert_in, moe_inter): (usize, usize),
    picks: &[(usize, usize, String)],
) -> usize {
    let (mut staging, mut compared) = (Vec::new(), 0);
    for (l, e, base) in picks {
        let (l, e) = (*l, *e);
        let mut slot = AlignedBuf::zeroed(set.expert_slot());
        let regions = set.read_regions(l, e).unwrap();
        read_regions_into(&regions, slot.as_mut_slice(), &mut staging).unwrap();
        let tensors = FP8_NAMING.tensors(expert_in, moe_inter);
        for ((tensor, dtype, _), off) in tensors.into_iter().zip(set.slot_offsets()) {
            let tensor = format!("{base}.{tensor}");
            let (want, _) = st.typed(&tensor, dtype).unwrap();
            let got = &slot.as_slice()[off..off + want.len()];
            assert!(got == want, "{tensor}: the slot at {off} holds other bytes");
            compared += 1;
        }
    }
    compared
}

fn open_fp8(dir: &str, n: usize) -> Result<ExpertSet> {
    let st = Safetensors::open_dir(dir)?;
    let name = |l: usize, e: usize| format!("x.{l}.{e}");
    ExpertSet::open_snapshot_as(&st, &name, &FP8_NAMING, fixture_dims(n, FP8_DIMS))
}

/// Every expert's slot holds its six tensors at the offsets the format documents.
#[test]
fn fp8_snapshot_slots_hold_every_tensor() {
    let dir = tmpdir("regions_fp8");
    write_fp8_fixture(&dir, 3, &Fp8Plant::default());
    let set = open_fp8(&dir, 3).unwrap();
    let st = Safetensors::open_dir(&dir).unwrap();
    let picks = [0, 1, 2].map(|e| (0, e, format!("x.0.{e}")));
    assert_eq!(fp8_slots_agree(&st, &set, FP8_DIMS, &picks), 18);
    let (i, m) = FP8_DIMS;
    assert_eq!(set.fmt(), RoutedFmt::Fp8);
    assert_eq!(set.slot_offsets(), RoutedFmt::Fp8.slot_offsets(i, m));
    assert_eq!(set.expert_slot(), RoutedFmt::Fp8.geometry(i, m).0);
    // Hand-computed at the shipped 4096 x 2048.
    assert_eq!(
        RoutedFmt::Fp8.slot_offsets(4096, 2048),
        [8_396_800, 2048, 16_785_408, 4096, 8192, 0]
    );
    assert_eq!(
        RoutedFmt::Fp8.geometry(4096, 2048),
        (25_174_016, 25_171_968)
    );
}

/// A converted artifact: a file a layer, each expert's tensors together in projection order, beside
/// files that are not the experts'. Every expert is one read, and its slot holds its tensors.
#[test]
fn a_converted_expert_is_one_read() {
    let dir = tmpdir("regions_converted");
    let (layers, experts) = (2, 3);
    let base = |l: usize, e: usize| format!("{WRAPPED_DECODER}layers.{l}.mlp.experts.{e}");
    let mut files = Vec::new();
    for l in 0..layers {
        let mut w = SafeWriter::new();
        for e in 0..experts {
            let tensors = FP8_NAMING.tensors(FP8_DIMS.0, FP8_DIMS.1);
            for (t, spec) in tensors.iter().enumerate() {
                let seed = 100 * l + 10 * e + t;
                let (dtype, data) = Fp8Plant::default().tensor(spec, seed);
                w.add(format!("{}.{}", base(l, e), spec.0), dtype, data);
            }
        }
        files.push(std::path::PathBuf::from(format!(
            "{dir}/L{l:02}.safetensors"
        )));
        w.write(files[l].to_str().unwrap()).unwrap();
    }
    std::fs::write(format!("{dir}/other.safetensors"), "not a tensor file").unwrap();
    let dims = SetDims::new(0..layers, experts, FP8_DIMS.0, FP8_DIMS.1);
    let set = ExpertSet::open_fp8_files(&files, dims).unwrap();
    let st = Safetensors::open_files(&files).unwrap();
    let picks: Vec<_> = (0..layers)
        .flat_map(|l| (0..experts).map(move |e| (l, e)))
        .map(|(l, e)| (l, e, base(l, e)))
        .collect();
    for (l, e, _) in &picks {
        assert_eq!(set.read_regions(*l, *e).unwrap().len(), 1, "({l}, {e})");
    }
    assert_eq!(fp8_slots_agree(&st, &set, FP8_DIMS, &picks), 36);
}

/// Six tensors in GLM-5.3-Flash's file order, `scale` and `weight` bytes each, of which the up
/// projection's of the kinds in `split` (0 the weight, 1 the scale) sit in the next shard.
fn located(scale: usize, weight: usize, split: &[usize]) -> Vec<Placed> {
    let mut tensors = Vec::new();
    let mut ends = [100, 0];
    for (kind, len) in [(1, scale), (0, weight)] {
        for proj in [2, 0, 1] {
            let shard = usize::from(proj == 1 && split.contains(&kind));
            let begin = ends[shard];
            ends[shard] += len;
            tensors.push((TensorLoc { shard, begin, len }, 2 * proj + kind));
        }
        ends = ends.map(|e| e + 7);
    }
    tensors.sort_by_key(|(at, _)| (at.shard, at.begin));
    tensors
}

/// An expert a shard boundary splits is read into the slot its neighbours have, in four pieces
/// where they take two; a scale grid too small to end on a block leaves no aligned place for it.
#[test]
fn a_split_expert_is_read_into_the_sets_slot() {
    let (scale, weight) = (2048, 2 * ALIGN);
    let whole = located(scale, weight, &[]);
    let set = SlotLayout::of_first("whole", &whole).unwrap();
    assert_eq!(set.stride, 8 * ALIGN);
    assert_eq!(set.proj, [4 * ALIGN, 2048, 6 * ALIGN, ALIGN, 2 * ALIGN, 0]);
    let run = |shard, begin, len, slot_off| Run {
        shard,
        begin,
        len,
        slot_off,
    };
    let weights = 3 * scale + 107;
    let two = [
        run(0, 100, 3 * scale, 0),
        run(0, weights, 3 * weight, 2 * ALIGN),
    ];
    assert_eq!(set.runs("whole", &whole).unwrap(), two);
    let four = [
        run(0, 100, 2 * scale, 0),
        run(0, 2 * scale + 107, 2 * weight, 2 * ALIGN),
        run(1, 0, scale, ALIGN),
        run(1, scale + 7, weight, 6 * ALIGN),
    ];
    let split = located(scale, weight, &[0, 1]);
    assert_eq!(set.runs("split", &split).unwrap(), four);
    // The boundary before the last weight: adjacent in the slot, not on disk, so not one read.
    let three = [
        two[0],
        run(0, weights, 2 * weight, 2 * ALIGN),
        run(1, 7, weight, 6 * ALIGN),
    ];
    let split = located(scale, weight, &[0]);
    assert_eq!(set.runs("split", &split).unwrap(), three);
    let small = SlotLayout::of_first("small", &located(24, weight, &[])).unwrap();
    let err = small
        .runs("split", &located(24, weight, &[0, 1]))
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("split: a tensor run would land at byte 48"),
        "{err}"
    );
}

/// A split expert whose pieces do not fit the slot, a wrong dtype and a wrong shape are each
/// refused by the expert's name — the split one also when it is the first, which would otherwise
/// set the layout.
#[test]
fn fp8_snapshot_refuses_split_dtype_and_shape() {
    let split = |e| Fp8Plant {
        split: Some(e),
        ..Fp8Plant::default()
    };
    let cases = [
        ("split1", split(1), "x.0.1: a tensor run would land at byte"),
        (
            "split0",
            split(0),
            "x.0.0: its tensors sit in 3 separate runs",
        ),
        (
            "dtype",
            Fp8Plant {
                dtype: Some(("up_proj.weight", Dtype::I8)),
                ..Fp8Plant::default()
            },
            "x.0.0.up_proj.weight",
        ),
        (
            "shape",
            Fp8Plant {
                transposed: Some("down_proj.weight_scale_inv"),
                ..Fp8Plant::default()
            },
            "x.0.0.down_proj.weight_scale_inv: shape [3, 2], a .fp8 expert",
        ),
    ];
    for (tag, plant, want) in cases {
        let dir = tmpdir(&format!("regions_fp8_{tag}"));
        write_fp8_fixture(&dir, 2, &plant);
        let err = format!("{:#}", open_fp8(&dir, 2).err().expect(tag));
        assert!(err.contains(want), "{tag}: {err}");
    }
}

/// The real snapshot: a few experts of one trunk layer through the reader against direct tensor
/// reads, and those of layer 45, whose expert 197 two shards hold. Only the complete
/// `*.safetensors` shards are indexed, so a partial download serves if it holds these two layers.
#[test]
#[ignore = "reads the FP8 snapshot named by RIVOLI_FP8_SNAPSHOT"]
fn fp8_live_snapshot_slots_hold_their_tensors() {
    let dir = std::env::var("RIVOLI_FP8_SNAPSHOT").expect("RIVOLI_FP8_SNAPSHOT");
    let layer: usize = std::env::var("RIVOLI_FP8_LAYER").map_or(10, |l| l.parse().unwrap());
    let st = Safetensors::open_dir(&dir).unwrap();
    let name = |l: usize, e: usize| format!("model.language_model.layers.{l}.mlp.experts.{e}");
    let (expert_in, moe_inter) = (4096, 2048);
    let dims = |l: usize| SetDims::new(l..l + 1, 288, expert_in, moe_inter);
    for (l, split) in [(layer, 287), (45, 197)] {
        let set = ExpertSet::open_snapshot_as(&st, &name, &FP8_NAMING, dims(l)).unwrap();
        assert_eq!(
            set.slot_offsets(),
            RoutedFmt::Fp8.slot_offsets(expert_in, moe_inter)
        );
        let reads = set.read_regions(l, split).unwrap().len();
        assert_eq!(reads, if split == 197 { 4 } else { 2 });
        let picks = [0, 1, 143, 286, split].map(|e| (l, e, name(l, e)));
        let n = fp8_slots_agree(&st, &set, (expert_in, moe_inter), &picks);
        println!("layer {l}: {n} tensors equal");
    }
}
