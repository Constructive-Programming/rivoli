//! Region math against the converter's own `.f4` block, on a two-shard fixture laid out the
//! way the upstream snapshot is: every expert's three scale grids in one shard, its three
//! weight matrices in the other, in w1/w2/w3 order (not slot order), behind an odd-length
//! filler so no region starts on a block boundary, the last one ending at end-of-file.
#![allow(clippy::unwrap_used, clippy::expect_used)]
use super::super::expert::{F4_NAMING_V4, F4Expert};
use super::super::fixtures::{
    DIMS, FILE_ORDER, fixture_dims, open_snapshot_fixture as open, tmpdir, write_fixture,
};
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

/// An expert whose tensors are ordered differently has a different slot layout, and a pool
/// holds one layout — refused, by name, at open.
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
    assert!(err.contains("x.0.1: region layout"), "{err}");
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
