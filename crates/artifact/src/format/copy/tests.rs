//! The copy's claims, deviceless, for both snapshot formats: a copy written from a snapshot
//! fixture opens beside it, each expert is ONE region, and that region decodes to the snapshot's
//! slot image byte for byte; a copy of another revision, format or layer set, one opened as a
//! plain layer file, and a fused layer holding a raw block are refused.
#![allow(clippy::unwrap_used, clippy::expect_used)]
use super::*;
use crate::format::fixtures::{
    FP8_DIMS, Fp8Plant, HEAD_DIMS, fixture_dims, snapshot_fixture, tmpdir, write_fp8_fixture,
};
use crate::format::{BlockCodec, EXPERT_HEADER_BYTES, FP8_NAMING, Safetensors};
use anyhow::Result;

const EXPERTS: usize = 3;

fn dims() -> SetDims {
    fixture_dims(EXPERTS, HEAD_DIMS)
}

/// A snapshot fixture, its set over `d`, and a copy of its layer 0 with the writer's tally.
struct Copied {
    snap_dir: String,
    copy_dir: String,
    snap: ExpertSet,
    d: SetDims,
    stats: CompressedLayerStats,
}

impl Copied {
    /// Give the snapshot a REVISION and write the copy into `<tag>_copy`.
    fn new(tag: &str, (snap_dir, snap): (String, ExpertSet), d: SetDims) -> Self {
        std::fs::write(format!("{snap_dir}/REVISION"), "abc123\n").unwrap();
        let copy_dir = tmpdir(&format!("{tag}_copy"));
        check_copy_target(&snap_dir, &copy_dir).unwrap();
        let stats = write_copy_layer(&copy_dir, &snap, d, 0).unwrap();
        stamp_revision(&snap_dir, &copy_dir).unwrap();
        Self {
            snap_dir,
            copy_dir,
            snap,
            d,
            stats,
        }
    }

    fn open(&self) -> Result<ExpertSet> {
        ExpertSet::open_copy(&self.copy_dir, &self.snap_dir, &self.snap, self.d)
    }

    fn refusal(&self) -> String {
        format!("{:#}", self.open().err().expect("the copy opened"))
    }

    /// The copy's layer 0 file.
    fn layer_file(&self) -> String {
        format!("{}/L00.{}", self.copy_dir, self.snap.fmt().ext())
    }

    fn assert_size_projected(&self) {
        let file_len = std::fs::metadata(self.layer_file()).unwrap().len();
        let projected = copy_layer_bytes(&self.snap, self.d, 0).unwrap();
        assert_eq!(projected, file_len, "size projection");
    }
}

/// The FP4 snapshot fixture and a copy of it.
fn snapshot_and_copy(tag: &str) -> Copied {
    let c = Copied::new(tag, snapshot_fixture(tag, EXPERTS), dims());
    assert_eq!(
        c.stats.compressed_blocks, EXPERTS,
        "every expert stored as a rANS-head record"
    );
    c
}

/// The FP8 snapshot fixture and a copy of it, `noisy` naming an expert that does not compress.
fn fp8_snapshot_and_copy(tag: &str, noisy: Option<usize>) -> Copied {
    let dir = tmpdir(tag);
    let plant = Fp8Plant {
        noisy,
        ..Fp8Plant::default()
    };
    write_fp8_fixture(&dir, EXPERTS, &plant);
    let st = Safetensors::open_dir(&dir).unwrap();
    let name = |l: usize, e: usize| format!("x.{l}.{e}");
    let d = fixture_dims(EXPERTS, FP8_DIMS);
    let snap = ExpertSet::open_snapshot_as(&st, &name, &FP8_NAMING, d).unwrap();
    Copied::new(tag, (dir, snap), d)
}

/// The copy opens beside its snapshot, its size was projected exactly, and every expert is ONE
/// shrunken `codec` record that decodes to the snapshot's slot image.
fn assert_reads_back(c: &Copied, codec: BlockCodec) {
    let (copy, snap) = (c.open().unwrap(), &c.snap);
    assert_eq!(copy.fmt(), snap.fmt());
    assert_eq!(copy.slot_offsets(), snap.slot_offsets());
    assert_eq!(copy.expert_slot(), snap.expert_slot());
    c.assert_size_projected();
    for e in 0..EXPERTS {
        let regions = copy.read_regions(0, e).unwrap();
        assert_eq!(regions.len(), 1, "expert {e}: one read");
        let r = regions[0];
        assert_eq!(r.span.codec, codec);
        assert!(
            r.span.len < snap.expert_slot(),
            "expert {e}: the record shrinks"
        );
        let (mut want, mut got) = (vec![0u8; snap.expert_slot()], vec![0u8; snap.expert_slot()]);
        snap.read_expert_into(0, e, &mut want).unwrap();
        copy.read_expert_into(0, e, &mut got).unwrap();
        assert!(
            want == got,
            "expert {e}: copy image differs from the snapshot's"
        );
    }
}

#[test]
fn a_copy_record_is_one_read_and_round_trips_the_snapshot_image() {
    let c = snapshot_and_copy("copy_round_trip");
    let head = c.snap.scale_head().unwrap() as u32;
    assert_reads_back(&c, BlockCodec::RansHead(head));
}

#[test]
fn an_fp8_copy_record_is_one_fused_read_and_round_trips_the_snapshot_image() {
    let c = fp8_snapshot_and_copy("copy_fp8", None);
    assert_eq!(c.stats.compressed_blocks, EXPERTS);
    assert_reads_back(&c, BlockCodec::RansFp8);
}

/// An expert that does not shrink is stored raw by the writer, sized as such by the projection,
/// and the layer is refused at open: a pool of fused records cannot hold a raw slot.
#[test]
fn an_fp8_copy_holding_a_raw_block_is_refused() {
    let c = fp8_snapshot_and_copy("copy_fp8_raw", Some(1));
    assert_eq!(
        (c.stats.compressed_blocks, c.stats.raw_blocks),
        (EXPERTS - 1, 1)
    );
    c.assert_size_projected();
    let err = c.refusal();
    assert!(err.contains("layer 0: expert 1 is stored raw"), "{err}");
}

/// A v6 header carries no `reserved` word and belongs to `.fp8` alone; an `.fp8` file of another
/// version is not a copy; a layer without a file is refused.
#[test]
fn an_fp8_copy_of_another_codec_or_missing_a_layer_is_refused() {
    let c = fp8_snapshot_and_copy("copy_fp8_codec", None);
    let path = c.layer_file();
    let good = std::fs::read(&path).unwrap();
    let head: [u8; EXPERT_HEADER_BYTES] = good[..EXPERT_HEADER_BYTES].try_into().unwrap();
    let h = ExpertHeader::from_bytes(&head, RoutedFmt::Fp8).unwrap();
    assert_eq!(h.version, ExpertHeader::VERSION_V6);
    let mut as_f4 = head;
    as_f4[..4].copy_from_slice(&F4_MAGIC);
    let err = ExpertHeader::from_bytes(&as_f4, RoutedFmt::F4).unwrap_err();
    assert!(err.to_string().contains("cannot carry a v6"), "{err}");

    for (at, byte, why) in [
        (32, 1u8, "v6 header reserved 0x1 must be zero"),
        (4, 3, "not a snapshot's copy"),
    ] {
        let mut bad = good.clone();
        bad[at] = byte;
        std::fs::write(&path, bad).unwrap();
        let err = c.refusal();
        assert!(err.contains(why), "{err}");
    }
    std::fs::remove_file(&path).unwrap();
    let err = c.refusal();
    assert!(err.contains("L00.fp8"), "{err}");
}

#[test]
fn a_copy_of_another_revision_is_refused() {
    let c = snapshot_and_copy("copy_revision");
    std::fs::write(format!("{}/REVISION", c.copy_dir), "def456\n").unwrap();
    let err = c.refusal();
    assert!(
        err.contains("revision def456")
            && err.contains("abc123")
            && err.contains(COPY_OF_ANOTHER_REVISION),
        "{err}"
    );
    // The fragment `tests/smoke-v41.sh`'s copy-revision cell greps.
    assert!(COPY_OF_ANOTHER_REVISION.contains("streams another model's experts"));
}

/// A copy may hold layers the run does not open, whatever is in them: one copy serves runs with
/// and without the draft layer.
#[test]
fn a_copy_opens_beside_a_layer_that_is_not_asked_for() {
    let c = fp8_snapshot_and_copy("copy_extra_layer", None);
    std::fs::write(format!("{}/L01.fp8", c.copy_dir), b"not read").unwrap();
    assert_reads_back(&c, BlockCodec::RansFp8);
}

/// The copy's files are `.f4`-named; opened as a plain `.f4` set they would be read in `.f4`'s
/// slot layout, which is not the snapshot's — refused, not streamed.
#[test]
fn a_copy_opened_as_a_plain_f4_set_is_refused() {
    let copy_dir = snapshot_and_copy("copy_as_f4").copy_dir;
    let err = ExpertSet::open_routed(&copy_dir, RoutedFmt::F4, dims()).err();
    let err = format!("{:#}", err.expect("a v5 copy opened as .f4"));
    assert!(err.contains("open_copy"), "{err}");
}

/// A copy's one REVISION vouches for every layer beside it, so the writer refuses a directory
/// holding a copy of another revision — and one holding files but no revision — while a copy of
/// the same revision may gain layers.
#[test]
fn a_copy_target_of_another_revision_is_refused() {
    let Copied {
        snap_dir, copy_dir, ..
    } = snapshot_and_copy("copy_target");
    check_copy_target(&snap_dir, &copy_dir).expect("same revision: more layers may join");
    std::fs::write(format!("{copy_dir}/REVISION"), "def456\n").unwrap();
    let err = format!("{:#}", check_copy_target(&snap_dir, &copy_dir).unwrap_err());
    assert!(err.contains("revision def456"), "{err}");
    std::fs::remove_file(format!("{copy_dir}/REVISION")).unwrap();
    let err = format!("{:#}", check_copy_target(&snap_dir, &copy_dir).unwrap_err());
    assert!(err.contains("records no revision"), "{err}");
}
