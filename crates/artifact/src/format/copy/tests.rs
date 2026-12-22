//! Arm C's claims, deviceless: a copy written from the snapshot fixture opens beside it, each
//! expert is ONE region, and that region decodes to the snapshot's slot image byte for byte; a
//! copy of another revision, or one opened as a plain `.f4`, is refused.
#![allow(clippy::unwrap_used, clippy::expect_used)]
use super::*;
use crate::format::BlockCodec;
use crate::format::fixtures::{HEAD_DIMS, fixture_dims, snapshot_fixture, tmpdir};

const EXPERTS: usize = 3;

fn dims() -> SetDims {
    fixture_dims(EXPERTS, HEAD_DIMS)
}

/// The snapshot fixture with a REVISION, its set, and a copy of it written into `<tag>_copy`.
fn snapshot_and_copy(tag: &str) -> (String, String, ExpertSet) {
    let (snap_dir, snap) = snapshot_fixture(tag, EXPERTS);
    std::fs::write(format!("{snap_dir}/REVISION"), "abc123\n").unwrap();
    let copy_dir = tmpdir(&format!("{tag}_copy"));
    check_copy_target(&snap_dir, &copy_dir).unwrap();
    let stats = write_copy_layer(&copy_dir, &snap, dims(), 0).unwrap();
    stamp_revision(&snap_dir, &copy_dir).unwrap();
    assert_eq!(
        stats.compressed_blocks, EXPERTS,
        "every expert stored as a rANS-head record"
    );
    (snap_dir, copy_dir, snap)
}

#[test]
fn a_copy_record_is_one_read_and_round_trips_the_snapshot_image() {
    let (snap_dir, copy_dir, snap) = snapshot_and_copy("copy_round_trip");
    let copy = ExpertSet::open_copy(&copy_dir, &snap_dir, &snap, dims()).unwrap();
    assert_eq!(copy.slot_offsets(), snap.slot_offsets());
    assert_eq!(copy.expert_slot(), snap.expert_slot());
    let head = snap.scale_head().unwrap() as u32;
    let file_len = std::fs::metadata(format!("{copy_dir}/L00.f4"))
        .unwrap()
        .len();
    assert_eq!(
        copy_layer_bytes(&snap, dims(), 0).unwrap(),
        file_len,
        "size projection"
    );
    for e in 0..EXPERTS {
        let regions = copy.read_regions(0, e).unwrap();
        assert_eq!(regions.len(), 1, "expert {e}: one read");
        let r = regions[0];
        assert_eq!(r.span.codec, BlockCodec::RansHead(head));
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
fn a_copy_of_another_revision_is_refused() {
    let (snap_dir, copy_dir, snap) = snapshot_and_copy("copy_revision");
    std::fs::write(format!("{copy_dir}/REVISION"), "def456\n").unwrap();
    let err = format!(
        "{:#}",
        ExpertSet::open_copy(&copy_dir, &snap_dir, &snap, dims())
            .err()
            .unwrap()
    );
    assert!(
        err.contains("revision def456")
            && err.contains("abc123")
            && err.contains(COPY_OF_ANOTHER_REVISION),
        "{err}"
    );
    // The fragment `tests/smoke-v41.sh`'s copy-revision cell greps.
    assert!(COPY_OF_ANOTHER_REVISION.contains("streams another model's experts"));
}

/// The copy's files are `.f4`-named; opened as a plain `.f4` set they would be read in `.f4`'s
/// slot layout, which is not the snapshot's — refused, not streamed.
#[test]
fn a_copy_opened_as_a_plain_f4_set_is_refused() {
    let (_snap_dir, copy_dir, _snap) = snapshot_and_copy("copy_as_f4");
    let err = ExpertSet::open_routed(&copy_dir, RoutedFmt::F4, dims()).err();
    let err = format!("{:#}", err.expect("a v5 copy opened as .f4"));
    assert!(err.contains("open_copy"), "{err}");
}

/// A copy's one REVISION vouches for every layer beside it, so the writer refuses a directory
/// holding a copy of another revision — and one holding files but no revision — while a copy of
/// the same revision may gain layers.
#[test]
fn a_copy_target_of_another_revision_is_refused() {
    let (snap_dir, copy_dir, _snap) = snapshot_and_copy("copy_target");
    check_copy_target(&snap_dir, &copy_dir).expect("same revision: more layers may join");
    std::fs::write(format!("{copy_dir}/REVISION"), "def456\n").unwrap();
    let err = format!("{:#}", check_copy_target(&snap_dir, &copy_dir).unwrap_err());
    assert!(err.contains("revision def456"), "{err}");
    std::fs::remove_file(format!("{copy_dir}/REVISION")).unwrap();
    let err = format!("{:#}", check_copy_target(&snap_dir, &copy_dir).unwrap_err());
    assert!(err.contains("records no revision"), "{err}");
}
