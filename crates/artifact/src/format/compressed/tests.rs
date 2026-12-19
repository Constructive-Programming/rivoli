//! The on-disk indexed container: writer, index validation, tamper refusals, and the one
//! per-block decode every reader shares. Fixtures are tiny synthetic blocks on disk.
// A firing unwrap/expect here IS the report.
#![allow(clippy::unwrap_used, clippy::expect_used)]
use super::super::fixtures::tmpdir;
use super::super::header::{F4_MAGIC, LayerDims};
use super::super::regions::{ReadRegion, read_regions_into};
use super::*;
use std::os::fd::AsRawFd;

const BYTES: usize = 400;
const STRIDE: usize = VQ_ALIGN;
const CHUNKS: u8 = 4;

fn test_dims(count: usize) -> LayerDims {
    LayerDims {
        layer: 0,
        n_experts: count,
        expert_in: 16,
        moe_inter: 16,
        stride: STRIDE,
    }
}

fn header_v2(count: usize) -> ExpertHeader {
    ExpertHeader::new_v2(F4_MAGIC, test_dims(count), CHUNKS).unwrap()
}

fn geometry(count: usize) -> ExpertBlocks {
    ExpertBlocks {
        stride: STRIDE,
        bytes: BYTES,
        count,
    }
}

/// Block 0 and 2 are compressible repeats; block 1 is a pseudo-random sequence that zstd
/// cannot shrink below `BYTES`, so the writer must fall back to raw.
fn fill(e: usize, slot: &mut [u8]) -> Result<()> {
    match e {
        1 => {
            let mut x = 0x9E37_79B9u32;
            for b in slot.iter_mut() {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = (x >> 24) as u8;
            }
        }
        _ => {
            for (i, b) in slot.iter_mut().enumerate() {
                *b = (i % 37 + e * 11) as u8;
            }
        }
    }
    Ok(())
}

fn parse_entry(bytes: &[u8], i: usize) -> IndexEntry {
    let b = &bytes[40 + i * INDEX_ENTRY_BYTES..40 + (i + 1) * INDEX_ENTRY_BYTES];
    IndexEntry {
        offset: u64::from_le_bytes(b[0..8].try_into().unwrap()),
        disk_len: u32::from_le_bytes(b[8..12].try_into().unwrap()),
        flags: u32::from_le_bytes(b[12..16].try_into().unwrap()),
    }
}

fn dims(total: usize, file_len: u64) -> IndexDims {
    IndexDims {
        total_blocks: total,
        expert_bytes: BYTES,
        stride: STRIDE,
        codec: LayerCodec::Zstd(CHUNKS),
        file_len,
    }
}

#[test]
fn data_start_matches_the_frozen_examples() {
    for (blocks, want) in [(128, 4096), (256, 8192), (384, 8192), (896, 16384)] {
        assert_eq!(data_start(blocks).unwrap(), want, "blocks {blocks}");
    }
}

fn write_test_layer(
    path: &str,
    header: ExpertHeader,
    geom: ExpertBlocks,
) -> Result<CompressedLayerStats> {
    write_compressed_expert_layer(
        CompressedLayerSpec {
            path,
            header,
            geometry: geom,
            level: zstd::DEFAULT_LEVEL,
        },
        fill,
    )
}

#[test]
fn the_writer_round_trips_and_falls_back_to_raw_for_incompressible_blocks() {
    let dir = tmpdir("compressed_roundtrip");
    let path = format!("{dir}/L00.f4");
    let stats = write_test_layer(&path, header_v2(3), geometry(3)).unwrap();
    assert_eq!(stats.compressed_blocks, 2);
    assert_eq!(stats.raw_blocks, 1);
    assert_eq!(stats.raw_bytes, (3 * BYTES) as u64);
    assert!(stats.disk_bytes < stats.raw_bytes);

    let bytes = std::fs::read(&path).unwrap();
    let mut f = std::fs::File::open(&path).unwrap();
    let idx = read_and_validate_index(&mut f, dims(3, bytes.len() as u64)).unwrap();
    assert_eq!(idx.codec, LayerCodec::Zstd(CHUNKS));
    let flags: Vec<u32> = idx.entries.iter().map(|e| e.flags).collect();
    assert_eq!(flags, vec![FLAG_ZSTD, FLAG_RAW, FLAG_ZSTD]);
    assert_eq!(idx.entries[1].disk_len as usize, BYTES);
    assert!(
        idx.entries
            .iter()
            .all(|e| (e.offset as usize).is_multiple_of(VQ_ALIGN))
    );

    for e in 0..idx.entries.len() {
        let mut want = vec![0u8; BYTES];
        fill(e, &mut want).unwrap();
        let reader = std::fs::File::open(&path).unwrap();
        let region = ReadRegion {
            fd: reader.as_raw_fd(),
            span: idx.span(e, BYTES).unwrap(),
            slot_off: 0,
        };
        let mut got = vec![0u8; BYTES];
        read_regions_into(&[region], &mut got, &mut Vec::new()).unwrap();
        assert_eq!(got, want, "block {e}");
    }
}

type Mutation = Box<dyn Fn(&mut Vec<u8>)>;

fn index_mutations() -> Vec<(&'static str, Mutation)> {
    let e1 = 40 + INDEX_ENTRY_BYTES;
    let put_u64 =
        |b: &mut Vec<u8>, at: usize, v: u64| b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    let put_u32 =
        |b: &mut Vec<u8>, at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    vec![
        (
            "duplicate-offset",
            Box::new(move |b| put_u64(b, e1, parse_entry(b, 0).offset)),
        ),
        (
            "overlap",
            Box::new(move |b| put_u64(b, e1, parse_entry(b, 0).offset + 8)),
        ),
        (
            "unaligned",
            Box::new(move |b| put_u64(b, e1, parse_entry(b, 1).offset + 1)),
        ),
        (
            "disk_len-gt-stride",
            Box::new(move |b| put_u32(b, e1 + 8, (STRIDE + 1) as u32)),
        ),
        ("unknown-flags", Box::new(move |b| put_u32(b, e1 + 12, 7))),
        (
            "rans-under-zstd",
            Box::new(move |b| put_u32(b, e1 + 12, FLAG_RANS)),
        ),
        (
            "raw-short",
            Box::new(move |b| put_u32(b, e1 + 8, (BYTES - 1) as u32)),
        ),
        (
            "zstd-not-smaller",
            Box::new(move |b| put_u32(b, 48, BYTES as u32)),
        ),
        ("zstd-short-table", Box::new(move |b| put_u32(b, 48, 3))),
    ]
}

#[test]
fn malformed_indices_are_all_refused() {
    let dir = tmpdir("compressed_index_bad");
    let path = format!("{dir}/L00.f4");
    write_test_layer(&path, header_v2(3), geometry(3)).unwrap();
    let good = std::fs::read(&path).unwrap();
    let check = |name: &str, bytes: &[u8]| check_index_bytes(&dir, name, bytes, dims);
    assert!(check("good", &good).is_ok());
    for (name, mutate) in index_mutations() {
        let mut b = good.clone();
        mutate(&mut b);
        assert!(
            check(name, &b).is_err(),
            "{name} accepted a malformed index"
        );
    }
    let bad_dims = [
        dims(3, (good.len() - VQ_ALIGN) as u64),
        IndexDims {
            expert_bytes: 100,
            codec: LayerCodec::Zstd(255),
            ..dims(3, good.len() as u64)
        },
        dims(3, 40),
    ];
    for bad in bad_dims {
        let mut f = std::fs::File::open(&path).unwrap();
        assert!(read_and_validate_index(&mut f, bad).is_err());
    }
}

#[test]
fn the_writer_refuses_bad_headers_and_geometry() {
    let dir = tmpdir("compressed_writer_bad");
    let path = format!("{dir}/L00.f4");
    let v1 = ExpertHeader::new(F4_MAGIC, test_dims(1));
    let too_many_chunks = ExpertHeader::new_v2(F4_MAGIC, test_dims(1), 0xFF).unwrap();
    let small = ExpertBlocks {
        stride: STRIDE,
        bytes: 100,
        count: 1,
    };
    for (hdr, geom) in [(v1, geometry(1)), (too_many_chunks, small)] {
        assert!(write_test_layer(&path, hdr, geom).is_err());
    }
    assert!(!std::path::Path::new(&path).exists());
}

const V3_BYTES: usize = 64 * 1024;

fn v3_header(count: usize) -> ExpertHeader {
    ExpertHeader::new_v3(
        F4_MAGIC,
        LayerDims {
            stride: V3_BYTES,
            ..test_dims(count)
        },
    )
}

fn check_index_bytes(
    dir: &str,
    name: &str,
    bytes: &[u8],
    mk: fn(usize, u64) -> IndexDims,
) -> Result<LayerIndex> {
    let p = format!("{dir}/{name}");
    std::fs::write(&p, bytes).unwrap();
    let mut f = std::fs::File::open(&p).unwrap();
    read_and_validate_index(&mut f, mk(3, bytes.len() as u64))
}

fn v3_dims(total: usize, file_len: u64) -> IndexDims {
    IndexDims {
        total_blocks: total,
        expert_bytes: V3_BYTES,
        stride: V3_BYTES,
        codec: LayerCodec::Rans,
        file_len,
    }
}

#[test]
fn v3_writer_and_index_round_trip_and_refuse_bad_entries() {
    let dir = tmpdir("compressed_v3");
    let path = format!("{dir}/L00.f4");
    let geometry = ExpertBlocks {
        stride: V3_BYTES,
        bytes: V3_BYTES,
        count: 3,
    };
    let stats = write_rans_expert_layer(
        CompressedLayerSpec::default_level(&path, v3_header(3), geometry),
        fill,
    )
    .unwrap();
    assert_eq!((stats.compressed_blocks, stats.raw_blocks), (2, 1));
    let good = std::fs::read(&path).unwrap();
    let mut f = std::fs::File::open(&path).unwrap();
    let idx = read_and_validate_index(&mut f, v3_dims(3, good.len() as u64)).unwrap();
    assert_eq!(idx.codec, LayerCodec::Rans);
    let flags: Vec<u32> = idx.entries.iter().map(|e| e.flags).collect();
    assert_eq!(flags, vec![FLAG_RANS, FLAG_RAW, FLAG_RANS]);
    assert!(idx.entries[0].disk_len.is_multiple_of(4));
    let check = |name: &str, bytes: &[u8]| check_index_bytes(&dir, name, bytes, v3_dims);
    let mut wrong = good.clone();
    wrong[52..56].copy_from_slice(&FLAG_ZSTD.to_le_bytes());
    assert!(check("wrong-flag", &wrong).is_err());
    let mut odd = good.clone();
    let old = u32::from_le_bytes(odd[48..52].try_into().unwrap());
    odd[48..52].copy_from_slice(&(old + 1).to_le_bytes());
    assert!(check("odd-len", &odd).is_err());
    let v2 = ExpertHeader::new_v2(F4_MAGIC, test_dims(3), CHUNKS).unwrap();
    let bad = CompressedLayerSpec {
        path: &path,
        header: v2,
        geometry,
        level: zstd::DEFAULT_LEVEL,
    };
    assert!(write_rans_expert_layer(bad, fill).is_err());
}

/// **Each codec decodes through its own decoder.** Every codec's record of the same block
/// decodes back to the block through [`BlockCodec::decode_into`] — the round trip a dispatch
/// arm wired to a sibling's decoder fails — and every OTHER codec refuses it or decodes
/// different bytes, so no decoder accepts a record that is not its own.
#[test]
fn decode_into_dispatches_each_codec_to_its_own_decoder() {
    let (expert_in, moe_inter) = (1024, 512);
    let raw = rans_mxfp8::test_expert(expert_in, moe_inter);
    let raw_len = raw.len();
    let records = [
        (BlockCodec::Raw, raw.clone()),
        (
            BlockCodec::Zstd(CHUNKS),
            zstd::compress_chunks(&raw, CHUNKS, 3).unwrap(),
        ),
        (BlockCodec::Rans, rans::encode_block(&raw).unwrap()),
        (
            BlockCodec::RansMxfp8,
            rans_mxfp8::encode_mxfp8_expert(&raw, expert_in, moe_inter).unwrap(),
        ),
    ];
    for (codec, record) in &records {
        let mut got = vec![0u8; raw_len];
        codec.decode_into(record, &mut got).unwrap();
        assert!(got == raw, "{codec:?} did not round-trip");
        for (other, _) in records.iter().filter(|(c, _)| c != codec) {
            let mut wrong = vec![0u8; raw_len];
            let decoded = other.decode_into(record, &mut wrong).is_ok() && wrong == raw;
            assert!(!decoded, "{other:?} decoded a {codec:?} record");
        }
    }
}
