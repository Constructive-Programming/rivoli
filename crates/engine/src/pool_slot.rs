//! What a routed pool's slot holds and the bytes it takes, from the set's read regions: the unit a
//! partition counts experts in. Arithmetic, so it is ungated.

use rivoli_artifact::format::{BlockCodec, ReadRegion};

/// What one resident pool slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolKind {
    /// Raw (or CPU-decoded zstd) experts, `stride` bytes each.
    Raw,
    /// Every block is rANS and the records are smaller than the raw slot: the pool stores
    /// compressed records and decodes into a per-layer scratch slot on demand.
    Rans,
    /// Every block is one fused rANS record (`FMX8` or `FFP8`) and the records are smaller than
    /// the raw slot: the pool stores compressed records with ZERO decode scratch VMM and the fused
    /// MoE kernel consumes them straight from the slot.
    Fused,
}

/// What a pool slot holds, and the bytes it occupies, from the table. A set whose every block
/// is rANS (or every block a fused rANS record) with records smaller than the raw slot keeps them
/// compressed in a slot sized to the largest aligned record; any other set holds raw experts at
/// `stride`.
pub fn pool_kind(table: &[ReadRegion], stride: usize) -> (PoolKind, usize) {
    let max_disk = table
        .iter()
        .map(|r| r.span.window().nbytes)
        .max()
        .unwrap_or(stride);
    let all = |f: fn(BlockCodec) -> bool| table.iter().all(|r| f(r.span.codec));
    match (all(BlockCodec::is_rans), all(BlockCodec::is_fused_rans)) {
        (true, _) if max_disk < stride => (PoolKind::Rans, max_disk),
        (_, true) if max_disk < stride => (PoolKind::Fused, max_disk),
        _ => (PoolKind::Raw, stride),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom
pub(crate) mod tests {
    use super::*;
    use rivoli_artifact::format::DiskSpan;
    use rivoli_core::residency::{Bytes, FetchShape, StreamedFloor, stream_units};

    const A: usize = 4096;
    pub(crate) const STRIDE: usize = 16 * A;
    pub(crate) const RAW: usize = 15 * A;

    /// An expert's one read, `len` bytes at `begin` that decode to [`RAW`], at its slot's start.
    pub(crate) fn region(begin: usize, len: usize, codec: BlockCodec) -> ReadRegion {
        ReadRegion {
            fd: -1,
            span: DiskSpan {
                begin,
                len,
                raw_len: RAW,
                codec,
            },
            slot_off: 0,
        }
    }

    #[test]
    fn pool_kind_keeps_records_only_when_every_block_is_one_rans_codec_and_smaller() {
        let rans = |len| region(0, len, BlockCodec::Rans);
        let fmx8 = |len| region(0, len, BlockCodec::RansMxfp8);
        // Every block rANS, largest aligned record 3 blocks: kept, at that stride.
        assert_eq!(
            pool_kind(&[rans(A + 1), rans(3 * A - 5)], STRIDE),
            (PoolKind::Rans, 3 * A)
        );
        assert_eq!(
            pool_kind(&[fmx8(2 * A), fmx8(A)], STRIDE),
            (PoolKind::Fused, 2 * A)
        );
        // The FP8 record is kept the same way, its slot the largest aligned record.
        let ffp8 = |len| region(0, len, BlockCodec::RansFp8);
        assert_eq!(
            pool_kind(&[ffp8(A - 4), ffp8(2 * A + 4)], STRIDE),
            (PoolKind::Fused, 3 * A)
        );
        // One raw (incompressible) block among them: the pool holds raw experts.
        assert_eq!(
            pool_kind(&[rans(A), region(0, RAW, BlockCodec::Raw)], STRIDE),
            (PoolKind::Raw, STRIDE)
        );
        // Mixed rANS codecs: neither kind holds for every block.
        assert_eq!(
            pool_kind(&[rans(A), fmx8(A)], STRIDE),
            (PoolKind::Raw, STRIDE)
        );
        // A record whose aligned superset is the whole stride saves nothing.
        assert_eq!(pool_kind(&[rans(STRIDE)], STRIDE), (PoolKind::Raw, STRIDE));
        // Zstd decodes on the CPU into a raw slot.
        assert_eq!(
            pool_kind(&[region(0, A, BlockCodec::Zstd(4))], STRIDE),
            (PoolKind::Raw, STRIDE)
        );
    }

    /// GLM-5.3-Flash's pool in 90 GiB, by hand: 12,096 experts, 8 a batch, 14.27 GiB resident and
    /// 0.5 GiB of state. Raw slots pin what 75.23 GiB less a ring of 32 and 8 slots leaves;
    /// records of at most 20,650,000 B, one read each, need a ring of 16 and pin 23% more.
    #[test]
    fn a_partition_counts_the_slots_the_pool_really_has() {
        const SLOT: usize = 25_174_016;
        let pinned = |table: &[ReadRegion], reads_per_expert| {
            let unit = pool_kind(table, SLOT).1 as u64;
            let longest = table.iter().map(|r| r.span.window().nbytes).max().unwrap();
            let shape = FetchShape {
                reads_per_expert,
                split_reads: 0,
                max_batch: 8,
                slot_span: Bytes(longest as u64),
                ram_resident: Bytes(0),
            };
            let floor = StreamedFloor {
                tier: Bytes(15_322_295_992),
                slots: Bytes(8 * unit),
                state: Bytes(1 << 29),
                fetch: shape.charge(None).unwrap(),
            };
            let units = stream_units(12_096, unit as usize);
            let placed = floor.place(&units, Bytes(90 << 30)).unwrap();
            (unit, floor.fetch.ring, placed.pinned.len())
        };
        let raw = |len| region(0, len, BlockCodec::Raw);
        assert_eq!(
            pinned(&[raw(6144), raw(25_165_824)], 2),
            (25_174_016, 32, 3168)
        );
        let record = |len| region(0, len, BlockCodec::RansFp8);
        let copy = [record(20_100_000), record(20_650_000)];
        assert_eq!(pinned(&copy, 1), (20_652_032, 16, 3887));
    }
}
