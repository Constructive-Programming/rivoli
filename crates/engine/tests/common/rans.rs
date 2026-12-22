//! The timed RAN4 record decode the on-demand rANS probes share: a record on the host and the
//! device, one launch per record on one stream, a byte check after every timed run, and the
//! first-then-median report. Shared by `rans_decode_v41_scales` (expert-scale records) and
//! `engram_tile_decode` (one 256 KiB Engram scale tile per record).

use rivoli_backend::gpustream::HipStream;
use rivoli_engine::fetch::stream::rans_decode_record;

use super::{DeviceBuf, Timing, dev, median, time_on, zeros};

/// Raw size of one V4.1 expert's three scale tensors (w1 and w3 are [2304, 160], w2 is
/// [5120, 72]): one rANS record, and the scale head `--scales-in-ram` decodes into a slot.
pub const RAW_PER_EXPERT: usize = 1_105_920;

/// One record: the source bytes it must decode to, the encoded record on the device, and its
/// decode destination.
pub struct Rec {
    pub raw: Vec<u8>,
    pub src: DeviceBuf,
    pub dst: DeviceBuf,
}

impl Rec {
    /// `record` is taken apart from `raw` so a probe can plant a record that does not encode its
    /// own source. The destination is zeroed before every timed run, so a launch that wrote
    /// nothing passes only if the source holds a 0x00 byte; that is refused here.
    pub fn new(raw: Vec<u8>, record: &[u8], what: &str) -> Self {
        assert!(!raw.contains(&0), "{what}: a 0x00 source byte");
        Self {
            src: dev(record),
            dst: zeros(raw.len()),
            raw,
        }
    }
}

/// `(count, first index)` of the bytes where `got` differs from `want`, or `None` when equal.
pub fn mismatches(got: &[u8], want: &[u8]) -> Option<(usize, usize)> {
    assert_eq!(got.len(), want.len(), "compared lengths");
    let mut bad = (0..got.len()).filter(|&i| got[i] != want[i]);
    bad.next().map(|first| (1 + bad.count(), first))
}

fn launch(r: &mut Rec, s: &HipStream) {
    // SAFETY: `src` holds the whole record, `dst` is `raw.len()` bytes, they do not overlap, and
    // both outlive the `device_sync` every caller issues before touching them again.
    unsafe { rans_decode_record(r.src.ptr(), r.dst.ptr_mut(), r.raw.len(), s.raw()) }
        .expect("rans_decode launch");
}

fn check(r: &Rec) -> usize {
    let got = r.dst.copy_out().expect("copy_out");
    if let Some((n, first)) = mismatches(&got, &r.raw) {
        panic!(
            "GPU decode differs from the source bytes: {n} of {} bytes, first at {first}",
            got.len()
        );
    }
    got.len()
}

/// Zero every destination, decode `recs` back to back on `s`, check every byte; returns the
/// timing and the raw bytes decoded.
pub fn timed(recs: &mut [Rec], s: &HipStream) -> (Timing, usize) {
    for r in recs.iter_mut() {
        r.dst
            .copy_in_at(0, &vec![0; r.raw.len()])
            .expect("zero dst");
    }
    let t = time_on(s.raw(), || recs.iter_mut().for_each(|r| launch(r, s)));
    (t, recs.iter().map(check).sum())
}

/// First run, then the median over `reps`; prints event and wall µs, and GB/s over the first
/// run's raw bytes. Returns the median wall µs.
pub fn report(what: &str, reps: usize, mut run: impl FnMut() -> (Timing, usize)) -> f64 {
    let (first, bytes) = run();
    let (evs, walls): (Vec<f64>, Vec<f64>) = (0..reps)
        .map(|_| run().0)
        .map(|t| (t.event_us, t.wall_us))
        .unzip();
    let (ev, wall) = (median(evs), median(walls));
    println!(
        "{what}: {bytes} B raw | first {:.1} µs event, {:.1} µs wall | median of {reps}: \
         {ev:.1} µs event ({:.2} GB/s), {wall:.1} µs wall ({:.2} GB/s)",
        first.event_us,
        first.wall_us,
        bytes as f64 / ev / 1e3,
        bytes as f64 / wall / 1e3,
    );
    wall
}
