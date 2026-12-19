//! How long the device `rans_decode` takes on DeepSeek-V4.1 expert-scale records.
//!
//! Each record is one routed expert's three `.scale` tensors concatenated in name order (w1, w2,
//! w3; 1,105,920 B raw), encoded on the host with `rans::encode_block`; the sample's ratio is
//! printed first. Timed on one stream:
//! (a) one record alone: the first launch of the process, then the median of the reps;
//! (b) a top-k batch of 24 records (6 experts x 4 rows) back to back on the same stream, first
//!     and median. The kernel decodes one record per launch, so a batch is 24 launches, and its
//!     "first" is warm, because it follows (a).
//! Each figure carries the event pair and the host wall (through `device_sync`). The device is
//! synced before the start event, so both include the enqueue of the first launch. Every decode
//! is compared byte for byte with the source scales after every rep, into a destination zeroed
//! beforehand (no source byte is 0x00), so a launch that wrote nothing cannot pass on the previous
//! rep's bytes.
//!
//! On demand, on the device, through the witnessed `run_arm` of `tests/gpu-witness.sh` (it takes
//! the flock itself; `LOCK` and `SCRATCH` set first, per that file's contract):
//! `run_arm rans-v41 <out> <err> env RIVOLI_V41_ART=/var/db/rivoli/deepseek-v4.1-flash-1214
//! <target>/debug/deps/rans_decode_v41_scales-<hash> --ignored --test-threads=1 --nocapture`
//! (`RIVOLI_V41_ART` unset means `tests/v41-snapshot.path`).
#![cfg(feature = "rocm")]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_artifact::rans::encode_block;
use rivoli_backend::gpustream::HipStream;
use rivoli_engine::fetch::stream::rans_decode_record;

mod common;
use common::{DeviceBuf, Timing, dev, time_on, v41_snapshot_dir, zeros};

/// Experts sampled, spread over every layer and the expert range.
/// A name outside the snapshot fails at `typed`, so a wrong shape constant cannot pass silently.
const N_EXPERTS: usize = 64;
const LAYERS: usize = 40;
const EXPERTS_PER_LAYER: usize = 384;
/// Reps after the first run: `N_EXPERTS`, so that (a)'s single runs, cycling through the records,
/// decode every sampled record at least once.
const REPS: usize = N_EXPERTS;
/// A top-k batch: 6 routed experts for each of 4 rows.
const BATCH: usize = 6 * 4;
/// Raw size of one expert's three scale tensors (w1 and w3 are [2304, 160], w2 is [5120, 72]).
const RAW_PER_EXPERT: usize = 1_105_920;

/// One expert's scale record, on the host and on the device, with its decode destination.
struct Rec {
    raw: Vec<u8>,
    src: DeviceBuf,
    dst: DeviceBuf,
}

fn load_records(st: &Safetensors) -> Vec<Rec> {
    (0..N_EXPERTS)
        .map(|i| {
            let (layer, expert) = (i % LAYERS, (i * 97) % EXPERTS_PER_LAYER);
            let raw: Vec<u8> = ["w1", "w2", "w3"]
                .iter()
                .flat_map(|w| {
                    let name = format!("layers.{layer}.ffn.experts.{expert}.{w}.scale");
                    st.typed(&name, Dtype::F8E8M0).expect(&name).0.to_vec()
                })
                .collect();
            assert_eq!(
                raw.len(),
                RAW_PER_EXPERT,
                "({layer}, {expert}): raw scale bytes"
            );
            // The zeroed destination is a stale-pass detector only if no source byte is zero.
            assert!(!raw.contains(&0), "({layer}, {expert}): a 0x00 scale byte");
            let record = encode_block(&raw).expect("encode");
            Rec {
                src: dev(&record),
                dst: zeros(raw.len()),
                raw,
            }
        })
        .collect()
}

fn launch(r: &mut Rec, s: &HipStream) {
    // SAFETY: `src` holds the whole record, `dst` is `raw.len()` bytes, they do not overlap, and
    // both outlive the `device_sync` every caller issues before touching them again.
    unsafe { rans_decode_record(r.src.ptr(), r.dst.ptr_mut(), r.raw.len(), s.raw()) }
        .expect("rans_decode launch");
}

/// Zero every destination with `zero`, decode `recs` back to back on `s`, check every byte;
/// returns the timing and the raw bytes decoded.
fn timed(recs: &mut [Rec], s: &HipStream, zero: &[u8]) -> (Timing, usize) {
    for r in recs.iter_mut() {
        r.dst.copy_in_at(0, zero).expect("zero dst");
    }
    let t = time_on(s.raw(), || recs.iter_mut().for_each(|r| launch(r, s)));
    (t, recs.iter().map(check).sum())
}

fn check(r: &Rec) -> usize {
    let got = r.dst.copy_out().expect("copy_out");
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i] != r.raw[i]).collect();
    assert!(
        bad.is_empty(),
        "GPU decode differs from the source scales: {} of {} bytes, first at {}",
        bad.len(),
        got.len(),
        bad[0]
    );
    got.len()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// First run, then the median over `reps`; prints event and wall µs and raw GB/s.
fn report(what: &str, reps: usize, mut run: impl FnMut() -> (Timing, usize)) -> usize {
    let (first, bytes) = run();
    let (ev0, wall0) = (first.event_us, first.wall_us);
    let (evs, walls): (Vec<f64>, Vec<f64>) = (0..reps)
        .map(|_| run().0)
        .map(|t| (t.event_us, t.wall_us))
        .unzip();
    let (ev, wall) = (median(evs), median(walls));
    println!(
        "{what}: {bytes} B raw | first {ev0:.1} µs event, {wall0:.1} µs wall | median of {reps}: \
         {ev:.1} µs event ({:.2} GB/s), {wall:.1} µs wall ({:.2} GB/s)",
        bytes as f64 / ev / 1e3,
        bytes as f64 / wall / 1e3,
    );
    bytes
}

#[test]
#[ignore = "device + the 1214 snapshot; see the header for the command"]
fn rans_decode_times_v41_expert_scale_records() {
    let dir = v41_snapshot_dir();
    let st = Safetensors::open_dir(&dir).expect("open snapshot");
    let mut recs = load_records(&st);
    assert!(!recs.is_empty(), "no records sampled: nothing to time");
    let enc: usize = recs.iter().map(|r| r.src.len()).sum();
    let raw: usize = recs.iter().map(|r| r.raw.len()).sum();
    println!(
        "{dir}: {} experts, raw {raw} B, encoded {enc} B ({:.2}%)",
        recs.len(),
        enc as f64 * 100.0 / raw as f64
    );
    let s = HipStream::new().expect("stream");
    let zero = vec![0u8; RAW_PER_EXPERT];
    let mut next = 0;
    report("one record", REPS, || {
        next = (next + 1) % recs.len();
        timed(&mut recs[next..=next], &s, &zero)
    });
    report("top-k batch (24 records)", REPS, || {
        timed(&mut recs[..BATCH], &s, &zero)
    });
}
