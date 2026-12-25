//! `crates/kernels/src/rans_fp8.rs`: the `FFP8` record's three kernels against the raw slot, bit for
//! bit.
//!
//! | kernel | reference |
//! |---|---|
//! | `gemv_fp8_rans_table_gateup` | `gemv_fp8_bf16_table` over the raw gates, then the raw ups |
//! | `gemv_fp8_rans_table_down` | `gemv_fp8_bf16_table` over the raw downs |
//! | `fp8_rans_unpack` | the raw slot's six runs, every other byte left alone |
//!
//! Each comparison also scores the wrong kernels it guards against ([`Answer::leaves`]): the raw
//! launch over operands a defective kernel would have read must disagree with the device.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
// Tests: a refused launch or a failed readback is the failure being reported.
#![allow(clippy::expect_used)]

mod common;
use common::{
    Answer, DeviceBuf, Entry, Lcg, STALE, assert_guards, back, block_scales, dev, draws, examined,
    f32b, fp8_table, median, ok, time_on, zeros,
};
use rivoli_artifact::format::RoutedFmt;
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_artifact::rans_fp8::encode_fp8_expert;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    FP8_RANS_TABLE_MAX, Fp8RansTable, Fp8RansUnpack, launch_fp8_rans_unpack,
    launch_gemv_fp8_bf16_table, launch_gemv_fp8_rans_table_down, launch_gemv_fp8_rans_table_gateup,
};

/// The routed expert of the shipped model.
const SHIPPED: Dims = Dims {
    hidden: 4096,
    inter: 2048,
};
/// Distinct records. Expert `t` takes `RECORD[t % 8]`, so experts 1 and 2 share one, and activation
/// row `t`.
const RECORDS: usize = 7;
const RECORD: [usize; 8] = [0, 1, 1, 2, 3, 4, 5, 6];

#[derive(Clone, Copy, Debug)]
struct Dims {
    hidden: usize,
    inter: usize,
}

impl Dims {
    fn weight(self) -> usize {
        self.hidden * self.inter
    }

    /// f32 scales in one of the three grids.
    fn grid(self) -> usize {
        (self.hidden / FP8_BLOCK) * (self.inter / FP8_BLOCK)
    }

    /// `(bytes, [gate, gate scale, up, up scale, down, down scale])` of the raw slot. The encoder
    /// refuses a nonzero byte outside the runs, so a layout that is not its own is an error there.
    fn slot(self) -> (usize, [usize; 6]) {
        let (w, s) = (self.weight(), self.grid() * size_of::<f32>());
        let base = (3 * s).next_multiple_of(4096);
        let bytes = RoutedFmt::Fp8.geometry(self.hidden, self.inter).0;
        (bytes, [base + w, s, base + 2 * w, 2 * s, base, 0])
    }
}

/// How an expert's weight bytes are drawn; none is an e4m3 NaN, which no record holds.
#[derive(Clone, Copy)]
enum Codes {
    /// A triangular pile of small codes in both signs: the case that compresses.
    Skewed,
    /// All 254 finite codes alike: about 8 bits a byte, a stream word for most symbols.
    Uniform,
}

impl Codes {
    fn draw(self, r: &mut Lcg) -> u8 {
        r.f();
        let v = (r.0 >> 32) as u32;
        match self {
            Codes::Skewed => {
                (0x18 + (v & 0x1F) + ((v >> 8) & 0x1F)) as u8 | ((v >> 9) & 0x80) as u8
            }
            Codes::Uniform => ((v >> 8) % 127) as u8 | (v & 0x80) as u8,
        }
    }
}

/// One raw expert slot: `codes` weights with `±448` and both zeros planted through every matrix,
/// positive scales, zero padding.
fn raw_slot(r: &mut Lcg, d: Dims, codes: Codes) -> Vec<u8> {
    let (bytes, at) = d.slot();
    let mut raw = vec![0u8; bytes];
    for m in 0..3 {
        let w = &mut raw[at[2 * m]..][..d.weight()];
        w.fill_with(|| codes.draw(r));
        for (i, tile) in w.chunks_mut(FP8_BLOCK).enumerate() {
            tile[i % FP8_BLOCK] = [0x7E, 0xFE, 0x00, 0x80][i % 4];
        }
        let scale = f32b(&block_scales(r, d.grid()));
        raw[at[2 * m + 1]..][..scale.len()].copy_from_slice(&scale);
    }
    raw
}

/// The experts of one shape: their raw slots, records and activation rows on the device.
struct Fixture {
    d: Dims,
    raw: Vec<Vec<u8>>,
    slots: Vec<DeviceBuf>,
    records: Vec<DeviceBuf>,
    /// `[FP8_RANS_TABLE_MAX][hidden]`, of which `down` reads the first `inter` of a row.
    x: DeviceBuf,
}

/// Which matrix of a slot, as an index into `Dims::slot`'s pairs.
const GATE: usize = 0;
const UP: usize = 1;
const DOWN: usize = 2;

impl Fixture {
    fn new(d: Dims) -> Self {
        let mut r = Lcg(0xffb8 + d.hidden as u64);
        let codes = |i: usize| [Codes::Skewed, Codes::Uniform][i % 2];
        let raw: Vec<_> = (0..RECORDS)
            .map(|i| raw_slot(&mut r, d, codes(i)))
            .collect();
        let encoded = |s: &Vec<u8>| encode_fp8_expert(s, d.hidden, d.inter).expect("encode");
        Self {
            d,
            slots: raw.iter().map(|s| dev(s)).collect(),
            records: raw.iter().map(|s| dev(&encoded(s))).collect(),
            raw,
            x: dev(&f32b(&draws(&mut r, FP8_RANS_TABLE_MAX * d.hidden))),
        }
    }

    fn x_row(&self, t: usize) -> *const f32 {
        self.x.ptr().cast::<f32>().wrapping_add(t * self.d.hidden)
    }

    /// Expert `t`'s `matrix` in `slots` with its scale grid entered `skew` tiles late.
    fn entry(&self, slots: &[DeviceBuf], (t, matrix): (usize, usize), skew: usize) -> Entry {
        let (at, slot) = (self.d.slot().1, slots[RECORD[t % 8]].ptr());
        let scale = slot.wrapping_add(at[2 * matrix + 1]).cast::<f32>();
        let w = slot.wrapping_add(at[2 * matrix]);
        (w, scale.wrapping_add(skew), self.x_row(t))
    }

    /// The raw table of `count` experts' `matrices`, matrix by matrix, over `slots`.
    fn raw_table(&self, slots: &[DeviceBuf], p: &Pass, skew: usize) -> Vec<f32> {
        let experts = |&m: &usize| (0..p.count).map(move |t| (t, m));
        let entries: Vec<Entry> = p
            .matrices
            .iter()
            .flat_map(experts)
            .map(|at| self.entry(slots, at, skew))
            .collect();
        let (n_out, k) = p.sides(self.d);
        let dims = [n_out, k, FP8_BLOCK].map(|v| v as i32);
        let init = vec![STALE; entries.len() * n_out];
        // SAFETY: every entry names live operands of `(n_out, k)`, `out` holds a row for each.
        Answer::landed("gemv_fp8_bf16_table".into(), &init, |out| unsafe {
            launch_gemv_fp8_bf16_table(fp8_table(&entries, out, dims), NULL_STREAM)
        })
        .words
    }

    fn rans_table(&self, count: usize, out: *mut f32) -> Fp8RansTable {
        Fp8RansTable {
            record: std::array::from_fn(|t| self.records[RECORD[t % 8]].ptr()),
            x: std::array::from_fn(|t| self.x_row(t)),
            out,
            count: count as u32,
            hidden: self.d.hidden as u32,
            inter: self.d.inter as u32,
        }
    }

    /// One fused pass over `p.count` experts.
    fn fused(&self, p: &Pass) -> Answer {
        let case = format!("{:?} matrices {:?} x {}", self.d, p.matrices, p.count);
        let init = vec![STALE; p.matrices.len() * p.count * p.sides(self.d).0];
        // SAFETY: the records and rows are live, and `out` holds every output of the pass.
        Answer::landed(case, &init, |out| unsafe {
            let table = self.rans_table(p.count, out);
            if p.matrices[0] == DOWN {
                launch_gemv_fp8_rans_table_down(table, NULL_STREAM)
            } else {
                launch_gemv_fp8_rans_table_gateup(table, NULL_STREAM)
            }
        })
    }

    /// The slots as a decoder that hands out a row's quads in 16-byte chunks would leave them.
    fn chunk_ordered(&self) -> Vec<DeviceBuf> {
        let d = self.d;
        let at = d.slot().1;
        let reorder = |s: &Vec<u8>| {
            let mut out = s.clone();
            for (m, cols) in [(GATE, d.hidden), (UP, d.hidden), (DOWN, d.inter)] {
                let run = at[2 * m]..at[2 * m] + d.weight();
                let rows = out[run.clone()].chunks_mut(cols).zip(s[run].chunks(cols));
                rows.for_each(|(to, from)| chunk_ordered_row(to, from));
            }
            dev(&out)
        };
        self.raw.iter().map(reorder).collect()
    }
}

/// `from` with the quad of step `4a + q`, lane `l` taken from chunk `l` of 512-byte round `a`; the
/// columns past the last whole round stay.
fn chunk_ordered_row(to: &mut [u8], from: &[u8]) {
    for (to, from) in to.chunks_exact_mut(512).zip(from.chunks_exact(512)) {
        for i in 0..128 {
            let (q, l) = (i / 32, i % 32);
            to[4 * i..][..4].copy_from_slice(&from[16 * l + 4 * q..][..4]);
        }
    }
}

/// One fused launch: the matrices it projects, in output order, for `count` experts.
struct Pass {
    matrices: &'static [usize],
    count: usize,
}

impl Pass {
    /// `(outputs, columns)` of each of the pass's matrices.
    fn sides(&self, d: Dims) -> (usize, usize) {
        if self.matrices[0] == DOWN {
            (d.hidden, d.inter)
        } else {
            (d.inter, d.hidden)
        }
    }
}

/// Both passes at every one of `counts`; the defects are judged at the last.
fn fused_is_raw(d: Dims, counts: &[usize]) {
    let f = Fixture::new(d);
    let mut words = 0;
    for matrices in [&[GATE, UP][..], &[DOWN]] {
        for &count in counts {
            let p = Pass { matrices, count };
            let want = f.raw_table(&f.slots, &p, 0);
            assert!(want.iter().all(|v| v.is_finite()), "{d:?}: not finite");
            words += f.fused(&p).holds(&want);
        }
        let p = Pass {
            matrices,
            count: counts[counts.len() - 1],
        };
        let got = f.fused(&p);
        got.leaves(&f.raw_table(&f.slots, &p, 1), "the next block's scale");
        if p.sides(d).1 >= 512 {
            let wrong = f.raw_table(&f.chunk_ordered(), &p, 0);
            got.leaves(&wrong, "quads in 16-byte chunk order");
        }
    }
    let count = counts[counts.len() - 1];
    let matrices = &[UP, GATE];
    let swapped = f.raw_table(&f.slots, &Pass { matrices, count }, 0);
    let matrices = &[GATE, UP];
    f.fused(&Pass { matrices, count })
        .leaves(&swapped, "gate and up swapped");
    examined(words, "fp8 rans tables");
}

/// One tile a side (no step ahead of the first), a width whose record order differs from the
/// 16-byte chunks', and a full table.
#[test]
fn small_fused_tables_are_the_raw_table() {
    let counts = [1, 2, 3, 4, 5, 6, 7, 8, FP8_RANS_TABLE_MAX];
    for (hidden, inter) in [(128, 128), (640, 256), (1024, 512)] {
        fused_is_raw(Dims { hidden, inter }, &counts);
    }
}

#[test]
fn shipped_shape_fused_tables_are_the_raw_table() {
    fused_is_raw(SHIPPED, &[1, 2, 3, 4, 5, 6, 7, 8]);
}

/// A codec that never met a code proves nothing about its decode.
#[test]
fn the_uniform_draw_holds_every_finite_code() {
    let d = Dims {
        hidden: 640,
        inter: 256,
    };
    let raw = raw_slot(&mut Lcg(1), d, Codes::Uniform);
    let mut seen = [false; 256];
    let gate = &raw[d.slot().1[2 * GATE]..][..d.weight()];
    gate.iter().for_each(|&b| seen[usize::from(b)] = true);
    let missing: Vec<usize> = (0..256).filter(|&b| !seen[b]).collect();
    assert_eq!(missing, [0x7F, 0xFF]);
}

// ── the unpack ──────────────────────────────────────────────────────────────────────────────

/// What a slot holds before its unpack; bytes the kernel must not write keep it.
const CANARY: u8 = 0xA5;

fn unpack(f: &Fixture, i: usize, slot: *mut u8) -> Fp8RansUnpack {
    Fp8RansUnpack {
        record: f.records[i].ptr(),
        slot,
        runs: f.d.slot().1.map(|at| at as u32),
        hidden: f.d.hidden as u32,
        inter: f.d.inter as u32,
    }
}

/// `raw`'s runs over a canary slot with a canary tail.
fn over_canary(raw: &[u8], d: Dims) -> Vec<u8> {
    let mut want = vec![CANARY; raw.len() + 4096];
    for (i, at) in d.slot().1.into_iter().enumerate() {
        let len = [d.weight(), 4 * d.grid()][i % 2];
        want[at..at + len].copy_from_slice(&raw[at..at + len]);
    }
    want
}

fn unpacked(f: &Fixture, i: usize, runs: [usize; 6]) -> Vec<u8> {
    let mut slot = dev(&vec![CANARY; f.raw[i].len() + 4096]);
    let mut args = unpack(f, i, slot.ptr_mut());
    args.runs = runs.map(|r| args.runs[r]);
    // SAFETY: the record is live and complete, and the slot holds all six runs.
    ok(
        unsafe { launch_fp8_rans_unpack(args, NULL_STREAM) },
        "unpack",
    );
    back(&slot)
}

#[test]
fn an_unpacked_record_is_its_raw_slot() {
    for (hidden, inter) in [(128, 128), (640, 256), (4096, 2048)] {
        let d = Dims { hidden, inter };
        let f = Fixture::new(d);
        for (i, raw) in f.raw.iter().enumerate() {
            let want = over_canary(raw, d);
            let got = unpacked(&f, i, [0, 1, 2, 3, 4, 5]);
            let first = got.iter().zip(&want).position(|(g, w)| g != w);
            assert_eq!(first, None, "{d:?} record {i}: first differing byte");
        }
        let want = over_canary(&f.raw[0], d);
        for (defect, runs) in [
            ("gate and up swapped", [2, 1, 0, 3, 4, 5]),
            ("gate's and up's scales swapped", [0, 3, 2, 1, 4, 5]),
        ] {
            assert!(unpacked(&f, 0, runs) != want, "{d:?}: cannot see {defect}");
            println!("RED {d:?}: {defect}");
        }
    }
}

// ── refusals ────────────────────────────────────────────────────────────────────────────────

#[test]
fn bad_arguments_are_refused_by_code() {
    let mut buf = zeros(4096);
    let p = buf.ptr_mut();
    let args = |[count, hidden, inter]: [u32; 3]| Fp8RansTable {
        record: [p.cast_const(); FP8_RANS_TABLE_MAX],
        x: [p.cast_const().cast(); FP8_RANS_TABLE_MAX],
        out: p.cast(),
        count,
        hidden,
        inter,
    };
    let past = FP8_RANS_TABLE_MAX as u32 + 1;
    for (code, what, dims) in [
        (1001, "count 0", [0, 128, 128]),
        (1001, "a count past the table", [past, 128, 128]),
        (1001, "hidden 0", [1, 0, 128]),
        (1001, "inter 0", [1, 128, 0]),
        (1002, "hidden 192", [1, 192, 128]),
        (1002, "inter 64", [1, 128, 64]),
    ] {
        // SAFETY (both): a refused launch touches nothing.
        let gateup = unsafe { launch_gemv_fp8_rans_table_gateup(args(dims), NULL_STREAM) };
        let down = unsafe { launch_gemv_fp8_rans_table_down(args(dims), NULL_STREAM) };
        assert_guards([(code, what, gateup), (code, what, down)]);
    }
    let unpack = |hidden, inter, last| unsafe {
        let args = Fp8RansUnpack {
            record: p,
            slot: p,
            runs: [0, 0, 0, 0, 0, last],
            hidden,
            inter,
        };
        launch_fp8_rans_unpack(args, NULL_STREAM)
    };
    assert_guards([
        (1001, "unpack hidden 0", unpack(0, 128, 0)),
        (1001, "unpack inter 0", unpack(128, 0, 0)),
        (1002, "unpack hidden 100", unpack(100, 128, 0)),
        (1002, "unpack inter 129", unpack(128, 129, 0)),
        (1005, "unpack run at byte 2", unpack(128, 128, 2)),
    ]);
}

// ── timing ──────────────────────────────────────────────────────────────────────────────────

/// Median device µs of 20 runs after three warm ones.
fn timed(mut run: impl FnMut() -> anyhow::Result<()>) -> f64 {
    let mut once = || time_on(NULL_STREAM, || ok(run(), "timed launch")).event_us;
    (0..3).for_each(|_| _ = once());
    median((0..20).map(|_| once()).collect())
}

/// Eight experts, each its own copy of one skewed record in memory: both passes fused and raw, and
/// eight unpacks. GB/s are of raw weight bytes.
#[test]
#[ignore]
fn bench_fused_raw_and_unpack() {
    const N: usize = 8;
    let d = SHIPPED;
    let mut r = Lcg(42);
    let raw = raw_slot(&mut r, d, Codes::Skewed);
    let record = encode_fp8_expert(&raw, d.hidden, d.inter).expect("encode");
    let f = Fixture {
        d,
        slots: (0..RECORDS + 1).map(|_| dev(&raw)).collect(),
        records: (0..RECORDS + 1).map(|_| dev(&record)).collect(),
        x: dev(&f32b(&draws(&mut r, FP8_RANS_TABLE_MAX * d.hidden))),
        raw: vec![],
    };
    let mut out = zeros(2 * N * d.hidden * size_of::<f32>());
    let mut slot = zeros(raw.len());
    let (out, slot) = (out.ptr_mut().cast::<f32>(), slot.ptr_mut());
    let at = d.slot().1;
    let raw_entry = |i: usize, m: usize| -> Entry {
        let s = f.slots[i].ptr();
        let scale = s.wrapping_add(at[2 * m + 1]).cast();
        (s.wrapping_add(at[2 * m]), scale, f.x_row(i))
    };
    let raw_run = |matrices: &[usize], [n_out, k]: [usize; 2]| {
        let of = |&m: &usize| (0..N).map(move |i| raw_entry(i, m));
        let entries: Vec<Entry> = matrices.iter().flat_map(of).collect();
        let t = fp8_table(&entries, out, [n_out, k, FP8_BLOCK].map(|v| v as i32));
        // SAFETY: live operands, and `out` holds the larger pass.
        timed(|| unsafe { launch_gemv_fp8_bf16_table(t, NULL_STREAM) })
    };
    let table = Fp8RansTable {
        record: std::array::from_fn(|t| f.records[t % N].ptr()),
        ..f.rans_table(N, out)
    };
    // SAFETY (all): live records and rows, `out` holds the larger pass and `slot` one expert.
    let times = [
        ("raw gate+up", 2, raw_run(&[GATE, UP], [d.inter, d.hidden])),
        ("raw down", 1, raw_run(&[DOWN], [d.hidden, d.inter])),
        (
            "fused gate+up",
            2,
            timed(|| unsafe { launch_gemv_fp8_rans_table_gateup(table, NULL_STREAM) }),
        ),
        (
            "fused down",
            1,
            timed(|| unsafe { launch_gemv_fp8_rans_table_down(table, NULL_STREAM) }),
        ),
        (
            "unpack x8",
            3,
            timed(|| {
                (0..N).try_for_each(|i| unsafe {
                    launch_fp8_rans_unpack(unpack(&f, i, slot), NULL_STREAM)
                })
            }),
        ),
    ];
    println!(
        "record {:.4} of raw",
        record.len() as f64 / raw.len() as f64
    );
    for (what, matrices, us) in times {
        let gb = (N * matrices * d.weight()) as f64 / 1e9;
        println!("{what}: {us:.1} us, {:.1} GB/s", gb / (us * 1e-6));
    }
}
