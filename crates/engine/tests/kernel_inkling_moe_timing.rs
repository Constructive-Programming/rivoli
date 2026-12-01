//! **Where the native NVFP4 artifact's extra ffn time goes** (`docs/investigations/inkling-nvfp4.md`,
//! window 15): the three Inkling routed-expert range kernels timed at Mini's shape, in one arena
//! each at the pool's real slot stride, interleaved block by block so every kernel sees the same
//! clocks. An INSTRUMENT, not a gate: `#[ignore]`d, run by name with `--ignored`, it scores
//! nothing and prints microseconds a launch.
//!
//! Window 14 measured the NVFP4 arms 10–19% slower than served f4, all in ffn, with every expert
//! resident. That splits into the NVFP4 kernel vs the second pool. This file times the kernel half;
//! the pool half is the two-pool `.f4` + `.mxfp8` diagnostic artifact's bench arm. Within the kernel
//! half the candidates are the e4m3 scale decode and the per-row factor (four tail loads and a
//! division). Planted builds of the KERNELS (decode swapped, factor removed), each compiled with
//! this suite, time each one against the same binary layout. The NVFP4 arena also runs at a 6 MiB stride, so a slot-placement effect
//! (the run-to-run spread) would show up as a difference between two otherwise identical arms.
//!
//! The experts are drawn bytes at sane scales: timing does not depend on the values, and N0's suite
//! is what scores them. Device tests: `-- --ignored --test-threads=1` under
//! `flock /var/run/sys-gpu.lock`.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use common::moe::{MoeIo, desc_buf};
use common::{dev, f32b, ok, zeros};
use rivoli_artifact::inkling_draws::MINI_NVFP4;
use rivoli_artifact::quant::{
    NVFP4_TAIL_BYTES, f4_expert_bytes, f4_expert_stride, f4_slot_offsets, mxfp8_expert_bytes,
    mxfp8_expert_stride, mxfp8_slot_offsets, nvfp4_expert_bytes, nvfp4_expert_stride,
    nvfp4_slot_offsets,
};
use rivoli_backend::hip::{
    ExpertDescF4, SituRangeLaunch, launch_moe_expert_range_f4_situ_f32,
    launch_moe_expert_range_mxfp8_situ, launch_moe_expert_range_nvfp4_situ,
};
use rivoli_engine::device::DeviceBuf;
use std::ffi::c_void;
use std::time::Instant;

const TOP_K: usize = 8;
/// Mini's `(mlp_gate_softcap, mlp_up_softcap)`, `k3::SHIPPED_BETAS`'s value. Spelled here because
/// pulling in `mod k3` makes this file's header a token clone of the NVFP4 suite's; timing does not
/// depend on it anyway.
const BETAS: (f32, f32) = (4.0, 25.0);
/// Independent expert sets an arm cycles through, one per launch. Production reads different
/// experts every layer, so nothing it reads stays cached; one set reused (about 34–66 MB at Mini's
/// shape) could sit in the 32 MB-class Infinity Cache for one container and not another, and time
/// the cache. Six sets put every arm past 200 MB.
const SETS: usize = 6;
/// Launches a timed block holds: about 17 ms of kernel at ~170 us a launch, long against the
/// sync's microseconds.
const PER_BLOCK: usize = 100;
/// Blocks a kernel gets, interleaved with the others so every arm sees the same clocks; odd, so
/// the median is a sample.
const BLOCKS: usize = 7;
/// Untimed launches first, so the code-object load and the clock ramp land outside the timers.
const WARMUP: usize = 20;

/// One kernel's arm: its `SETS` expert sets (each an arena of `TOP_K` blocks at the arm's stride
/// and the descriptor table into it) and the per-dispatch buffers.
struct Arm {
    name: &'static str,
    launch: SituRangeLaunch,
    sets: Vec<(DeviceBuf, DeviceBuf)>,
    x: DeviceBuf,
    w: DeviceBuf,
    h: DeviceBuf,
    acc: DeviceBuf,
}

/// A deterministic byte stream in `[lo, lo + span)` (half-open: `(0x70, 0x0F)` is `0x70..=0x7E`).
fn bytes(n: usize, seed: u64, (lo, span): (u8, u8)) -> impl Iterator<Item = u8> {
    let mut s = seed | 1;
    (0..n).map(move |_| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        lo + (s >> 40) as u8 % span
    })
}

/// One container's block geometry and the byte ranges its drawn codes and scales take.
struct Container {
    bytes: usize,
    off: [usize; 6],
    /// `(code range, scale range)` as `(lo, span)`.
    ranges: ((u8, u8), (u8, u8)),
    /// Bytes past the six spans (the NVFP4 factor tail), written as unit factors.
    tail: usize,
}

impl Arm {
    fn new(name: &'static str, launch: SituRangeLaunch, c: Container, stride: usize) -> Self {
        let (h, i) = (MINI_NVFP4.hidden, MINI_NVFP4.inter);
        let sets: Vec<(DeviceBuf, DeviceBuf)> =
            (0..SETS).map(|set| expert_set(&c, stride, set)).collect();
        let x: Vec<f32> = bytes(h, 3, (0, 255))
            .map(|b| f32::from(b) / 128.0 - 1.0)
            .collect();
        Self {
            name,
            launch,
            sets,
            x: dev(&f32b(&x)),
            w: dev(&f32b(&[1.0 / TOP_K as f32; TOP_K])),
            h: zeros(TOP_K * i * 4),
            acc: zeros(h * 8),
        }
    }

    /// `n` launches of the whole range on `stream`, each on the next expert set, then a sync;
    /// returns the wall time.
    fn run(&mut self, n: usize, stream: *mut c_void) -> f64 {
        let (h, i) = (MINI_NVFP4.hidden, MINI_NVFP4.inter);
        let (x, w, hb, acc) = MoeIo::new(&self.x, &self.w, &mut self.h, &mut self.acc).ptrs();
        let t = Instant::now();
        for k in 0..n {
            let table = self.sets[k % SETS].1.ptr() as *const ExpertDescF4;
            // SAFETY: every buffer is sized for `(TOP_K, hidden, inter)`; each block is a whole
            // block of its container (the NVFP4 one with its tail); all outlive the sync below.
            ok(
                unsafe {
                    (self.launch)(
                        x, h, i, 0, TOP_K, TOP_K, table, w, BETAS.0, BETAS.1, hb, acc, 1, stream,
                    )
                },
                self.name,
            );
        }
        ok(rivoli_backend::device_sync(), "sync");
        t.elapsed().as_secs_f64()
    }
}

/// One expert set: an arena of `TOP_K` drawn blocks at `stride` (seeded by `set`) and its
/// descriptor table.
fn expert_set(c: &Container, stride: usize, set: usize) -> (DeviceBuf, DeviceBuf) {
    let mut arena = vec![0u8; TOP_K * stride];
    // The six spans in descriptor order — codes, scales, codes, scales, codes, scales.
    let ends = [
        c.off[1],
        c.off[2],
        c.off[3],
        c.off[4],
        c.off[5],
        c.bytes - c.tail,
    ];
    for e in 0..TOP_K {
        let block = &mut arena[e * stride..e * stride + c.bytes];
        for (k, (&lo, &hi)) in c.off.iter().zip(&ends).enumerate() {
            let range = if k % 2 == 0 { c.ranges.0 } else { c.ranges.1 };
            let seed = ((set * TOP_K + e) * 6 + k) as u64 + 7;
            for (b, v) in block[lo..hi].iter_mut().zip(bytes(hi - lo, seed, range)) {
                *b = v;
            }
        }
        for word in block[c.bytes - c.tail..].chunks_exact_mut(4) {
            word.copy_from_slice(&1.0f32.to_le_bytes());
        }
    }
    let arena = dev(&arena);
    let at = |e: usize, k: usize| unsafe { arena.ptr().add(e * stride + c.off[k]) };
    let table: Vec<ExpertDescF4> = (0..TOP_K)
        .map(|e| ExpertDescF4 {
            gate_packed: at(e, 0),
            gate_scale: at(e, 1),
            up_packed: at(e, 2),
            up_scale: at(e, 3),
            down_packed: at(e, 4),
            down_scale: at(e, 5),
        })
        .collect();
    let descs = desc_buf(&table);
    (arena, descs)
}

/// **Microseconds a launch of each range kernel, interleaved.** Prints every block and the median;
/// asserts only that each arm ran.
#[test]
#[ignore = "timing instrument: run by name with --ignored under the GPU lock"]
fn time_the_three_inkling_range_kernels() {
    let (h, i) = (MINI_NVFP4.hidden, MINI_NVFP4.inter);
    let nv = || Container {
        bytes: nvfp4_expert_bytes(h, i),
        off: nvfp4_slot_offsets(h, i),
        ranges: ((0, 255), (0x30, 0x30)),
        tail: NVFP4_TAIL_BYTES,
    };
    let mut arms = [
        Arm::new(
            "nvfp4",
            launch_moe_expert_range_nvfp4_situ,
            nv(),
            nvfp4_expert_stride(h, i),
        ),
        Arm::new(
            "nvfp4@6MiB",
            launch_moe_expert_range_nvfp4_situ,
            nv(),
            6 << 20,
        ),
        Arm::new(
            "f4",
            launch_moe_expert_range_f4_situ_f32,
            Container {
                bytes: f4_expert_bytes(h, i),
                off: f4_slot_offsets(h, i),
                ranges: ((0, 255), (0x70, 0x0F)),
                tail: 0,
            },
            f4_expert_stride(h, i),
        ),
        Arm::new(
            "mxfp8",
            launch_moe_expert_range_mxfp8_situ,
            Container {
                bytes: mxfp8_expert_bytes(h, i),
                off: mxfp8_slot_offsets(h, i),
                ranges: ((0, 0x3F), (0x70, 0x0F)),
                tail: 0,
            },
            mxfp8_expert_stride(h, i),
        ),
    ];
    let stream = ok(rivoli_backend::Stream::compute(), "stream");
    for a in &mut arms {
        a.run(WARMUP, stream.raw());
    }
    let mut us: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
    for block in 0..BLOCKS {
        for (k, a) in arms.iter_mut().enumerate() {
            let t = a.run(PER_BLOCK, stream.raw()) * 1e6 / PER_BLOCK as f64;
            eprintln!("block {block} {:>11}: {t:8.2} us/launch", a.name);
            us[k].push(t);
        }
    }
    for (a, t) in arms.iter().zip(&mut us) {
        t.sort_by(f64::total_cmp);
        eprintln!(
            "TIMING {:>11}: median {:8.2} us/launch (min {:.2}, max {:.2}, {BLOCKS}x{PER_BLOCK})",
            a.name,
            t[BLOCKS / 2],
            t[0],
            t[BLOCKS - 1]
        );
        assert!(t[0] > 0.0, "{} never ran", a.name);
    }
}
