//! **Option 2's expert tier is BIT-EXACT: the same experts split across two devices compute the
//! same f32 row as all of them on one.**
//!
//! The claim this file exists to score is the one `secondary_moe`'s header argues and no
//! tolerance can express: an expert's contribution depends on its descriptor, the activation and
//! its routing weight — not on WHICH device ran it — and the fixed-point accumulator makes the
//! regrouping invisible because integer addition is associative. So the comparison here is
//! `f32::to_bits` equality, element by element, and a red run means the claim is false rather
//! than "the difference is small".
//!
//! Two arms, because the two streaming MoE models launch different kernels over the same
//! `.f4` container:
//!
//! * **V4's** `moe_expert_range_f4` (clamped SwiGLU, weight folded into pass 1) drained by
//!   `moe_acc_drain` — which ADDS into the sublayer buffer.
//! * **Inkling's** `moe_expert_range_f4_situ_f32` (SiTU-GLU, fp32 latent, weight on pass 2)
//!   drained by `moe_acc_drain_to` — which assigns.
//!
//! Each arm runs every expert of a 2-layer × 4-expert synthetic set on ONE device and compares
//! that row against 2 experts on the primary plus 2 through [`SecondaryMoETier`]. The fixture
//! is generated here rather than shipped: the bytes only have to be identical on both sides and
//! FINITE (an e8m0 scale of `0x00`/`0xff` would make the comparison about NaN classification
//! instead of arithmetic), so the scale spans carry `0x7c` = `2^-3` and the packed spans a
//! deterministic pattern.
//!
//! Device suite: run it with `-- --test-threads=1`, like every other GPU arm.

#![cfg(feature = "rocm")]
#![allow(clippy::expect_used, clippy::unwrap_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::format::{
    EXPERT_HEADER_BYTES, ExpertHeader, ExpertSet, F4_MAGIC, LayerDims, RoutedFmt, SetDims,
};
use rivoli_artifact::quant::VQ_ALIGN;
use rivoli_artifact::quant::f4::{f4_expert_stride, f4_slot_offsets};
use rivoli_artifact::quant::read_f32;
use rivoli_backend::{
    DeviceGuard, DeviceId, ExpertDescF4, NULL_STREAM, device_sync, discover_devices, fill_u32,
    launch_moe_acc_drain, launch_moe_acc_drain_to, launch_moe_expert_range_f4,
    launch_moe_expert_range_f4_situ_f32,
};
use rivoli_engine::device::{DeviceBuf, as_le_bytes};
use rivoli_engine::routed::slot_at;
use rivoli_engine::secondary_moe::{
    MOE_ACC_ROWS, SecondaryMoETier, TierCfg, TierDispatch, TierKernel, TierWeights, desc_of,
};

const HIDDEN: usize = 256;
const INTER: usize = 256;
const N_EXPERTS: usize = 4;
const N_LAYERS: usize = 2;
/// V4's `swiglu_limit`; any positive finite value is the same arithmetic on both arms.
const LIMIT: f32 = 10.0;
/// Inkling's SiTU betas.
const B1: f32 = 4.0;
const B2: f32 = 25.0;

/// A fresh fixture directory under Cargo's own tmp — never `/tmp`, which on this box is a tmpfs
/// inside the RAM the GPU shares, and whose filesystems refuse `O_DIRECT`.
fn scratch(tag: &str) -> String {
    let p = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("secmoe_{tag}"));
    if p.exists() {
        std::fs::remove_dir_all(&p).expect("clear scratch dir");
    }
    std::fs::create_dir_all(&p).expect("mkdir scratch dir");
    p.display().to_string()
}

/// The second device, or `None` on a one-GPU box (where this file has nothing to score and says
/// so rather than failing).
fn second_device() -> Option<DeviceId> {
    let devices = discover_devices().ok()?;
    devices
        .into_iter()
        .find(|d| d.id != DeviceId::PRIMARY && d.supported)
        .map(|d| d.id)
}

/// One expert block: a deterministic pattern everywhere, then `2^-3` over every scale span.
fn fill_block(block: &mut [u8], seed: u64) {
    let mut x = seed | 1;
    for b in block.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    let off = f4_slot_offsets(HIDDEN, INTER);
    for (lo, hi) in [(off[1], off[2]), (off[3], off[4]), (off[5], block.len())] {
        block[lo..hi].fill(0x7c);
    }
}

/// Write one `.f4` layer file and hand back its bytes, so the arms can place experts without a
/// second trip through the filesystem.
fn write_layer(dir: &str, layer: usize) -> Vec<u8> {
    let stride = f4_expert_stride(HIDDEN, INTER);
    let mut file = vec![0u8; VQ_ALIGN + N_EXPERTS * stride];
    let header = ExpertHeader::new(
        F4_MAGIC,
        LayerDims {
            layer,
            n_experts: N_EXPERTS,
            expert_in: HIDDEN,
            moe_inter: INTER,
            stride,
        },
    );
    file[..EXPERT_HEADER_BYTES].copy_from_slice(&header.to_bytes());
    for e in 0..N_EXPERTS {
        let at = VQ_ALIGN + e * stride;
        fill_block(
            &mut file[at..at + stride],
            (layer as u64 + 1) * 100 + e as u64,
        );
    }
    std::fs::write(format!("{dir}/L{layer:02}.f4"), &file).unwrap();
    file
}

/// One arm's PRIMARY-side operands: `n` experts' bytes in one slab, their descriptors, the
/// routing weights the kernel reads by descriptor index, and the `h` scratch it writes.
struct Primary {
    _slab: DeviceBuf,
    descs: DeviceBuf,
    wexpert: DeviceBuf,
    h: DeviceBuf,
    n: usize,
}

/// Place `experts` of `file` on the primary. `weights` is indexed by ABSOLUTE expert id, the
/// convention both arms' launch-order gathers use.
fn primary(
    file: &[u8],
    experts: &[usize],
    weights: &[f32],
    (stride, offs): (usize, &[usize; 6]),
) -> Primary {
    let mut slab = DeviceBuf::new(experts.len() * stride).unwrap();
    let mut descs = Vec::with_capacity(experts.len());
    let mut w = Vec::with_capacity(experts.len());
    for (j, &e) in experts.iter().enumerate() {
        let at = VQ_ALIGN + e * stride;
        slab.copy_in_at(j * stride, &file[at..at + stride]).unwrap();
        // SAFETY: slot `j` lies inside the slab and `offs` are this format's six offsets.
        let slot = unsafe { slot_at(slab.ptr().add(j * stride), offs) };
        descs.push(desc_of(&slot));
        w.push(weights[e]);
    }
    let mut descs_buf = DeviceBuf::new(size_of_val(descs.as_slice())).unwrap();
    descs_buf.copy_in_at(0, as_le_bytes(&descs)).unwrap();
    let mut wexpert = DeviceBuf::new(w.len() * size_of::<f32>()).unwrap();
    wexpert.copy_in_at(0, as_le_bytes(&w)).unwrap();
    Primary {
        _slab: slab,
        descs: descs_buf,
        wexpert,
        h: DeviceBuf::new(experts.len() * INTER * size_of::<f32>()).unwrap(),
        n: experts.len(),
    }
}

/// A zeroed accumulator, `MOE_ACC_ROWS` rows of `HIDDEN` u64.
fn accumulator() -> DeviceBuf {
    let mut acc = DeviceBuf::new(MOE_ACC_ROWS * HIDDEN * size_of::<u64>()).unwrap();
    // SAFETY: the buffer owns exactly that many bytes (a multiple of 4).
    unsafe { fill_u32(acc.ptr_mut(), 0, MOE_ACC_ROWS * HIDDEN * size_of::<u64>()).unwrap() };
    acc
}

/// The primary's launches, both arms' shapes. `kernel` picks which pair.
///
/// Kept compact on purpose: the two calls differ only in the launcher and the one
/// kernel-specific parameter, so the shared twelve positional arguments are readable as a
/// table instead of two lists a line at a time.
#[rustfmt::skip]
fn launch(p: &Primary, x: *const f32, acc: *mut u64, kernel: TierKernel) {
    // SAFETY: `x` is `HIDDEN` f32 on the primary, every descriptor names a live slot in the
    // arm's slab, `wexpert` holds `n` weights, `h` is `n · INTER` f32 and `acc` is a zeroed
    // accumulator row; all outlive the null stream this runs on.
    let (n, d, w) = (p.n, p.descs.ptr().cast::<ExpertDescF4>(), p.wexpert.ptr().cast::<f32>());
    let h = p.h.ptr() as *mut f32;
    let r = unsafe { match kernel {
        TierKernel::F4Swiglu { limit } => launch_moe_expert_range_f4(
            x, HIDDEN, INTER, 0, n, n, d, w, limit, h, acc, 1, NULL_STREAM),
        TierKernel::Situ { b1, b2 } => launch_moe_expert_range_f4_situ_f32(
            x, HIDDEN, INTER, 0, n, n, d, w, b1, b2, h, acc, 1, NULL_STREAM),
    } };
    r.unwrap()
}

/// Drain `rows` accumulator rows into a fresh f32 row and read it back.
///
/// `moe_acc_drain` ADDS into its destination, so the destination is zeroed first; the `_to`
/// variant assigns and needs no zeroing — but zeroing both keeps the two arms' outputs
/// comparable without the caller remembering which is which.
fn drain(acc: &DeviceBuf, rows: usize, assign: bool) -> Vec<f32> {
    let mut out = DeviceBuf::new(HIDDEN * size_of::<f32>()).unwrap();
    // SAFETY: `out` owns exactly `HIDDEN` f32.
    unsafe { fill_u32(out.ptr_mut(), 0, HIDDEN * size_of::<f32>()).unwrap() };
    // SAFETY: `out` is `HIDDEN` f32, `acc` is `MOE_ACC_ROWS · HIDDEN` u64, every producer has
    // retired by the caller's own join, and the two buffers do not alias.
    let (o, a) = (
        out.ptr_mut().cast::<f32>(),
        acc.ptr().cast::<u64>() as *mut u64,
    );
    let r = unsafe {
        match assign {
            true => launch_moe_acc_drain_to(o, a, HIDDEN, rows, NULL_STREAM),
            false => launch_moe_acc_drain(o, a, HIDDEN, rows, 1.0, NULL_STREAM),
        }
    };
    r.unwrap();
    device_sync().unwrap();
    read_f32(&out.copy_out().unwrap())
}

/// `==` on f32 bits, element by element, with the first mismatch named.
fn assert_bits(want: &[f32], got: &[f32], what: &str) {
    assert_eq!(want.len(), got.len(), "{what}: row length");
    assert!(
        want.iter().any(|v| *v != 0.0),
        "{what}: the fixture produced an all-zero row, so the comparison scored nothing"
    );
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        assert_eq!(
            w.to_bits(),
            g.to_bits(),
            "{what}: element {i} is not bit-identical ({w:e} vs {g:e})"
        );
    }
}

/// Run one layer's experts split across the two devices and return the drained row.
///
/// The order is the production protocol: enqueue the tier (asynchronous on ITS null stream),
/// launch the primary's range, join the primary, merge the tier's row into the accumulator, and
/// drain once.
fn split_row(
    tier: &mut SecondaryMoETier,
    (layer, pri, x, weights): (usize, &Primary, *const f32, &[f32]),
    (sec, acc, kernel): (&[usize], &DeviceBuf, TierKernel),
) -> Vec<f32> {
    let d = TierDispatch {
        layer,
        experts: sec,
        weights: TierWeights::Absolute(weights),
        x,
    };
    assert_eq!(
        tier.enqueue(d, kernel).unwrap(),
        sec.len(),
        "the tier did not keep every expert the test handed it"
    );
    launch(pri, x, acc.ptr().cast::<u64>() as *mut u64, kernel);
    device_sync().unwrap();
    assert!(
        unsafe { tier.merge_into(acc.ptr().cast::<u64>() as *mut u64) }.unwrap(),
        "the tier had a dispatch in flight, so the merge must report one"
    );
    drain(acc, MOE_ACC_ROWS, matches!(kernel, TierKernel::Situ { .. }))
}

/// The whole comparison for one kernel shape: every layer, one-device row against two-device row.
fn compare(kernel: TierKernel, tag: &str) {
    let Some(dev) = second_device() else {
        eprintln!("secondary_gpu: no second device — nothing to score on this box");
        return;
    };
    let _guard = DeviceGuard::enter(DeviceId::PRIMARY).unwrap();
    let dir = scratch(tag);
    let files: Vec<Vec<u8>> = (0..N_LAYERS).map(|l| write_layer(&dir, l)).collect();
    let set = ExpertSet::open_routed(
        &dir,
        RoutedFmt::F4,
        SetDims::new(0..N_LAYERS, N_EXPERTS, HIDDEN, INTER),
    )
    .unwrap();
    let (stride, offs) = (set.expert_slot(), set.slot_offsets());
    let weights = [0.4f32, 0.3, 0.2, 0.1];
    let x_host: Vec<f32> = (0..HIDDEN).map(|i| (i as f32 - 128.0) * 0.01).collect();
    let mut x = DeviceBuf::new(HIDDEN * size_of::<f32>()).unwrap();
    x.copy_in_at(0, as_le_bytes(&x_host)).unwrap();
    let x_ptr = x.ptr().cast::<f32>();
    let mut tier = SecondaryMoETier::build(
        dev,
        &set,
        &[(0, 2), (0, 3), (1, 2), (1, 3)],
        TierCfg {
            hidden: HIDDEN,
            inter: INTER,
            max_k: N_EXPERTS,
        },
    )
    .unwrap();
    assert_eq!(tier.len(), 4, "the tier placed the wrong number of experts");
    assert!(tier.contains(0, 2) && tier.contains(1, 3) && !tier.contains(0, 0));
    for (layer, file) in files.iter().enumerate() {
        let acc = accumulator();
        let all = primary(file, &[0, 1, 2, 3], &weights, (stride, &offs));
        launch(&all, x_ptr, acc.ptr().cast::<u64>() as *mut u64, kernel);
        let want = drain(&acc, 2, matches!(kernel, TierKernel::Situ { .. }));
        let acc = accumulator();
        let pri = primary(file, &[0, 1], &weights, (stride, &offs));
        // The two slices are bound with an explicit type so the unsizing happens at a `let`,
        // which is a coercion site, rather than inside a tuple literal.
        let sec: &[usize] = &[2, 3];
        let w: &[f32] = &weights;
        let got = split_row(&mut tier, (layer, &pri, x_ptr, w), (sec, &acc, kernel));
        assert_bits(&want, &got, &format!("{tag} layer {layer}"));
    }
    assert_eq!(tier.hits(), (N_LAYERS * 2) as u64, "tier hit count");
}

/// V4's shape: clamped SwiGLU, the routing weight folded into pass 1, an ADDING drain.
#[test]
fn v4_routed_experts_are_bit_identical_when_split_across_two_devices() {
    compare(TierKernel::F4Swiglu { limit: LIMIT }, "v4");
}

/// Inkling's shape: SiTU-GLU over an fp32 latent, the weight on pass 2, an ASSIGNING drain.
#[test]
fn inkling_routed_experts_are_bit_identical_when_split_across_two_devices() {
    compare(TierKernel::Situ { b1: B1, b2: B2 }, "situ");
}
