//! **Option 2 on real silicon: the logit head on device 1, bit-identical to device 0.**
//!
//! The claim this file scores is narrow and total: for the same hidden state, the same norm,
//! the same weights and the same softcap, the head computes the SAME token id and the SAME
//! 1024 logit bit patterns whether it runs on the primary (`gfx1151`, unified memory) or on
//! the secondary (`gfx1010`, discrete VRAM). It is bit-exact rather than tolerant because
//! both sides run the SAME kernel — the arch's own code object, same source, same launch
//! geometry — and because the head sits in front of every greedy comparison the repo makes
//! (`tests/parity-glm.sh` demands token-identical ids). A tolerance here would be a tolerance
//! on the token stream.
//!
//! Each architecture's own kernel is preserved rather than unified: Inkling's head runs
//! `gemv_bf16`, Glimmer/V4/K3 run `gemm_bf16` at `m = 1`, GLM runs the per-row int8 GEMV.
//! Those reduce in different orders, so the primary arm must use the same one the secondary
//! does — swapping them is a different answer, not a rounding difference.
//!
//! **On a one-GPU box every test here passes after printing a notice.** `probe_secondary()`
//! returning `None` is the documented single-GPU answer, and a test that failed on it would
//! make the ordinary developer machine red for having one GPU.
//!
//! Run under `flock /var/run/sys-gpu.lock` with `--test-threads=1`, like every device suite.
#![cfg(feature = "rocm")]
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_backend::{
    DeviceGuard, DeviceId, NULL_STREAM, device_sync, discover_devices, launch_argmax,
    launch_gemm_bf16, launch_gemv_bf16, launch_gemv_i8, launch_logit_softcap,
    launch_rmsnorm_single,
};
use rivoli_core::num::f32_to_bf16;
use rivoli_core::secondary::SECONDARY_HEADROOM;
use rivoli_engine::device::DeviceBuf;
use rivoli_engine::secondary::{
    Bf16Upload, HeadSpec, Int8Upload, SecondaryBuf, SecondaryHead, SecondaryTier, probe_secondary,
};

mod common;
use common::{Lcg, assert_bits, back, dev, draws, f32b, f32v, u16b};

/// A head small enough to allocate on any card and wide enough that `gemv_bf16`'s 128-bit
/// vector path, the `gemm_bf16` scalar path and the int8 GEMV all take their real code paths
/// (256 is one full wave step of 256 columns).
const HIDDEN: usize = 256;
const VOCAB: usize = 1024;
const EPS: f32 = 1e-5;
const PICK_BYTES: usize = 8;

/// The primary's own answer for one head configuration, plus the `x` buffer it read — kept
/// alive so the secondary's peer copy has a source.
struct PrimaryArm {
    x: DeviceBuf,
    logits: Vec<f32>,
    token: (u32, f32),
}

/// The primary's head in the three forms the secondary mirrors. Each arm names its own host
/// slices, so the projection below is the only place a weight upload is spelled.
#[derive(Clone, Copy)]
enum PrimaryHead<'a> {
    Bf16Gemv {
        norm: &'a [f32],
        head: &'a [u16],
    },
    Bf16Gemm {
        norm: &'a [f32],
        head: &'a [u16],
    },
    Int8 {
        norm: &'a [f32],
        packed: &'a [u8],
        scale: &'a [f32],
    },
}

impl<'a> PrimaryHead<'a> {
    fn norm(&self) -> &'a [f32] {
        match *self {
            Self::Bf16Gemv { norm, .. } | Self::Bf16Gemm { norm, .. } | Self::Int8 { norm, .. } => {
                norm
            }
        }
    }

    /// The projection on the primary, and the join that makes its weight uploads safe to drop.
    ///
    /// # Safety
    /// `xn` is `hidden` live f32 and `out` is `vocab` writable f32 on [`DeviceId::PRIMARY`],
    /// no argument aliases another, and the calling thread is on the primary.
    unsafe fn project(&self, xn: *const u8, out: *mut u8, spec: HeadSpec) {
        match *self {
            Self::Bf16Gemv { head, .. } => {
                let w = dev(&u16b(head));
                // SAFETY: the caller's contract; the null stream orders the upload's H2D
                // before the launch (HIP's `hipMemcpy` waits for completion).
                unsafe {
                    launch_gemv_bf16(
                        xn.cast(),
                        w.ptr().cast(),
                        spec.vocab,
                        spec.hidden,
                        out.cast(),
                        NULL_STREAM,
                    )
                    .expect("gemv_bf16");
                }
            }
            Self::Bf16Gemm { head, .. } => {
                let w = dev(&u16b(head));
                // SAFETY: the caller's contract.
                unsafe {
                    launch_gemm_bf16(
                        xn.cast(),
                        w.ptr().cast(),
                        out.cast(),
                        1,
                        spec.vocab,
                        spec.hidden,
                        NULL_STREAM,
                    )
                    .expect("gemm_bf16");
                }
            }
            Self::Int8 { packed, scale, .. } => {
                let p = dev(packed);
                let s = dev(&f32b(scale));
                // SAFETY: the caller's contract.
                unsafe {
                    launch_gemv_i8(
                        xn.cast(),
                        p.ptr(),
                        s.ptr().cast(),
                        spec.vocab,
                        spec.hidden,
                        1,
                        out.cast(),
                    )
                    .expect("gemv_i8");
                }
            }
        }
        // The weight buffers above are locals of this function: join the launch before they
        // drop, or the free could race the kernel that is still reading them.
        device_sync().expect("sync head weights");
    }
}

/// Run the primary's head end to end and read its answer back.
fn run_primary(x: &[f32], head: PrimaryHead<'_>, spec: HeadSpec) -> PrimaryArm {
    let _guard = DeviceGuard::enter(DeviceId::PRIMARY).expect("enter primary");
    let xb = dev(&f32b(x));
    let norm = dev(&f32b(head.norm()));
    let mut xn = common::zeros(spec.hidden * 4);
    let mut logits = common::zeros(spec.vocab * 4);
    let mut pick = common::zeros(PICK_BYTES);
    let pick_ptr = pick.ptr_mut();
    // SAFETY: every buffer is `hidden`/`vocab` f32 on the primary, none aliases another, and
    // `project` joins the device before its uploads drop.
    unsafe {
        launch_rmsnorm_single(
            xb.ptr().cast(),
            norm.ptr().cast(),
            spec.hidden,
            spec.eps,
            xn.ptr_mut().cast(),
        )
        .expect("rmsnorm_single");
        head.project(xn.ptr(), logits.ptr_mut(), spec);
        if let Some((mult, cap)) = spec.softcap {
            launch_logit_softcap(logits.ptr_mut().cast(), spec.vocab, mult, cap, NULL_STREAM)
                .expect("logit_softcap");
        }
        launch_argmax(
            logits.ptr().cast(),
            spec.vocab,
            pick_ptr.cast(),
            pick_ptr.add(4).cast::<f32>(),
        )
        .expect("argmax");
    }
    let logits_host = f32v(&back(&logits));
    let pick_host = back(&pick);
    PrimaryArm {
        x: xb,
        logits: logits_host,
        token: parse_pick(&pick_host),
    }
}

/// `(i32 token index, f32 winning logit)` from an argmax readback.
fn parse_pick(bytes: &[u8]) -> (u32, f32) {
    let mut idx = [0u8; 4];
    let mut val = [0u8; 4];
    idx.copy_from_slice(&bytes[0..4]);
    val.copy_from_slice(&bytes[4..8]);
    (i32::from_ne_bytes(idx) as u32, f32::from_ne_bytes(val))
}

/// A hidden state and a norm weight off one salted stream — the fixture both parity tests
/// read, so their inputs differ only by the seed that names them.
fn head_fixture(rng: &mut Lcg) -> (Vec<f32>, Vec<f32>) {
    let x = draws(rng, HIDDEN);
    let norm: Vec<f32> = draws(rng, HIDDEN).iter().map(|v| 1.0 + 0.25 * v).collect();
    (x, norm)
}

/// The suite's own skip path: a one-GPU box is a pass with a notice, never a failure.
fn secondary_or_skip(what: &str) -> Option<DeviceId> {
    match probe_secondary() {
        Some(info) => Some(info.id),
        None => {
            eprintln!(
                "single-GPU box: no supported secondary GPU with > {} MiB free; {what} skipped",
                SECONDARY_HEADROOM.0 >> 20
            );
            None
        }
    }
}

#[test]
fn discovers_primary_and_secondary_with_embedded_kernels() {
    let devices = discover_devices().expect("discover_devices");
    assert!(!devices.is_empty(), "HIP enumerated no devices");
    let primary = &devices[0];
    assert_eq!(
        primary.id,
        DeviceId::PRIMARY,
        "device 0 is not DeviceId::PRIMARY"
    );
    assert!(
        primary.supported,
        "the primary {} ({}) has no embedded code object",
        primary.name, primary.arch
    );
    eprintln!(
        "primary: {} ({}) {} MiB free",
        primary.name,
        primary.arch,
        primary.free_bytes >> 20
    );

    let Some(info) = probe_secondary() else {
        eprintln!(
            "single-GPU box: no supported secondary GPU with > {} MiB free; Option 2 parity \
             tests skipped",
            SECONDARY_HEADROOM.0 >> 20
        );
        return;
    };
    assert_ne!(
        info.id,
        DeviceId::PRIMARY,
        "probe returned the primary device"
    );
    assert!(info.supported, "probe returned an unsupported device");
    assert!(
        info.free_bytes > SECONDARY_HEADROOM.0 as usize,
        "probe returned a device inside the headroom"
    );
    assert!(
        devices.iter().any(|d| d.id == info.id),
        "probe returned a device discovery did not list"
    );
    eprintln!(
        "secondary: {} ({}) {} of {} MiB free",
        info.name,
        info.arch,
        info.free_bytes >> 20,
        info.total_bytes >> 20
    );
}

#[test]
fn secondary_head_bf16_bit_exact_with_primary() {
    let Some(dev_id) = secondary_or_skip("bf16 head parity") else {
        return;
    };
    let mut rng = Lcg(0x5eed_0001);
    let (x, norm) = head_fixture(&mut rng);
    let head_bits: Vec<u16> = draws(&mut rng, VOCAB * HIDDEN)
        .iter()
        .map(|v| f32_to_bf16(v * 0.05))
        .collect();
    let norm_b = f32b(&norm);
    let head_b = u16b(&head_bits);

    for (use_gemv_bf16, softcap) in [(true, Some((1.0, 30.0))), (false, Some((2.5, 30.0)))] {
        let spec = HeadSpec {
            hidden: HIDDEN,
            vocab: VOCAB,
            eps: EPS,
            softcap,
            use_gemv_bf16,
        };
        let head = if use_gemv_bf16 {
            PrimaryHead::Bf16Gemv {
                norm: &norm,
                head: &head_bits,
            }
        } else {
            PrimaryHead::Bf16Gemm {
                norm: &norm,
                head: &head_bits,
            }
        };
        let primary = run_primary(&x, head, spec);
        let mut secondary = SecondaryHead::from_bf16(
            dev_id,
            Bf16Upload {
                norm: &norm_b,
                head: &head_b,
            },
            spec,
        )
        .expect("secondary bf16 head");
        // SAFETY: `primary.x` is HIDDEN live f32 on the primary, written by the launches
        // `run_primary` joined before returning.
        let token = unsafe { secondary.sample_from_primary(primary.x.ptr().cast()) }
            .expect("sample on the secondary");
        let logits = secondary.logits().expect("secondary logits");
        let label = if use_gemv_bf16 {
            "gemv_bf16 arm"
        } else {
            "gemm_bf16 arm"
        };
        assert_eq!(
            token.0, primary.token.0,
            "{label}: token id diverged (softcap {softcap:?})"
        );
        assert_eq!(
            token.1.to_bits(),
            primary.token.1.to_bits(),
            "{label}: winning logit diverged"
        );
        assert_bits(&primary.logits, &logits, label);
    }
}

#[test]
fn secondary_int8_head_bit_exact_with_primary() {
    let Some(dev_id) = secondary_or_skip("int8 head parity") else {
        return;
    };
    let mut rng = Lcg(0x5eed_0002);
    let (x, norm) = head_fixture(&mut rng);
    let packed: Vec<u8> = draws(&mut rng, VOCAB * HIDDEN)
        .iter()
        .map(|v| (v * 127.0) as i8 as u8)
        .collect();
    let scale: Vec<f32> = (0..VOCAB).map(|r| 0.001 * (1 + r % 7) as f32).collect();
    // GLM's head carries no softcap, and the int8 GEMV is its own kernel: the arm runs what
    // GLM runs.
    let spec = HeadSpec {
        hidden: HIDDEN,
        vocab: VOCAB,
        eps: EPS,
        softcap: None,
        use_gemv_bf16: false,
    };
    let primary = run_primary(
        &x,
        PrimaryHead::Int8 {
            norm: &norm,
            packed: &packed,
            scale: &scale,
        },
        spec,
    );
    let norm_b = f32b(&norm);
    let scale_b = f32b(&scale);
    let mut secondary = SecondaryHead::from_int8(
        dev_id,
        Int8Upload {
            norm: &norm_b,
            packed: &packed,
            scale: &scale_b,
        },
        spec,
    )
    .expect("secondary int8 head");
    // SAFETY: as in the bf16 test.
    let token = unsafe { secondary.sample_from_primary(primary.x.ptr().cast()) }
        .expect("sample on the secondary");
    let logits = secondary.logits().expect("secondary logits");
    assert_eq!(token.0, primary.token.0, "int8: token id diverged");
    assert_eq!(
        token.1.to_bits(),
        primary.token.1.to_bits(),
        "int8: winning logit diverged"
    );
    assert_bits(&primary.logits, &logits, "int8 head logits");
}

#[test]
fn secondary_tier_and_peer_roundtrip() {
    let Some(dev_id) = secondary_or_skip("tier/peer round trip") else {
        return;
    };
    let pattern: Vec<u8> = (0..4096).map(|i| (i * 37 % 251) as u8).collect();
    let other: Vec<u8> = pattern.iter().map(|b| !*b).collect();

    let mut tier = SecondaryTier::new(dev_id, 8192).expect("secondary tier");
    let placed = tier.place(&pattern).expect("place");
    assert!(!placed.is_null(), "place returned a null device pointer");
    let mut placed_bytes = Vec::new();
    tier.slab()
        .copy_out_prefix(&mut placed_bytes, pattern.len())
        .expect("read placement");
    assert_eq!(
        placed_bytes, pattern,
        "the tier did not store the placed bytes"
    );

    // The peer copy's source must be allocated while the primary is current.
    let src = {
        let _guard = DeviceGuard::enter(DeviceId::PRIMARY).expect("enter primary");
        dev(&pattern)
    };
    let mut dst = SecondaryBuf::new(dev_id, pattern.len()).expect("secondary buffer");
    dst.copy_in_at(0, &other).expect("seed the destination");
    // SAFETY: `src` is `pattern.len()` live bytes on the primary; the primitive joins the
    // primary before the copy, so the bytes are final.
    unsafe { dst.copy_from_primary(src.ptr(), pattern.len()) }.expect("peer copy");
    assert_eq!(
        dst.copy_out().expect("read back"),
        pattern,
        "peer copy did not overwrite the destination with the primary's bytes"
    );
}
