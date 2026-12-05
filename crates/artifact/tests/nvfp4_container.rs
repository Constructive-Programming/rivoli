//! The `.nvfp4` container's standing red proofs (gate g1 of `docs/investigations/inkling-nvfp4.md`),
//! deviceless, on a synthetic layer whose every byte is drawn so the plants have something to
//! move.
//!
//! - **Green:** a layer packed by `Nvfp4Layout::pack` hashes back to the vendor's eight tensors.
//! - **The three plants the census exists for**, each reddening EXACTLY the tensors it touches: a
//!   flipped scale byte, gate and up taken in the wrong parity, and two experts' amax tails
//!   swapped (the one a decode spot-check at expert 0 would miss).
//! - **The map's meaning**, which the census cannot see because pack and unpack share one segment
//!   map: the block's gate/up/down spans, decoded by the S2-gated `inkling_dequant::Nvfp4`, equal
//!   the vendor projection decoded and de-interleaved by the S2-gated `deinterleave_rows`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::quant::{
    NVFP4_TAIL_BYTES, Nvfp4Layout, nvfp4_expert_bytes, nvfp4_slot_offsets,
};

const E: usize = 3;
const L: Nvfp4Layout = Nvfp4Layout {
    hidden: 64,
    inter: 32,
};

/// Drawn bytes. Scale bytes stay in `0x30..0x5F`: finite, non-zero e4m3 that vary, so a decoded
/// span is never constant.
fn draw(n: usize, seed: u64, lo: u8, span: u8) -> Vec<u8> {
    // xorshift64: any well-mixed stream will do, and the LCG the oracle tests spell is a clone.
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            lo + ((s >> 33) as u8 % span)
        })
        .collect()
}

/// The eight vendor tensors of one synthetic layer, `NVFP4_TENSORS` order.
fn vendor() -> [Vec<u8>; 8] {
    let p = L.per_expert();
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    [
        draw(E * p[0], 1, 0, 255),
        draw(E * p[1], 2, 0x30, 0x30),
        f32s(&[3.0, 5.5, 7.25]),
        f32s(&[2688.0]),
        draw(E * p[4], 3, 0, 255),
        draw(E * p[5], 4, 0x30, 0x30),
        f32s(&[1.5, 9.0, 4.75]),
        f32s(&[1344.0]),
    ]
}

fn views(v: &[Vec<u8>; 8]) -> [&[u8]; 8] {
    core::array::from_fn(|t| v[t].as_slice())
}

fn packed(v: &[Vec<u8>; 8]) -> Vec<Vec<u8>> {
    (0..E)
        .map(|e| {
            let mut slot = vec![0u8; nvfp4_expert_bytes(L.hidden, L.inter)];
            L.pack(e, &views(v), &mut slot).unwrap();
            slot
        })
        .collect()
}

fn mismatches(blocks: &[Vec<u8>], v: &[Vec<u8>; 8]) -> Vec<&'static str> {
    let refs: Vec<&[u8]> = blocks.iter().map(Vec::as_slice).collect();
    L.census_mismatches(&refs, &views(v)).unwrap()
}

#[test]
fn a_packed_layer_hashes_back_to_the_vendor_tensors() {
    let v = vendor();
    assert_eq!(mismatches(&packed(&v), &v), Vec::<&str>::new());
}

/// Plant 1: one gate scale byte flipped in expert 1 — reddens the w13 scale and nothing else.
#[test]
fn a_flipped_scale_byte_reddens_the_scale_tensor_alone() {
    let v = vendor();
    let mut b = packed(&v);
    b[1][nvfp4_slot_offsets(L.hidden, L.inter)[1] + 3] ^= 0x01;
    assert_eq!(mismatches(&b, &v), vec!["w13_weight_scale"]);
}

/// Plant 2: gate and up taken in the wrong parity (their spans swapped in expert 0). The data
/// must first be shown able to tell them apart, or the swap is invisible by construction.
#[test]
fn gate_and_up_in_the_wrong_parity_redden_w13() {
    let v = vendor();
    let mut b = packed(&v);
    let off = nvfp4_slot_offsets(L.hidden, L.inter);
    let (gate, up) = (off[0]..off[2], off[2]..off[4]);
    assert_ne!(
        b[0][gate.clone()],
        b[0][up.clone()],
        "gate and up must differ"
    );
    let g = b[0][gate.clone()].to_vec();
    b[0].copy_within(up.clone(), gate.start);
    b[0][up].copy_from_slice(&g);
    assert_eq!(mismatches(&b, &v), vec!["w13_weight", "w13_weight_scale"]);
}

/// Plant 3: experts 0 and 2 trade amax tails — both amax tensors redden, no weight byte does.
#[test]
fn swapped_amax_tails_redden_both_amax_tensors() {
    let v = vendor();
    let mut b = packed(&v);
    let tail = nvfp4_expert_bytes(L.hidden, L.inter) - NVFP4_TAIL_BYTES;
    assert_ne!(b[0][tail..], b[2][tail..], "the tails must differ");
    let t0 = b[0][tail..].to_vec();
    let t2 = b[2][tail..].to_vec();
    // Swap only the amax words (offsets 0 and 8); the denominators are equal in every block.
    for k in [0, 8] {
        b[0][tail + k..tail + k + 4].copy_from_slice(&t2[k..k + 4]);
        b[2][tail + k..tail + k + 4].copy_from_slice(&t0[k..k + 4]);
    }
    assert_eq!(
        mismatches(&b, &v),
        vec!["w13_weight_amax", "w2_weight_amax"]
    );
}

/// A denominator one block disagrees about is refused outright: every block carries the same.
#[test]
fn a_block_disagreeing_about_a_denominator_is_refused() {
    let v = vendor();
    let mut b = packed(&v);
    let tail = nvfp4_expert_bytes(L.hidden, L.inter) - NVFP4_TAIL_BYTES;
    b[1][tail + 4] ^= 0x10;
    let refs: Vec<&[u8]> = b.iter().map(Vec::as_slice).collect();
    let err = format!("{:#}", L.census_mismatches(&refs, &views(&v)).unwrap_err());
    assert!(err.contains("w13_weight_outer_scale_denominator"), "{err}");
}

/// The block's spans MEAN what the kernel reads them as: `decode_block` (spans at the slot offsets,
/// under the block's own factor tail) equals `decode_expert` (the vendor projection through the
/// S2-gated `Nvfp4` decode and `deinterleave_rows`), and gate differs from up so the comparison can
/// tell a parity error.
#[test]
fn the_blocks_spans_decode_to_the_deinterleaved_vendor_projections() {
    let v = vendor();
    let p = L.per_expert();
    for (e, b) in packed(&v).iter().enumerate() {
        let share: [Vec<u8>; 8] = core::array::from_fn(|t| {
            let at = if Nvfp4Layout::shared(t) { 0 } else { e * p[t] };
            v[t][at..at + p[t]].to_vec()
        });
        let got = L.decode_block(b).unwrap();
        assert_eq!(got, L.decode_expert(&share).unwrap(), "expert {e}");
        let gate_up = got.0;
        let half = L.inter * L.hidden;
        assert_ne!(
            gate_up[..half],
            gate_up[half..],
            "expert {e}: gate and up must differ"
        );
    }
}

/// **A scale code outside what the kernel's decode is scored on is refused at pack**, naming the
/// tensor, in BOTH scale tensors (gate/up's and down's): the NaN codes (`0x7F`, `0xFF`) and the
/// subnormals (`0x01`, `0x87`). Zero (`0x00`, `0x80`) is exact and packs; so does every drawn normal
/// code above.
#[test]
fn a_nan_or_subnormal_scale_code_is_refused_at_pack() {
    let codes = [
        (0x7Fu8, true),
        (0xFF, true),
        (0x01, true),
        (0x87, true),
        (0x00, false),
        (0x80, false),
    ];
    for (t, name) in [(1, "w13_weight_scale"), (5, "w2_weight_scale")] {
        for (code, refused) in codes {
            let mut v = vendor();
            v[t][3] = code;
            let mut slot = vec![0u8; nvfp4_expert_bytes(L.hidden, L.inter)];
            let r = L.pack(0, &views(&v), &mut slot);
            assert_eq!(r.is_err(), refused, "{name} code {code:#04x}");
            if let Err(e) = r {
                assert!(format!("{e:#}").contains(name), "{e:#}");
            }
        }
    }
}
