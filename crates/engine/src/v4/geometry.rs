//! What a V4-family layer IS — its class and its compressor's shape. Arithmetic and nothing
//! else: no device, no feature gate, and every relation checked at the point of use rather
//! than trusted.
//!
//! Ported from `old:src/kvcompress.rs` (the host half). The attention widths live in
//! `crate::v41::geometry`.

use rivoli_backend::abi::CompGeom;

/// `act_quant(kv[..., :-rope_head_dim], **64**, …)` — the reference's KV entry finish, and
/// NOT the block every `Linear` quantizes its activation on.
///
/// Kept as a named constant so it is visibly a different number from the `Linear` block rather
/// than one number someone rounded. The reference engine recorded a first-principles
/// argument that this choice "provably cannot be observed" — ue8m0 scales are powers of two
/// and e4m3 is exactly scale-invariant under those — and then MEASURED it wrong: the
/// invariance holds only while both blockings keep every value inside e4m3's range, and at a
/// rounding boundary the two blockings differ. Three readers passed over the derivation with
/// the contradicting numbers in front of them. Where a comment is about to say a choice
/// cannot be observed, check a run.
pub const KV_QUANT_BLOCK: usize = 64;

/// The only `compress_ratio` that carries a trained-in indexer.
const INDEXED_RATIO: usize = 4;

/// Which layer class this is, from its `compress_ratio`.
///
/// Three states rather than a `usize`, because every arithmetic path below divides by the
/// ratio and `0` is a legal entry in the config's table. A bare `usize` re-opens exactly that
/// division: read from one, `should_compress` was `seqlen >= 0` (always TRUE) at prefill and
/// `is_multiple_of(0)` (always false) at decode — two different answers for one layer, and
/// the prefill one sent every ratio-0 layer into a divide by zero. A decode-only smoke test
/// would not have shown it.
///
/// **This type does not catch the indexing mistake, and saying otherwise would be the
/// load-bearing lie.** [`LayerKind::from_ratio`] receives one already-extracted ratio and
/// never sees the layer index or the table's length — and that table is LONGER than the model
/// (its tail entries describe the checkpoint's speculative blocks, which this arm does not
/// run). The guard that catches a tail entry reaching a main-path layer is the config's own
/// bounds-checked accessor on the V4.1 config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// `compress_ratio == 0`: no compressor, no indexer, base `rope_theta`, **no YaRN**.
    Plain,
    /// `compress_ratio == 4`: an OVERLAPPING compressor, and the only class with an indexer.
    Overlap,
    /// Any other non-zero ratio: a non-overlapping compressor and no indexer; the selection
    /// is the arithmetic one in [`super::select`]. The ratio is CARRIED rather than baked
    /// into the name, because nothing in the reference fixes it — `overlap` keys on `== 4`
    /// alone, and this checkpoint's other value is a fact about this checkpoint.
    ///
    /// [`LayerKind::from_ratio`] is the only constructor, so `NonOverlap(0)` and
    /// `NonOverlap(4)` — each of which would make [`LayerKind::compressor_ratio`] disagree
    /// with [`LayerKind::overlap`] and [`LayerKind::has_indexer`] — are unrepresentable
    /// outside this module.
    NonOverlap(usize),
}

impl LayerKind {
    /// Classify one layer from a raw ratio. This trusts the caller to have indexed the ratio
    /// table correctly — see the type's doc for which accessor bounds-checks it.
    pub fn from_ratio(ratio: usize) -> Self {
        match ratio {
            0 => Self::Plain,
            INDEXED_RATIO => Self::Overlap,
            r => Self::NonOverlap(r),
        }
    }

    /// The reference's `Compressor.overlap` — true iff the ratio is [`INDEXED_RATIO`].
    pub fn overlap(self) -> bool {
        match self {
            Self::Overlap => true,
            Self::Plain | Self::NonOverlap(_) => false,
        }
    }

    /// `coff = 1 + overlap`: the width multiplier on the positional table and on both
    /// compressor projections.
    ///
    /// At ratio 4 the compressor projects to `2 * head_dim` and splits it into an overlapping
    /// half and a normal half, so the table is `[4, 2*d]`; at any other ratio it is `[r, d]`.
    /// **A shape assumption that holds on one layer class breaks on the next**, which is why
    /// this is derived once here and read from [`Geom`] everywhere else.
    pub fn coff(self) -> usize {
        1 + usize::from(self.overlap())
    }

    /// The ratio, if this layer has a compressor at all — `None` for [`LayerKind::Plain`].
    ///
    /// The ONLY ratio accessor, deliberately. A companion returning a bare `usize` (0 for
    /// `Plain`) is the hazard this type was added to remove: offering both would make every
    /// future caller choose between a `0` that panics the divide and a `None` that cannot.
    /// The reference's own guard is `if self.compress_ratio:`.
    pub fn compressor_ratio(self) -> Option<usize> {
        match self {
            Self::Plain => None,
            Self::Overlap => Some(INDEXED_RATIO),
            Self::NonOverlap(r) => Some(r),
        }
    }

    /// Whether this layer carries a trained-in indexer — true only at [`INDEXED_RATIO`].
    pub fn has_indexer(self) -> bool {
        self.overlap()
    }
}

/// The tightest compressor ratio any layer class uses — what sizes shared selection-space
/// buffers and bounds the indexer's positional reach, since one buffer serves every class.
///
/// Read through [`LayerKind`] rather than spelled, so a change to which ratio carries an
/// indexer lands here — and only here: three call sites each spelling this read carried
/// the same comment making that promise, which three copies cannot keep (review 2026-08-16).
pub fn tightest_ratio() -> usize {
    LayerKind::Overlap.compressor_ratio().unwrap_or(1)
}

/// Which quantization a compressor finishes with — the reference's `rotate` flag, which is
/// the ONLY thing that differs between the attention compressor and the indexer's nested one.
///
/// An enum rather than a `bool`, and a FIELD of [`Geom`] rather than an argument beside it,
/// because the two are a different *algorithm* over an identical *shape*. Both arms accept
/// every geometry a `Geom` can hold, so nothing downstream would reject the wrong one:
/// block-64 e4m3 over a prefix where a Hadamard spread plus fp4 over the whole row was due is
/// finite, plausible, and wrong. Making it a field means the choice is made by whichever
/// constructor ran and cannot be made again at the launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantize {
    /// `rotate = false` — block-64 e4m3 over dims `[0, d - rd)` only, leaving the rotary tail
    /// in bf16 to match how the checkpoint was trained.
    PartialFp8,
    /// `rotate = true` — the Hadamard spread then fp4 over the WHOLE row, rotary tail
    /// included. Takes no partial extent at all, which is the other half of the same trap.
    HadamardFp4,
}

/// One compressor's geometry **and the finish it owes**.
///
/// Built from a [`LayerKind`], so [`LayerKind::Plain`] — which has no compressor object in
/// the reference at all — cannot produce one.
///
/// **This module is the sole producer of [`CompGeom`]**, which is the rule `rivoli-backend`'s
/// `abi` states in the other direction: it owns the `repr(C)` layout and a compile-time
/// assert on it, and it deliberately owns no constructor, because the derivation
/// (`coff` from overlap, `cd` and `ents` from `coff`) is semantic and belongs where the
/// layer class is known. The kernel's own `compress_guard` catches a REORDER of the six
/// integers at run time and the layout assert catches a field being added or resized; what
/// neither can catch is a `coff` that went stale, and one derivation site is the answer to
/// that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geom {
    abi: CompGeom,
    quant: Quantize,
}

impl Geom {
    /// The **attention** compressor's geometry — the partial block-64 finish.
    ///
    /// **Named `attention`, not `new`, and that name is the guard.** The other compressor on
    /// a ratio-4 layer is the indexer's nested one, whose geometry is identical in shape and
    /// whose algorithm is not; a `Geom` built by the wrong constructor passes every dimension
    /// check there is.
    ///
    /// `d` is the *compressor's* `head_dim` — the attention's for this one, the much narrower
    /// `index_head_dim` for [`Geom::indexer`]. They are different geometries on the SAME
    /// layer, and taking one for the other still "works".
    ///
    /// `None` for [`LayerKind::Plain`]: there is no geometry to describe and every path below
    /// would divide by zero.
    ///
    /// Only the ratio is validated here, by the [`LayerKind`] that carries it. `d`,
    /// `rope_head_dim` and `norm_eps` come from the config, so a bad one is a bad checkpoint
    /// and is caught at the ABI wall where every launcher sees it. That split is deliberate
    /// rather than an omission — but it does mean a `Geom` can exist that no launcher will
    /// accept, and the error then names a guard code and not a field.
    pub fn attention(
        kind: LayerKind,
        d: usize,
        rope_head_dim: usize,
        norm_eps: f32,
    ) -> Option<Self> {
        // The ONE derivation of `cd`/`ents`: `Geom::indexer` refines what this returns rather
        // than repeating it, because two copies of the arithmetic are two places for a `coff`
        // to go stale.
        let ratio = kind.compressor_ratio()?;
        let coff = kind.coff();
        Some(Self {
            abi: CompGeom {
                ratio: ratio as i32,
                coff: coff as i32,
                d: d as i32,
                cd: (coff * d) as i32,
                ents: (coff * ratio) as i32,
                rd: rope_head_dim as i32,
                eps: norm_eps,
            },
            quant: Quantize::PartialFp8,
        })
    }

    /// The **indexer's** compressor geometry — the Hadamard-plus-fp4 finish.
    ///
    /// `None` unless the layer [`LayerKind::has_indexer`], which is stricter than
    /// [`Geom::attention`] accepts: an indexer exists only at [`INDEXED_RATIO`], so every
    /// other ratio is unrepresentable here rather than merely undocumented.
    ///
    /// Refining `attention`'s result is sound because [`Quantize`] is an input to none of the
    /// derived integers — and that is not left to this comment: it is what makes
    /// `a.abi() == i.abi()` for this pair a checkable claim rather than a hope.
    pub fn indexer(kind: LayerKind, d: usize, rope_head_dim: usize, norm_eps: f32) -> Option<Self> {
        // `has_indexer`, not `compressor_ratio().is_some()`: the question is whether the
        // layer HAS an indexer, so routing it through the accessor that answers exactly that
        // keeps a future change to which ratios carry one in a single place. The `?` below
        // cannot fire — `has_indexer()` implies a ratio `compressor_ratio()` answers `Some`
        // for — and is spelled rather than unwrapped because a total expression is cheaper
        // than a panic nobody could act on.
        if !kind.has_indexer() {
            return None;
        }
        Some(Self {
            quant: Quantize::HadamardFp4,
            ..Self::attention(kind, d, rope_head_dim, norm_eps)?
        })
    }

    /// The `repr(C)` half, for the launchers. Hands out a shared reference to an
    /// all-private-field value, so a caller across the ABI wall can pass one and cannot build
    /// or mutate one.
    pub fn abi(&self) -> &CompGeom {
        &self.abi
    }

    /// Which finish this geometry owes. See [`Quantize`].
    pub fn quantize(self) -> Quantize {
        self.quant
    }

    /// `compress_ratio`. Public because the launchers' safety contracts are stated in it —
    /// the positional table is `ratio * cd`, and a caller that cannot read the field cannot
    /// check the contract it is being asked to uphold.
    pub fn ratio(self) -> usize {
        self.abi.ratio as usize
    }

    /// This compressor's `head_dim` — the width of ONE pooled block. Not [`Geom::cd`], which
    /// is twice this on an overlapping layer.
    pub fn d(self) -> usize {
        self.abi.d as usize
    }

    /// `coff * d` — the width both projections produce, and the positional table's row
    /// stride.
    pub fn cd(self) -> usize {
        self.abi.cd as usize
    }

    /// Only the LAST this-many dims of a pooled row are rotated; the first `d - rd` are what
    /// the partial finish covers.
    pub fn rd(self) -> usize {
        self.abi.rd as usize
    }

    /// `coff * ratio` — entries in one pooling window, and the row count of both state
    /// buffers.
    pub fn ents(self) -> usize {
        self.abi.ents as usize
    }

    /// Elements in each pooling state buffer: `[ents, cd]`.
    pub fn state_len(self) -> usize {
        self.ents() * self.cd()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

    use super::*;

    /// The classification's whole point: the three accessors that can disagree never do,
    /// whichever ratio produced the kind.
    #[test]
    fn a_layer_kinds_ratio_overlap_and_indexer_answers_cannot_disagree() {
        for r in [0usize, 1, 2, 4, 8, 128] {
            let k = LayerKind::from_ratio(r);
            assert_eq!(k.compressor_ratio(), (r != 0).then_some(r));
            assert_eq!(k.overlap(), r == INDEXED_RATIO);
            assert_eq!(k.has_indexer(), k.overlap());
            assert_eq!(k.coff(), 1 + usize::from(r == INDEXED_RATIO));
        }
    }

    /// Two geometries on ONE layer, differing only in the finish and the width — which is the
    /// pairing that has no runtime check anywhere downstream.
    #[test]
    fn the_indexers_geom_differs_from_the_attentions_only_in_its_finish_at_equal_widths() {
        let k = LayerKind::from_ratio(4);
        let a = Geom::attention(k, 128, 64, 1e-6).expect("ratio 4 has a compressor");
        let i = Geom::indexer(k, 128, 64, 1e-6).expect("ratio 4 has an indexer");
        assert_eq!(a.abi(), i.abi(), "the ABI half is the SHAPE and must match");
        assert_eq!(a.quantize(), Quantize::PartialFp8);
        assert_eq!(i.quantize(), Quantize::HadamardFp4);
        // And the derivation: overlap doubles the projected width and the window's entries.
        assert_eq!((a.d(), a.cd(), a.ents()), (128, 256, 8));
    }

    /// The two live attention geometries disagree on both derived fields in OPPOSITE directions —
    /// the shape trap between ratio 4 and ratio 128 stated as an inequality rather than as prose.
    #[test]
    fn the_two_attention_geometries_differ_in_opposite_directions() {
        let g4 = Geom::attention(LayerKind::Overlap, 512, 64, 1e-6).expect("ratio 4");
        let g128 = Geom::attention(LayerKind::NonOverlap(128), 512, 64, 1e-6).expect("ratio 128");
        assert_eq!((g4.cd(), g4.ents(), g4.state_len()), (1024, 8, 8192));
        assert_eq!(
            (g128.cd(), g128.ents(), g128.state_len()),
            (512, 128, 65536)
        );
        assert!(
            g4.cd() > g128.cd() && g4.ents() < g128.ents(),
            "ratio 128 HALVES the projection width and multiplies the window — a loader that \
             inferred one from the other would be right on exactly one of the two layers"
        );
        // Both owe the PARTIAL fp8 finish, which is what separates them from the indexer's
        // nested compressor at the identical dimensions.
        for g in [g4, g128] {
            assert_eq!(g.quantize(), Quantize::PartialFp8);
        }
    }

    /// Neither constructor may produce a geometry for a layer that has no such compressor —
    /// the states this type exists to make unrepresentable.
    #[test]
    fn a_plain_layer_has_no_compressor_and_only_ratio_four_has_an_indexer() {
        assert!(Geom::attention(LayerKind::from_ratio(0), 512, 64, 1e-6).is_none());
        assert!(Geom::indexer(LayerKind::from_ratio(0), 128, 64, 1e-6).is_none());
        assert!(Geom::indexer(LayerKind::from_ratio(128), 128, 64, 1e-6).is_none());
        assert!(Geom::attention(LayerKind::from_ratio(128), 512, 64, 1e-6).is_some());
    }
}
