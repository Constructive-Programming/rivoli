//! The sublayer's launches.

use super::super::geometry::Dims;
use super::super::project::project;
use super::super::weights::LinearPin;
use crate::device::DeviceBuf;
use crate::kda::{self, KdaGeom, KdaProjected, KdaScratch, KdaStep};
use crate::recurrent_carry::{Carry, RowCarry};
use anyhow::{Result, ensure};
use std::ops::{Deref, DerefMut};

/// The rows one call carries.
#[derive(Clone, Copy)]
pub struct LinearRows {
    /// `[n][hidden]`, the normed input; only read.
    pub x: *const f32,
    pub n: usize,
    /// `[n][hidden]`.
    pub out: *mut f32,
}

/// Buffers reused across the linear layers.
pub struct LinearScratch {
    geom: KdaGeom,
    /// `[n][q | k | v | b]`.
    qkvb: DeviceBuf,
    /// `[n][head_dim]`, between a gate's two matrices.
    mid: DeviceBuf,
    /// `[n][channels]`.
    forget: DeviceBuf,
    /// `[n][channels]`.
    gate: DeviceBuf,
    kda: KdaScratch,
}

impl LinearScratch {
    pub fn new(d: &Dims) -> Result<Self> {
        let geom = d.linear;
        let tile = |width| DeviceBuf::new(d.rows * width * size_of::<f32>());
        Ok(Self {
            geom,
            qkvb: tile(3 * geom.channels() + geom.heads)?,
            mid: tile(geom.head_dim)?,
            forget: tile(geom.channels())?,
            gate: tile(geom.channels())?,
            kda: KdaScratch::new(&geom, d.rows)?,
        })
    }

    /// Device bytes held, which [`super::scratch_bytes`] predicts.
    pub fn bytes(&self) -> usize {
        let own = [&self.qkvb, &self.mid, &self.forget, &self.gate];
        own.iter().map(|b| b.len()).sum::<usize>() + self.kda.bytes()
    }
}

/// One layer's recurrent state and convolution windows; [`RowCarry`] resets and steps it.
pub struct LinearState(RowCarry<Carry>);

impl LinearState {
    /// A zeroed carry; `rollback` also holds the saved copy a cut step restarts from.
    pub fn new(d: &Dims, rollback: bool) -> Result<Self> {
        let g = &d.linear;
        RowCarry::zeroed(g.state_bytes(), g.window_bytes(), rollback).map(Self)
    }
}

impl Deref for LinearState {
    type Target = RowCarry<Carry>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for LinearState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// The widths the scratch was sized for, confronted with the matrices that write into it.
fn confront(pin: &LinearPin, g: &KdaGeom) -> Result<()> {
    let (ch, rank) = (g.channels(), g.head_dim);
    let have = [
        pin.qkvb.o_dim,
        pin.forget[0].o_dim,
        pin.forget[1].o_dim,
        pin.gate[0].o_dim,
        pin.gate[1].o_dim,
    ];
    let want = [3 * ch + g.heads, rank, ch, rank, ch];
    ensure!(
        have == want && pin.out.i_dim == ch,
        "linear attention matrices of {have:?} rows and an output over {}, not {want:?} and {ch}",
        pin.out.i_dim
    );
    Ok(())
}

/// The sublayer over `rows.n` consecutive tokens: `state` moves over them.
///
/// The first party's bf16 run rounds every linear's output, and so does this. It also rounds the
/// convolved q, k, v and the recurrence's and head norm's outputs, which live inside the chain
/// and stay f32 here.
///
/// # Safety
/// `pin`'s weights are live, `rows.x` holds `n` rows of `hidden` live f32 and `rows.out` as many
/// writable, the two apart.
pub unsafe fn forward(
    pin: &LinearPin,
    state: &mut LinearState,
    sc: &mut LinearScratch,
    rows: LinearRows,
) -> Result<()> {
    let LinearRows { x, n, out } = rows;
    let geom = sc.geom;
    let room = sc.forget.len() / (geom.channels() * size_of::<f32>());
    ensure!(
        (1..=room).contains(&n),
        "{n} rows in a linear attention scratch of {room}"
    );
    confront(pin, &geom)?;
    // SAFETY: the caller's contract; every scratch buffer holds `n <= room` rows of the widths
    // just confronted, and the launches are ordered on the null stream.
    unsafe {
        let x = x.cast();
        project(x, pin.qkvb, sc.qkvb.ptr_mut(), n)?;
        for (pair, to) in [(pin.forget, &mut sc.forget), (pin.gate, &mut sc.gate)] {
            project(x, pair[0], sc.mid.ptr_mut(), n)?;
            project(sc.mid.ptr(), pair[1], to.ptr_mut(), n)?;
        }
        let (ch, qkvb) = (geom.channels(), sc.qkvb.ptr().cast::<f32>());
        let stride = 3 * ch + geom.heads;
        let step = KdaStep {
            geom,
            w: pin.chain,
            x: KdaProjected {
                qkv: [0, 1, 2].map(|part| qkvb.add(part * ch)),
                qkv_stride: stride,
                decay: sc.forget.ptr().cast(),
                beta: qkvb.add(3 * ch),
                beta_stride: stride,
                gate: sc.gate.ptr().cast(),
            },
        };
        let kda = &mut sc.kda;
        state.run(n, |carry, rows| kda::advance(&step, rows, carry, kda))?;
        kda::gated_norm(&step, n, kda)?;
        project(kda.normed(), pin.out, out.cast(), n)
    }
}
