//! The sublayer's launches.

use super::super::geometry::Dims;
use super::super::project::project;
use super::super::weights::LinearPin;
use crate::device::DeviceBuf;
use crate::kda::{self, KdaGeom, KdaProjected, KdaScratch, KdaStep};
use crate::recurrent_carry::{Carry, RowCarry};
use anyhow::{Context as _, Result, ensure};
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::memcpy_dtod_async;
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
pub struct LinearState {
    carry: RowCarry<Carry>,
    /// The normed inputs of the last step's rows from the second on, for [`rollback`].
    replay: Option<DeviceBuf>,
    /// Rows `replay` holds of the last step.
    held: usize,
}

impl LinearState {
    /// A zeroed carry; `rollback` also holds the saved copy a cut step restarts from and the
    /// inputs it replays.
    pub fn new(d: &Dims, rollback: bool) -> Result<Self> {
        let g = &d.linear;
        let replay = rollback.then(|| DeviceBuf::new(super::replay_bytes(d)));
        Ok(Self {
            carry: RowCarry::zeroed(g.state_bytes(), g.window_bytes(), rollback)?,
            replay: replay.transpose()?,
            held: 0,
        })
    }

    /// Keep a copy of the inputs a rollback of this step may replay. A step too long to be a
    /// verified one keeps none, and [`rollback`] refuses to replay it.
    ///
    /// # Safety
    /// [`forward`]'s, for `rows.x`.
    unsafe fn hold(&mut self, LinearRows { x, n, .. }: LinearRows, hidden: usize) -> Result<()> {
        self.held = 0;
        let (Some(to), middle) = (&mut self.replay, n.saturating_sub(2)) else {
            return Ok(());
        };
        if (1..=super::REPLAY_ROWS).contains(&middle) {
            let bytes = middle * hidden * size_of::<f32>();
            // SAFETY: rows 1 .. n - 1 of the caller's `n`, into room for `REPLAY_ROWS`.
            unsafe { memcpy_dtod_async(to.ptr_mut(), x.add(hidden).cast(), bytes, NULL_STREAM)? };
            self.held = middle;
        }
        Ok(())
    }
}

impl Deref for LinearState {
    type Target = RowCarry<Carry>;

    fn deref(&self) -> &Self::Target {
        &self.carry
    }
}

impl DerefMut for LinearState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.carry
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

/// `n` normed rows at `x` through every projection the chain reads, left in `sc`.
///
/// # Safety
/// [`forward`]'s, for its `pin` and `rows.x`.
unsafe fn project_in(
    pin: &LinearPin,
    sc: &mut LinearScratch,
    (x, n): (*const f32, usize),
) -> Result<KdaStep> {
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
    }
    let (ch, qkvb) = (geom.channels(), sc.qkvb.ptr().cast::<f32>());
    let stride = 3 * ch + geom.heads;
    Ok(KdaStep {
        geom,
        w: pin.chain,
        x: KdaProjected {
            qkv: [0, 1, 2].map(|part| qkvb.wrapping_add(part * ch)),
            qkv_stride: stride,
            decay: sc.forget.ptr().cast(),
            beta: qkvb.wrapping_add(3 * ch),
            beta_stride: stride,
            gate: sc.gate.ptr().cast(),
        },
    })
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
    // SAFETY: the caller's contract, and `project_in` bounds `n` by the scratch.
    unsafe {
        let step = project_in(pin, sc, (x, n))?;
        state.hold(rows, pin.qkvb.i_dim)?;
        let kda = &mut sc.kda;
        state.run(n, |carry, rows| kda::advance(&step, rows, carry, kda))?;
        kda::gated_norm(&step, n, kda)?;
        project(kda.normed(), pin.out, out.cast(), n)
    }
}

/// Leave `state` as the first `kept` of the last [`forward`]'s rows leave it, by running the kept
/// rows after the first again from the saved carry.
///
/// # Safety
/// `pin` is that call's, its weights live.
pub unsafe fn rollback(
    pin: &LinearPin,
    state: &mut LinearState,
    sc: &mut LinearScratch,
    kept: usize,
) -> Result<()> {
    let (replay, held) = (state.replay.as_ref().map(DeviceBuf::ptr), state.held);
    state.carry.keep(kept, |carry, rows| {
        let n = rows.len();
        let x = replay.filter(|_| n <= held);
        let x = x.context("a linear attention rollback over rows whose inputs were not kept")?;
        // SAFETY: the caller's contract; `x` holds `held >= n` rows, the first of them row 1.
        unsafe {
            let step = project_in(pin, sc, (x.cast(), n))?;
            kda::advance(&step, 0..n, carry, &mut sc.kda)
        }
    })
}
