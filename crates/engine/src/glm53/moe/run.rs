//! The launches of the feed-forward half, over `n` consecutive rows.
//!
//! **Fetch under compute.** The router's logits come back through a tap, so the shared expert runs
//! while the host picks experts and submits their reads. [`crate::moe_table::stream`] then computes
//! what is resident while the rest loads, and says why no slot is evicted under a launch.
//!
//! **Raw slots or records.** Over a packed copy the pool's slots hold compressed records
//! ([`Held::Records`]). A table launch multiplies straight from them; a tile's kernel reads raw
//! matrices, so each expert's record is first unpacked into the one scratch slot. The schedule and
//! the bits are the same.
//!
//! **Before the router.** [`MoeScratch::score`] and [`MoeScratch::read_ahead`] are the first half of
//! a pass over rows that only stand for its input. They start reads and publish nothing.
//!
//! **Why the unpack slot is never stale or torn.** Only a tile uses it, and the unpack, its
//! expert's launches and the next expert's unpack are all on the null stream in that order. The
//! missing picks' stream never touches it, and no submit writes it: it is scratch, not a pool slot.

use super::{Held, MLP_ROWS, MoeExtents, Routes, TABLE_PICKS};
use crate::device::DeviceBuf;
use crate::glm53::geometry::{Dims, FP8_BLOCK};
use crate::glm53::pin::expert_record;
use crate::glm53::weights::MoePin;
use crate::moe_shared::SharedMlp;
use crate::moe_table::arith::{DeviceRows, expert_quantise};
use crate::moe_table::decode::{RankFold, RouterTap, TapShape};
use crate::moe_table::stream::{ExpertStream, Source, TableIo, expert_mlp};
use crate::moe_table::tile::ExpertTile;
use crate::moe_table::{ExpertRows, group_by_expert};
use crate::resident::{Fp8Mlp, bproj_rows};
use crate::routed::{ExpertSlot, MAX_BATCH, RoutedPool, slot_at};
use crate::v4::engine::Fp8Bf16Gemv;
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::RoutedFmt;
use rivoli_artifact::quant::ExpertArith;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{FP8_TABLE_MAX, memcpy_dtod_async};
use rivoli_core::routing::extend_union;

const _: () = assert!(TABLE_PICKS <= MAX_BATCH && 2 * TABLE_PICKS <= FP8_TABLE_MAX);

/// The rows of one pass: `x`, `[n][hidden]`, is only read; `out`, `[n][hidden]`, only written.
#[derive(Clone, Copy)]
pub struct Rows {
    pub x: *const f32,
    pub n: usize,
    pub out: *mut f32,
}

/// The buffers of the feed-forward half, one set for every layer.
pub struct MoeScratch {
    d: Dims,
    arith: ExpertArith,
    xq: DeviceBuf,
    logits: DeviceBuf,
    shared: DeviceBuf,
    ranks: DeviceBuf,
    gathered: DeviceBuf,
    gate: DeviceBuf,
    up: DeviceBuf,
    table_inner: DeviceBuf,
    down: DeviceBuf,
    /// Over a pool of records, the raw slot a tile's expert is unpacked into; `None` over raw slots.
    unpacked: Option<DeviceBuf>,
    tap: RouterTap,
    stream: ExpertStream,
    routes: Routes,
    groups: Vec<ExpertRows>,
}

impl MoeScratch {
    /// The buffers over a pool whose slots hold `held`.
    pub fn new(d: &Dims, held: Held) -> Result<Self> {
        let e = MoeExtents::new(d, held);
        let f32s = |n: usize| DeviceBuf::new(n * size_of::<f32>());
        let picks = d.rows * d.moe.top_k;
        Ok(Self {
            d: *d,
            arith: ExpertArith::AmaxClamped {
                limit: d.swiglu_limit,
            },
            xq: f32s(e.xq)?,
            logits: f32s(e.logits)?,
            shared: f32s(e.shared)?,
            ranks: f32s(e.ranks)?,
            gathered: f32s(e.gathered)?,
            gate: f32s(e.inner)?,
            up: f32s(e.inner)?,
            table_inner: f32s(e.table_inner)?,
            down: f32s(e.down)?,
            unpacked: match held {
                Held::Raw => None,
                Held::Records => Some(f32s(e.unpacked)?),
            },
            tap: RouterTap::new(TapShape {
                logits: e.logits,
                // One row for every layer: a pass publishes after its tap has landed, when the
                // fold that read the last weights has retired.
                layers: 1,
                weights: picks,
            })?,
            stream: ExpertStream::new(picks)?,
            routes: Routes::new(d.moe),
            groups: vec![Vec::new(); d.moe.experts],
        })
    }

    /// Device bytes held, what [`MoeExtents::bytes`] computes.
    pub fn device_bytes(&self) -> usize {
        let rows = [&self.xq, &self.logits, &self.shared, &self.ranks];
        let tiles = [&self.gathered, &self.gate, &self.up, &self.table_inner];
        let all = rows.into_iter().chain(tiles).chain([&self.down]);
        let all = all.chain(&self.unpacked);
        all.map(DeviceBuf::len).sum()
    }

    /// A dense layer's mlp.
    ///
    /// # Safety
    /// `rows` names live device memory of its shapes, `out` apart from `x`, and `w` is resident,
    /// all until the null stream has run this.
    pub unsafe fn dense(&mut self, w: Fp8Mlp, rows: Rows) -> Result<()> {
        // SAFETY: the caller's contract.
        unsafe {
            self.quantise(rows)?;
            self.mlp(w, rows.n, rows.out)
        }
    }

    /// The routed mixture of `layer`: the shared expert plus every row's picks.
    ///
    /// # Safety
    /// [`Self::dense`]'s for `rows` and `pin`; `pool` holds this model's experts, and only this
    /// function launches on its slots.
    ///
    /// A pool that does not hold what the scratch was built for is refused.
    pub unsafe fn forward(
        &mut self,
        (pin, layer): (&MoePin, usize),
        pool: &mut RoutedPool,
        rows: Rows,
    ) -> Result<()> {
        ensure!(
            pool.is_fused_rans() == self.unpacked.is_some(),
            "the pool and the scratch disagree on whether a slot holds a record"
        );
        let n = rows.n;
        // SAFETY: the caller's contract, and buffers of `d.rows >= n` rows (`quantise` checks). The
        // router reads `x` itself; what the experts read is a copy.
        unsafe {
            self.quantise(rows)?;
            self.score(pin, rows)?;
            let shared = self.shared.ptr_mut().cast();
            self.mlp(pin.shared, n, shared)?;
        }
        self.route((&pin.bias, layer), pool, n)?;
        let weights = self.tap.publish(0, &self.routes.weights);
        let mut union = Vec::with_capacity(TABLE_PICKS);
        if self.routes.experts.len() <= TABLE_PICKS {
            extend_union(&mut union, self.routes.experts.iter().copied());
        }
        let one_table = (1..=pool.max_batch()).contains(&union.len());
        let io = self.table_io();
        // SAFETY: as above; `ranks` is whichever buffer now holds every pick at its rank.
        unsafe {
            let ranks = match one_table {
                false => self.tile(pool, layer)?,
                true => {
                    let src = source(&self.routes, pool, layer);
                    let picks = (&self.routes.experts[..], &union[..]);
                    match &self.unpacked {
                        None => self.stream.table(src, picks, (io, expert_mlp))?,
                        Some(_) => self.stream.table(src, picks, (io, expert_record))?,
                    }
                }
            };
            let fold = RankFold {
                shared: self.shared.ptr().cast(),
                ranks,
                weights,
                out: rows.out,
            };
            fold.launch(n, (self.d.hidden, self.d.moe.top_k))
        }
    }

    /// Queue the router over `rows.x` and the copy of its logits to the host.
    ///
    /// # Safety
    /// `rows.x` heads `rows.n <= d.rows` live rows and the router is resident, until the null
    /// stream has run this; the logits before have been read.
    pub unsafe fn score(&mut self, pin: &MoePin, rows: Rows) -> Result<()> {
        let logits = self.logits.ptr_mut();
        let read = rows.n * self.d.moe.experts * size_of::<f32>();
        // SAFETY: the caller's contract; `logits` holds `d.rows` rows.
        unsafe {
            bproj_rows(rows.x.cast(), pin.router, logits, rows.n)?;
            self.tap.fetch(logits.cast_const(), read)
        }
    }

    /// Start reads for the experts that lead the `n` rows last [scored](Self::score) and are not
    /// resident.
    pub fn read_ahead(
        &mut self,
        (pin, layer): (&MoePin, usize),
        pool: &mut RoutedPool,
        n: usize,
    ) -> Result<()> {
        let mut guess = Vec::with_capacity(TABLE_PICKS);
        for logits in logit_rows(&self.tap, self.d.moe.experts, n)? {
            extend_union(&mut guess, self.routes.lead(logits, &pin.bias)?);
        }
        pool.read_ahead((layer, &guess), None)
    }

    /// `xq`, the rows every fp8 matrix reads: a copy of `x`, rounded to bf16 and quantised.
    ///
    /// # Safety
    /// [`Self::dense`]'s.
    unsafe fn quantise(&mut self, rows: Rows) -> Result<()> {
        let (n, hidden) = (rows.n, self.d.hidden);
        ensure!(
            (1..=self.d.rows).contains(&n),
            "a pass of {n} rows outside 1..={}",
            self.d.rows
        );
        let buf = self.xq.ptr_mut();
        let copy = DeviceRows::fp8(buf, [n, hidden]);
        // SAFETY: `xq` holds `d.rows >= n` rows; `x` is the caller's.
        unsafe {
            memcpy_dtod_async(
                buf,
                rows.x.cast(),
                n * hidden * size_of::<f32>(),
                NULL_STREAM,
            )?;
            expert_quantise(self.arith, copy)
        }
    }

    /// A resident mlp over the first `n` rows of `xq`.
    ///
    /// # Safety
    /// `w` is resident and `out` holds `n` live rows, until the null stream has run this.
    unsafe fn mlp(&mut self, w: Fp8Mlp, n: usize, out: *mut f32) -> Result<()> {
        let hidden = self.d.hidden;
        ensure!(
            MLP_ROWS.min(n) * w.gate.o_dim * size_of::<f32>() <= self.gate.len(),
            "an mlp {} wide over the scratch's width",
            w.gate.o_dim
        );
        for t in (0..n).step_by(MLP_ROWS) {
            let x = self.xq.ptr().cast::<f32>().wrapping_add(t * hidden);
            let call = SharedMlp {
                from_xq: Fp8Bf16Gemv::on_null(x, (MLP_ROWS.min(n - t), hidden), FP8_BLOCK),
                inter: w.gate.o_dim,
                arith: self.arith,
                g: self.gate.ptr_mut().cast(),
                u: self.up.ptr_mut().cast(),
                out: out.wrapping_add(t * hidden),
            };
            // SAFETY: rows `t..` of `xq` and `out`; `gate` and `up` hold `MLP_ROWS` of the wider
            // inner width, and one stream orders their reuse.
            unsafe { call.run(w)? };
        }
        Ok(())
    }

    /// Wait for the router and route every row.
    fn route(
        &mut self,
        (bias, layer): (&[f32], usize),
        pool: &mut RoutedPool,
        n: usize,
    ) -> Result<()> {
        self.routes.clear();
        for logits in logit_rows(&self.tap, self.d.moe.experts, n)? {
            self.routes
                .push(logits, bias)
                .with_context(|| format!("layer {layer}"))?;
            pool.record_candidates(self.routes.choice());
        }
        Ok(())
    }

    /// The buffers of a step's table launches.
    fn table_io(&mut self) -> TableIo {
        TableIo {
            x: self.xq.ptr().cast(),
            inner: self.table_inner.ptr_mut(),
            down: self.down.ptr_mut(),
            ranks: self.ranks.ptr_mut().cast(),
            dims: (self.d.hidden, self.d.moe.inter),
            top_k: self.d.moe.top_k,
            arith: self.arith,
        }
    }

    /// Every pick expert by expert, in pool batches. Returns the picks at their ranks.
    ///
    /// # Safety
    /// `xq` is quantised and has landed; no launch still reads a slot the submits may evict
    /// ([`crate::moe_table::stream`]).
    unsafe fn tile(&mut self, pool: &mut RoutedPool, layer: usize) -> Result<*const f32> {
        let (hidden, inter, top_k) = (self.d.hidden, self.d.moe.inter, self.d.moe.top_k);
        let ids = self.routes.experts.iter().map(|&e| e as i32);
        group_by_expert(ids, top_k, &mut self.groups)?;
        let (experts, pairs) = self.stream.publish_groups(&self.groups);
        let arith = self.arith;
        let scratch = self.unpacked.as_mut().map(|b| b.ptr_mut());
        let tile = ExpertTile {
            x: self.xq.ptr().cast(),
            pairs: self.stream.pairs_at(0),
            sel_x: self.gathered.ptr_mut().cast(),
            gate: self.gate.ptr_mut().cast(),
            up: self.up.ptr_mut().cast(),
            down: self.down.ptr_mut().cast(),
            ranks: self.ranks.ptr_mut().cast(),
            hidden,
            top_k,
        };
        // SAFETY: this function's contract. A slot stays until the null stream has run its
        // launches; every buffer holds `MLP_ROWS` rows of its width, and the null stream orders
        // their reuse.
        let mut run = |i: usize, slot: ExpertSlot| unsafe {
            let w = raw(slot, scratch, (hidden, inter))?;
            for at in pairs[i].clone().step_by(MLP_ROWS) {
                let (tile, n) = (tile.group(at), MLP_ROWS.min(pairs[i].end - at));
                tile.gather(n)?;
                tile.run(arith, w, n)?;
            }
            Ok(())
        };
        let src = source(&self.routes, pool, layer);
        // SAFETY: this function's contract, and `run` launches on the null stream alone.
        unsafe { self.stream.walk(src, &experts, &mut run)? };
        Ok(self.ranks.ptr().cast())
    }
}

/// `layer`'s experts in `pool`, for the pass `routes` holds.
fn source<'a>(routes: &'a Routes, pool: &'a mut RoutedPool, layer: usize) -> Source<'a> {
    Source {
        pool,
        layer,
        choice: routes.choice(),
        next: &[],
    }
}

/// The first `n` rows of the `experts` logits last copied to the host, once they have landed.
fn logit_rows(tap: &RouterTap, experts: usize, n: usize) -> Result<impl Iterator<Item = &[u8]>> {
    let row = experts * size_of::<f32>();
    Ok(tap.wait()?.chunks_exact(row).take(n))
}

/// The expert in `slot` as the matrices a tile reads: the slot's own, or its record unpacked into
/// `scratch`, where it stays until the next call.
///
/// # Safety
/// `slot` stays until the null stream has run this, behind its bytes' landing, and `scratch` is a
/// raw slot of this format.
unsafe fn raw(
    slot: ExpertSlot,
    scratch: Option<*mut u8>,
    (hidden, inter): (usize, usize),
) -> Result<Fp8Mlp> {
    let Some(to) = scratch else {
        return Ok(expert_mlp(slot, hidden, inter));
    };
    let runs = RoutedFmt::Fp8.slot_offsets(hidden, inter);
    // SAFETY: the caller's contract: every run lies inside the scratch slot.
    unsafe {
        expert_record(slot, hidden, inter).unpack(to, runs)?;
        Ok(expert_mlp(slot_at(to, &runs), hidden, inter))
    }
}
