//! **DFlash / DFlash2 speculative decode for Muse Glimmer** — the drafter's state, the
//! batched target verify, and the greedy acceptance rule.
//!
//! # The shape of one step
//!
//! The decode loop hands this module the token it just emitted (`cur`, sitting at position
//! `pos` and NOT yet fed through the target) and asks for the next one. One step:
//!
//! 1. **Draft** `block_size - 1` tokens from the drafter, anchored on `cur`. The drafter's
//!    cache already holds every committed position below `pos` ([`SpecState::ingest_capture`]
//!    put them there), so the anchor's raw embedding is the whole of what it needs about
//!    `cur` — the reference's own contract (`old:`/`dflash_model.py`).
//! 2. **Verify** `[cur, draft…]` against the target in ONE batched pass
//!    ([`GlimmerEngine::verify_block`]): every projection is an eight-row launch, every norm,
//!    RoPE, cache write and attend is the single-row kernel at its own absolute position, so
//!    row `r`'s logits are bit-identical to an autoregressive step at `pos + r`.
//! 3. **Accept** greedily: the longest prefix of drafts that equals the target's own next
//!    tokens, plus the target's token after the last accepted draft (the bonus). `accepted ==
//!    0` degenerates to exactly the autoregressive step — one target token, then the same
//!    `cur` offered next iteration.
//! 4. **Ingest** the `accepted + 1` committed rows' captured hidden states into the drafter,
//!    in `block_size` slices, so its cache now ends at the new position.
//!
//! # Why the drafter may live on the secondary card, and why the head copy does
//!
//! The RX 5700 is the design point: an fp8 DFlash2 drafter is 3.10 GB and the target's
//! `lm_head` is 2.68 GB, so the two together fit in 7.5 GiB while the drafter alone (bf16,
//! 5.54 GB) leaves no room for the head. [`plan_device`] decides with the artifact's exact
//! slab capacity ([`super::drafter::footprint`]) plus the head's bytes against the card's
//! usable free memory: both fit → the drafter goes there and [`SpecState`] uploads a head
//! copy beside it; otherwise the drafter falls back to the primary and shares the pin's own
//! head, which costs no VRAM at all.
//!
//! **`--mtp` suppresses Option 2's tail offload** (`GlimmerPinCfg::mtp`), so the target's 52
//! layers and `lm_head` are all on the primary when this module opens. The card is untouched
//! when [`plan_device`] probes it, which is what makes the "both fit" test the real one.
//!
//! # Why the verify is lossless
//!
//! Acceptance compares the target's argmax with the draft token at the SAME absolute
//! position, and the target's row `r` is computed by the same launches the decode loop runs:
//! `proj_rows` uses the four-row GEMV whose per-row output is bit-identical to four one-row
//! GEMVs, and everything else is already one row at a time. So a draft that is accepted is a
//! token the autoregressive loop would have produced, and a rejected suffix is simply
//! overwritten on the next pass (both cache kinds index by absolute position, so advancing
//! `pos` past the accepted rows is all the rollback needed).

use super::drafter::{DraftIo, GlimmerDrafter, footprint};
use super::engine::GlimmerEngine;
use super::geometry::PREFILL_CHUNK;
use super::layer::{Batch, Handles, LayerWork, check_pick, proj_rows};
use super::pin::{Bf16Weight, GlimmerPin, ProjPin, scratch};
use crate::device::DeviceBuf;
use crate::seam::Emit;
use crate::secondary::{PeerStage, SecondaryBuf, SecondaryTier, budget_of, probe_secondary};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::glimmer_config::{GlimmerTextConfig, LayerKind};
use rivoli_backend::{
    DeviceId, NULL_STREAM, device_sync, device_sync_on, launch_argmax, launch_logit_softcap,
    launch_rmsnorm_single,
};

/// Slack over the head's exact bytes for the secondary tier's 256-byte placement alignment
/// (one placement, at most 255 bytes) and the driver's own bookkeeping.
const HEAD_SLACK: usize = 1 << 20;

/// The verify-block width one speculative step runs: **eight rows, so every projection is ONE
/// `_r8` weight read**. The drafter's artifact `block_size` is 16, and a 16-row verify through
/// `_r4` launches read the target's 25.8 GB of weights FOUR times per step (measured
/// 2026-12-05: 835 ms/step, 6.7 tok/s). At `R = 8` the same read covers eight rows and the
/// drafter drafts seven tokens — the reference's own runtime block (`dflash_generate`'s
/// `verify_size`, `dflash_model.py:234`; vLLM's `num_speculative_tokens = 7`) — measured
/// 2026-12-05 at ~250 ms/step, 15-22 tok/s.
const SPEC_VERIFY_MAX: usize = 8;

/// What opening a drafter needs beyond the pin — bundled so [`SpecState::open`] stays at
/// CodeScene's arity and the caller cannot transpose `n_ctx` with anything.
pub(super) struct SpecOpen<'a> {
    pub dir: &'a str,
    pub cfg: &'a GlimmerTextConfig,
    pub n_ctx: usize,
    pub secondary_gpu: bool,
}

/// The anchor token and its absolute position — two values that index different axes, the
/// same transposition hazard [`super::layer::At`] names. `cur` is the token AT `pos`, decided
/// by the previous step and not yet fed through the target.
#[derive(Clone, Copy)]
pub(super) struct Anchor {
    pub tok: u32,
    pub pos: usize,
}

/// One argmax result: an `i32` index followed by an `f32` value.
const PICK_BYTES: usize = 8;

/// The head chain's operands, bundled so [`SpecState::head_rows`] stays at CodeScene's arity
/// and the two `f32` scalars cannot be read in the wrong order at a call site.
#[derive(Clone, Copy)]
pub(super) struct HeadCtx {
    norm: *const f32,
    head: Bf16Weight,
    vocab: usize,
    eps: f32,
    multiplier: f32,
    cap: f32,
}

/// What one run's speculation accepted, for the close-out log line.
#[derive(Default)]
struct SpecStats {
    steps: u64,
    accepted: u64,
    drafted: u64,
}

/// The ingest's staging pair: a `[block, n_target · hidden]` f32 buffer on the drafter's device
/// and the pinned bounce its copy rides.
///
/// **The bounce, not `hipMemcpyPeer`.** A peer copy pays a 1.5-10 ms cold wake-up before its
/// first byte moves, and this one runs on every speculative step; the same bytes through
/// host-pinned memory are a blocking D2H plus H2D in the tens of microseconds
/// (`secondary.rs`'s argument for the per-token path, measured there). Both halves live here so
/// a buffer can never exist without its stage.
struct Stage {
    buf: SecondaryBuf,
    peer: PeerStage,
}

/// The drafter, its head, the batched verify scratch, and the capture buffer the target's
/// chosen layers write into.
pub(super) struct SpecState {
    drafter: GlimmerDrafter,
    /// The target's `lm_head`, **on the drafter's device**: a copy on the secondary card when
    /// the drafter lives there, the primary's own placement when it does not.
    head: Bf16Weight,
    /// Owns `head` when it is a secondary-card copy; `None` when the primary's pin owns it.
    _head_tier: Option<SecondaryTier>,
    /// The target layers whose POST-layer hidden states the encoder concatenates, ascending —
    /// the artifact's `target_layer_ids` (`[1, 13, 25, 37, 49]` on the shipped drafter).
    targets: Vec<usize>,
    block: usize,
    hidden: usize,
    n_target: usize,
    /// How many rows one verify may carry: [`SPEC_VERIFY_MAX`] capped by the prefill chunk (a
    /// tiny `--ctx` makes the latter the binding one).
    batch_rows: usize,
    /// Rows the capture buffer holds — one prefill chunk's worth.
    capture_cap: usize,

    // The verify's batch scratch, on the PRIMARY.
    xn: DeviceBuf,
    br: DeviceBuf,
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    attn: DeviceBuf,
    gate: DeviceBuf,
    mg: DeviceBuf,
    mu: DeviceBuf,
    mh: DeviceBuf,
    logits: DeviceBuf,
    pick: DeviceBuf,
    /// `[capture_cap, n_target · hidden]` f32 — the target's chosen layers, concatenated.
    capture: DeviceBuf,
    /// Context staging on the drafter's device; `None` when the drafter is the primary, where
    /// the capture buffer is already readable.
    stage: Option<Stage>,

    // Host scratch, sized once.
    noise: Vec<f32>,
    mask_row: Vec<f32>,
    host_pick: Vec<u8>,
    stats: SpecStats,
}

impl SpecState {
    /// Open `<dir>/drafter` on the device [`plan_device`] chooses and allocate the verify
    /// scratch. The manifest's presence is already guaranteed by `GlimmerPin::build`.
    pub(super) fn open(open: SpecOpen<'_>, pin: &GlimmerPin) -> Result<Self> {
        let SpecOpen {
            dir,
            cfg,
            n_ctx,
            secondary_gpu,
        } = open;
        let dev = plan_device(dir, cfg, n_ctx, secondary_gpu)?;
        let drafter = GlimmerDrafter::open(dir, cfg, n_ctx, dev)?
            .context("--mtp requested, but the drafter sub-artifact failed to open")?;
        let (head, head_tier) = resolve_drafter_head(dev, pin, cfg)?;
        let block = drafter.block_size().min(SPEC_VERIFY_MAX);
        let targets = drafter.target_layer_ids();
        let hidden = cfg.hidden;
        let n_target = targets.len();
        let capture_cap = PREFILL_CHUNK.min(n_ctx);
        let batch_rows = block.min(capture_cap);
        ensure!(
            batch_rows >= 2,
            "a speculative run needs at least two verify rows, got {batch_rows} (--ctx {n_ctx})"
        );
        let mask_row = pin.embed_row(u32::try_from(drafter.mask_token_id())?)?;
        let stage = make_stage(dev, block * n_target * hidden * 4)?;
        Ok(Self {
            drafter,
            head,
            _head_tier: head_tier,
            targets,
            block,
            hidden,
            n_target,
            batch_rows,
            capture_cap,
            xn: scratch(batch_rows * hidden)?,
            br: scratch(batch_rows * hidden)?,
            q: scratch(batch_rows * cfg.n_heads * cfg.head_dim)?,
            k: scratch(batch_rows * cfg.num_key_value_heads * cfg.head_dim)?,
            v: scratch(batch_rows * cfg.num_key_value_heads * cfg.head_dim)?,
            attn: scratch(batch_rows * cfg.n_heads * cfg.head_dim)?,
            gate: scratch(batch_rows * cfg.n_heads * cfg.head_dim)?,
            mg: scratch(batch_rows * cfg.inter)?,
            mu: scratch(batch_rows * cfg.inter)?,
            mh: scratch(batch_rows * cfg.inter)?,
            logits: scratch(batch_rows * cfg.vocab)?,
            pick: DeviceBuf::new(batch_rows * PICK_BYTES)?,
            capture: scratch(capture_cap * n_target * hidden)?,
            stage,
            noise: vec![0.0; block * hidden],
            mask_row,
            host_pick: Vec::new(),
            stats: SpecStats::default(),
        })
    }

    pub(super) fn block_size(&self) -> usize {
        self.block
    }

    /// The most rows one verify may carry.
    pub(super) fn capacity(&self) -> usize {
        self.batch_rows
    }

    /// The capture slot target layer `layer` owns, or `None` if the encoder does not read it.
    pub(super) fn slot_of(&self, layer: usize) -> Option<usize> {
        self.targets.iter().position(|&t| t == layer)
    }

    /// A [`Batch`] over the caller's residual rows, with the per-layer cache bases left null
    /// for the caller to point at each layer.
    pub(super) fn batch(&self, xs: *mut f32, rows: usize, base: usize) -> Batch {
        Batch {
            rows,
            base,
            xs,
            xn: self.xn.ptr() as *mut f32,
            br: self.br.ptr() as *mut f32,
            q: self.q.ptr() as *mut f32,
            k: self.k.ptr() as *mut f32,
            v: self.v.ptr() as *mut f32,
            attn: self.attn.ptr() as *mut f32,
            gate: self.gate.ptr() as *mut f32,
            mg: self.mg.ptr() as *mut f32,
            mu: self.mu.ptr() as *mut f32,
            mh: self.mh.ptr() as *mut f32,
            logits: self.logits.ptr() as *mut f32,
            pick: self.pick.ptr() as *mut f32,
            kc: std::ptr::null_mut(),
            vc: std::ptr::null_mut(),
        }
    }

    /// Copy `rows` rows of `src`'s POST-layer residual into the capture buffer's `slot`
    /// column. Enqueued on the null stream, so it is ordered after the layer's own kernels.
    pub(super) fn capture_rows(&mut self, src: *const f32, rows: usize, slot: usize) -> Result<()> {
        ensure!(
            rows <= self.capture_cap,
            "capture rows {rows} exceed the buffer's {}",
            self.capture_cap
        );
        let dst = self.capture.ptr() as *mut f32;
        let stride = self.n_target * self.hidden;
        for r in 0..rows {
            // SAFETY: `r < capture_cap` and `slot < n_target` keep both extents inside their
            // buffers; the two regions are distinct allocations.
            unsafe {
                rivoli_backend::memcpy_dtod_async(
                    dst.add(r * stride + slot * self.hidden) as *mut u8,
                    src.add(r * self.hidden) as *const u8,
                    self.hidden * 4,
                    NULL_STREAM,
                )?;
            }
        }
        Ok(())
    }

    /// Ingest `rows` captured context rows into the drafter, in `block_size` slices, at
    /// absolute positions `first_pos..`. Slices longer than one block are split because the
    /// encoder's `fc` destination is one block deep.
    pub(super) fn ingest_capture(&mut self, rows: usize, first_pos: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let stride = self.n_target * self.hidden;
        let src = self.capture.ptr() as *const f32;
        let mut start = 0;
        while start < rows {
            let n = self.block.min(rows - start);
            let at = unsafe { src.add(start * stride) };
            match self.stage.as_mut() {
                // SAFETY: `n · stride` f32 is inside the capture buffer (the caller keeps
                // `rows <= capture_cap`) and inside the stage (one block, which `peer` matches).
                Some(stage) => {
                    unsafe {
                        stage.buf.stage_copy_from_primary(
                            &mut stage.peer,
                            at as *const u8,
                            n * stride * 4,
                        )?;
                    }
                    // SAFETY: `stage.buf` holds one block (`n <= block`) of `stride` f32 rows,
                    // copied from the capture buffer above.
                    unsafe {
                        self.drafter.ingest_context(
                            stage.buf.ptr() as *const f32,
                            n,
                            first_pos + start,
                        )?;
                    }
                }
                // SAFETY: `at` points into the capture buffer at row `start`, which the caller
                // keeps at `rows <= capture_cap` rows.
                None => unsafe {
                    self.drafter.ingest_context(at, n, first_pos + start)?;
                },
            }
            start += n;
        }
        Ok(())
    }

    /// Draft `rows - 1` tokens after `anchor` (its token at its absolute position).
    ///
    /// `rows` is the verify block the caller is about to run, so the draft is exactly as long
    /// as the block it will be checked in — the reference's own runtime sizing
    /// (`dflash_generate`'s `verify_size`). A `rows` of `block_size` drafts the artifact's
    /// maximum; the engine passes [`SPEC_VERIFY_MAX`].
    ///
    /// The noise block is the RAW embedding rows — `[anchor, mask, …]` — because the target's
    /// own forward is what norms the embedding; the drafter's encoder takes the anchor as a
    /// block row, not as a context row.
    pub(super) fn draft(
        &mut self,
        pin: &GlimmerPin,
        anchor: Anchor,
        rows: usize,
    ) -> Result<Vec<u32>> {
        let hidden = self.hidden;
        let row = pin.embed_row(anchor.tok)?;
        self.noise[..hidden].copy_from_slice(&row);
        for r in 1..rows {
            let at = r * hidden;
            self.noise[at..at + hidden].copy_from_slice(&self.mask_row);
        }
        let noise: &[f32] = &self.noise[..rows * hidden];
        self.drafter.draft_block(DraftIo {
            anchor_tok: anchor.tok,
            start_pos: anchor.pos,
            ctx_rows: 0,
            ctx: std::ptr::null(),
            noise,
            head: self.head,
        })
    }

    /// The final norm, the head, the softcap and one argmax per row — the batched twin of
    /// `forward::sample`, with the same plain final norm and the same post-softcap argmax.
    pub(super) fn head_rows(&mut self, b: &Batch, h: HeadCtx) -> Result<Vec<u32>> {
        let (rows, hidden) = (b.rows, self.hidden);
        for r in 0..rows {
            // SAFETY: `xs`/`xn` are `rows · hidden` f32; `norm` is `hidden` f32 in the pin.
            unsafe {
                launch_rmsnorm_single(
                    b.xs.add(r * hidden),
                    h.norm,
                    hidden,
                    h.eps,
                    b.xn.add(r * hidden),
                )?;
            }
        }
        // SAFETY: `xn` is `rows · hidden` live f32 and `logits` is `rows · vocab` writable;
        // the head stays bf16 in both artifact formats, so it is wrapped not converted.
        unsafe {
            proj_rows(
                b.xn as *const f32,
                &ProjPin::Bf16(h.head),
                b.logits,
                (rows, hidden),
            )?;
            launch_logit_softcap(b.logits, rows * h.vocab, h.multiplier, h.cap, NULL_STREAM)?;
        }
        for r in 0..rows {
            let pick = unsafe { b.pick.add(r * 2) };
            // SAFETY: row `r` of `logits` is `vocab` f32 and `pick` has two words per row.
            unsafe {
                launch_argmax(
                    b.logits.add(r * h.vocab) as *const f32,
                    h.vocab,
                    pick as *mut i32,
                    pick.add(1),
                )?;
            }
        }
        device_sync()?;
        self.host_pick.clear();
        self.pick
            .copy_out_prefix(&mut self.host_pick, rows * PICK_BYTES)?;
        (0..rows)
            .map(|r| check_pick(&self.host_pick[r * PICK_BYTES..], h.vocab))
            .collect()
    }

    pub(super) fn note(&mut self, accepted: usize, drafted: usize) {
        self.stats.steps += 1;
        self.stats.accepted += accepted as u64;
        self.stats.drafted += drafted as u64;
    }

    /// The run's acceptance summary — one line at the end of decode, beside the phase report.
    pub(super) fn report(&self) {
        let s = &self.stats;
        if s.steps == 0 {
            return;
        }
        tracing::info!(
            "SPECULATIVE (DFlash2): {} steps, mean acceptance {:.2} tok/step ({} accepted / {} \
             drafted)",
            s.steps,
            s.accepted as f64 / s.steps as f64,
            s.accepted,
            s.drafted
        );
    }
}

fn resolve_drafter_head(
    dev: DeviceId,
    pin: &GlimmerPin,
    cfg: &GlimmerTextConfig,
) -> Result<(Bf16Weight, Option<SecondaryTier>)> {
    if dev == DeviceId::PRIMARY {
        let h = pin.head.context(
            "the target's lm_head is not on the primary — an --mtp run keeps the whole stack there",
        )?;
        return Ok((h, None));
    }
    let mut tier = SecondaryTier::new(dev, cfg.vocab * cfg.hidden * 2 + HEAD_SLACK)?;
    let h = pin.place_head_on(&mut tier, cfg)?;
    Ok((h, Some(tier)))
}

fn make_stage(dev: DeviceId, bytes: usize) -> Result<Option<Stage>> {
    if dev == DeviceId::PRIMARY {
        return Ok(None);
    }
    Ok(Some(Stage {
        buf: SecondaryBuf::new(dev, bytes)?,
        peer: PeerStage::new(bytes)?,
    }))
}

impl Drop for SpecState {
    fn drop(&mut self) {
        // The drafter's ingest/draft kernels are asynchronous, and `decode`'s error path joins
        // the PRIMARY only. Freeing a secondary buffer with work in flight is the hazard that
        // join exists for, so this is its other-device half. On the primary it is a no-op
        // second join, paid once at teardown.
        let _ = device_sync_on(self.drafter.dev());
    }
}

/// Which device the drafter (and its head copy) should live on.
///
/// **The rule is "both or primary", never "drafter alone".** The drafter's logits come from
/// the target's head, so a drafter on the secondary card without room for a head copy cannot
/// run there at all; and a head copy that does not fit would OOM the card after the drafter's
/// 3 GB slab is already committed. Both checks are against [`budget_of`]'s usable bytes
/// (free minus the 512 MiB headroom), using the artifact's exact slab capacity rather than its
/// file length.
fn plan_device(
    dir: &str,
    cfg: &GlimmerTextConfig,
    n_ctx: usize,
    secondary_gpu: bool,
) -> Result<DeviceId> {
    if !secondary_gpu {
        return Ok(DeviceId::PRIMARY);
    }
    let Some(info) = probe_secondary() else {
        return Ok(DeviceId::PRIMARY);
    };
    let drafter = footprint(dir, cfg, n_ctx)?;
    let head = cfg.vocab * cfg.hidden * 2;
    let need = drafter
        .checked_add(head)
        .and_then(|n| n.checked_add(HEAD_SLACK))
        .context("the drafter + head footprint overflows a usize")?;
    let usable = budget_of(&info).usable().0;
    if need as u64 <= usable {
        tracing::info!(
            device = info.id.0,
            "speculative decode: drafter {:.2} GiB + lm_head {:.2} GiB on {} ({}), {:.2} GiB usable",
            drafter as f64 / (1u64 << 30) as f64,
            head as f64 / (1u64 << 30) as f64,
            info.arch,
            info.name,
            usable as f64 / (1u64 << 30) as f64,
        );
        Ok(info.id)
    } else {
        tracing::info!(
            device = info.id.0,
            "speculative decode: drafter + lm_head need {:.2} GiB but {} has {:.2} GiB usable; \
             the drafter shares the primary's lm_head",
            need as f64 / (1u64 << 30) as f64,
            info.name,
            usable as f64 / (1u64 << 30) as f64,
        );
        Ok(DeviceId::PRIMARY)
    }
}

impl GlimmerEngine<'_> {
    /// The capture slot target layer `layer` owns, if this run has a drafter.
    pub(super) fn capture_slot(&self, layer: usize) -> Option<usize> {
        self.spec.as_ref().and_then(|s| s.slot_of(layer))
    }

    /// Run `tokens` through the WHOLE target at `base..base + tokens.len()` and return the
    /// target's own next token for every row.
    ///
    /// **Row `r`'s logits are an autoregressive step's**, because the projections are the only
    /// batched launches and the four-row GEMV is bit-identical per row. The KV cache is left
    /// holding `base..base + rows` — rejected rows included, which the next pass overwrites —
    /// and the capture buffer holds the chosen layers' post-layer residuals for the same rows.
    pub(super) fn verify_block(&mut self, tokens: &[u32], base: usize) -> Result<Vec<u32>> {
        let hidden = self.cfg.hidden;
        let rows = tokens.len();
        let xs = self.xs.ptr() as *mut f32;
        // The head's logits live in this module's buffer, not `self.logits`, so the accessor
        // must refuse rather than hand back the prefill's last vector — the same discipline
        // `embed` applies.
        self.sampled = false;
        // The embed launches plus every layer: the target's forward for these rows, the
        // `Ffn` bucket's meaning on this arm (there is no routed MLP to separate out).
        let t = std::time::Instant::now();
        for (i, &tok) in tokens.iter().enumerate() {
            // SAFETY: `xs` holds `PREFILL_CHUNK.min(n_ctx)` rows and `rows <= capacity()`,
            // which is that same value capped by the block.
            unsafe { self.embed_row(tok, xs.add(i * hidden))? };
        }
        let spec = self
            .spec
            .as_mut()
            .context("verify_block ran without a drafter")?;
        ensure!(
            rows <= spec.capacity(),
            "a verify of {rows} rows exceeds the {}-row batch",
            spec.capacity()
        );
        let mut b = spec.batch(xs, rows, base);
        for l in 0..self.pin.primary_layers() {
            let h = Handles::of(self.pin.layer(l)?);
            let work = LayerWork::for_rows(self.cfg, self.n_ctx, l)?;
            b.kc = self.kc[l].ptr() as *mut f32;
            b.vc = self.vc[l].ptr() as *mut f32;
            work.layer_rows(&b, &h)?;
            if let Some(slot) = spec.slot_of(l) {
                spec.capture_rows(xs, rows, slot)?;
            }
        }
        self.prof.lap(crate::telemetry::Phase::Ffn, t);
        let head = HeadCtx {
            norm: self
                .pin
                .final_norm
                .context("an --mtp run's final norm is on the primary")?,
            head: self
                .pin
                .head
                .context("an --mtp run's lm_head is on the primary")?,
            vocab: self.cfg.vocab,
            eps: self.eps_pre,
            multiplier: self.cfg.output_multiplier as f32,
            cap: self.cfg.final_logit_softcapping as f32,
        };
        // The final norm, the head, the softcap and the argmax D2H — the bucket that already
        // means "everything still in flight" on the other arms.
        let t = std::time::Instant::now();
        let picks = spec.head_rows(&b, head)?;
        self.prof.lap(crate::telemetry::Phase::Head, t);
        Ok(picks)
    }

    /// One speculative step: draft, verify, accept greedily, ingest, and return the new
    /// `(pos, cur)` — or `None` when an accepted draft token ended the run (EOS, budget or a
    /// closed sink), in which case the caller must stop.
    ///
    /// `cur` has ALREADY been offered to `emit` by the loop's condition, so this only offers
    /// the tokens the target verified BEYOND it. The bonus is returned as the next `cur` and
    /// offered by the loop's own condition, exactly as the autoregressive path's sample is.
    pub(super) fn spec_step(
        &mut self,
        at: Anchor,
        emit: &mut Emit<'_>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Option<(usize, u32)>> {
        let block = self
            .spec
            .as_ref()
            .context("spec_step ran without a drafter")?
            .block_size();
        let remaining = emit.remaining();
        // `max_ctx - pos` is at least 1 by the loop's own invariant; `remaining + 1` lets a
        // final single-token budget still verify one draft and take the bonus.
        let verify_size = block.min(self.max_ctx() - at.pos).min(remaining + 1);
        // A sliding layer's cache is a ring of `sliding_window` slots: a verify row at position
        // `p` writes slot `p % sliding_window`. Past the boundary a rejected row would overwrite
        // a slot a later step still reads, so the batch stops there — full speculation below
        // 2048, then exactly one row per step, which never wraps a slot and loses no token.
        let verify_size = if self.cfg.layer_types.contains(&LayerKind::SlidingAttention) {
            verify_size.min(self.cfg.sliding_window.saturating_sub(at.pos).max(1))
        } else {
            verify_size
        };
        ensure!(
            verify_size >= 1,
            "a speculative verify at position {} is past the context ceiling {}",
            at.pos,
            self.max_ctx()
        );
        let mut block_tokens = Vec::with_capacity(verify_size);
        block_tokens.push(at.tok);
        // **The draft is sized to what this step can verify**, so the drafter's own weight read
        // is ONE `_r8` pass instead of four `_r4` ones — and a one-row verify (the sliding
        // window's boundary, or a final single-token budget) has nothing to draft for.
        let mut draft: Vec<u32> = Vec::new();
        if verify_size >= 2 {
            let t = std::time::Instant::now();
            draft = {
                let spec = self
                    .spec
                    .as_mut()
                    .context("spec_step ran without a drafter")?;
                spec.draft(&self.pin, at, verify_size)?
            };
            self.prof.lap(crate::telemetry::Phase::Attend, t);
            block_tokens.extend_from_slice(&draft);
        }
        let posterior = self.verify_block(&block_tokens, at.pos)?;
        let mut accepted = 0;
        while accepted + 1 < verify_size && draft[accepted] == posterior[accepted] {
            accepted += 1;
        }
        self.spec
            .as_mut()
            .context("spec_step ran without a drafter")?
            .note(accepted, verify_size - 1);
        for &tok in &draft[..accepted] {
            if !emit.offer(tok, sink) {
                return Ok(None);
            }
        }
        // The committed rows' encoder chain, and (on the secondary card) the staged copy that
        // rides a pinned bounce rather than a cold peer copy.
        let t = std::time::Instant::now();
        self.spec
            .as_mut()
            .context("spec_step ran without a drafter")?
            .ingest_capture(accepted + 1, at.pos)?;
        self.prof.lap(crate::telemetry::Phase::Head, t);
        Ok(Some((at.pos + accepted + 1, posterior[accepted])))
    }
}
