//! The DSpark drafter's prompt path: `forward_embed`'s stage-0 projection and the
//! `start_pos == 0` window seeding.
//!
//! Split out of [`super::forward`] when that file crossed the 800-line cap. The draft path
//! (`draft_hidden`, the three layers, the Markov head) stays there; three methods cross the
//! seam and each says so where it is defined: `ensure_freqs` and `kv_rows` (the draft's rows
//! call them at their own positions) and `main_embed_chain` (the draft's one-row form calls it
//! with `rows = 1`).

use super::DsparkDrafter;
use crate::device::as_le_bytes;
use crate::v41::engine::copy_ring_span;
use crate::v41::geometry::FP8_BLOCK;
use anyhow::{Context, Result, ensure};
use rivoli_backend::{
    DeviceGuard, NULL_STREAM, launch_act_quant_f8_prefix, launch_gemv_fp8_bf16,
    launch_rmsnorm_batch, memcpy_dtod_async,
};

impl DsparkDrafter {
    /// Seed the 3 window KV rings from a prompt's captured target hiddens.
    ///
    /// `main_hidden` is `[seqlen, 3 · dim]` f32 on the host: the concatenated `h.mean(dim=2)` of
    /// the target layers `[37, 38, 39]`, exactly what `Transformer.forward` returns as
    /// `main_hidden`. The stage-0 projection and norm are the reference's `forward_embed`; the
    /// window write is `DSparkAttention.forward`'s `start_pos == 0` branch.
    pub fn prefill(&mut self, main_hidden: &[f32], seqlen: usize) -> Result<()> {
        ensure!(seqlen > 0, "DSpark prefill needs at least one row");
        self.commit_window(main_hidden, 0, seqlen)
    }

    /// Commit `rows` accepted target hiddens starting at `start_pos` into the 3 window KV rings.
    ///
    /// Used both for prompt prefill (`start_pos == 0`) and after a verify step accepts `hit > 0`
    /// draft tokens so intermediate positions `[start_pos .. start_pos + hit)` leave no holes.
    pub fn commit_window(
        &mut self,
        main_hidden: &[f32],
        start_pos: usize,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let g = self.geom;
        ensure!(
            main_hidden.len() == rows * 3 * g.dim,
            "DSpark commit_window: {} values for {rows} rows of {}",
            main_hidden.len(),
            3 * g.dim
        );
        // Only the last `window` rows can survive in a `window`-row ring, and each row's KV is a
        // function of its own hidden and position alone, so the rest are never computed. Without
        // this the prompt scratch on the 8 GB secondary grew 60 KiB per prompt row and a
        // 7608-token prompt failed `hipMalloc(467435520)` (measured 2026-12-09).
        let keep = rows.min(g.window);
        let (start_pos, rows) = (start_pos + rows - keep, keep);
        let main_hidden = &main_hidden[main_hidden.len() - rows * 3 * g.dim..];
        let _guard = DeviceGuard::enter(self.pin.dev)?;
        self.ensure_freqs(start_pos + rows)?;
        self.ensure_prefill_rows(rows)?;
        self.prefill_main(main_hidden, rows)?;
        for layer in 0..self.layers.len() {
            self.commit_layer(layer, start_pos, rows)?;
        }
        Ok(())
    }

    /// Undo the rejected rows of the last verify commit at `pos` (`m` rows, `hit` drafts
    /// accepted): rows `hit + 1 ..` wrote slots that held positions `window` back, which every
    /// later draft still attends. Measured 2026-12-09 on the target's identical ring: left
    /// unrestored, the first rejection past position 128 changed the next logit.
    pub fn rollback_window(&mut self, (pos, m): (usize, usize), hit: usize) -> Result<()> {
        let g = self.geom;
        let _guard = DeviceGuard::enter(self.pin.dev)?;
        let row = g.head_dim * size_of::<f32>();
        self.layers.iter_mut().try_for_each(|st| {
            // SAFETY: as in `commit_layer`, the other direction.
            unsafe {
                copy_ring_span(
                    (st.window_kv.ptr_mut(), st.stash.ptr()),
                    (pos + hit + 1, m - hit - 1),
                    (g.window, row),
                )
            }
        })
    }

    fn commit_layer(&mut self, layer: usize, start_pos: usize, rows: usize) -> Result<()> {
        let g = self.geom;
        let (x, kv) = {
            let pf = self.prefill_scratch()?;
            (pf.x.ptr().cast::<f32>(), pf.kv.ptr_mut().cast::<f32>())
        };
        self.kv_rows(layer, (x, kv), (rows, start_pos))?;
        let cache = self.layers[layer].window_kv.ptr_mut().cast::<f32>();
        if start_pos == 0 {
            // SAFETY: `cache` is `window · head_dim` and `kv` is `rows · head_dim`, distinct.
            return unsafe { seed_window(cache, kv, rows, (g.window, g.head_dim)) };
        }
        let row_bytes = g.head_dim * size_of::<f32>();
        let st = &mut self.layers[layer];
        // SAFETY: `stash` and `window_kv` are `window · head_dim` f32 on this device, distinct.
        unsafe {
            copy_ring_span(
                (st.stash.ptr_mut(), st.window_kv.ptr()),
                (start_pos, rows),
                (g.window, row_bytes),
            )?;
        }
        for t in 0..rows {
            let slot = (start_pos + t) % g.window;
            // SAFETY: `kv + t*hd` and `cache + slot*hd` are distinct in-bounds device rows.
            unsafe {
                memcpy_dtod_async(
                    cache.add(slot * g.head_dim).cast(),
                    kv.add(t * g.head_dim).cast(),
                    row_bytes,
                    NULL_STREAM,
                )?;
            }
        }
        Ok(())
    }

    /// Grow the prompt scratch to `rows`; a smaller prompt keeps the existing allocation.
    fn ensure_prefill_rows(&mut self, rows: usize) -> Result<()> {
        if self.prefill.as_ref().is_some_and(|p| p.rows >= rows) {
            return Ok(());
        }
        let (dev, g) = (self.pin.dev, self.geom);
        self.prefill = Some(super::PrefillScratch {
            rows,
            hidden: crate::secondary::SecondaryBuf::new(dev, rows * 3 * g.dim * 4)?,
            x: crate::secondary::SecondaryBuf::new(dev, rows * g.dim * 4)?,
            kv: crate::secondary::SecondaryBuf::new(dev, rows * g.head_dim * 4)?,
        });
        Ok(())
    }

    /// The prompt scratch `prefill` grew — the two halves of `forward_embed` both bind it.
    fn prefill_scratch(&mut self) -> Result<&mut super::PrefillScratch> {
        self.prefill
            .as_mut()
            .context("the DSpark prefill scratch was never sized")
    }

    /// `forward_embed`'s stage-0 half: `main_norm(main_proj(act_quant(main_hidden)))` per row,
    /// left fp8-quantized because every stage's `wkv` reads it as a quantized activation.
    ///
    /// `hidden` is the caller's `[rows, 3 · dim]` upload and `x` its `[rows, dim]` output; the
    /// draft's one-row form is the same chain at `rows = 1`, which is why this takes raw
    /// pointers rather than either scratch.
    pub(super) fn main_embed_chain(
        &self,
        hidden: *mut f32,
        x: *mut f32,
        rows: usize,
    ) -> Result<()> {
        let g = self.geom;
        let (proj, norm) = (self.pin.main_proj, self.pin.main_norm);
        let (k, dim) = (3 * g.dim, g.dim);
        // SAFETY: `hidden` is `rows · k` and `x` is `rows · dim`; the weight is a pin placement
        // at `[dim, k]`; one null stream orders the quantize, the projection and the norm.
        unsafe {
            launch_act_quant_f8_prefix(hidden, hidden, rows, k, k, FP8_BLOCK, NULL_STREAM)?;
            launch_gemv_fp8_bf16(
                hidden,
                proj.packed,
                proj.scale,
                rows,
                dim,
                k,
                FP8_BLOCK,
                1,
                x,
                NULL_STREAM,
            )?;
            launch_rmsnorm_batch(x, norm, rows, dim, g.eps, NULL_STREAM)?;
            launch_act_quant_f8_prefix(x, x, rows, dim, dim, FP8_BLOCK, NULL_STREAM)?;
        }
        Ok(())
    }

    /// The prompt's `forward_embed`: upload `main_hidden`, then `main_embed_chain`.
    fn prefill_main(&mut self, main_hidden: &[f32], rows: usize) -> Result<()> {
        let (hidden, x) = {
            let pf = self.prefill_scratch()?;
            pf.hidden.copy_in_at(0, as_le_bytes(main_hidden))?;
            (
                pf.hidden.ptr_mut().cast::<f32>(),
                pf.x.ptr_mut().cast::<f32>(),
            )
        };
        self.main_embed_chain(hidden, x, rows)
    }
}

/// Seed a window ring from `rows` prompt KV rows, in position order.
///
/// The reference's `start_pos == 0` branch: a prompt no longer than the ring lands at its start,
/// otherwise the LAST `window` rows are split at `rows % window` so slot `p % window` holds
/// position `p`. A zero-width segment is skipped (`memcpy` of 0 bytes is not an error but the
/// loop is clearer without it).
///
/// # Safety
/// `cache` is `window · head_dim` f32 and `kv` is `rows · head_dim` f32, both live on the
/// current device and distinct.
unsafe fn seed_window(
    cache: *mut f32,
    kv: *const f32,
    rows: usize,
    (window, head_dim): (usize, usize),
) -> Result<()> {
    let row = head_dim * size_of::<f32>();
    if rows <= window {
        // SAFETY: forwarded from this function's own contract; `rows ≤ window` keeps the copy
        // inside both allocations.
        return unsafe { memcpy_dtod_async(cache.cast(), kv.cast(), rows * row, NULL_STREAM) };
    }
    // The ring is filled from `cut` to its end and then from its start, so the last `window`
    // prompt rows land in position order; a zero-width segment is skipped.
    let cut = rows % window;
    for (dst_row, src_row, n) in [(cut, rows - window, window - cut), (0, rows - cut, cut)] {
        if n == 0 {
            continue;
        }
        // SAFETY: forwarded from this function's contract; `src_row + n ≤ rows` and
        // `dst_row + n ≤ window` by the arithmetic above.
        unsafe {
            memcpy_dtod_async(
                cache.add(dst_row * head_dim).cast(),
                kv.add(src_row * head_dim).cast(),
                n * row,
                NULL_STREAM,
            )?;
        }
    }
    Ok(())
}
