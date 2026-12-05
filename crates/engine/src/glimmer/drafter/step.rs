//! The drafter's STEP half: one draft block's launch chain, and the D2H decodes that end it.
//!
//! Everything here runs per block and reads no tensor name — the placement is `mod.rs`'s and
//! `pin.rs`'s. The chain is one copy for both generations: v1 and v2 differ only in the encoder's
//! names (resolved at open), whether a layer's convs are `Some`, and the selector versus argmax.

use anyhow::{Context, Result, ensure};
use rivoli_artifact::drafter_config::DrafterModel;
use rivoli_backend::{
    DeviceGuard, NULL_STREAM, launch_gqa_block_attend, launch_grouped_dyn_conv_f32,
    launch_logit_softcap, launch_rmsnorm_batch, launch_rmsnorm_single, launch_rope_split_half,
    launch_row_topk16_f32, launch_swiglu, launch_vadd,
};

use super::super::layer::{proj_dims, proj_rows};
use super::super::pin::ProjPin;
use super::selector::Candidates;
use super::{AttnCall, ConvCall, ConvWeights, DraftIo, GlimmerDrafter, NormCall, Proj, TOP_K};
use crate::secondary::SecondaryBuf;

/// One projection over `rows` rows: `out = w · x`, `w` being `[o_dim, i_dim]`.
///
/// **The launch chain is the TARGET's** ([`proj_rows`]), not a drafter-local spelling. The
/// fp8 GEMV's batched form accepts `nrow` in `1..=2` (guard 1004), so a `nrow = rows` call
/// refuses every block of three or more rows outright — which is every projection this
/// module makes. [`proj_rows`] steps eight rows through the r8 kernels (four through the r4
/// ones for a remainder) and the rest one row at a time, and its per-row output is
/// bit-identical to the single-row chain, so the draft and the target's verify share one
/// arithmetic.
///
/// The `Proj` → [`ProjPin`] hop is a field-for-field rename: the drafter keeps its own enum
/// because it must not import the pin's census, but the two weight views are the same
/// resident structs, and sharing the launcher is what keeps the two paths from drifting.
///
/// # Safety
/// `x` is `rows · w.i_dim` live f32, `out` `rows · w.o_dim` writable f32, the two do not alias,
/// and both live until the device is next joined.
unsafe fn project(rows: usize, x: *const f32, w: Proj, out: *mut f32) -> Result<()> {
    let pin = match w {
        Proj::Bf16(w) => ProjPin::Bf16(w),
        Proj::Fp8(w) => ProjPin::Fp8(w),
    };
    let (_, i_dim) = proj_dims(&pin);
    // SAFETY: the caller's contract; the shared chain checks `i_dim` against the weight before
    // any launch.
    unsafe { proj_rows(x, &pin, out, (rows, i_dim)) }
}

impl GlimmerDrafter {
    /// Draft `block_size - 1` tokens after `io.anchor_tok` at `io.start_pos`.
    ///
    /// `io.ctx_rows` is how many NEW context rows the target produced since the last draft
    /// (`≤ block_size`), and `io.start_pos` is the absolute position of the anchor token; the
    /// cache already holds rows `[0, start_pos - ctx_rows)`.
    pub fn draft_block(&mut self, io: DraftIo<'_>) -> Result<Vec<u32>> {
        let s = &self.shape;
        // **The block is the CALLER's, not the artifact's `block_size`.** DFlash2's own
        // `dflash_generate` derives `verify_size = min(block_size, max_length - start)` and
        // drafts exactly that many rows (`dflash_model.py:234`), and the 2-tap conv and the
        // block attend are block-local — so a shorter block is a shorter block, not a
        // different computation. The engine runs eight (one `_r8` weight read per verify
        // step); the artifact's 16 stays the ceiling the buffers are sized for.
        ensure!(
            io.noise.len().is_multiple_of(s.hidden),
            "noise is {} floats, not a multiple of the {}-wide hidden",
            io.noise.len(),
            s.hidden
        );
        let rows = io.noise.len() / s.hidden;
        ensure!(
            (2..=s.block).contains(&rows),
            "a draft block is 2..={} rows, got {rows}",
            s.block
        );
        // **Zero is legal**: the caller may have already run [`Self::ingest_context`] over
        // every committed row, which is how a prompt of any length enters the cache in
        // `block_size` slices. A non-zero count still has to fit one block, because `fc`
        // writes into the one-block `ctx` scratch.
        ensure!(
            io.ctx_rows <= s.block,
            "ctx_rows {} is outside [0, {}]",
            io.ctx_rows,
            s.block
        );
        ensure!(
            io.start_pos >= io.ctx_rows && io.start_pos + rows <= self.cache_rows(),
            "start_pos {} (ctx {}) does not leave room for a {rows}-row block in {} cache rows",
            io.start_pos,
            io.ctx_rows,
            self.cache_rows()
        );
        ensure!(
            io.head.i_dim == s.hidden && io.head.o_dim == s.vocab,
            "lm_head is [{} x {}], the drafter expects [{} x {}]",
            io.head.o_dim,
            io.head.i_dim,
            s.vocab,
            s.hidden
        );
        let _guard = DeviceGuard::enter(self.dev)?;
        // Host f32 is little-endian and so is the device; the cast is the upload, and it is the
        // only place the noise rows materialise.
        let bytes = unsafe {
            std::slice::from_raw_parts(io.noise.as_ptr().cast::<u8>(), io.noise.len() * 4)
        };
        self.scratch.x.copy_in_at(0, bytes)?;

        // The encoder: `fc` over the concatenated target features, then the plain RMSNorm.
        // Skipped entirely when the caller has already ingested its context.
        if io.ctx_rows > 0 {
            let ctxh = self.scratch.ctx.ptr() as *mut f32;
            unsafe { project(io.ctx_rows, io.ctx, self.fc, ctxh)? };
            self.norm_rows(NormCall {
                src: ctxh,
                w: self.hidden_norm,
                rows: io.ctx_rows,
                dst: ctxh,
            })?;
        }
        for l in 0..self.layers.len() {
            self.layer_forward(l, &io, rows)?;
        }
        self.finish(&io, rows)
    }

    /// Ingest `rows` TARGET context rows into the absolute-position KV cache at `first_pos`,
    /// running the same encoder chain [`Self::draft_block`] runs on its `ctx` slice.
    ///
    /// `ctx` points at the concatenated target features (`[rows, n_target_layers · hidden]`
    /// f32) **on this drafter's device**, at most one block at a time — a longer prompt is
    /// ingested in `block_size` slices by the caller, because `fc`'s destination is the
    /// one-block `ctx` scratch. The cache write, the per-head K norm and RoPE are the same
    /// launches, in the same order, as the draft's own context half: one encoder, one spelling.
    ///
    /// # Safety
    /// `ctx` is `rows · n_target_layers · hidden` live f32 on this drafter's device, readable
    /// until the next device join. A shorter allocation is read past its end.
    pub unsafe fn ingest_context(
        &mut self,
        ctx: *const f32,
        rows: usize,
        first_pos: usize,
    ) -> Result<()> {
        let s = &self.shape;
        ensure!(
            rows > 0 && rows <= s.block,
            "ingest rows {rows} is outside [1, {}]",
            s.block
        );
        ensure!(
            first_pos + rows <= self.cache_rows(),
            "context rows [{first_pos}, {}) do not fit {} cache rows",
            first_pos + rows,
            self.cache_rows()
        );
        let _guard = DeviceGuard::enter(self.dev)?;
        let ctxh = self.scratch.ctx.ptr() as *mut f32;
        unsafe { project(rows, ctx, self.fc, ctxh)? };
        self.norm_rows(NormCall {
            src: ctxh,
            w: self.hidden_norm,
            rows,
            dst: ctxh,
        })?;
        let (hkv, hd) = (s.kv_heads, s.head_dim);
        let eps = self.model.eps() as f32;
        for l in 0..self.layers.len() {
            let layer = &self.layers[l];
            // SAFETY: `first_pos + rows <= cache_rows`, so this row range is inside the cache
            // each layer allocated; `ctxh` is the encoder's output for exactly `rows` rows.
            let kdst = unsafe { (layer.k_cache.ptr() as *mut f32).add(first_pos * hkv * hd) };
            let vdst = unsafe { (layer.v_cache.ptr() as *mut f32).add(first_pos * hkv * hd) };
            unsafe { project(rows, ctxh, layer.k, kdst)? };
            unsafe { project(rows, ctxh, layer.v, vdst)? };
            unsafe {
                launch_rmsnorm_batch(kdst, layer.k_norm, rows * hkv, hd, eps, NULL_STREAM)?;
            }
            self.rope_rows(kdst, hkv, (rows, first_pos))?;
        }
        Ok(())
    }

    fn cache_rows(&self) -> usize {
        self.n_ctx + self.shape.block
    }

    /// One layer's launch chain — the same for v1 and v2, with the convs `Option`al.
    fn layer_forward(&self, l: usize, io: &DraftIo<'_>, rows: usize) -> Result<()> {
        let layer = &self.layers[l];
        let (x, xn, _hb, h2) = self.four();
        self.norm_rows(NormCall {
            src: x,
            w: layer.input_ln,
            rows,
            dst: xn,
        })?;
        let attn_in = self.prepare(
            layer.attn_conv.as_ref().map(|c| (c, &self.scratch.dyn_a)),
            xn,
            rows,
        )?;
        self.attention(
            AttnCall {
                layer: l,
                io,
                input: attn_in,
                out: h2,
            },
            rows,
        )?;
        self.residual(
            (x, h2),
            layer.attn_conv.as_ref().map(|c| (c, &self.scratch.dyn_a)),
            rows,
        )?;

        self.norm_rows(NormCall {
            src: x,
            w: layer.post_ln,
            rows,
            dst: xn,
        })?;
        let mlp_in = self.prepare(
            layer.mlp_conv.as_ref().map(|c| (c, &self.scratch.dyn_b)),
            xn,
            rows,
        )?;
        self.mlp(l, (mlp_in, h2), rows)?;
        self.residual(
            (x, h2),
            layer.mlp_conv.as_ref().map(|c| (c, &self.scratch.dyn_b)),
            rows,
        )
    }

    /// One conv's `prepare`: project the dynamic kernel, then the grouped conv over the input.
    /// Returns the conv's output buffer, or the input itself on a layer with no conv (v1).
    fn prepare(
        &self,
        conv: Option<(&ConvWeights, &SecondaryBuf)>,
        input: *mut f32,
        rows: usize,
    ) -> Result<*mut f32> {
        let Some((c, dyn_buf)) = conv else {
            return Ok(input);
        };
        let dyn_k = dyn_buf.ptr() as *mut f32;
        unsafe { project(rows, input, c.proj, dyn_k)? };
        let out = self.scratch.h.ptr() as *mut f32;
        self.conv(ConvCall {
            h: input,
            dyn_k,
            base: c.base,
            stage: 0,
            rows,
            out,
        })?;
        Ok(out)
    }

    /// `x += finish(h2)` on a conv layer (the conv's second stage), `x += h2` otherwise. The
    /// conv and the dynamic kernel it reads travel as one `Option`, so the v1 and v2 arms differ
    /// only in that value rather than in a second spelling of the add.
    fn residual(
        &self,
        (x, h2): (*mut f32, *mut f32),
        conv: Option<(&ConvWeights, &SecondaryBuf)>,
        rows: usize,
    ) -> Result<()> {
        let n = self.shape.hidden * rows;
        let Some((c, dyn_buf)) = conv else {
            return unsafe { launch_vadd(x, h2, n) };
        };
        let hb = self.scratch.h.ptr() as *mut f32;
        self.conv(ConvCall {
            h: h2,
            dyn_k: dyn_buf.ptr() as *const f32,
            base: c.base,
            stage: 1,
            rows,
            out: hb,
        })?;
        unsafe { launch_vadd(x, hb, n) }
    }

    /// The four large hidden-state buffers, in the order the chain uses them.
    fn four(&self) -> (*mut f32, *mut f32, *mut f32, *mut f32) {
        (
            self.scratch.x.ptr() as *mut f32,
            self.scratch.xn.ptr() as *mut f32,
            self.scratch.h.ptr() as *mut f32,
            self.scratch.h2.ptr() as *mut f32,
        )
    }

    fn norm_rows(&self, n: NormCall) -> Result<()> {
        let (h, eps) = (self.shape.hidden, self.model.eps() as f32);
        for r in 0..n.rows {
            // SAFETY: the caller's buffers are `rows · h` f32; the row is inside them.
            unsafe { launch_rmsnorm_single(n.src.add(r * h), n.w, h, eps, n.dst.add(r * h))? };
        }
        Ok(())
    }

    fn conv(&self, c: ConvCall) -> Result<()> {
        let p = self
            .model
            .selector()
            .context("a conv launch on a drafter with no conv weights")?;
        let h = self.shape.hidden;
        let groups = h / p.conv_group_size;
        let stride = 2 * p.conv_kernel_size * groups;
        // SAFETY: every pointer is a live device buffer of the extents `ConvCall` names; the
        // launcher guards the group map and the stage before any device access.
        unsafe {
            launch_grouped_dyn_conv_f32(
                c.h,
                c.dyn_k,
                c.base,
                c.out,
                c.rows,
                h,
                groups,
                p.conv_group_size,
                p.conv_kernel_size,
                c.stage,
                stride,
                NULL_STREAM,
            )
        }
    }

    /// Q/K/V projection, per-head norms, RoPE and the bidirectional block attend, then `o_proj`.
    fn attention(&self, a: AttnCall<'_>, rows: usize) -> Result<()> {
        self.qkv(&a, rows)?;
        self.attend(&a, rows)
    }

    /// Q/K/V into the block's rows and the caches' context rows, the WEIGHTED per-head QK-norms,
    /// and RoPE at absolute positions — the half that writes the caches.
    fn qkv(&self, a: &AttnCall<'_>, rows: usize) -> Result<()> {
        let (_block, q_heads, kv_heads, head_dim) = self.shape.attn();
        let layer = &self.layers[a.layer];
        let io = a.io;
        let q = self.scratch.q.ptr() as *mut f32;
        unsafe { project(rows, a.input, layer.q, q)? };

        let kbase = layer.k_cache.ptr() as *mut f32;
        let vbase = layer.v_cache.ptr() as *mut f32;
        let ctx_row = io.start_pos - io.ctx_rows;
        let kctx = unsafe { kbase.add(ctx_row * kv_heads * head_dim) };
        let vctx = unsafe { vbase.add(ctx_row * kv_heads * head_dim) };
        let ctxh = self.scratch.ctx.ptr() as *const f32;
        unsafe { project(io.ctx_rows, ctxh, layer.k, kctx)? };
        unsafe { project(io.ctx_rows, ctxh, layer.v, vctx)? };
        let kn = unsafe { kbase.add(io.start_pos * kv_heads * head_dim) };
        let vn = unsafe { vbase.add(io.start_pos * kv_heads * head_dim) };
        unsafe { project(rows, a.input, layer.k, kn)? };
        unsafe { project(rows, a.input, layer.v, vn)? };

        // The per-head QK-norms are WEIGHTED and batched; the cache rows are contiguous from
        // `ctx_row` through the noise block, so one call covers both.
        let eps = self.model.eps() as f32;
        unsafe {
            launch_rmsnorm_batch(q, layer.q_norm, rows * q_heads, head_dim, eps, NULL_STREAM)?;
        }
        unsafe {
            launch_rmsnorm_batch(
                kctx,
                layer.k_norm,
                (io.ctx_rows + rows) * kv_heads,
                head_dim,
                eps,
                NULL_STREAM,
            )?;
        }
        self.rope_rows(kctx, kv_heads, (io.ctx_rows, ctx_row))?;
        self.rope_rows(q, q_heads, (rows, io.start_pos))?;
        self.rope_rows(kn, kv_heads, (rows, io.start_pos))
    }

    /// RoPE at absolute positions over `rows` rows of `x`, one launch per row — the three regions
    /// one block ropes (the caches' context rows, `q`, and the block's `k`) differ only in
    /// buffer, head count and first position.
    fn rope_rows(&self, x: *mut f32, heads: usize, (rows, first): (usize, usize)) -> Result<()> {
        let (head_dim, theta) = (self.shape.head_dim, self.model.rope_theta());
        for r in 0..rows {
            // SAFETY: row `r` is `heads · head_dim` f32 inside the buffer the caller names.
            unsafe {
                launch_rope_split_half(
                    x.add(r * heads * head_dim),
                    heads,
                    head_dim,
                    head_dim,
                    first + r,
                    theta,
                )?;
            }
        }
        Ok(())
    }

    /// The bidirectional block attend over `q` and the two caches, then `o_proj`.
    fn attend(&self, a: &AttnCall<'_>, rows: usize) -> Result<()> {
        let (_block, q_heads, kv_heads, head_dim) = self.shape.attn();
        let layer = &self.layers[a.layer];
        let q = self.scratch.q.ptr() as *const f32;
        let kbase = layer.k_cache.ptr() as *const f32;
        let vbase = layer.v_cache.ptr() as *const f32;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let ao = self.scratch.attn_out.ptr() as *mut f32;
        // SAFETY: `q` is rows·q_heads·head_dim, both caches hold `start_pos + rows` rows, and
        // `ao` is rows·q_heads·head_dim; all live until the next device join.
        unsafe {
            launch_gqa_block_attend(
                q,
                kbase,
                vbase,
                q_heads,
                kv_heads,
                head_dim,
                rows,
                a.io.start_pos,
                self.model.sliding_window(),
                a.io.start_pos + rows,
                scale,
                ao,
                NULL_STREAM,
            )?;
        }
        unsafe { project(rows, ao, layer.o, a.out) }
    }

    fn mlp(&self, l: usize, (input, out): (*const f32, *mut f32), rows: usize) -> Result<()> {
        let inter = self.shape.intermediate;
        let layer = &self.layers[l];
        let (ga, up) = (
            self.scratch.mlp_a.ptr() as *mut f32,
            self.scratch.mlp_b.ptr() as *mut f32,
        );
        unsafe { project(rows, input, layer.gate, ga)? };
        unsafe { project(rows, input, layer.up, up)? };
        // SAFETY: `ga`/`up` are rows·inter f32, `ga` written in place.
        unsafe { launch_swiglu(ga, up, rows * inter, ga, NULL_STREAM)? };
        unsafe { project(rows, ga, layer.down, out) }
    }

    /// Final norm on rows `1..block`, the target's head, the logit transform, the top-16, and
    /// the selector (v2) or rank-0 argmax (v1).
    fn finish(&mut self, io: &DraftIo<'_>, block: usize) -> Result<Vec<u32>> {
        let (hidden, vocab) = (self.shape.hidden, self.shape.vocab);
        let rows = block - 1;
        let (x, dh) = (
            self.scratch.x.ptr() as *const f32,
            self.scratch.dh.ptr() as *mut f32,
        );
        let eps = self.model.eps() as f32;
        for r in 1..block {
            // SAFETY: `x` and `dh` are block·hidden f32; row `r-1` of `dh` is inside.
            unsafe {
                launch_rmsnorm_single(
                    x.add(r * hidden),
                    self.final_norm,
                    hidden,
                    eps,
                    dh.add((r - 1) * hidden),
                )?;
            }
        }
        let logits = self.scratch.logits.ptr() as *mut f32;
        unsafe { project(rows, dh, Proj::Bf16(io.head), logits)? };
        if let Some((mult, cap)) = logit_transform(&self.model) {
            unsafe { launch_logit_softcap(logits, rows * vocab, mult, cap, NULL_STREAM)? };
        }
        let (tv, ti) = (
            self.scratch.topk_vals.ptr() as *mut f32,
            self.scratch.topk_idx.ptr() as *mut i32,
        );
        unsafe { launch_row_topk16_f32(logits, tv, ti, rows, vocab, NULL_STREAM)? };
        self.scratch
            .topk_vals
            .copy_out_prefix(&mut self.host_vals, rows * TOP_K * 4)?;
        self.scratch
            .topk_idx
            .copy_out_prefix(&mut self.host_idx, rows * TOP_K * 4)?;
        let unary = decode_words(&self.host_vals, f32::from_le_bytes);
        let indices = decode_words(&self.host_idx, i32::from_le_bytes);

        let Some(sel) = &self.selector else {
            // v1 takes the plain argmax; rank 0 of the top-16 is that argmax, tie rule included.
            return indices
                .chunks_exact(TOP_K)
                .map(|c| {
                    ensure!(c[0] >= 0, "the top-16 left a padding argmax");
                    Ok(c[0] as u32)
                })
                .collect();
        };
        let rank = sel.rank;
        let hp_buf = self
            .scratch
            .hp
            .as_ref()
            .context("a selector without its hidden projection buffer")?;
        let hp = hp_buf.ptr() as *mut f32;
        let weight = self
            .hidden_proj
            .context("a selector without its hidden projection weight")?;
        unsafe { project(rows, dh, Proj::Bf16(weight), hp)? };
        hp_buf.copy_out_prefix(&mut self.host_hp, rows * rank * 4)?;
        let hidden_rows = decode_words(&self.host_hp, f32::from_le_bytes);
        sel.select(
            io.anchor_tok,
            Candidates {
                unary: &unary,
                indices: &indices,
                hidden: &hidden_rows,
                rows,
            },
        )
    }
}

/// The logit transform: DFlash2's `(output_multiplier, softcap)`, v1's identity.
fn logit_transform(model: &DrafterModel) -> Option<(f32, f32)> {
    let p = model.selector()?;
    let cap = p.final_logit_softcapping?;
    Some((p.output_multiplier as f32, cap as f32))
}

/// Little-endian 4-byte words from a D2H buffer, reinterpreted by `from` — the f32 values and
/// the i32 indices the top-16 kernel writes both arrive this way.
fn decode_words<T>(bytes: &[u8], from: fn([u8; 4]) -> T) -> Vec<T> {
    bytes
        .chunks_exact(4)
        .map(|c| from([c[0], c[1], c[2], c[3]]))
        .collect()
}
