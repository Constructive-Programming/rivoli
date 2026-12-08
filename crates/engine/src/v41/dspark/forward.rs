//! The DSpark drafter's forward pass: the prompt's window seeding (`prefill`), the 5-token
//! draft (`draft_hidden`), and the Markov head's logit bias (`markov_bias`).
//!
//! Ported from `inference/model.py`'s `DSparkBlock.forward` / `forward_embed` / `forward_head`
//! and `DSparkAttention.forward`. Three facts from that source are load-bearing here:
//!
//! * **`main_x` is computed ONCE and shared by all three stages.** `Transformer.forward_spec`
//!   calls `mtp[0].forward_embed` and hands the result to every `DSparkBlock`; each stage's
//!   attention derives its own `main_kv` from it at the MAIN model's position `start_pos`.
//! * **The draft rows are one step AHEAD of the main model.** Their rotary positions are
//!   `start_pos + 1 .. start_pos + block`, which is why the ring slot written is
//!   `start_pos % window` and the attention row list is
//!   `[0 .. min(window, start_pos + 1)) ∪ [window .. window + block)` over
//!   `[window_kv ‖ draft_kv]`.
//! * **The hyper-connection mixes are shift-by-one.** A sublayer collapses the stream with the
//!   `pre_mix` its PREDECESSOR produced and hands its own to the next one; the first is the
//!   identity `[1, 0, 0, 0]` and the last is the final collapse before `norm`.
//!
//! Everything runs on `self.pin.dev` under one [`DeviceGuard`]: the launches take the calling
//! thread's current device, and the types do not say which one that is.

use super::DsparkDrafter;
use crate::device::as_le_bytes;
use crate::v4::forward::{HcExpand, HcMix, SubNorm, hc_post, hc_pre, sub_norm};
use crate::v41::geometry::FP8_BLOCK;
use anyhow::{Context, Result, ensure};
use rivoli_artifact::quant::read_f32;
use rivoli_backend::{
    DeviceGuard, ExpertDescF4, NULL_STREAM, launch_act_quant_f8_prefix,
    launch_embed_bf16_row_bcast, launch_gather_attn_shared_kv, launch_gemv_bf16, launch_gemv_f32,
    launch_gemv_fp8_bf16, launch_hc_head_collapse, launch_moe_acc_drain,
    launch_moe_expert_range_f4_batch, launch_rmsnorm_batch, launch_rope_adjacent,
    launch_swiglu_clamped_bf16, memcpy_dtod_async,
};
use rivoli_core::routing::{RoutePolicy, RouteScratch, route_into};

/// Deduplicated expert ids and per-row `(expert_id, weight)` picks for one batched MoE chunk.
type ChunkRoutes = (Vec<usize>, Vec<Vec<(usize, f32)>>);

impl DsparkDrafter {
    /// The 5-row draft: `[seed_embed, noise × 4]` through 3 DSpark layers, collapsed and normed.
    ///
    /// `main_hidden` is `[3 · dim]` — the LAST token's captured mean hiddens. `seed_embed` and
    /// `noise_embed` are the `[dim]` embeddings of the seed token and of
    /// `dspark_noise_token_id`; rows 1.. carry the noise embedding. Returns the collapsed,
    /// normed hidden `[block · dim]` the head and Markov head consume.
    ///
    /// Enqueue the full 3-layer draft forward on `self.pin.dev` and copy the resulting
    /// `[block · dim]` f32 bytes into `out_bytes` (zero per-step Vec allocations).
    ///
    /// When `main_hidden` is `None`, the caller already committed `start_pos` into all 3 window
    /// KV rings (via `commit_window` overlapped with target layer 39 + head), so `draft_main`
    /// and the per-layer `main_kv` ring write are skipped.
    pub fn draft_hidden_bytes(
        &mut self,
        (main_hidden, start_pos): (Option<&[f32]>, usize),
        (seed_embed, noise_embed): (&[f32], &[f32]),
        out_bytes: &mut Vec<u8>,
    ) -> Result<()> {
        let g = self.geom;
        if let Some(mh) = main_hidden {
            ensure!(
                mh.len() == 3 * g.dim,
                "DSpark draft: {} main values, want {}",
                mh.len(),
                3 * g.dim
            );
        }
        ensure!(
            seed_embed.len() == g.dim && noise_embed.len() == g.dim,
            "DSpark draft: embeddings are {} and {}, want {}",
            seed_embed.len(),
            noise_embed.len(),
            g.dim
        );
        ensure!(
            start_pos > 0,
            "DSpark draft at start_pos 0 is the prefill's ring seeding, not a draft"
        );
        let _guard = DeviceGuard::enter(self.pin.dev)?;
        self.ensure_freqs(start_pos + g.block + 1)?;
        let write_main = if let Some(mh) = main_hidden {
            self.draft_main(mh)?;
            true
        } else {
            false
        };
        self.load_draft_inputs(seed_embed, noise_embed)?;
        self.init_pre_mix()?;
        for layer in 0..self.layers.len() {
            self.sublayer(layer, (false, write_main), start_pos)?;
            self.swap_pre_mix();
            self.sublayer(layer, (true, write_main), start_pos)?;
            self.swap_pre_mix();
        }
        self.collapse_and_norm()?;
        let n = g.block * g.dim;
        self.scratch
            .xw
            .copy_out_prefix(out_bytes, n * size_of::<f32>())
    }

    /// The 5-row draft: `[seed_embed, noise × 4]` through 3 DSpark layers, collapsed and normed.
    pub fn draft_hidden(
        &mut self,
        main_hidden: &[f32],
        embeds: (&[f32], &[f32]),
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        let mut bytes = std::mem::take(&mut self.hidden_bytes);
        let res = self.draft_hidden_bytes((Some(main_hidden), start_pos), embeds, &mut bytes);
        let out = res.map(|()| read_f32(&bytes));
        self.hidden_bytes = bytes;
        out
    }
    /// Compute `DSparkMarkovHead.forward` for `token_id` on primary GPU into `scratch.markov_out`.
    pub fn launch_markov_bias_primary(&self, token_id: u32) -> Result<*const f32> {
        let g = self.geom;
        ensure!(
            (token_id as usize) < g.vocab,
            "DSpark markov token {token_id} is outside the {} the artifact holds",
            g.vocab
        );
        let (embed, head) = (self.pin.markov_embed, self.pin.markov_head);
        let x = self.scratch.markov_x.ptr().cast_mut().cast::<f32>();
        let out = self.scratch.markov_out.ptr().cast_mut().cast::<f32>();
        // SAFETY: `markov_x`/`markov_out` and `markov_embed`/`markov_head` all live on primary GPU.
        unsafe {
            launch_embed_bf16_row_bcast(
                embed.packed,
                token_id as usize,
                g.markov_rank,
                1,
                x,
                NULL_STREAM,
            )?;
            launch_gemv_bf16(x, head.packed, head.o_dim, head.i_dim, 1, out, NULL_STREAM)?;
        }
        Ok(out.cast_const())
    }

    /// `DSparkMarkovHead.forward`'s logit bias for one token, into a caller-reused byte buffer.
    pub fn markov_bias_into(&mut self, token_id: u32, out_bytes: &mut Vec<u8>) -> Result<()> {
        self.launch_markov_bias_primary(token_id)?;
        self.scratch
            .markov_out
            .copy_out_prefix(out_bytes, self.geom.vocab * size_of::<f32>())
    }

    /// `DSparkMarkovHead.forward`'s logit bias for one token: `head(embed_row(token_id))`.
    pub fn markov_bias(&mut self, token_id: u32) -> Result<Vec<f32>> {
        let mut bytes = Vec::with_capacity(self.geom.vocab * size_of::<f32>());
        self.markov_bias_into(token_id, &mut bytes)?;
        Ok(read_f32(&bytes))
    }

    /// The shared rotary table, grown by doubling until it covers `positions`.
    pub(super) fn ensure_freqs(&mut self, positions: usize) -> Result<()> {
        if self.freqs_rows >= positions {
            return Ok(());
        }
        let mut rows = self.freqs_rows.max(super::FREQS_MIN_ROWS);
        while rows < positions {
            rows *= 2;
        }
        let table = crate::v4::rope::table(self.geom.rope_params(), rows);
        let mut buf = crate::secondary::SecondaryBuf::new(self.pin.dev, table.len() * 4)?;
        buf.copy_in_at(0, as_le_bytes(&table))?;
        self.freqs = Some(buf);
        self.freqs_rows = rows;
        Ok(())
    }

    fn freqs_ptr(&self) -> Result<*const f32> {
        self.freqs
            .as_ref()
            .map(|b| b.ptr().cast())
            .context("the DSpark rotary table was never built")
    }

    /// One KV row batch: `wkv` over `x`, its norm, its rotary position, and the in-place
    /// quantize every consumer's `wkv` reads.
    ///
    /// The prompt (position 0), the draft rows (`start_pos + 1`) and the main model's own row
    /// (`start_pos`) are this same chain at three positions, so it is written once.
    pub(super) fn kv_rows(
        &self,
        layer: usize,
        (x, dst): (*const f32, *mut f32),
        (rows, pos): (usize, usize),
    ) -> Result<()> {
        let g = self.geom;
        let (wkv, kv_norm) = {
            let lp = &self.pin.layers[layer];
            (lp.wkv, lp.kv_norm)
        };
        let freqs = self.freqs_ptr()?;
        // SAFETY: `x` is `rows · dim` quantized f32 and `dst` is `rows · head_dim`; `wkv` is a
        // pin placement at `[head_dim, dim]`; the rotary table covers `pos + rows` positions.
        unsafe {
            launch_gemv_fp8_bf16(
                x,
                wkv.packed,
                wkv.scale,
                rows,
                g.head_dim,
                g.dim,
                FP8_BLOCK,
                1,
                dst,
                NULL_STREAM,
            )?;
            launch_rmsnorm_batch(dst, kv_norm, rows, g.head_dim, g.eps, NULL_STREAM)?;
            launch_rope_adjacent(
                dst,
                freqs,
                rows,
                g.head_dim,
                g.rope_head_dim,
                pos,
                1,
                false,
                NULL_STREAM,
            )?;
            launch_act_quant_f8_prefix(
                dst,
                dst,
                rows,
                g.head_dim,
                g.head_dim,
                FP8_BLOCK,
                NULL_STREAM,
            )?;
        }
        Ok(())
    }

    /// `forward_embed`'s `main_x`, for one row: quantize, project, norm, quantize in place.
    fn draft_main(&mut self, main_hidden: &[f32]) -> Result<()> {
        self.scratch
            .main_hidden
            .copy_in_at(0, as_le_bytes(main_hidden))?;
        let (hidden, x) = (
            self.scratch.main_hidden.ptr_mut().cast::<f32>(),
            self.scratch.main_x.ptr_mut().cast::<f32>(),
        );
        self.main_embed_chain(hidden, x, 1)
    }

    /// Broadcast `seed_embed` (20 KB USB4 H2D) to row 0 and resident `noise_embed` (uploaded
    /// once) to rows 1.., `hc` times each on RX 5700 — avoiding a 400 KB USB4 upload per step.
    fn load_draft_inputs(&mut self, seed_embed: &[f32], noise_embed: &[f32]) -> Result<()> {
        let g = self.geom;
        if !self.noise_uploaded {
            self.scratch
                .noise_embed
                .copy_in_at(0, as_le_bytes(noise_embed))?;
            self.noise_uploaded = true;
        }
        self.scratch
            .seed_embed
            .copy_in_at(0, as_le_bytes(seed_embed))?;
        let row_bytes = g.dim * size_of::<f32>();
        let h0 = self.scratch.h[0].ptr_mut().cast::<f32>();
        let seed_ptr = self.scratch.seed_embed.ptr();
        let noise_ptr = self.scratch.noise_embed.ptr();
        // SAFETY: `h[0]` holds `block · hc · dim` f32; `seed_embed`/`noise_embed` hold `dim` f32;
        // all live on `self.pin.dev` and distinct.
        unsafe {
            for t in 0..g.block {
                let src = if t == 0 { seed_ptr } else { noise_ptr };
                for c in 0..g.hc {
                    let dst = h0.add((t * g.hc + c) * g.dim).cast();
                    memcpy_dtod_async(dst, src, row_bytes, NULL_STREAM)?;
                }
            }
        }
        Ok(())
    }

    /// `make_identity_pre_mix`: copy the constant `[1, 0, 0, 0]` template on device (zero USB4).
    fn init_pre_mix(&mut self) -> Result<()> {
        let bytes = self.geom.block * self.geom.hc * size_of::<f32>();
        // SAFETY: `pre_mix` and `init_pre_dev` are distinct `block · hc` f32 buffers on `pin.dev`.
        unsafe {
            memcpy_dtod_async(
                self.scratch.pre_mix.ptr_mut(),
                self.scratch.init_pre_dev.ptr(),
                bytes,
                NULL_STREAM,
            )?;
        }
        self.cur = 0;
        Ok(())
    }

    fn swap_pre_mix(&mut self) {
        std::mem::swap(&mut self.scratch.pre_mix, &mut self.scratch.head_pre);
    }

    /// One `Block.forward` half: the sandwich, then attention or the MoE, then the expansion.
    fn sublayer(
        &mut self,
        layer: usize,
        (ffn, write_main): (bool, bool),
        start_pos: usize,
    ) -> Result<()> {
        let g = self.geom;
        let sn = {
            let lp = &self.pin.layers[layer];
            sub_norm((lp.hc_attn, lp.attn_norm), (lp.hc_ffn, lp.ffn_norm), ffn)
        };
        let cur = self.cur;
        let h = self.scratch.h[cur].ptr().cast::<f32>();
        let pre = self.scratch.pre_mix.ptr().cast::<f32>();
        let xw = self.scratch.xw.ptr_mut().cast::<f32>();
        let sub = self.scratch.sub.ptr_mut().cast::<f32>();
        let m = g.block;
        self.hc_tables(sn, (h, sub))?;
        // The collapse uses the INCOMING mix, which is what makes the discipline shift-by-one.
        self.blend((h, pre, xw), (m, g.hc, g.dim))?;
        // SAFETY: `xw` is `m · dim` and `sn.norm` is the half's `[dim]` norm weight.
        unsafe { launch_rmsnorm_batch(xw, sn.norm, m, g.dim, g.eps, NULL_STREAM)? };
        match ffn {
            true => self.moe(layer)?,
            false => self.attention(layer, start_pos, write_main)?,
        }
        let y = self.scratch.h[1 - cur].ptr_mut().cast::<f32>();
        let (post, comb) = (
            self.scratch.post.ptr().cast::<f32>(),
            self.scratch.comb.ptr().cast::<f32>(),
        );
        // (`dst != cur`), `post`/`comb` are the tables `hc_tables` wrote above.
        unsafe {
            hc_post(HcExpand {
                x: sub,
                y,
                residual: h,
                post,
                comb,
                m,
                hc: g.hc,
                dim: g.dim,
                stream: NULL_STREAM,
            })?;
        }
        self.cur = 1 - cur;
        Ok(())
    }

    /// The sandwich's pre-mix half: `hc_pre`'s `(post, comb)` tables and the NEXT sublayer's
    /// `pre_mix`, both over `h` (`[m, hc, dim]`) with this half's `hc` weights.
    ///
    /// `y` is `hc_pre`'s collapse output, which this half does not use (the collapse below runs
    /// the INCOMING mix); `hc_head_collapse` overwrites it, so it is the `sub` scratch. The two
    /// kernels' `base`/`scale` order is OPPOSITE (`HcMix`'s doc) — written beside each other
    /// here, a transposition has one place to be seen.
    fn hc_tables(&mut self, sn: SubNorm, (h, y): (*const f32, *mut f32)) -> Result<()> {
        let g = self.geom;
        let (m, n_hc, n_dim, eps, hc_eps) = (g.block, g.hc, g.dim, g.eps, g.hc_eps);
        let (post, comb) = (
            self.scratch.post.ptr_mut().cast::<f32>(),
            self.scratch.comb.ptr_mut().cast::<f32>(),
        );
        let next = self.scratch.head_pre.ptr_mut().cast::<f32>();
        // SAFETY: `h` is `m · hc · dim`; `y` is `m · dim`; `post` is `m · hc`; `comb` is
        // `m · hc · hc`; `next` is `m · hc`; none aliases `h`; one null stream orders them.
        unsafe {
            hc_pre(HcMix {
                h,
                w: sn.w,
                m,
                hc: n_hc,
                dim: n_dim,
                iters: g.hc_iters,
                eps,
                hc_eps,
                y,
                post,
                comb,
                stream: NULL_STREAM,
            })?;
            launch_hc_head_collapse(
                h,
                sn.w.func,
                sn.w.base,
                sn.w.scale,
                next,
                y,
                m,
                n_hc,
                n_dim,
                eps,
                hc_eps,
                NULL_STREAM,
            )
        }
    }

    /// `hc_pre`'s collapse of `[rows, hc, dim]` through `pre` into `dst` (`rivoli_hc_blend_only`).
    fn blend(
        &self,
        (h, pre, dst): (*const f32, *const f32, *mut f32),
        (rows, hc, dim): (usize, usize, usize),
    ) -> Result<()> {
        // SAFETY: `h` is `rows · hc · dim`, `pre` is `rows · hc`, `dst` is `rows · dim`, all on
        // this device, and `dst` does not alias either input.
        let rc = unsafe {
            rivoli_backend::rivoli_hc_blend_only((h, pre, dst), (rows, hc, dim), NULL_STREAM)
        };
        ensure!(rc == 0, "hc_blend_only failed with status {rc}");
        Ok(())
    }

    /// `DSparkAttention.forward` for a draft step: ring slot, concatenation, then the attend.
    fn attention(&mut self, layer: usize, start_pos: usize, write_main: bool) -> Result<()> {
        let g = self.geom;
        self.qkv_chain(layer, start_pos, write_main)?;
        let cache = self.layers[layer].window_kv.ptr_mut().cast::<f32>();
        let main_kv = self.scratch.main_kv.ptr().cast::<f32>();
        let kv = self.scratch.kv.ptr().cast::<f32>();
        let cat = self.scratch.kv_cat.ptr_mut().cast::<f32>();
        let (win, hd, m) = (g.window, g.head_dim, g.block);
        let row = hd * size_of::<f32>();
        // SAFETY: `cache` is `win · hd` and `slot < win`; `cat` is `(win + m) · hd`; `kv` is
        // `m · hd`; the copies are between distinct allocations.
        unsafe {
            if write_main {
                let slot = start_pos % win;
                memcpy_dtod_async(
                    cache.add(slot * hd).cast(),
                    main_kv.cast(),
                    row,
                    NULL_STREAM,
                )?;
            }
            memcpy_dtod_async(cat.cast(), cache.cast(), win * row, NULL_STREAM)?;
            memcpy_dtod_async(cat.add(win * hd).cast(), kv.cast(), m * row, NULL_STREAM)?;
        }
        let visible = (start_pos + 1).min(win);
        self.upload_idxs(visible, visible + m)?;
        self.attend_project(layer, start_pos, visible + m)
    }

    /// The q chain, then the draft KV rows and (when `write_main`) the main model's own row
    /// through [`Self::kv_rows`].
    fn qkv_chain(&mut self, layer: usize, start_pos: usize, write_main: bool) -> Result<()> {
        let g = self.geom;
        let (wq_a, wq_b, q_norm) = {
            let lp = &self.pin.layers[layer];
            (lp.wq_a, lp.wq_b, lp.q_norm)
        };
        let freqs = self.freqs_ptr()?;
        let s = &mut self.scratch;
        let xw = s.xw.ptr().cast::<f32>();
        let xq = s.xq.ptr_mut().cast::<f32>();
        let qr = s.qr.ptr_mut().cast::<f32>();
        let q = s.q.ptr_mut().cast::<f32>();
        let kv = s.kv.ptr_mut().cast::<f32>();
        let main_x = s.main_x.ptr().cast::<f32>();
        let main_kv = s.main_kv.ptr_mut().cast::<f32>();
        let (m, hd, nh) = (g.block, g.head_dim, g.n_heads);
        let (dim, ql, rd) = (g.dim, g.q_lora, g.rope_head_dim);
        // SAFETY: every destination is scratch sized for `m` rows at its own width; every weight
        // is a pin placement; the rotary table covers `start_pos + 1 + m` positions; one null
        // stream orders the chain.
        unsafe {
            launch_act_quant_f8_prefix(xw, xq, m, dim, dim, FP8_BLOCK, NULL_STREAM)?;
            launch_gemv_fp8_bf16(
                xq,
                wq_a.packed,
                wq_a.scale,
                m,
                ql,
                dim,
                FP8_BLOCK,
                1,
                qr,
                NULL_STREAM,
            )?;
            launch_rmsnorm_batch(qr, q_norm, m, ql, g.eps, NULL_STREAM)?;
            launch_act_quant_f8_prefix(qr, qr, m, ql, ql, FP8_BLOCK, NULL_STREAM)?;
            launch_gemv_fp8_bf16(
                qr,
                wq_b.packed,
                wq_b.scale,
                m,
                nh * hd,
                ql,
                FP8_BLOCK,
                1,
                q,
                NULL_STREAM,
            )?;
            launch_rope_adjacent(
                q,
                freqs,
                m * nh,
                hd,
                rd,
                start_pos + 1,
                nh,
                false,
                NULL_STREAM,
            )?;
        }
        self.kv_rows(layer, (xq, kv), (m, start_pos + 1))?;
        if write_main {
            self.kv_rows(layer, (main_x, main_kv), (1, start_pos))?;
        }
        Ok(())
    }

    /// The gathered attention, the inverse rotation, and the grouped `wo_a` / `wo_b`.
    fn attend_project(&mut self, layer: usize, start_pos: usize, topk: usize) -> Result<()> {
        let g = self.geom;
        let (wo_a, wo_b, sink) = {
            let lp = &self.pin.layers[layer];
            (lp.wo_a, lp.wo_b, lp.attn_sink)
        };
        let freqs = self.freqs_ptr()?;
        let s = &mut self.scratch;
        let q = s.q.ptr().cast::<f32>();
        let cat = s.kv_cat.ptr().cast::<f32>();
        let idxs = s.idxs.ptr().cast::<i32>();
        let o = s.o.ptr_mut().cast::<f32>();
        let y = s.y.ptr_mut().cast::<f32>();
        let sub = s.sub.ptr_mut().cast::<f32>();
        let (m, hd, nh) = (g.block, g.head_dim, g.n_heads);
        let (gw, gr) = (g.group_width(), g.groups_lora());
        let softmax_scale = (hd as f32).powf(-0.5);
        // SAFETY: `q` is `m · nh · hd`, `cat` is `(window + m) · hd` and `topk` names only rows
        // inside it, `idxs` is `m · topk` i32, `o` is `m · nh · hd`; the weight is a pin
        // placement; one null stream orders them.
        unsafe {
            launch_gather_attn_shared_kv(
                q,
                cat,
                sink,
                idxs,
                m,
                nh,
                hd,
                topk,
                softmax_scale,
                o,
                NULL_STREAM,
            )?;
            launch_rope_adjacent(
                o,
                freqs,
                m * nh,
                hd,
                g.rope_head_dim,
                start_pos + 1,
                nh,
                true,
                NULL_STREAM,
            )?;
        }
        // The grouped pair: each `gemv` reads a quantized activation, and `y` is both `wo_a`'s
        // output and `wo_b`'s input, so the quantize rides inside the loop over `(n, k)`.
        let chain = [
            (o, wo_a, (gr, gw), g.o_groups, y),
            (y, wo_b, (g.dim, gr), 1, sub),
        ];
        for (src, w, (n, k), groups, dst) in chain {
            let span = k * groups;
            // SAFETY: `src` is `m · span` quantized in place; `w` is a pin placement at
            // `[n, k]`; `dst` is `m · n`; one null stream orders the loop's two launches.
            unsafe {
                launch_act_quant_f8_prefix(src, src, m, span, span, FP8_BLOCK, NULL_STREAM)?;
                launch_gemv_fp8_bf16(
                    src,
                    w.packed,
                    w.scale,
                    m,
                    n,
                    k,
                    FP8_BLOCK,
                    groups,
                    dst,
                    NULL_STREAM,
                )?;
            }
        }
        Ok(())
    }

    /// `get_dspark_topk_idxs`: the same row list for every draft row —
    /// `[0 .. visible) ∪ [window .. window + block)` over the concatenated buffer.
    /// Cached once uploaded for a given `visible`, eliminating USB4 H2D once `visible == window`.
    fn upload_idxs(&mut self, visible: usize, topk: usize) -> Result<()> {
        if self.idx_uploaded_visible == Some(visible) {
            return Ok(());
        }
        let g = self.geom;
        let mut n = 0;
        for _ in 0..g.block {
            for i in 0..visible {
                self.idx_host[n] = i as i32;
                n += 1;
            }
            for i in 0..g.block {
                self.idx_host[n] = (g.window + i) as i32;
                n += 1;
            }
        }
        debug_assert_eq!(n, g.block * topk);
        self.scratch
            .idxs
            .copy_in_at(0, as_le_bytes(&self.idx_host[..n]))?;
        self.idx_uploaded_visible = Some(visible);
        Ok(())
    }

    /// `MoE.forward`: the router (batched in pairs via `gemv_f32` r2), shared expert, then
    /// deduplicated `R = 2..=4` batched MXFP4 experts across the 5 draft rows.
    fn moe(&mut self, layer: usize) -> Result<()> {
        let g = self.geom;
        let (gate_w, shared) = {
            let lp = &self.pin.layers[layer];
            (lp.gate_w, lp.shared)
        };
        let xw = self.scratch.xw.ptr().cast::<f32>();
        let xq = self.scratch.xq.ptr_mut().cast::<f32>();
        let logits = self.scratch.gate_logits.ptr_mut().cast::<f32>();
        // SAFETY: `xw` is `block · dim` and `xq` the same; `gate_w` is `[n_experts, dim]`;
        // `logits` is `block · n_experts`. `dim % 4 == 0`, so `nrow = 2` is bit-identical to `1`.
        unsafe {
            let mut t = 0usize;
            while t < g.block {
                let r = (g.block - t).min(2);
                launch_gemv_f32(
                    xw.add(t * g.dim),
                    gate_w,
                    g.n_experts,
                    g.dim,
                    r,
                    logits.add(t * g.n_experts),
                    NULL_STREAM,
                )?;
                t += r;
            }
            launch_act_quant_f8_prefix(xw, xq, g.block, g.dim, g.dim, FP8_BLOCK, NULL_STREAM)?;
        }
        // The one blocking D2H per layer: routing is host math.
        self.scratch
            .gate_logits
            .copy_out_prefix(&mut self.gl_host, g.block * g.n_experts * size_of::<f32>())?;
        self.shared_expert(shared)?;
        self.routed_batched(layer)
    }
    /// The always-resident fp8 shared expert over every draft row, into `sub`.
    fn shared_expert(&mut self, shared: crate::resident::Fp8Mlp) -> Result<()> {
        let g = self.geom;
        let s = &mut self.scratch;
        let xq = s.xq.ptr().cast::<f32>();
        let gate = s.shared_g.ptr_mut().cast::<f32>();
        let up = s.shared_u.ptr_mut().cast::<f32>();
        let sub = s.sub.ptr_mut().cast::<f32>();
        let (m, inter, dim) = (g.block, g.inter, g.dim);
        // SAFETY: `xq` is `m · dim` quantized f32, `gate`/`up` are `m · inter`, `sub` is
        // `m · dim`; the three weights are pin placements; one null stream orders the chain.
        unsafe {
            for (w, dst) in [(shared.gate, gate), (shared.up, up)] {
                launch_gemv_fp8_bf16(
                    xq,
                    w.packed,
                    w.scale,
                    m,
                    inter,
                    dim,
                    FP8_BLOCK,
                    1,
                    dst,
                    NULL_STREAM,
                )?;
            }
            launch_swiglu_clamped_bf16(gate, up, m * g.inter, g.swiglu_limit, gate, NULL_STREAM)?;
            launch_act_quant_f8_prefix(gate, gate, m, g.inter, g.inter, FP8_BLOCK, NULL_STREAM)?;
            launch_gemv_fp8_bf16(
                gate,
                shared.down.packed,
                shared.down.scale,
                m,
                g.dim,
                g.inter,
                FP8_BLOCK,
                1,
                sub,
                NULL_STREAM,
            )?;
        }
        Ok(())
    }

    /// Route all `g.block` draft rows on host, pack BOTH chunks' (`r=4` + tail `r=1`) descriptors
    /// and weights into one contiguous USB4 upload each (halving USB4 H2D syncs per layer), and
    /// launch both MXFP4 chunks back-to-back without an intervening host stall.
    fn routed_batched(&mut self, layer: usize) -> Result<()> {
        let g = self.geom;
        let r0 = g.block.min(4);
        let r1 = g.block.saturating_sub(r0);
        let (n0, n1) = self.pack_all_chunks(layer, r0, r1)?;
        self.launch_routed_chunk((0, r0), (0, n0), 0)?;
        if r1 > 0 {
            self.launch_routed_chunk((r0, r1), (n0, n1), n0 * r0)?;
        }
        Ok(())
    }

    /// Route one row `t` on host and return its `(expert_id, normalized_weight)` pairs.
    fn route_one(&mut self, layer: usize, t: usize) -> Result<Vec<(usize, f32)>> {
        let g = self.geom;
        let n = g.n_experts;
        let logits = &self.gl_host[t * n * 4..(t + 1) * n * 4];
        let bias_ptr = self.pin.layers[layer].bias.as_ptr();
        // SAFETY: the pin's bias is `n_experts` f32 and lives as long as the drafter.
        let bias = unsafe { std::slice::from_raw_parts(bias_ptr, n) };
        route_into(
            logits,
            bias,
            RoutePolicy {
                top_k: g.top_k,
                scoring: rivoli_core::num::Scoring::SqrtSoftplus,
            },
            RouteScratch {
                scores: &mut self.scores,
                choice: &mut self.choice,
                sel: &mut self.sel,
            },
        );
        let sum: f32 = self.sel.iter().map(|&e| self.scores[e]).sum();
        ensure!(
            sum > 0.0 && sum.is_finite(),
            "layer {layer} row {t}: routing weights sum to {sum}"
        );
        let scale = g.route_scale / sum;
        Ok(self
            .sel
            .iter()
            .map(|&e| (e, self.scores[e] * scale))
            .collect())
    }

    /// Pack chunk 0 (`[0..r0)`) and optional tail chunk 1 (`[r0..r0+r1)`) into `descs_host` /
    /// `wexpert_host` and upload both in ONE pair of USB4 copies per layer (instead of two).
    fn pack_all_chunks(&mut self, layer: usize, r0: usize, r1: usize) -> Result<(usize, usize)> {
        let r0_routes = self.collect_chunk_routes(layer, 0, r0)?;
        let n0 = r0_routes.0.len();
        self.fill_chunk_tables(layer, &r0_routes, (0, 0));
        let (n1, w_total) = if r1 > 0 {
            let r1_routes = self.collect_chunk_routes(layer, r0, r1)?;
            let n1 = r1_routes.0.len();
            self.fill_chunk_tables(layer, &r1_routes, (n0, n0 * r0));
            (n1, n0 * r0 + n1 * r1)
        } else {
            (0, n0 * r0)
        };
        let n_total = n0 + n1;
        self.scratch
            .descs
            .copy_in_at(0, as_le_bytes(&self.descs_host[..n_total]))?;
        self.scratch
            .wexpert
            .copy_in_at(0, as_le_bytes(&self.wexpert_host[..w_total]))?;
        Ok((n0, n1))
    }

    /// Route `r` rows `[t0 .. t0 + r)` and collect their deduplicated expert union.
    fn collect_chunk_routes(&mut self, layer: usize, t0: usize, r: usize) -> Result<ChunkRoutes> {
        let mut union = Vec::with_capacity(r * self.geom.top_k);
        let mut rows_sel = Vec::with_capacity(r);
        for row in 0..r {
            let picks = self.route_one(layer, t0 + row)?;
            for &(e, _) in &picks {
                if !union.contains(&e) {
                    union.push(e);
                }
            }
            rows_sel.push(picks);
        }
        Ok((union, rows_sel))
    }

    /// Populate `descs_host[d_off..]` and expert-major `wexpert_host[w_off..]` from one chunk.
    fn fill_chunk_tables(
        &mut self,
        layer: usize,
        (union, rows_sel): &ChunkRoutes,
        (d_off, w_off): (usize, usize),
    ) {
        let (off, slot, base) = {
            let lp = &self.pin.layers[layer];
            (lp.expert_off, lp.expert_slot, lp.experts.ptr())
        };
        let (r, n_desc) = (rows_sel.len(), union.len());
        for (u, &e) in union.iter().enumerate() {
            // SAFETY: `e < n_experts` and the slab holds `n_experts · slot` bytes.
            let picked = unsafe { crate::routed::slot_at(base.add(e * slot), &off) };
            self.descs_host[d_off + u] = crate::secondary_moe::desc_of(&picked);
        }
        self.wexpert_host[w_off..w_off + n_desc * r].fill(0.0);
        for (row, picks) in rows_sel.iter().enumerate() {
            for &(e, w) in picks {
                if let Some(u) = union.iter().position(|&id| id == e) {
                    self.wexpert_host[w_off + u * r + row] = w;
                }
            }
        }
    }

    /// Dispatch one `r`-row MXFP4 chunk (`1..=4`) at descriptor/weight offsets `(d_off, w_off)`.
    fn launch_routed_chunk(
        &mut self,
        (t0, r): (usize, usize),
        (d_off, n_desc): (usize, usize),
        w_off: usize,
    ) -> Result<()> {
        let g = self.geom;
        let xq = self.scratch.xq.ptr().cast::<f32>();
        let descs = self.scratch.descs.ptr().cast::<ExpertDescF4>();
        let wexpert = self.scratch.wexpert.ptr().cast::<f32>();
        let h = self.scratch.moe_h.ptr_mut().cast::<f32>();
        let acc = self.scratch.acc.ptr_mut().cast::<u64>();
        let sub = self.scratch.sub.ptr_mut().cast::<f32>();
        // SAFETY: `descs + d_off` holds `n_desc`; `wexpert + w_off` holds `r * n_desc`.
        unsafe {
            launch_moe_expert_range_f4_batch(
                xq.add(t0 * g.dim),
                g.dim,
                g.inter,
                0,
                n_desc,
                n_desc,
                descs.add(d_off),
                wexpert.add(w_off),
                g.swiglu_limit,
                h,
                acc,
                r,
                NULL_STREAM,
            )?;
            for row in 0..r {
                launch_moe_acc_drain(
                    sub.add((t0 + row) * g.dim),
                    acc.add(row * g.dim),
                    g.dim,
                    1,
                    1.0,
                    NULL_STREAM,
                )?;
            }
        }
        Ok(())
    }

    /// `forward_head`'s first half: the last mix's collapse, then the model norm.
    fn collapse_and_norm(&mut self) -> Result<()> {
        let g = self.geom;
        let h = self.scratch.h[self.cur].ptr().cast::<f32>();
        let pre = self.scratch.pre_mix.ptr().cast::<f32>();
        let xw = self.scratch.xw.ptr_mut().cast::<f32>();
        self.blend((h, pre, xw), (g.block, g.hc, g.dim))?;
        // SAFETY: `xw` is `block · dim` and `pin.norm` is the final `[dim]` norm weight.
        unsafe { launch_rmsnorm_batch(xw, self.pin.norm, g.block, g.dim, g.eps, NULL_STREAM) }
    }
}
