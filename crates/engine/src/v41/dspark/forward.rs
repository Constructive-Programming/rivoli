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
    launch_moe_expert_range_f4, launch_rmsnorm_batch, launch_rope_adjacent,
};
use rivoli_backend::{launch_swiglu_clamped_bf16, memcpy_dtod_async};
use rivoli_core::num::Scoring;
use rivoli_core::routing::{RoutePolicy, RouteScratch, route_into};

impl DsparkDrafter {
    /// The 5-row draft: `[seed_embed, noise × 4]` through 3 DSpark layers, collapsed and normed.
    ///
    /// `main_hidden` is `[3 · dim]` — the LAST token's captured mean hiddens. `seed_embed` and
    /// `noise_embed` are the `[dim]` embeddings of the seed token and of
    /// `dspark_noise_token_id`; rows 1.. carry the noise embedding. Returns the collapsed,
    /// normed hidden `[block · dim]` the head and Markov head consume.
    ///
    /// The two embeddings are ONE tuple parameter because they are one input — the block's row
    /// 0 and its rows 1.. — and the arity gate refuses the flat five-argument form.
    pub fn draft_hidden(
        &mut self,
        main_hidden: &[f32],
        (seed_embed, noise_embed): (&[f32], &[f32]),
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        let g = self.geom;
        ensure!(
            main_hidden.len() == 3 * g.dim,
            "DSpark draft: {} main values, want {}",
            main_hidden.len(),
            3 * g.dim
        );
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
        self.draft_main(main_hidden)?;
        self.load_draft_inputs(seed_embed, noise_embed)?;
        self.init_pre_mix()?;
        for layer in 0..self.layers.len() {
            self.sublayer(layer, false, start_pos)?;
            self.swap_pre_mix();
            self.sublayer(layer, true, start_pos)?;
            self.swap_pre_mix();
        }
        self.collapse_and_norm()?;
        let n = g.block * g.dim;
        let mut bytes = Vec::with_capacity(n * size_of::<f32>());
        self.scratch
            .xw
            .copy_out_prefix(&mut bytes, n * size_of::<f32>())?;
        Ok(read_f32(&bytes))
    }

    /// `DSparkMarkovHead.forward`'s logit bias for one token, into a caller-reused byte buffer.
    pub fn markov_bias_into(&mut self, token_id: u32, out_bytes: &mut Vec<u8>) -> Result<()> {
        let g = self.geom;
        ensure!(
            (token_id as usize) < g.vocab,
            "DSpark markov token {token_id} is outside the {} the artifact holds",
            g.vocab
        );
        let _guard = DeviceGuard::enter(self.pin.dev)?;
        let (embed, head) = (self.pin.markov_embed, self.pin.markov_head);
        let x = self.scratch.markov_x.ptr_mut().cast::<f32>();
        let out = self.scratch.markov_out.ptr_mut().cast::<f32>();
        // SAFETY: `markov_x` is `markov_rank` f32 and `markov_out` is `vocab` f32; the two bf16
        // weights are pin placements at the dims they carry; one null stream orders the pair.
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
        self.scratch
            .markov_out
            .copy_out_prefix(out_bytes, g.vocab * size_of::<f32>())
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

    /// Broadcast the seed embedding to row 0 and the noise embedding to rows 1.., `hc` times.
    fn load_draft_inputs(&mut self, seed_embed: &[f32], noise_embed: &[f32]) -> Result<()> {
        let g = self.geom;
        let mut host = vec![0.0f32; g.block * g.hc * g.dim];
        for t in 0..g.block {
            let src = if t == 0 { seed_embed } else { noise_embed };
            for c in 0..g.hc {
                let at = (t * g.hc + c) * g.dim;
                host[at..at + g.dim].copy_from_slice(src);
            }
        }
        self.scratch.h[0].copy_in_at(0, as_le_bytes(&host))
    }

    /// `make_identity_pre_mix`: `[1, 0, 0, 0]` per draft row.
    fn init_pre_mix(&mut self) -> Result<()> {
        let g = self.geom;
        let mut host = vec![0.0f32; g.block * g.hc];
        for t in 0..g.block {
            host[t * g.hc] = 1.0;
        }
        self.scratch.pre_mix.copy_in_at(0, as_le_bytes(&host))?;
        self.cur = 0;
        Ok(())
    }

    fn swap_pre_mix(&mut self) {
        std::mem::swap(&mut self.scratch.pre_mix, &mut self.scratch.head_pre);
    }

    /// One `Block.forward` half: the sandwich, then attention or the MoE, then the expansion.
    fn sublayer(&mut self, layer: usize, ffn: bool, start_pos: usize) -> Result<()> {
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
            false => self.attention(layer, start_pos)?,
        }
        let y = self.scratch.h[1 - cur].ptr_mut().cast::<f32>();
        let (post, comb) = (
            self.scratch.post.ptr().cast::<f32>(),
            self.scratch.comb.ptr().cast::<f32>(),
        );
        // SAFETY: `sub` is `m · dim`, `residual` and `y` are `m · hc · dim` and DISTINCT buffers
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
    fn attention(&mut self, layer: usize, start_pos: usize) -> Result<()> {
        let g = self.geom;
        self.qkv_chain(layer, start_pos)?;
        let cache = self.layers[layer].window_kv.ptr_mut().cast::<f32>();
        let main_kv = self.scratch.main_kv.ptr().cast::<f32>();
        let kv = self.scratch.kv.ptr().cast::<f32>();
        let cat = self.scratch.kv_cat.ptr_mut().cast::<f32>();
        let (win, hd, m) = (g.window, g.head_dim, g.block);
        let row = hd * size_of::<f32>();
        // SAFETY: `cache` is `win · hd` and `slot < win`; `cat` is `(win + m) · hd`; `kv` is
        // `m · hd`; the three copies are between distinct allocations.
        unsafe {
            let slot = start_pos % win;
            memcpy_dtod_async(
                cache.add(slot * hd).cast(),
                main_kv.cast(),
                row,
                NULL_STREAM,
            )?;
            memcpy_dtod_async(cat.cast(), cache.cast(), win * row, NULL_STREAM)?;
            memcpy_dtod_async(cat.add(win * hd).cast(), kv.cast(), m * row, NULL_STREAM)?;
        }
        let visible = (start_pos + 1).min(win);
        self.upload_idxs(visible, visible + m)?;
        self.attend_project(layer, start_pos, visible + m)
    }

    /// The q chain, then the draft KV rows and the main model's own row through
    /// [`Self::kv_rows`].
    fn qkv_chain(&mut self, layer: usize, start_pos: usize) -> Result<()> {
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
        self.kv_rows(layer, (main_x, main_kv), (1, start_pos))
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
    fn upload_idxs(&mut self, visible: usize, topk: usize) -> Result<()> {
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
            .copy_in_at(0, as_le_bytes(&self.idx_host[..n]))
    }

    /// `MoE.forward`: the router, the shared expert, then 3 resident MXFP4 experts per row.
    fn moe(&mut self, layer: usize) -> Result<()> {
        let g = self.geom;
        let (gate_w, shared) = {
            let lp = &self.pin.layers[layer];
            (lp.gate_w, lp.shared)
        };
        let xw = self.scratch.xw.ptr().cast::<f32>();
        let xq = self.scratch.xq.ptr_mut().cast::<f32>();
        let logits = self.scratch.gate_logits.ptr_mut().cast::<f32>();
        // SAFETY: `xw` is `block · dim` and `xq` the same; `gate_w` is the `[n_experts, dim]`
        // resident router; `logits` is `block · n_experts`. One null stream orders them.
        unsafe {
            for t in 0..g.block {
                launch_gemv_f32(
                    xw.add(t * g.dim),
                    gate_w,
                    g.n_experts,
                    g.dim,
                    1,
                    logits.add(t * g.n_experts),
                    NULL_STREAM,
                )?;
            }
            launch_act_quant_f8_prefix(xw, xq, g.block, g.dim, g.dim, FP8_BLOCK, NULL_STREAM)?;
        }
        // The one blocking D2H on this path: routing is host math.
        self.scratch
            .gate_logits
            .copy_out_prefix(&mut self.gl_host, g.block * g.n_experts * size_of::<f32>())?;
        self.shared_expert(shared)?;
        for t in 0..g.block {
            self.routed_row(layer, t)?;
        }
        Ok(())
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

    /// One draft row's router: select top-k on `score + bias`, weight by the raw scores.
    fn routed_row(&mut self, layer: usize, t: usize) -> Result<()> {
        let g = self.geom;
        let n = g.n_experts;
        let logits = &self.gl_host[t * n * 4..(t + 1) * n * 4];
        let bias_ptr = self.pin.layers[layer].bias.as_ptr();
        // SAFETY: the pin's bias is `n_experts` f32 (its length is checked at load) and lives as
        // long as the drafter.
        let bias = unsafe { std::slice::from_raw_parts(bias_ptr, n) };
        let policy = RoutePolicy {
            top_k: g.top_k,
            scoring: Scoring::SqrtSoftplus,
        };
        let scratch = RouteScratch {
            scores: &mut self.scores,
            choice: &mut self.choice,
            sel: &mut self.sel,
        };
        route_into(logits, bias, policy, scratch);
        let sum: f32 = self.sel.iter().map(|&e| self.scores[e]).sum();
        ensure!(
            sum > 0.0 && sum.is_finite(),
            "layer {layer} row {t}: routing weights sum to {sum}"
        );
        let scale = g.route_scale / sum;
        let (off, slot) = {
            let lp = &self.pin.layers[layer];
            (lp.expert_off, lp.expert_slot)
        };
        let base = self.pin.layers[layer].experts.ptr();
        for (i, &e) in self.sel.iter().enumerate() {
            // SAFETY: `e < n_experts` and the slab holds `n_experts · slot` bytes.
            let picked = unsafe { crate::routed::slot_at(base.add(e * slot), &off) };
            self.descs_host[i] = crate::secondary_moe::desc_of(&picked);
            self.wexpert_host[i] = self.scores[e] * scale;
        }
        let k = self.sel.len();
        self.scratch
            .descs
            .copy_in_at(0, as_le_bytes(&self.descs_host[..k]))?;
        self.scratch
            .wexpert
            .copy_in_at(0, as_le_bytes(&self.wexpert_host[..k]))?;
        let xq = self.scratch.xq.ptr().cast::<f32>();
        let descs = self.scratch.descs.ptr().cast::<ExpertDescF4>();
        let wexpert = self.scratch.wexpert.ptr().cast::<f32>();
        let h = self.scratch.moe_h.ptr_mut().cast::<f32>();
        let acc = self.scratch.acc.ptr_mut().cast::<u64>();
        let sub = self.scratch.sub.ptr_mut().cast::<f32>();
        // SAFETY: `xq` row `t` is `dim` quantized f32 and 16-byte aligned; `descs`/`wexpert` hold
        // `k` entries; `h` is `k · inter`; `acc` is one row of `dim` u64 (zeroed by the previous
        // drain); the drain adds the routed sum onto the shared expert's `sub` row.
        unsafe {
            launch_moe_expert_range_f4(
                xq.add(t * g.dim),
                g.dim,
                g.inter,
                0,
                k,
                k,
                descs,
                wexpert,
                g.swiglu_limit,
                h,
                acc,
                1,
                NULL_STREAM,
            )?;
            launch_moe_acc_drain(sub.add(t * g.dim), acc, g.dim, 1, 1.0, NULL_STREAM)?;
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
