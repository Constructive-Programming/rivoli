//! Qwen3.8-Flash-Next decode loop, layer-major chunked prefill, and `teacher-forcing` scoring
//! (`QwenEngine::decode`, `QwenEngine::prefill_chunked`, `QwenEngine::score`), backed by the
//! shared greedy loop, [`crate::greedy::decode`].
//!
//! **Prefill is layer-major and the decode step is not.** A prompt walks
//! [`PREFILL_CHUNK`]-row chunks; inside a chunk every row walks layer 0, then every row walks
//! layer 1, and so on, so each routed expert a layer's router selects is streamed and used by
//! all of its rows before the next layer rotates the pool's protection set. Decode keeps the
//! per-token walk (`forward`), which is what the recorded ids and every single-row kernel were
//! pinned against; the two paths share the same arithmetic row for row, and
//! `tests/qwen_prefill.rs` scores that on the real artifact.

use super::engine::{QwenEngine, f32_from_le};
use super::forward::{PleGate, Tile, ple_gate_into};
use super::forward::{CycleNorm, CycleRows, CycleShape, PrefillCall, PrefillTimes};
use super::geometry::{PREFILL_CHUNK, PREFILL_ROWS};
use crate::device::{DeviceBuf, as_le_bytes};
use anyhow::{Result, ensure};
use std::mem::size_of;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::{
    device_sync, launch_embed_bf16_row_bcast, launch_gemm_bf16_rows,
    launch_vadd,
};

impl QwenEngine<'_> {
    /// Run `prompt` through the model in layer-major `chunk`-row chunks, leaving `logits`
    /// holding the LAST prompt row's distribution (what `decode` samples before its first step).
    ///
    /// `chunk` is bounded by [`PREFILL_CHUNK`] because the chunk scratch is sized for it: a
    /// larger chunk is REFUSED rather than run into a short buffer, and the budget that cannot
    /// hold the full chunk was already refused at the P6 door (`plan_partition`).
    ///
    /// Refusals are the sequential path's: an empty prompt, and a prompt that leaves no room to
    /// generate under `--ctx`.
    pub fn prefill_chunked(&mut self, prompt: &[u32], chunk: usize, progress: bool) -> Result<()> {
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(
            prompt.len() < self.max_ctx,
            "a {}-token prompt leaves no room to generate under --ctx {}",
            prompt.len(),
            self.max_ctx,
        );
        ensure!(
            chunk > 0 && chunk <= PREFILL_CHUNK,
            "prefill chunk {chunk} outside 1..={PREFILL_CHUNK} — the chunk scratch is sized for \
             {PREFILL_CHUNK} rows",
        );
        let misses0 = self.fetched().misses;
        let wall = std::time::Instant::now();
        let mut times = PrefillTimes::default();
        let progress = crate::seam::PrefillProgress::new("qwen", prompt.len(), chunk, progress);
        let mut base = 0;
        while base < prompt.len() {
            let n = chunk.min(prompt.len() - base);
            self.prefill_chunk(base, &prompt[base..base + n], &mut times)?;
            base += n;
            progress.done(base);
        }
        // The head runs for the last prompt row only: every earlier row's logits are dead, and
        // `lm_head` is `[vocab, hidden]` — 2.5 GB of weights per row not computed.
        self.head_tail_chunk((prompt.len() - 1) % chunk)?;
        times.report();
        tracing::info!(
            "PREFILL (qwen): {} tokens in {:.1} s (layer-major, C={chunk}, R={PREFILL_ROWS}) \
             | {} expert reads",
            prompt.len(),
            wall.elapsed().as_secs_f64(),
            self.fetched().misses - misses0,
        );
        Ok(())
    }

    /// One chunk: seed every row's 4-wide stream from the embedding table, then walk the layers.
    fn prefill_chunk(&mut self, base: usize, tokens: &[u32], times: &mut PrefillTimes) -> Result<()> {
        let (vocab, hid, hc) = (self.cfg.vocab, self.d.hidden, self.d.hc_count);
        let stream_row = self.d.hc_stream * size_of::<f32>();
        for (t, &tok) in tokens.iter().enumerate() {
            ensure!((tok as usize) < vocab, "token id {tok} is past vocab {vocab}");
            // SAFETY: row `t` of the chunk's stream is inside its `chunk · hc_stream` floats.
            let row = unsafe { self.chunk.stream.ptr_mut().add(t * stream_row) };
            let (table, id) = (self.pin.embed.packed, tok as usize);
            // SAFETY: `row` is this token's `hc · hidden` writable floats, and `table` is
            // `[vocab, hidden]` bf16 with `id < vocab` just checked.
            unsafe {
                launch_embed_bf16_row_bcast(table, id, hid, hc, row.cast(), NULL_STREAM)?;
            }
        }
        #[cfg(feature = "pred-probe")]
        self.capture(base, tokens, super::probe::ProbeStage::Layer)?;
        for l in 0..self.d.n_layers {
            self.prefill_layer(PrefillCall { l, base, tokens, times: &mut *times })?;
            #[cfg(feature = "pred-probe")]
            self.capture(base, tokens, super::probe::ProbeStage::Layer)?;
        }
        Ok(())
    }
}

/// The chunked prefill's PLE stage: one [`PREFILL_ROWS`]-row tile at a time.
impl QwenEngine<'_> {
    /// PLE hashed n-gram injection over a chunk's rows, one tile at a time: the n-gram hasher
    /// and the dilated conv walk the tokens IN ORDER (both carry history), while the
    /// projections, the three branch norms and the residual add are batched over the tile.
    pub(super) fn ple_inject_chunk(&mut self, tokens: &[u32]) -> Result<()> {
        for (i, rows) in tokens.chunks(PREFILL_ROWS).enumerate() {
            let tile = Tile {
                t0: i * PREFILL_ROWS,
                rows: rows.len(),
            };
            self.ple_tile(tile, rows)?;
        }
        Ok(())
    }

    /// One PLE tile: the n-gram gather and the projections, then the branch norms and the host
    /// gate, then the dilated conv and the residual add.
    fn ple_tile(&mut self, tile: Tile, tokens: &[u32]) -> Result<()> {
        self.ple_project(tile, tokens)?;
        self.ple_gate_tile(tile.rows)?;
        self.ple_conv_tile(tile)
    }

    /// The tile's n-gram gather, `key_proj`/`value_proj`, and the key and query norms.
    fn ple_project(&mut self, tile: Tile, tokens: &[u32]) -> Result<()> {
        let (hid, rows) = (self.d.hidden, tile.rows);
        self.chunk_host.ngram_rows.clear();
        let one = &mut self.chunk_host.ngram_one;
        for &tok in tokens {
            self.ngram_hasher.step(tok, one);
            self.chunk_host.ngram_rows.extend_from_slice(one);
        }
        self.pin.ngram.gather_dequant(
            &self.chunk_host.ngram_rows,
            &mut self.chunk_host.ngram[..rows * hid],
        )?;
        self.chunk
            .ple_embed
            .copy_in_at(0, as_le_bytes(&self.chunk_host.ngram[..rows * hid]))?;
        let ple = self.pin.ple;
        // SAFETY: `ple_embed` holds `rows` `hidden`-wide rows and the projections write the
        // tile-sized PLE buffers (`hc_stream` and `hidden` wide per row).
        unsafe {
            launch_gemm_bf16_rows(
                self.chunk.ple_embed.ptr().cast(),
                ple.key_proj.packed,
                self.chunk.ple_key.ptr_mut().cast(),
                rows,
                self.d.hc_stream,
                hid,
                NULL_STREAM,
            )?;
            launch_gemm_bf16_rows(
                self.chunk.ple_embed.ptr().cast(),
                ple.value_proj.packed,
                self.chunk.ple_val.ptr_mut().cast(),
                rows,
                hid,
                hid,
                NULL_STREAM,
            )?;
        }
        let key_io = RowsIo {
            src: self.chunk.ple_key.ptr(),
            dst: self.chunk.ple_key.ptr_mut(),
        };
        let q_io = RowsIo {
            src: unsafe {
                self.chunk
                    .stream
                    .ptr()
                    .add(tile.t0 * self.d.hc_stream * size_of::<f32>())
            },
            dst: self.chunk.ple_norm_q.ptr_mut(),
        };
        self.ple_norm_tile(ple.norm_key, key_io, rows)?;
        self.ple_norm_tile(ple.norm_query, q_io, rows)
    }

    /// The tile's three host readbacks and the per-row gate: the branch dot products are
    /// decode's own f64 fold, so they stay on the host.
    fn ple_gate_tile(&mut self, rows: usize) -> Result<()> {
        let (hc, hid, n) = (self.d.hc_count, self.d.hidden, self.d.hc_stream);
        let (f, stream_row) = (size_of::<f32>(), self.d.hc_stream * size_of::<f32>());
        let span = rows * n;
        device_sync()?;
        self.chunk
            .ple_key
            .copy_out_prefix(&mut self.chunk_host.stage, rows * stream_row)?;
        f32_from_le(&self.chunk_host.stage, &mut self.chunk_host.ple_k[..span])?;
        self.chunk
            .ple_norm_q
            .copy_out_prefix(&mut self.chunk_host.stage, rows * stream_row)?;
        f32_from_le(&self.chunk_host.stage, &mut self.chunk_host.ple_q[..span])?;
        self.chunk
            .ple_val
            .copy_out_prefix(&mut self.chunk_host.stage, rows * hid * f)?;
        f32_from_le(&self.chunk_host.stage, &mut self.chunk_host.ple_val[..rows * hid])?;
        for r in 0..rows {
            let s = r * n;
            let gate = PleGate {
                nk: &self.chunk_host.ple_k[s..s + n],
                nq: &self.chunk_host.ple_q[s..s + n],
                val: &self.chunk_host.ple_val[r * hid..(r + 1) * hid],
            };
            ple_gate_into(gate, hc, &mut self.chunk_host.ple_v[s..s + n]);
        }
        Self::upload_ple_v(&mut self.chunk.ple_v, span, &self.chunk_host.ple_v)
    }

    /// The tile's conv norm, the sequential dilated conv, and the residual add.
    fn ple_conv_tile(&mut self, tile: Tile) -> Result<()> {
        let (rows, n) = (tile.rows, self.d.hc_stream);
        let stream_row = n * size_of::<f32>();
        let span = rows * n;
        let io = RowsIo {
            src: self.chunk.ple_v.ptr(),
            dst: self.chunk.ple_v.ptr_mut(),
        };
        self.ple_norm_tile(self.pin.ple.norm_conv, io, rows)?;
        device_sync()?;
        self.chunk
            .ple_v
            .copy_out_prefix(&mut self.chunk_host.stage, rows * stream_row)?;
        f32_from_le(&self.chunk_host.stage, &mut self.chunk_host.ple_vnorm[..span])?;
        // The dilated conv walks tokens in order: its rolling history is the sequence.
        for r in 0..rows {
            self.ple_conv_row(r);
        }
        Self::upload_ple_v(&mut self.chunk.ple_v, span, &self.chunk_host.ple_out)?;
        // SAFETY: `vadd` is elementwise over the tile's `rows · hc_stream` floats, which is
        // decode's per-row add with the rows contiguous.
        unsafe {
            launch_vadd(
                self.chunk.stream.ptr_mut().add(tile.t0 * stream_row).cast(),
                self.chunk.ple_v.ptr().cast(),
                span,
            )
        }
    }

    /// One PLE branch norm over a tile: `rows · hc_count` rows of `hidden`, flat row `r·hc + b`
    /// reading branch `b` of the `hc_stream`-wide concatenation through the cycle kernel, so no
    /// per-row weight copy is needed.
    fn ple_norm_tile(&self, w: *const f32, io: RowsIo, rows: usize) -> Result<()> {
        let (hc, hid) = (self.d.hc_count, self.d.hidden);
        let eps = self.cfg.rms_norm_eps as f32;
        // SAFETY: `io.src`/`io.dst` hold `rows · hc_count` live `hidden`-wide rows (`dst` may
        // alias `src`), and `w` is the `hc_stream`-wide concatenation the cycle indexes.
        CycleNorm::new(
            CycleRows { x: io.src.cast(), w, y: io.dst.cast(), stream: NULL_STREAM },
            CycleShape { rows: rows * hc, n: hid, n_r: hc, eps },
        )
        .run()
    }

    /// Upload a tile's `n` staging floats into the PLE value buffer.
    fn upload_ple_v(buf: &mut DeviceBuf, n: usize, src: &[f32]) -> Result<()> {
        buf.copy_in_at(0, as_le_bytes(&src[..n]))
    }
}

/// A row-wise kernel's input and output device rows (the same buffer for an in-place pass).
#[derive(Clone, Copy)]
struct RowsIo {
    src: *const u8,
    dst: *mut u8,
}

impl QwenEngine<'_> {
    /// Greedy argmax over the logit buffer — [`crate::greedy::HeadOut::argmax`]; this arm has
    /// no offloaded head.
    fn argmax(&mut self) -> Result<u32> {
        self.head.argmax(&mut self.prof, None)
    }
}

crate::greedy::greedy_arm!(QwenEngine<'_> {
    fn prefill(&mut self, prompt: &[u32], progress: bool) -> Result<u32> {
        self.reset()?;
        self.prefill_chunked(prompt, PREFILL_CHUNK, progress)?;
        self.argmax()
    }
    /// The chunked prefill's own `PREFILL (qwen)` line carries its expert reads and shape.
    fn prefill_note(&self, _f0: crate::seam::Fetched, _tokens: usize) -> String {
        format!(" (layer-major, C={PREFILL_CHUNK})")
    }
    fn step(&mut self, cur: u32, pos: usize) -> Result<u32> {
        self.forward(cur, pos)?;
        self.argmax()
    }
    /// The same single-token forward the decode loop steps, reached by name so the scoring arm
    /// and the chunked prefill arm cannot diverge.
    #[cfg(feature = "teacher-forcing")]
    fn score_first(&mut self, tok: u32) -> Result<u32> {
        self.reset()?;
        self.step(tok, 0)
    }
});
