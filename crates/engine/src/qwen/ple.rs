//! PLE n-gram injection at the host layer, for a prefill tile's rows or a decode step's: the hashed
//! n-gram gather, the gated value, and the dilated conv whose history is the token sequence.

use super::engine::{QwenEngine, f32_from_le};
use super::forward::RowsIo;
use super::geometry::{Dims, PREFILL_ROWS};
use crate::device::{DeviceBuf, as_le_bytes};
use crate::resident::bproj_rows;
use anyhow::Result;
use rivoli_backend::hip::{device_sync, launch_vadd};
use rivoli_core::num::silu;
use std::mem::size_of;

/// One token's dilated-conv rows: the pre-norm gated values, their conv norm, and the output.
struct ConvRows<'a> {
    v_host: &'a [f32],
    v_norm: &'a [f32],
    out_host: &'a mut [f32],
}

/// One token's PLE gate inputs: the normed key, the normed query, and the raw values.
struct PleGate<'a> {
    nk: &'a [f32],
    nq: &'a [f32],
    val: &'a [f32],
}

/// Per-branch signed-sqrt sigmoid gate over `value_proj(e)`, into a caller's buffer.
fn ple_gate_into(gate: PleGate<'_>, n_r: usize, v_host: &mut [f32]) {
    let (nk, nq, val) = (gate.nk, gate.nq, gate.val);
    let dim = val.len();
    let inv_sqrt_d = 1.0f32 / (dim as f32).sqrt();
    for b in 0..n_r {
        let base = b * dim;
        let mut dot = 0.0f64;
        for j in 0..dim {
            dot += f64::from(nk[base + j]) * f64::from(nq[base + j]);
        }
        let g_raw = (dot as f32) * inv_sqrt_d;
        let g_ss = g_raw.signum() * g_raw.abs().max(1e-6).sqrt();
        let gate = 1.0f32 / (1.0f32 + (-g_ss).exp());
        for j in 0..dim {
            v_host[base + j] = gate * val[j];
        }
    }
}

/// Drop the oldest row of a rolling history and append `row`.
pub(super) fn push_row(hist: &mut [f32], row: &[f32]) {
    hist.copy_within(row.len().., 0);
    let at = hist.len() - row.len();
    hist[at..].copy_from_slice(row);
}

/// The chunked prefill's PLE stage: one [`PREFILL_ROWS`]-row tile at a time.
impl QwenEngine<'_> {
    /// PLE hashed n-gram injection over a chunk's rows, one tile at a time: the n-gram hasher
    /// and the dilated conv walk the tokens IN ORDER (both carry history), while the
    /// projections, the three branch norms and the residual add are batched over the tile.
    pub(super) fn ple_inject_chunk(&mut self, tokens: &[u32]) -> Result<()> {
        for (i, rows) in tokens.chunks(PREFILL_ROWS).enumerate() {
            let at = i * PREFILL_ROWS * self.d.hc_stream;
            // SAFETY: the tile's first row is inside the chunk's stream.
            let stream = unsafe { self.chunk.stream.ptr_mut().cast::<f32>().add(at) };
            self.ple_tile(stream, rows)?;
        }
        Ok(())
    }

    /// One PLE tile over `tokens`' rows at `stream`, a prefill's or a decode step's: the n-gram
    /// gather and the projections, then the branch norms and the host gate, then the dilated conv
    /// and the residual add.
    pub(super) fn ple_tile(&mut self, stream: *mut f32, tokens: &[u32]) -> Result<()> {
        self.ple_project(stream, tokens)?;
        self.ple_gate_tile(tokens.len())?;
        self.ple_conv_tile(stream, tokens.len())
    }

    /// The tile's n-gram gather, `key_proj`/`value_proj`, and the key and query norms.
    fn ple_project(&mut self, stream: *const f32, tokens: &[u32]) -> Result<()> {
        let (hid, rows) = (self.d.hidden, tokens.len());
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
            let embed = self.chunk.ple_embed.ptr();
            bproj_rows(embed, ple.key_proj, self.chunk.ple_key.ptr_mut(), rows)?;
            bproj_rows(embed, ple.value_proj, self.chunk.ple_val.ptr_mut(), rows)?;
        }
        let key_io = RowsIo {
            src: self.chunk.ple_key.ptr(),
            dst: self.chunk.ple_key.ptr_mut(),
        };
        let q_io = RowsIo {
            src: stream.cast(),
            dst: self.chunk.ple_norm_q.ptr_mut(),
        };
        self.branch_norm(ple.norm_key, key_io, rows)?;
        self.branch_norm(ple.norm_query, q_io, rows)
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
        f32_from_le(
            &self.chunk_host.stage,
            &mut self.chunk_host.ple_val[..rows * hid],
        )?;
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
    fn ple_conv_tile(&mut self, stream: *mut f32, rows: usize) -> Result<()> {
        let n = self.d.hc_stream;
        let stream_row = n * size_of::<f32>();
        let span = rows * n;
        let io = RowsIo {
            src: self.chunk.ple_v.ptr(),
            dst: self.chunk.ple_v.ptr_mut(),
        };
        self.branch_norm(self.pin.ple.norm_conv, io, rows)?;
        device_sync()?;
        self.chunk
            .ple_v
            .copy_out_prefix(&mut self.chunk_host.stage, rows * stream_row)?;
        f32_from_le(
            &self.chunk_host.stage,
            &mut self.chunk_host.ple_vnorm[..span],
        )?;
        // The dilated conv walks tokens in order: its rolling history is the sequence.
        for r in 0..rows {
            self.ple_conv_row(r);
        }
        Self::upload_ple_v(&mut self.chunk.ple_v, span, &self.chunk_host.ple_out)?;
        // SAFETY: `vadd` is elementwise over the tile's `rows · hc_stream` floats, which is
        // decode's per-row add with the rows contiguous.
        unsafe { launch_vadd(stream, self.chunk.ple_v.ptr().cast(), span) }
    }

    /// Upload a tile's `n` staging floats into the PLE value buffer.
    fn upload_ple_v(buf: &mut DeviceBuf, n: usize, src: &[f32]) -> Result<()> {
        buf.copy_in_at(0, as_le_bytes(&src[..n]))
    }

    /// Dilated depthwise conv (kernel 4, dilation 3) of one token: taps `{t-9, t-6, t-3, t}` with
    /// `w[0..3]`, then shift rolling history left by 1 token and append `v_norm` at the newest slot.
    fn ple_dilated_conv_into(d: &Dims, w_host: &[f32], hist: &mut [f32], rows: ConvRows<'_>) {
        let ConvRows {
            v_host,
            v_norm,
            out_host,
        } = rows;
        let stream_w = d.hc_stream;
        let dil = d.ple_conv_dilation; // 3
        let taps = d.ple_conv_taps; // 4
        for c in 0..stream_w {
            let w_off = c * taps;
            // Oldest taps from history: index 0 is t-9, 3 is t-6, 6 is t-3; newest is current t.
            let mut acc = 0.0f32;
            for k in 0..(taps - 1) {
                let hist_row = k * dil;
                acc += w_host[w_off + k] * hist[hist_row * stream_w + c];
            }
            acc += w_host[w_off + (taps - 1)] * v_norm[c];
            out_host[c] = v_host[c] + silu(acc);
        }
        push_row(hist, v_norm);
    }

    /// One token's PLE conv row, from the engine's own history and the tile's three staging
    /// rows. A method rather than a call with three borrowed arguments: the history, the
    /// widened weights and the staging rows are all fields of this engine, and only a
    /// field-split body borrows them disjointly.
    fn ple_conv_row(&mut self, r: usize) {
        let n = self.d.hc_stream;
        let s = r * n;
        let hist = &mut self.ple_conv_hist;
        let (v_host, v_norm) = (
            &self.chunk_host.ple_v[s..s + n],
            &self.chunk_host.ple_vnorm[s..s + n],
        );
        let out = &mut self.chunk_host.ple_out[s..s + n];
        let rows = ConvRows {
            v_host,
            v_norm,
            out_host: out,
        };
        Self::ple_dilated_conv_into(&self.d, &self.ple_conv_w_host, hist, rows);
    }
}
