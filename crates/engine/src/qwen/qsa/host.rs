//! Deviceless QSA reference path: bf16 host KV cache, sparse GQA attention, and one-step or
//! chunked prefill execution (`QsaLayerState`, `qsa_step_host`, `qsa_prefill_chunked_host`).

use anyhow::{Result, ensure};
use rivoli_core::num::{bf16_to_f32, f32_to_bf16};

use super::super::indexer::{
    AppendSpan, HeadNormRope, HostIndexerState, IndexerChunk, TokenSelection,
    check_contiguous_append, norm_and_rope_heads,
};
use super::QsaGeom;

/// Apply the bounded sigmoid output gate in place: `attn_out[i] *= sigmoid(gate[i])`.
pub fn apply_sigmoid_output_gate_in_place(attn_out: &mut [f32], gate: &[f32]) -> Result<()> {
    ensure!(
        attn_out.len() == gate.len(),
        "apply_sigmoid_output_gate: len mismatch {} vs {}",
        attn_out.len(),
        gate.len()
    );
    for (o, &g) in attn_out.iter_mut().zip(gate.iter()) {
        *o = (f64::from(*o) / (1.0 + (-f64::from(g)).exp())) as f32;
    }
    Ok(())
}

/// bf16-stored KV rows `[len][n_kv_heads][head_dim]` read by one sparse query.
pub struct Bf16KvRows<'a> {
    pub k: &'a [u16],
    pub v: &'a [u16],
}

/// One causal query's selected token positions and the `[n_heads * head_dim]` row it writes.
pub struct SparseQuery<'a> {
    pub selected: &'a [usize],
    pub out: &'a mut [f32],
}

/// Single-query sparse GQA attention over `query.selected`, reading bf16-stored `kv`.
pub fn sparse_gqa_attend_query(
    geom: QsaGeom,
    q_row: &[f32],
    kv: Bf16KvRows<'_>,
    query: SparseQuery<'_>,
) -> Result<()> {
    let (nh, nkv, hd, group) = (geom.n_heads, geom.n_kv_heads, geom.head_dim, geom.gqa_group);
    let (selected, out) = (query.selected, query.out);
    ensure!(
        q_row.len() == nh * hd && out.len() == nh * hd,
        "sparse_gqa_attend_query: q/out len mismatch against {}",
        nh * hd
    );
    ensure!(
        !selected.is_empty(),
        "sparse_gqa_attend_query: empty selection (a causal query must attend at least itself)"
    );
    let kv_stride = nkv * hd;
    ensure!(
        kv.k.len() == kv.v.len() && kv.k.len().is_multiple_of(kv_stride),
        "sparse_gqa_attend_query: KV cache length mismatch"
    );
    let cached_tokens = kv.k.len() / kv_stride;
    for &tok in selected {
        ensure!(
            tok < cached_tokens,
            "sparse_gqa_attend_query: selected token {tok} >= cached_tokens {cached_tokens}"
        );
    }

    let scale = f64::from(geom.attn_scale);
    let mut weights = Vec::with_capacity(selected.len());
    for h in 0..nh {
        let kvh = h / group;
        let qh = &q_row[h * hd..(h + 1) * hd];
        weights.clear();
        let mut max_l = f64::NEG_INFINITY;
        for &tok in selected {
            let k_base = tok * kv_stride + kvh * hd;
            let dot: f64 = (0..hd)
                .map(|i| f64::from(qh[i]) * f64::from(bf16_to_f32(kv.k[k_base + i])))
                .sum();
            let l = dot * scale;
            max_l = max_l.max(l);
            weights.push(l);
        }
        let mut denom = 0.0f64;
        for l in &mut weights {
            *l = (*l - max_l).exp();
            denom += *l;
        }
        let inv_denom = 1.0 / denom;
        let oh = &mut out[h * hd..(h + 1) * hd];
        for (i, out_i) in oh.iter_mut().enumerate() {
            let acc: f64 = selected
                .iter()
                .zip(weights.iter())
                .map(|(&tok, &w)| {
                    (w * inv_denom) * f64::from(bf16_to_f32(kv.v[tok * kv_stride + kvh * hd + i]))
                })
                .sum();
            *out_i = acc as f32;
        }
    }
    Ok(())
}

/// Host-side bf16 KV cache storage used by [`QsaLayerState`].
struct Bf16KvCache {
    k: Vec<u16>,
    v: Vec<u16>,
    len: usize,
}

impl Bf16KvCache {
    fn new() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.len = 0;
    }

    fn append_f32_row(&mut self, k_f32: &[f32], v_f32: &[f32]) {
        self.k.extend(k_f32.iter().map(|&x| f32_to_bf16(x)));
        self.v.extend(v_f32.iter().map(|&x| f32_to_bf16(x)));
        self.len += 1;
    }
}

/// Host-side persistent state for one QSA layer (`LayerState::Qsa` deviceless / reference path).
pub struct QsaLayerState {
    geom: QsaGeom,
    kv: Bf16KvCache,
    indexer: HostIndexerState,
}

impl QsaLayerState {
    pub fn new(geom: QsaGeom) -> Self {
        Self {
            geom,
            kv: Bf16KvCache::new(),
            indexer: HostIndexerState::new(geom.indexer),
        }
    }

    pub fn reset(&mut self) {
        self.kv.clear();
        self.indexer.reset();
    }

    fn prepare_qkv_host(
        &mut self,
        inp: &QsaStepInputs<'_>,
        seqlen: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let g = self.geom;
        let w = g.step_widths();
        let mut q_all = vec![0.0f32; seqlen * w.out_w];
        let mut gate_all = vec![0.0f32; seqlen * w.out_w];
        let mut k_row = vec![0.0f32; w.kv_w];
        let mut norm_tmp = vec![0.0f32; g.head_dim];
        for t in 0..seqlen {
            let pos = inp.start_pos + t;
            let q_dst = &mut q_all[t * w.out_w..(t + 1) * w.out_w];
            let g_dst = &mut gate_all[t * w.out_w..(t + 1) * w.out_w];
            g.split_q_and_gate_per_head(&inp.q_proj[t * w.q_w..(t + 1) * w.q_w], q_dst, g_dst)?;
            norm_and_rope_heads(
                HeadNormRope {
                    rope: g.rope(),
                    heads: g.n_heads,
                    hd: g.head_dim,
                    w: inp.q_norm_w,
                    eps: g.norm_eps,
                    pos,
                },
                q_dst,
                &mut norm_tmp,
            )?;
            k_row.copy_from_slice(&inp.k_proj[t * w.kv_w..(t + 1) * w.kv_w]);
            norm_and_rope_heads(
                HeadNormRope {
                    rope: g.rope(),
                    heads: g.n_kv_heads,
                    hd: g.head_dim,
                    w: inp.k_norm_w,
                    eps: g.norm_eps,
                    pos,
                },
                &mut k_row,
                &mut norm_tmp,
            )?;
            self.kv
                .append_f32_row(&k_row, &inp.v_proj[t * w.kv_w..(t + 1) * w.kv_w]);
        }
        Ok((q_all, gate_all))
    }

    fn run_indexer_host(
        &mut self,
        inp: &QsaStepInputs<'_>,
        seqlen: usize,
    ) -> Result<Vec<TokenSelection>> {
        let w = self.geom.step_widths();
        let mut idx_q = Vec::with_capacity(seqlen * w.idx_q_w);
        let mut idx_k = Vec::with_capacity(seqlen * w.idx_k_w);
        for t in 0..seqlen {
            let row = &inp.index_qk_proj[t * w.idx_qk_w..(t + 1) * w.idx_qk_w];
            idx_q.extend_from_slice(&row[..w.idx_q_w]);
            idx_k.extend_from_slice(&row[w.idx_q_w..]);
        }
        self.indexer.step_chunk(
            &mut idx_q,
            IndexerChunk {
                start_pos: inp.start_pos,
                k_raw: &idx_k,
                q_norm_weight: inp.idx_q_norm_w,
                k_norm_weight: inp.idx_k_norm_w,
            },
        )
    }

    fn attend_host(
        &self,
        q_all: &[f32],
        gate_all: &[f32],
        selections: &[TokenSelection],
    ) -> Result<Vec<f32>> {
        let w = self.geom.step_widths();
        let seqlen = selections.len();
        let mut gated_attn_out = vec![0.0f32; seqlen * w.out_w];
        for t in 0..seqlen {
            let o_slice = &mut gated_attn_out[t * w.out_w..(t + 1) * w.out_w];
            sparse_gqa_attend_query(
                self.geom,
                &q_all[t * w.out_w..(t + 1) * w.out_w],
                Bf16KvRows {
                    k: &self.kv.k,
                    v: &self.kv.v,
                },
                SparseQuery {
                    selected: &selections[t].tokens,
                    out: o_slice,
                },
            )?;
            apply_sigmoid_output_gate_in_place(o_slice, &gate_all[t * w.out_w..(t + 1) * w.out_w])?;
        }
        Ok(gated_attn_out)
    }
}

/// Inputs to one QSA layer step (decode `seqlen == 1` or prefill chunk `seqlen >= 1`).
pub struct QsaStepInputs<'a> {
    pub start_pos: usize,
    pub q_proj: &'a [f32],
    pub k_proj: &'a [f32],
    pub v_proj: &'a [f32],
    pub index_qk_proj: &'a [f32],
    pub q_norm_w: &'a [f32],
    pub k_norm_w: &'a [f32],
    pub idx_q_norm_w: &'a [f32],
    pub idx_k_norm_w: &'a [f32],
}

/// Output of one QSA step before `o_proj`: gated attention output `[seqlen][n_heads * head_dim]`
/// plus the per-query [`TokenSelection`] decisions.
#[derive(Debug, Clone)]
pub struct QsaStepOutput {
    pub gated_attn_out: Vec<f32>,
    pub selections: Vec<TokenSelection>,
}

/// Execute one QSA step (decode or one prefill chunk) on host, updating `state` in place.
pub fn qsa_step_host(state: &mut QsaLayerState, inp: &QsaStepInputs<'_>) -> Result<QsaStepOutput> {
    let g = state.geom;
    let w = g.step_widths();
    let seqlen = validate_q_proj_rows(inp.q_proj, w.q_w, "qsa_step_host")?;
    ensure!(
        inp.k_proj.len() == seqlen * w.kv_w
            && inp.v_proj.len() == seqlen * w.kv_w
            && inp.index_qk_proj.len() == seqlen * w.idx_qk_w,
        "qsa_step_host: projection length mismatch for seqlen {seqlen}"
    );
    check_contiguous_append(
        "qsa_step_host",
        AppendSpan::at(g.rope(), inp.start_pos, seqlen, state.kv.len),
    )?;

    let (q_all, gate_all) = state.prepare_qkv_host(inp, seqlen)?;
    let selections = state.run_indexer_host(inp, seqlen)?;
    let gated_attn_out = state.attend_host(&q_all, &gate_all, &selections)?;

    Ok(QsaStepOutput {
        gated_attn_out,
        selections,
    })
}

fn validate_q_proj_rows(q_proj: &[f32], q_w: usize, who: &str) -> Result<usize> {
    ensure!(
        q_proj.len().is_multiple_of(q_w) && !q_proj.is_empty(),
        "{who}: q_proj len {} must be a positive multiple of {q_w}",
        q_proj.len()
    );
    Ok(q_proj.len() / q_w)
}

/// Run a multi-token prefill across `chunk_size`-token chunks on host, producing bit-identical
/// state, selections, and gated attention outputs to an unchunked prefill.
pub fn qsa_prefill_chunked_host(
    state: &mut QsaLayerState,
    inp: &QsaStepInputs<'_>,
    chunk_size: usize,
) -> Result<QsaStepOutput> {
    ensure!(
        chunk_size > 0,
        "qsa_prefill_chunked_host: chunk_size must be positive"
    );
    let w = state.geom.step_widths();
    let total = validate_q_proj_rows(inp.q_proj, w.q_w, "qsa_prefill_chunked_host")?;
    let mut gated_attn_out = Vec::with_capacity(total * w.out_w);
    let mut selections = Vec::with_capacity(total);
    let mut off = 0usize;
    while off < total {
        let len = chunk_size.min(total - off);
        let sub = QsaStepInputs {
            start_pos: inp.start_pos + off,
            q_proj: &inp.q_proj[off * w.q_w..(off + len) * w.q_w],
            k_proj: &inp.k_proj[off * w.kv_w..(off + len) * w.kv_w],
            v_proj: &inp.v_proj[off * w.kv_w..(off + len) * w.kv_w],
            index_qk_proj: &inp.index_qk_proj[off * w.idx_qk_w..(off + len) * w.idx_qk_w],
            ..*inp
        };
        let step = qsa_step_host(state, &sub)?;
        gated_attn_out.extend_from_slice(&step.gated_attn_out);
        selections.extend(step.selections);
        off += len;
    }
    Ok(QsaStepOutput {
        gated_attn_out,
        selections,
    })
}
