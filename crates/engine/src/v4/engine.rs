//! The V4-family helpers the DeepSeek-V4.1 arm decodes with: the two device-resident rotary
//! tables, the KV ceiling and its startup refusals, the per-step bounds, and the fp8 GEMV every
//! projection goes through.
//!
//! > **CORRECTED 2026-12-19.** This file was V4-Flash-0731's decode engine (`V4Engine`, ported
//! > from `old:src/f4gpu.rs`'s `F4Engine`) and the helpers its sibling arm borrowed. V4-0731 was
//! > dropped (`docs/investigations/standard-formats.md`); its engine, per-layer state and
//! > admission went with it, and what is left is the shared half `crate::v41` uses.

use super::geometry::LayerKind;
use super::rope::{self, Params};
use crate::device::{DeviceBuf, as_le_bytes};
use crate::resident::Fp8Weight;
use anyhow::{Result, ensure};

/// Both rotary tables, device-resident, with the per-layer selection happening at exactly ONE
/// site.
///
/// **This is the enforcing construction the reference recorded as owed and handed back three
/// times.** A layer's rotary table reaches the kernels as a bare `*const f32`; the plain table
/// and the YaRN one have the same element type, the same stride and the same shape, so nothing
/// downstream can tell them apart, and substituting one for the other keeps the frequencies
/// plausible at every scale and the text fluent. The reference measured its numeric gate BLIND
/// to the swap at `ratio4/decode` (separation 8 bf16 codes against a resolvable floor of 64,
/// i.e. half an e4m3 step), so no tolerance anywhere would have caught a caller that got it
/// wrong. The answer is not a check — it is that there is only one place to get it wrong.
///
/// **The cache is content-addressed, not an arm per [`LayerKind`].** Keying on
/// `(theta, original_seq_len)` — the pair [`rope::for_layer`] moves together, and the only two
/// fields the model's two sets differ in — makes this a MEMO OVER that function rather than a
/// second copy of its decision. A `match kind { Plain => .., _ => .. }` accessor was written
/// first in the reference and rejected as "a second place to state the same fact, and
/// therefore a second place to state it wrongly".
pub(crate) struct RopeTables {
    /// `(theta bits, original_seq_len) -> table`. At most two entries on any real config; a
    /// `Vec` because a two-entry linear scan beats a hash and the key half is `f32::to_bits`,
    /// which has no `Hash` worth reaching for.
    tables: Vec<((u32, usize), DeviceBuf)>,
    compressed: Params,
    rope_theta: f32,
    max_pos: usize,
}

impl RopeTables {
    /// The table set from an already-resolved parameter pair (`max_pos` is the context the
    /// decode was sized for; it enters no weight and only sizes the tables).
    ///
    /// `Params` is the type that keeps `theta` and `original_seq_len` travelling together,
    /// and it is config-agnostic; only its CONSTRUCTION reads a checkpoint's fields.
    pub(crate) fn from_params(compressed: Params, rope_theta: f32, max_pos: usize) -> Self {
        Self {
            compressed,
            rope_theta,
            max_pos,
            tables: Vec::new(),
        }
    }

    /// This layer's rotary table. **The one site where the two-table selection happens.**
    ///
    /// `&mut self` because it uploads on first use: a table is `max_pos * rope_head_dim` f32
    /// (512 KB at 2048 positions), and building both eagerly would upload one a run may never
    /// touch — a 43-layer artifact reaches both, a 2-layer fixture only one.
    pub(crate) fn for_layer(&mut self, kind: LayerKind) -> Result<*const f32> {
        let p = rope::for_layer(self.compressed, self.rope_theta, kind);
        let key = (p.theta.to_bits(), p.original_seq_len);
        if let Some((_, buf)) = self.tables.iter().find(|(k, _)| *k == key) {
            return Ok(buf.ptr().cast());
        }
        // `rope::table` already produces the interleaved `(cos, sin)` layout
        // `launch_rope_adjacent` indexes, so there is no flattening step here — which is the
        // other half of "one site": a second interleave would be a second thing to get wrong.
        let flat = rope::table(p, self.max_pos);
        let mut buf = DeviceBuf::new(std::mem::size_of_val(flat.as_slice()))?;
        buf.copy_in_at(0, as_le_bytes(&flat))?;
        let ptr = buf.ptr().cast();
        self.tables.push((key, buf));
        Ok(ptr)
    }
}

/// The run's KV ceiling and the whole-prompt row bound it implies — what the V4.1 engine's
/// per-layer state is sized by. `max_m` is derived, never chosen: [`Ceiling::new`] is
/// the one place that happens, so the engine cannot be handed a `max_m` the ceiling does not
/// imply.
#[derive(Clone, Copy)]
pub(crate) struct Ceiling {
    max_ctx: usize,
    max_m: usize,
}

impl Ceiling {
    pub(crate) fn new(max_ctx: usize) -> Result<Self> {
        // The largest prompt this engine can be handed, and therefore what every `[m, ..]`
        // buffer is sized for. `max_ctx - 1` and not `max_ctx`: a run that spent the whole
        // ceiling on its prompt has no room to generate, so `Emit` would stop before the
        // first token.
        ensure!(
            max_ctx >= 2,
            "--ctx {max_ctx} leaves no room for a prompt and a generated token"
        );
        Ok(Self {
            max_ctx,
            max_m: max_ctx - 1,
        })
    }

    /// The KV ceiling, in tokens.
    pub(crate) fn max_ctx(self) -> usize {
        self.max_ctx
    }

    /// Query rows every `[m, ..]` buffer is sized for — `max_ctx - 1`, the largest prompt.
    pub(crate) fn max_m(self) -> usize {
        self.max_m
    }
}

/// Bound a step's rows and its starting position against the engine's ceiling; returns the row
/// count.
///
/// One function because a step refuses the SAME two overruns wherever it is bound, and a
/// second copy is where one of them stops refusing: `m` rows into buffers sized for `max_m`,
/// and a position the rotary tables were not sized for. The pair travels as a tuple so neither
/// can be handed the other's number.
pub(crate) fn bind_step(
    ids: &[u32],
    start_pos: usize,
    (max_m, max_ctx): (usize, usize),
) -> Result<usize> {
    let m = ids.len();
    ensure!(
        m > 0 && m <= max_m,
        "{m} rows into buffers sized for {max_m}"
    );
    ensure!(
        start_pos + m <= max_ctx,
        "position {} exceeds the {max_ctx} this engine was sized for",
        start_pos + m
    );
    Ok(m)
}

/// The tail every arm's `reset` shares: the residual stream starts at buffer 0 and the pool
/// counters are rebased onto the sequence that is about to start.
///
/// `f` is passed rather than read here because reading it borrows the whole engine, which the
/// three `&mut` fields below would contradict.
pub(crate) fn reset_tail(
    f: crate::seam::Fetched,
    cur: &mut usize,
    hits: &mut u64,
    misses: &mut u64,
) {
    *cur = 0;
    f.rebase(hits, misses);
}

/// The fewest rows [`Fp8Bf16Gemv`] sends to the matrix cores: one 16-row WMMA tile. Below it
/// the tile would read padding, and every row count that low is decode or verify.
pub(crate) const W16_MIN_ROWS: usize = 16;

/// A `groups = 1` fp8-e4m3 GEMV with a bf16-rounded output (`launch_gemv_fp8_bf16`, NOT the
/// f32-output `launch_gemv_fp8`) — every projection on this arm except the grouped output one.
///
/// One helper for every attention, indexer and shared-expert projection, because they differ
/// ONLY in `(activation, weight, extents, destination)` and spelling the rest at every site is
/// how `m`/`k`/`n_out` get transposed in one copy and not the others. The block size is the
/// config's `QUANT_BLOCK` (32, [`crate::v41::geometry::FP8_BLOCK`]), carried in `block` rather
/// than read off each weight.
///
/// The activation side `(x, m, k, stream)` is bound once by NAME and each projection is one
/// [`Fp8Bf16Gemv::proj`]: one quantized activation feeds several weights, and the one extent
/// `proj` takes positionally is the only `usize` among its arguments, so no two extents can
/// trade places silently.
#[derive(Clone, Copy)]
pub(crate) struct Fp8Bf16Gemv {
    /// `[m, k]` f32, **already fp8-quantized**.
    pub(crate) x: *const f32,
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) block: usize,
    pub(crate) stream: *mut std::ffi::c_void,
}

/// Whether a projection may take the matrix cores ([`Fp8Bf16Gemv::grouped`]).
#[derive(Clone, Copy)]
pub(crate) enum Cores {
    /// At a prefill's row count, where the shape tiles.
    May,
    /// The GEMV at every row count — the DSpark drafter, whose rows were always the GEMV's.
    Never,
}

impl Fp8Bf16Gemv {
    /// The null-stream form every arm's single-stream projections use.
    pub(crate) fn on_null(x: *const f32, (m, k): (usize, usize), block: usize) -> Self {
        Self {
            x,
            m,
            k,
            block,
            stream: rivoli_backend::NULL_STREAM,
        }
    }

    /// `out = x · wᵀ` with `w` read as `[n_out, k]`.
    ///
    /// # Safety
    /// `x` holds `m * k` **already fp8-quantized** f32, `w` is a pin placement, `out` holds
    /// `m * n_out` f32, none aliasing another, all live until `stream` completes.
    pub(crate) unsafe fn proj(self, w: Fp8Weight, n_out: usize, out: *mut f32) -> Result<()> {
        // SAFETY: forwarded verbatim from this function's own contract.
        unsafe { self.grouped((w, Cores::May), (n_out, 1), out) }
    }

    /// [`Self::proj`] with `x` read as `m` rows of `groups` `k`-wide slices, output `j` reading
    /// slice `j / (n_out / groups)` (the grouped `wo_a`). A prefill (`m >=` [`W16_MIN_ROWS`])
    /// runs on the matrix cores, one weight read per 16 rows, where the shape tiles and `cores`
    /// allows it for `w`; that output is within the measured accumulator bound of the GEMV's, not
    /// bit-identical (`kernel_gemm_fp8_w16.rs`). Decode and verify (`m <= 5`) stay on the GEMV,
    /// whose rows are bit-identical at every `m` (the speculative verify's contract).
    ///
    /// # Safety
    /// [`Self::proj`]'s, with `x` holding `m * groups * k` f32.
    pub(crate) unsafe fn grouped(
        self,
        (w, cores): (Fp8Weight, Cores),
        (n_out, groups): (usize, usize),
        out: *mut f32,
    ) -> Result<()> {
        let (x, m, k, block, stream) = (self.x, self.m, self.k, self.block, self.stream);
        let w16 = matches!(cores, Cores::May)
            && m >= W16_MIN_ROWS
            && rivoli_backend::gemm_fp8_w16_fits(n_out, k, block, groups);
        let (pw, ps) = (w.packed, w.scale);
        use rivoli_backend::{launch_gemm_fp8_bf16_w16, launch_gemv_fp8_bf16};
        // SAFETY: forwarded verbatim from this function's own contract; both launchers share it.
        unsafe {
            if w16 {
                launch_gemm_fp8_bf16_w16(x, pw, ps, m, n_out, k, block, groups, out, stream)
            } else {
                launch_gemv_fp8_bf16(x, pw, ps, m, n_out, k, block, groups, out, stream)
            }
        }
    }
}
