//! What a V4.1 layer's attention is shaped like, checked where it is used.
//!
//! Arithmetic over [`V41TextConfig`] and nothing else: no device, no feature gate. The widths
//! are the checkpoint's, and the relations below are the ones the launchers assume — a
//! violation is a guard code from whichever kernel runs first, which is late and anonymous.
//!
//! **The block sizes are this arm's, not V4's.** Every quantized resident projection here is
//! fp8 at `[32, 32]`, and every activation fed to one is quantized at 32 along K. V4's
//! `FP8_BLOCK` is 128, so reusing that constant would read four times too few scales and
//! stride every weight row wrongly — finite, fluent, wrong (port doc §3.4). The window KV
//! entry is ALSO block 32 here, where V4 quantized a partial 64-wide prefix; V4.1 quantizes
//! the whole post-RoPE vector.

use anyhow::{Result, ensure};
use rivoli_artifact::v41_config::{QUANT_BLOCK, V41TextConfig};

/// The resident fp8 block, and the block every activation into one is quantized on.
pub const FP8_BLOCK: usize = QUANT_BLOCK;

/// The window KV entry's finish: the reference's `act_quant(kv, fp8_block_size, …, True)`
/// over the WHOLE row, rotary tail included. Spelled separately from [`FP8_BLOCK`] because
/// V4's KV finish is a different number (64) over a partial extent, and the two must not be
/// carried across arms by habit.
pub const KV_QUANT_BLOCK: usize = QUANT_BLOCK;

/// The indexer's q/k finish — fp4 with E8M0 scales after a Hadamard spread, block 32.
pub const INDEX_FP4_BLOCK: usize = 32;

/// Every attention width a kernel on this path reads.
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    /// `hidden_size` — the residual stream's width, and every projection's K extent.
    pub dim: usize,
    /// `num_attention_heads`; each head is `head_dim` wide.
    pub n_heads: usize,
    /// `head_dim` — the shared K=V entry's width, and one head's output width.
    pub head_dim: usize,
    /// `qk_rope_head_dim` — the rotary tail of `head_dim`, interleaved `(cos, sin)`.
    pub rope_head_dim: usize,
    /// `q_lora_rank` — the `wq_a`/`wq_b` bottleneck.
    pub q_lora_rank: usize,
    /// `index_n_heads` — the lightning indexer's head count.
    pub index_n_heads: usize,
    /// `index_head_dim` — one index head's width, fp4-quantized after a Hadamard spread.
    pub index_head_dim: usize,
    /// `index_topk` — compressed positions the scored selection keeps per query row.
    pub index_topk: usize,
    /// `o_groups` — how many contiguous head runs `wo_a` reduces over.
    pub o_groups: usize,
    /// `o_lora_rank` — one `wo_a` output row's width.
    pub o_lora_rank: usize,
    /// `sliding_window` — the ring's size, and the window region's row count in every cache.
    pub window: usize,
    /// `rms_norm_eps`, narrowed to f32 — the one precision the norm kernels take.
    pub norm_eps: f32,
    /// `hc_mult` — hyper-connection copies of the residual stream.
    pub hc: usize,
}

/// One quantized row's guard: `n` must be a whole number of [`FP8_BLOCK`]s.
fn whole_blocks(n: usize, what: &str) -> Result<()> {
    ensure!(
        n.is_multiple_of(FP8_BLOCK),
        "v4.1 geometry: {what} = {n} is not a multiple of {FP8_BLOCK}"
    );
    Ok(())
}

impl Geom {
    /// Derive from the artifact's config, validating every relation the kernels assume.
    pub fn from_config(cfg: &V41TextConfig) -> Result<Self> {
        // JSON numbers are f64 and the norm kernels take f32; the narrowing ROUNDS, which for
        // this checkpoint's 1e-20 lands on the same bits as the f32 literal.
        let norm_eps = cfg.rms_norm_eps as f32;
        let g = Self {
            dim: cfg.hidden_size,
            n_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
            rope_head_dim: cfg.qk_rope_head_dim,
            q_lora_rank: cfg.q_lora_rank,
            index_n_heads: cfg.index_n_heads,
            index_head_dim: cfg.index_head_dim,
            index_topk: cfg.index_topk,
            o_groups: cfg.o_groups,
            o_lora_rank: cfg.o_lora_rank,
            window: cfg.sliding_window,
            norm_eps,
            hc: cfg.hc_mult,
        };
        g.validate()?;
        Ok(g)
    }

    /// The reduction extent of one `wo_a` group — `n_heads · head_dim / o_groups`.
    pub fn group_width(&self) -> usize {
        self.n_heads * self.head_dim / self.o_groups
    }

    /// `n_heads · head_dim` — the attention output's width per row.
    pub fn nhd(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// `hc · dim` — the flattened residual stream's width per token.
    pub fn hc_dim(&self) -> usize {
        self.hc * self.dim
    }

    /// Checked at construction AND at the attention block's entry: `Geom` is `Copy` with
    /// public fields, so a struct literal skips `from_config` entirely.
    pub fn validate(&self) -> Result<()> {
        for (v, what) in [
            (self.dim, "hidden_size"),
            (self.n_heads, "num_attention_heads"),
            (self.head_dim, "head_dim"),
            (self.rope_head_dim, "qk_rope_head_dim"),
            (self.q_lora_rank, "q_lora_rank"),
            (self.o_groups, "o_groups"),
            (self.o_lora_rank, "o_lora_rank"),
            (self.window, "sliding_window"),
            (self.index_n_heads, "index_n_heads"),
            (self.index_head_dim, "index_head_dim"),
            (self.index_topk, "index_topk"),
            (self.hc, "hc_mult"),
        ] {
            ensure!(v > 0, "v4.1 geometry: {what} is zero");
        }
        let (hd, rd) = (self.head_dim, self.rope_head_dim);
        ensure!(
            rd < hd && rd.is_multiple_of(2),
            "v4.1 geometry: qk_rope_head_dim {rd} must be even and below head_dim {hd}"
        );
        // The three activation quantizers' rows, and the window KV row, are whole blocks.
        for (n, what) in [
            (self.dim, "hidden_size"),
            (self.q_lora_rank, "q_lora_rank"),
            (self.head_dim, "head_dim"),
            (self.o_groups * self.o_lora_rank, "o_groups*o_lora_rank"),
        ] {
            whole_blocks(n, what)?;
        }
        ensure!(
            self.group_width() * self.o_groups == self.nhd(),
            "v4.1 geometry: {} attention outputs do not split into {} equal o_groups",
            self.nhd(),
            self.o_groups
        );
        // The Hadamard spread the indexer's finish performs takes a power-of-two width no
        // greater than 256 (`act_quant_f4_rotated`'s guards 1002/1003/1004).
        let ihd = self.index_head_dim;
        ensure!(
            ihd.is_power_of_two() && ihd <= 256 && ihd.is_multiple_of(INDEX_FP4_BLOCK),
            "v4.1 geometry: index_head_dim {ihd} must be a power of two <= 256 and a multiple \
             of {INDEX_FP4_BLOCK}"
        );
        Ok(())
    }
}
