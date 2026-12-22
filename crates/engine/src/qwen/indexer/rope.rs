//! The rotary schedules QSA and its indexer share: which one a member's config selects at a
//! context length, its frequencies, and its application to head rows on host and device.

use anyhow::{Result, bail, ensure};
use rivoli_artifact::qwen_config::QwenTextConfig;

#[cfg(feature = "rocm")]
use crate::device::{DeviceBuf, as_le_bytes};
#[cfg(feature = "rocm")]
use rivoli_artifact::quant::read_f32;
#[cfg(feature = "rocm")]
use rivoli_backend::hip::launch_rope_split_half;

/// Native context length of Qwen3.8-Flash-Next (`max_position_embeddings`).
pub const NATIVE_MAX_CTX: usize = 262_144;

/// Qwen3.8-Flash-Next's extended ceiling under factor-4 static YaRN (`4 * 262_144`).
pub const YARN_1M_MAX_CTX: usize = 1_048_576;

/// Default YaRN NTK-by-parts parameters from `transformers/modeling_rope_utils.py`.
pub const YARN_BETA_FAST: f64 = 32.0;
pub const YARN_BETA_SLOW: f64 = 1.0;

/// Rotary head layout and position for device-side RoPE application.
#[cfg(feature = "rocm")]
#[derive(Clone, Copy)]
pub(crate) struct DeviceRopeSpan {
    pub base_off_bytes: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub pos: usize,
}

/// Supported rotary scaling schedules for QSA and its indexer.
///
/// Both the core attention (256-dim heads, first 64 rotated) and the indexer (128-dim heads,
/// first 64 rotated) share one rotary schedule (`rotary_dim = 64`, `rope_theta = 1e7`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeSchedule {
    /// Standard partial split-half RoPE (`rope_type = "default"`), valid up to native max ctx.
    Default {
        rotary_dim: usize,
        theta: f64,
        max_ctx: usize,
    },
    /// Static YaRN (`rope_type = "yarn"`), extending `original_max_pos` by `factor` (4.0 → 1M).
    Yarn {
        rotary_dim: usize,
        theta: f64,
        original_max_pos: usize,
        factor: f64,
        beta_fast: f64,
        beta_slow: f64,
        attention_factor: f64,
        max_ctx: usize,
    },
}

/// The rotary parameters every schedule needs, refused before one is chosen.
fn validate_rope_core(rotary_dim: usize, theta: f64, orig: usize) -> Result<()> {
    ensure!(
        rotary_dim > 0 && rotary_dim.is_multiple_of(2),
        "QSA RoPE: rotary_dim {rotary_dim} must be positive and even"
    );
    ensure!(
        theta.is_finite() && theta > 1.0,
        "QSA RoPE: rope_theta {theta} must be finite and > 1.0"
    );
    ensure!(orig > 0, "QSA RoPE: original_max_pos must be positive");
    Ok(())
}

impl RopeSchedule {
    /// Build a validated rotary schedule from the model config and the requested `max_ctx`.
    ///
    /// Refuses an invalid `rotary_dim` or `theta`, `mrope_interleaved == false`, and every
    /// context [`Self::for_context`] refuses.
    pub fn from_config(cfg: &QwenTextConfig, max_ctx: usize) -> Result<Self> {
        let rp = &cfg.rope_parameters;
        let rotary_dim = cfg.rotary_dim();
        let orig = cfg.max_position_embeddings;
        validate_rope_core(rotary_dim, rp.rope_theta, orig)?;
        ensure!(
            rp.mrope_interleaved,
            "QSA RoPE: mrope_interleaved must be true (text-only v1 requires the checkpoint's \
             layout; vision mRoPE is out of scope)"
        );
        ensure!(
            rotary_dim <= cfg.head_dim && rotary_dim <= cfg.indexer_head_dim,
            "QSA RoPE: rotary_dim {rotary_dim} exceeds head_dim {} or indexer_head_dim {}",
            cfg.head_dim,
            cfg.indexer_head_dim
        );
        let section_sum: usize = rp.mrope_section.iter().sum();
        ensure!(
            section_sum == rotary_dim / 2,
            "QSA RoPE: mrope_section {:?} sums to {section_sum}, expected {}",
            rp.mrope_section,
            rotary_dim / 2
        );
        ensure!(
            max_ctx >= 1,
            "QSA RoPE: max_ctx must be >= 1, got {max_ctx}"
        );

        Self::for_context(cfg, max_ctx)
    }

    /// The schedule `cfg`'s member runs at `max_ctx`: `Default` up to the native length, then
    /// static YaRN only where the member's row declares a factor. Every shipped config says
    /// `rope_type: "default"`, so the config alone cannot tell a member that extends from one
    /// that stops.
    fn for_context(cfg: &QwenTextConfig, max_ctx: usize) -> Result<Self> {
        let rope_type = cfg.rope_parameters.rope_type.as_str();
        let native = cfg.max_position_embeddings;
        let limit = cfg.context_limit()?;
        match (rope_type, limit.yarn_factor) {
            ("default", _) if max_ctx <= native => Ok(Self::Default {
                rotary_dim: cfg.rotary_dim(),
                theta: cfg.rope_parameters.rope_theta,
                max_ctx,
            }),
            ("default" | "yarn", Some(factor)) => {
                let cap = limit.ceiling(native);
                ensure!(
                    max_ctx <= cap,
                    "YaRN: max_ctx {max_ctx} outside 1..={cap} (native {native} x factor {factor})"
                );
                Ok(Self::yarn_scaled(cfg, factor as f64, max_ctx))
            }
            ("default" | "yarn", None) => bail!(
                "QSA RoPE: {} declares no YaRN extension; rope_type {rope_type:?} at max_ctx \
                 {max_ctx} is refused (native {native})",
                limit.member
            ),
            _ => bail!(
                "QSA RoPE: unsupported rope_type {rope_type:?}; only \"default\" and \"yarn\" are \
                 supported"
            ),
        }
    }

    /// Static YaRN at `factor` over the native length.
    fn yarn_scaled(cfg: &QwenTextConfig, factor: f64, max_ctx: usize) -> Self {
        Self::Yarn {
            rotary_dim: cfg.rotary_dim(),
            theta: cfg.rope_parameters.rope_theta,
            original_max_pos: cfg.max_position_embeddings,
            factor,
            beta_fast: YARN_BETA_FAST,
            beta_slow: YARN_BETA_SLOW,
            attention_factor: 0.1 * factor.ln() + 1.0,
            max_ctx,
        }
    }

    pub const fn rotary_dim(self) -> usize {
        match self {
            Self::Default { rotary_dim, .. } | Self::Yarn { rotary_dim, .. } => rotary_dim,
        }
    }
    pub const fn max_ctx(self) -> usize {
        match self {
            Self::Default { max_ctx, .. } | Self::Yarn { max_ctx, .. } => max_ctx,
        }
    }
    pub const fn theta(self) -> f64 {
        match self {
            Self::Default { theta, .. } | Self::Yarn { theta, .. } => theta,
        }
    }
    pub const fn is_yarn(self) -> bool {
        matches!(self, Self::Yarn { .. })
    }
    pub const fn attention_factor(self) -> f64 {
        match self {
            Self::Default { .. } => 1.0,
            Self::Yarn {
                attention_factor, ..
            } => attention_factor,
        }
    }
    /// Inverse frequencies `inv_freq[0..rotary_dim/2]` in `f64`, matching transformers'
    /// `_compute_default_rope_parameters` and `_compute_yarn_parameters` (`truncate = True`).
    pub fn inv_freqs(self) -> Vec<f64> {
        let rd = self.rotary_dim();
        let theta = self.theta();
        let base: Vec<f64> = (0..rd / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / rd as f64))
            .collect();
        match self {
            Self::Default { .. } => base,
            Self::Yarn {
                original_max_pos,
                factor,
                beta_fast,
                beta_slow,
                ..
            } => {
                let (low, high) = yarn_ramp_bounds(YarnRampCfg {
                    rotary_dim: rd,
                    theta,
                    original_max_pos,
                    beta_fast,
                    beta_slow,
                });
                let span = if high == low { 0.001 } else { high - low };
                base.into_iter()
                    .enumerate()
                    .map(|(i, extrap)| {
                        let interp = extrap / factor;
                        let extrap_w = 1.0 - ((i as f64 - low) / span).clamp(0.0, 1.0);
                        interp * (1.0 - extrap_w) + extrap * extrap_w
                    })
                    .collect()
            }
        }
    }

    /// Apply partial split-half RoPE IN PLACE to one head row of length `row.len() >= rotary_dim`
    /// at absolute position `pos`.
    pub fn apply_split_half_in_place(self, row: &mut [f32], pos: usize) -> Result<()> {
        let hd = row.len();
        self.apply_heads_in_place(row, hd, pos)
    }

    /// Apply partial split-half RoPE IN PLACE to `buf.len() / head_dim` contiguous `head_dim`-wide
    /// rows at the same absolute position `pos` (decode query / key or indexer query heads).
    pub fn apply_heads_in_place(self, buf: &mut [f32], head_dim: usize, pos: usize) -> Result<()> {
        let rd = self.rotary_dim();
        ensure!(
            head_dim >= rd,
            "QSA RoPE: head_dim {head_dim} < rotary_dim {rd}"
        );
        ensure!(
            !buf.is_empty() && buf.len().is_multiple_of(head_dim),
            "QSA RoPE: buf len {} must be a positive multiple of head_dim {head_dim}",
            buf.len()
        );
        ensure!(
            pos < self.max_ctx(),
            "QSA RoPE: position {pos} >= max_ctx {}",
            self.max_ctx()
        );
        let half = rd / 2;
        let attn_scale = self.attention_factor();
        let trig: Vec<(f64, f64)> = self
            .inv_freqs()
            .into_iter()
            .map(|f| {
                let ang = pos as f64 * f;
                (ang.cos() * attn_scale, ang.sin() * attn_scale)
            })
            .collect();
        for head in buf.chunks_exact_mut(head_dim) {
            for (j, &(cs, sn)) in trig.iter().enumerate() {
                let (a, b) = (f64::from(head[j]), f64::from(head[half + j]));
                head[j] = (a * cs - b * sn) as f32;
                head[half + j] = (b * cs + a * sn) as f32;
            }
        }
        Ok(())
    }

    /// Apply partial split-half RoPE on device to `span.heads` contiguous `span.head_dim`-wide
    /// rows at `span.base_off_bytes` inside `buf` at `span.pos`: `launch_rope_split_half` for
    /// default RoPE, or host YaRN round-trip with `attention_factor` when YaRN is active.
    #[cfg(feature = "rocm")]
    pub(crate) unsafe fn apply_device_heads_at(
        self,
        buf: &mut DeviceBuf,
        span: DeviceRopeSpan,
        stage: &mut Vec<u8>,
    ) -> Result<()> {
        match self {
            Self::Default {
                rotary_dim, theta, ..
            } => unsafe {
                let ptr = buf.ptr_mut().add(span.base_off_bytes).cast::<f32>();
                launch_rope_split_half(ptr, span.heads, span.head_dim, rotary_dim, span.pos, theta)
            },
            Self::Yarn { .. } => {
                let bytes = span.heads * span.head_dim * size_of::<f32>();
                unsafe {
                    DeviceBuf::copy_out_raw(buf.ptr().add(span.base_off_bytes), bytes, stage)?;
                }
                let mut rows = read_f32(stage);
                self.apply_heads_in_place(&mut rows, span.head_dim, span.pos)?;
                buf.copy_in_at(span.base_off_bytes, as_le_bytes(&rows))
            }
        }
    }
}

/// Parameters for NTK-by-parts YaRN correction range calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnRampCfg {
    pub rotary_dim: usize,
    pub theta: f64,
    pub original_max_pos: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

/// NTK-by-parts correction range `(low, high)` matching transformers'
/// `_find_correction_range(..., truncate=True)`.
/// At `dim = 64, theta = 1e7, original_max_pos = 262_144, beta_fast = 32, beta_slow = 1`,
/// produces `(14.0, 22.0)` (`qwen-architecture.md` §7).
pub fn yarn_ramp_bounds(cfg: YarnRampCfg) -> (f64, f64) {
    let dim = cfg.rotary_dim as f64;
    let corr = |rot: f64| {
        (dim * (cfg.original_max_pos as f64 / (rot * 2.0 * std::f64::consts::PI)).ln())
            / (2.0 * cfg.theta.ln())
    };
    (
        corr(cfg.beta_fast).floor().max(0.0),
        corr(cfg.beta_slow).ceil().min(dim - 1.0),
    )
}
