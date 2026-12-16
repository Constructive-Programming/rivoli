//! The template arguments: `normalize_thinking_controls` (its validation and its
//! `THINKING_MAPPING`, row by row), `normalize_messages`'s `preserve_thinking` check, and the
//! explicit `add_generation_prompt` this port demands.

use anyhow::{Result, anyhow, bail};
use serde_json::{Map, Value};

/// `SUPPORTED_REASONING_EFFORTS`, in upstream's order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Xhigh,
    High,
    Low,
    Off,
}

impl Effort {
    const ALL: [Effort; 4] = [Effort::Xhigh, Effort::High, Effort::Low, Effort::Off];

    /// The wire spelling, which is also the word `REASONING_INSTRUCTIONS` interpolates.
    pub fn name(self) -> &'static str {
        match self {
            Effort::Xhigh => "xhigh",
            Effort::High => "high",
            Effort::Low => "low",
            Effort::Off => "off",
        }
    }

    /// The effort a wire spelling names; public because `tests/qwen4_moe_chat.rs` reads the
    /// mapping cases' efforts through it.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|e| e.name() == name)
    }

    /// `REASONING_INSTRUCTIONS[effort]`: every effort, `off` included, has one, so `encode`
    /// always opens with this system turn.
    pub(super) fn instruction(self) -> String {
        format!("Reasoning effort is set to {}.", self.name())
    }
}

/// `THINKING_MAPPING`: `(enable_thinking, reasoning_effort) -> effective effort`, with `None`
/// for the four conflict rows. All fifteen keys are present, as upstream's are, so a lookup
/// always finds its row. Public because `tests/qwen4_moe_chat.rs` holds every row to a case.
pub const THINKING_MAPPING: [(Option<bool>, Option<Effort>, Option<Effort>); 15] = {
    use Effort::{High, Low, Off, Xhigh};
    [
        (None, None, Some(High)),
        (None, Some(Off), Some(Off)),
        (None, Some(Low), Some(Low)),
        (None, Some(High), Some(High)),
        (None, Some(Xhigh), Some(Xhigh)),
        (Some(false), None, Some(Off)),
        (Some(false), Some(Off), Some(Off)),
        (Some(false), Some(Low), None),
        (Some(false), Some(High), None),
        (Some(false), Some(Xhigh), None),
        (Some(true), None, Some(High)),
        (Some(true), Some(Off), None),
        (Some(true), Some(Low), Some(Low)),
        (Some(true), Some(High), Some(High)),
        (Some(true), Some(Xhigh), Some(Xhigh)),
    ]
};

/// The arguments `encode` takes besides messages and tools, validated. No `Default`: a caller
/// states `add_generation_prompt` every time (module header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatArgs {
    pub add_generation_prompt: bool,
    /// The effective effort, after [`THINKING_MAPPING`].
    pub effort: Effort,
    pub preserve_thinking: bool,
}

/// `encode`'s keyword arguments, the only keys [`ChatArgs::from_options`] accepts.
const OPTION_KEYS: [&str; 4] = [
    "add_generation_prompt",
    "enable_thinking",
    "reasoning_effort",
    "preserve_thinking",
];

impl ChatArgs {
    /// The table half of `normalize_thinking_controls`.
    fn resolve_effort(enable: Option<bool>, effort: Option<Effort>) -> Result<Effort> {
        THINKING_MAPPING
            .iter()
            .find(|(e, r, _)| *e == enable && *r == effort)
            .and_then(|row| row.2)
            .ok_or_else(|| {
                anyhow!(
                    "conflict thinking settings: enable_thinking={enable:?} reasoning_effort={:?}",
                    effort.map(Effort::name)
                )
            })
    }

    /// The keyword arguments as JSON (a request's template kwargs), validated in upstream's
    /// order: `enable_thinking`, `reasoning_effort`, the mapping, then `preserve_thinking`.
    pub fn from_options(options: &Value) -> Result<Self> {
        let Value::Object(o) = options else {
            bail!("chat options are not an object: {options}");
        };
        if let Some(k) = o.keys().find(|k| !OPTION_KEYS.contains(&k.as_str())) {
            bail!("unknown chat option {k:?}, expected one of {OPTION_KEYS:?}");
        }
        let add_generation_prompt = o
            .get("add_generation_prompt")
            .and_then(Value::as_bool)
            .ok_or_else(|| {
                anyhow!(
                    "add_generation_prompt must be stated as a bool: the first-party wrapper \
                     defaults it to true and the encoder to false"
                )
            })?;
        let enable = optional_bool(o, "enable_thinking")?;
        let effort = optional_effort(o.get("reasoning_effort"))?;
        Ok(Self {
            add_generation_prompt,
            effort: Self::resolve_effort(enable, effort)?,
            preserve_thinking: optional_bool(o, "preserve_thinking")?.unwrap_or(true),
        })
    }
}

/// `enable_thinking` and `preserve_thinking`: `None` or a bool, and upstream words both
/// refusals the same way.
fn optional_bool(o: &Map<String, Value>, key: &str) -> Result<Option<bool>> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(v) => bail!("unsupported {key} value: {v}, expected True, False, or None"),
    }
}

fn optional_effort(v: Option<&Value>) -> Result<Option<Effort>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .and_then(Effort::from_name)
            .map(Some)
            .ok_or_else(|| {
                let names = Effort::ALL.map(Effort::name);
                anyhow!("unsupported reasoning_effort value: {v}, expected one of {names:?}")
            }),
    }
}
