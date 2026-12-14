//! The [`ExpertRead`] flags' half of the legality table: the knobs, their spellings, and the
//! refusal each gets on every architecture but DeepSeek V4.1.

use super::{Arch, Outcome};

/// How a routed miss reads a DeepSeek V4.1 snapshot expert: where its bytes come from, and the
/// depth of the ring that fetches them. One variant per flag: they share a row shape (V4.1 supports them, every other architecture refuses) but not a
/// reason. [`ExpertRead::on`] is the one place the cell is decided; every row forwards to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertRead {
    /// `--scales-in-ram`: every expert's scale run rANS-packed in RAM, the weights read alone.
    ScalesInRam,
    /// `--expert-copy DIR`: a rANS-head copy of the snapshot, one read per miss.
    ExpertCopy,
    /// `--fetch-ring N`: the routed pool's fetch-ring depth.
    FetchRing,
}

pub(super) const EXPERT_SOURCE_IS_THE_V41_SNAPSHOTS: &str = "--scales-in-ram and \
     --expert-copy choose where a DeepSeek V4.1 snapshot expert's bytes are read from — its scale run kept \
     rANS-packed in RAM, or a rANS-head copy pack_snapshot wrote from that snapshot — and both are \
     defined over the snapshot's slot layout, the scale run first and then the weights. This \
     architecture streams no V4.1 snapshot, so there is no scale run to hold and no copy to read";

pub(super) const FETCH_RING_IS_WIRED_INTO_V41: &str = "--fetch-ring sets the routed \
     pool's fetch-ring depth, an A/B knob wired into the DeepSeek V4.1 pin only: on this architecture nothing \
     reads it, and accepting it would record a knob the run did not spend";

impl ExpertRead {
    pub(super) fn spelling(self) -> &'static str {
        match self {
            ExpertRead::ScalesInRam => "--scales-in-ram",
            ExpertRead::ExpertCopy => "--expert-copy",
            ExpertRead::FetchRing => "--fetch-ring",
        }
    }

    /// The knob's cell on `arch`: V4.1 is the arm whose snapshot layout all three read, and
    /// every other architecture refuses each with its own reason. By architecture, exhaustively,
    /// so a new arm states its answer here.
    pub(super) fn on(self, arch: Arch) -> Outcome {
        match arch {
            Arch::V41 => Outcome::Support,
            Arch::GlmMoeDsa
            | Arch::KimiK3
            | Arch::MuseGlimmer
            | Arch::QwenFlashNext
            | Arch::Qwen4Moe
            | Arch::Inkling2Loop
            | Arch::Inkling2 => self.off_v41(),
        }
    }

    fn off_v41(self) -> Outcome {
        match self {
            ExpertRead::ScalesInRam | ExpertRead::ExpertCopy => {
                Outcome::Refuse(EXPERT_SOURCE_IS_THE_V41_SNAPSHOTS)
            }
            ExpertRead::FetchRing => Outcome::Refuse(FETCH_RING_IS_WIRED_INTO_V41),
        }
    }
}
