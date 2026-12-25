//! The [`V41Knob`] flags' half of the legality table: the knobs only DeepSeek V4.1's arm
//! has, their spellings, and the refusal each gets on every other architecture.

use super::{Arch, Outcome};

/// The knobs over a DeepSeek V4.1 snapshot: where a routed miss's bytes come from, the depth of
/// the ring that fetches them, and the drafter stored beside them. One variant per flag: they
/// share a row shape (V4.1 supports them, every other architecture refuses) but not a reason. [`V41Knob::on`] is the one place the cell is decided; every row forwards to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V41Knob {
    /// `--scales-in-ram`: every expert's scale run rANS-packed in RAM, the weights read alone.
    ScalesInRam,
    /// `--expert-copy DIR`: a rANS-head copy of the snapshot, one read per miss.
    ExpertCopy,
    /// `--fetch-ring N`: the routed pool's fetch-ring depth.
    FetchRing,
    /// `--dspark DIR`: speculative decode with the snapshot's own drafter layers.
    Dspark,
}

pub(super) const EXPERT_SOURCE_IS_THE_V41_SNAPSHOTS: &str = "--scales-in-ram and \
     --expert-copy choose where a DeepSeek V4.1 snapshot expert's bytes are read from — its scale run kept \
     rANS-packed in RAM, or a rANS-head copy pack_snapshot wrote from that snapshot — and both are \
     defined over the snapshot's slot layout, the scale run first and then the weights. This \
     architecture streams no V4.1 snapshot, so there is no scale run to hold and no copy to read";

pub(super) const FETCH_RING_IS_WIRED_INTO_V41: &str = "--fetch-ring sets the routed \
     pool's fetch-ring depth, an A/B knob wired into the DeepSeek V4.1 pin only: on this architecture nothing \
     reads it, and accepting it would record a knob the run did not spend";

pub(super) const DSPARK_DRAFTS_FOR_V41_ONLY: &str = "--dspark names the snapshot holding DeepSeek \
     V4.1's 3-layer drafter, and only that arm has the loop that drafts with it. On this \
     architecture nothing would load it, and accepting it would record a knob the run did not \
     spend";

impl V41Knob {
    pub(super) fn spelling(self) -> &'static str {
        match self {
            V41Knob::ScalesInRam => "--scales-in-ram",
            V41Knob::ExpertCopy => "--expert-copy",
            V41Knob::FetchRing => "--fetch-ring",
            V41Knob::Dspark => "--dspark",
        }
    }

    /// The knob's cell on `arch`: V4.1 is the arm whose snapshot they all read, and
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
            | Arch::Inkling2
            | Arch::Glm5Next => self.off_v41(),
        }
    }

    fn off_v41(self) -> Outcome {
        match self {
            V41Knob::ScalesInRam | V41Knob::ExpertCopy => {
                Outcome::Refuse(EXPERT_SOURCE_IS_THE_V41_SNAPSHOTS)
            }
            V41Knob::FetchRing => Outcome::Refuse(FETCH_RING_IS_WIRED_INTO_V41),
            V41Knob::Dspark => Outcome::Refuse(DSPARK_DRAFTS_FOR_V41_ONLY),
        }
    }
}
