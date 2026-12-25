//! The diagnostic probes' seam entry points: `--divergence-log` (GLM and V4.1,
//! `corruption-probe`) and `--route-probe` (V4.1, `pred-probe`). Each is armed before the decode
//! and written after it, and each refuses every arm it was not built for.

use super::Engine;
use anyhow::Result;

impl<'a> Engine<'a> {
    /// The arm carrying the divergence probe, or the refusal `--divergence-log` gives
    /// everywhere else.
    ///
    /// **A refusal, not a silent no-op.** GLM and V4.1 are the two arms shown not to reproduce
    /// themselves (`tests/determinism-v41.sh`), so they are the arms the folds are placed for;
    /// an arm that accepted the flag and wrote an empty log would be a recorded command line
    /// carrying a knob nothing spent, which is what [`rivoli_core::legality`] exists to stop.
    /// Delegated here rather than plumbed through [`super::OpenSpec`] for the same reason — a
    /// shared startup struct would gain a field most arms fill and never read.
    ///
    /// One accessor for both callers below, so the arm-or-refuse decision is made once.
    ///
    /// Gated on `rocm` (by this module) as well as its own feature: the probe IS part of the
    /// device path, so a deviceless build has no arm to point it at and [`Engine::open`] has
    /// already refused to decode.
    #[cfg(feature = "corruption-probe")]
    fn probe_host(&mut self) -> Result<&mut dyn crate::probe::DivergenceHost> {
        match self {
            Engine::Glm(e) => Ok(e),
            Engine::V41(arm) => Ok(&mut arm.eng),
            // A bare `bail!` rather than a `rivoli_core::legality` row, unlike `--trace`'s
            // `DENSE_HAS_NO_EXPERT_TRACE`, and the reason is the DAG: the legality table lives in
            // `rivoli-core`, which cannot name a feature this crate declares — a row for a flag
            // that does not exist in most builds would have to be unconditional, and then the
            // table would advertise a flag `--help` does not show. If `corruption-probe` ever
            // becomes unconditional, this belongs in the table, where the smoke gate would
            // assert its message (nothing asserts this one).
            Engine::Glimmer(_)
            | Engine::K3(_)
            | Engine::Inkling(_)
            | Engine::Qwen(_)
            | Engine::Glm53(_) => {
                anyhow::bail!(
                    "--divergence-log is implemented for GLM and V4.1 only: it folds the routed-MoE \
                 quantities that split a run-to-run divergence, and no other arm has been shown \
                 not to reproduce itself"
                )
            }
        }
    }

    /// Arm `--divergence-log`: fold per-layer quantities on the device so two runs of one
    /// input can be diffed to a (position, layer, quantity) coordinate.
    #[cfg(feature = "corruption-probe")]
    pub fn arm_divergence_log(&mut self, folds: crate::probe::Folds) -> Result<()> {
        self.probe_host()?.arm_divergence_log(folds)
    }

    /// Write the `--divergence-log`. After the run, never during it — the records are held in
    /// memory precisely so the measurement is not perturbed by its own instrument.
    #[cfg(feature = "corruption-probe")]
    pub fn write_divergence_log(&mut self, path: &str) -> Result<()> {
        self.probe_host()?.write_divergence_log(path)
    }

    #[cfg(feature = "pred-probe")]
    fn v41_for_route_probe(&mut self) -> Result<&mut crate::v41::engine::V41Engine<'a>> {
        match self {
            Engine::V41(arm) => Ok(&mut arm.eng),
            _ => anyhow::bail!(
                "--route-probe is implemented for V4.1 only: it reads that arm's \
                 hyper-connection streams to build each router candidate"
            ),
        }
    }

    /// Arm `--route-probe` for the next decode (`crate::v41::route_probe`).
    #[cfg(feature = "pred-probe")]
    pub fn arm_route_probe(&mut self) -> Result<()> {
        self.v41_for_route_probe()?.arm_route_probe()
    }

    /// Write the `--route-probe` records. After the decode, never during it.
    #[cfg(feature = "pred-probe")]
    pub fn write_route_probe(&mut self, path: &str) -> Result<()> {
        self.v41_for_route_probe()?.write_route_probe(path)
    }
}
