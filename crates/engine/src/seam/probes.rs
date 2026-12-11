//! The diagnostic probes' seam entry points: `--divergence-log` (GLM, `corruption-probe`) and
//! `--route-probe` (V4.1, `pred-probe`). Each is armed before the decode and written after it,
//! and each refuses every arm it was not built for.

use super::Engine;
use anyhow::Result;

impl<'a> Engine<'a> {
    /// The GLM arm, or the refusal `--divergence-log` gives everywhere else.
    ///
    /// **A refusal, not a silent no-op.** GLM is the arm that does not reproduce itself, so
    /// it is the only arm the folds are placed for; an arm that accepted the flag and wrote
    /// an empty log would be a recorded command line carrying a knob nothing spent, which is
    /// what [`rivoli_core::legality`] exists to stop. Delegated here rather than plumbed
    /// through [`super::OpenSpec`] for the same reason — a shared startup struct would gain a field
    /// three arms fill and never read.
    ///
    /// One accessor rather than the same `#[cfg]`-split match in both callers below, because
    /// that is exactly the pair `build.rs`'s duplication gate reported when they were two
    /// (2026-08-17). It also removes the fudge the split version needed: the writer used to
    /// return `Ok(())` on a non-GLM arm on the grounds that the door had already refused,
    /// which is a second, weaker copy of the same decision.
    ///
    /// Gated on `rocm` (by this module) as well as its own feature, unlike the seam's other
    /// methods: the probe IS part of the device path, so a deviceless build has no arm to
    /// point it at and [`Engine::open`] has already refused to decode. That also keeps the
    /// two callers below
    /// single-bodied — a `#[cfg]`-split body in each is the shape the duplication gate
    /// rejected in the first place.
    #[cfg(feature = "corruption-probe")]
    fn glm_for_probe(&mut self) -> Result<&mut crate::glm::engine::GlmEngine<'a>> {
        match self {
            Engine::Glm(e) => Ok(e),
            // A bare `bail!` rather than a `rivoli_core::legality` row, unlike `--trace`'s
            // `DENSE_HAS_NO_EXPERT_TRACE`, and the reason is the DAG: the legality table lives in
            // `rivoli-core`, which cannot name a feature this crate declares — a row for a flag
            // that does not exist in most builds would have to be unconditional, and then the
            // table would advertise a flag `--help` does not show. If `corruption-probe` ever
            // becomes unconditional, this belongs in the table, where the smoke gate would
            // assert its message (nothing asserts this one).
            _ => anyhow::bail!(
                "--divergence-log is implemented for GLM only: it folds the routed-MoE \
                 quantities that split GLM's own run-to-run divergence, and no other arm has \
                 been shown not to reproduce itself"
            ),
        }
    }

    /// Arm `--divergence-log`: fold three per-layer quantities on the device so two runs of
    /// one input can be diffed to a (position, layer, quantity) coordinate.
    #[cfg(feature = "corruption-probe")]
    pub fn arm_divergence_log(&mut self, folds: crate::probe::Folds) -> Result<()> {
        self.glm_for_probe()?.arm_divergence_log(folds)
    }

    /// Write the `--divergence-log`. After the run, never during it — the records are held in
    /// memory precisely so the measurement is not perturbed by its own instrument.
    #[cfg(feature = "corruption-probe")]
    pub fn write_divergence_log(&mut self, path: &str) -> Result<()> {
        self.glm_for_probe()?.write_divergence_log(path)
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
