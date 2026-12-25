//! One row routed to its weighed picks, with the buffers it takes.

use super::{Picks, RoutePolicy, RouteScale, RouteScratch, route_into, weigh_refusing};
use anyhow::Result;

/// Routes rows one at a time under one policy and scale.
pub struct RowRouter {
    policy: RoutePolicy,
    scale: RouteScale,
    scores: Vec<f32>,
    choice: Vec<f32>,
    sel: Vec<usize>,
}

impl RowRouter {
    pub fn new(experts: usize, policy: RoutePolicy, scale: RouteScale) -> Self {
        Self {
            policy,
            scale,
            scores: vec![0.0; experts],
            choice: vec![0.0; experts],
            sel: Vec::with_capacity(policy.top_k),
        }
    }

    /// The `(expert, weight)` picks of one row of little-endian f32 logits, in rank order. `bias`
    /// moves the choice only: a weight is the pick's own score, over the picks' sum, scaled. A sum
    /// that is not positive and finite is refused ([`weigh_refusing`]).
    pub fn route(
        &mut self,
        logits: &[u8],
        bias: &[f32],
    ) -> Result<impl Iterator<Item = (usize, f32)> + '_> {
        let out = RouteScratch {
            scores: &mut self.scores,
            choice: &mut self.choice,
            sel: &mut self.sel,
        };
        route_into(logits, bias, self.policy, out);
        let picks = Picks {
            scores: &self.scores,
            sel: &self.sel,
        };
        let weight = weigh_refusing(picks, self.scale)?;
        let weighed = move |&e: &usize| (e, weight.of(picks.scores[e]));
        Ok(picks.sel.iter().map(weighed))
    }

    /// The last row's biased scores, one an expert.
    pub fn choice(&self) -> &[f32] {
        &self.choice
    }
}
