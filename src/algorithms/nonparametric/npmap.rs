use anyhow::Result;
use pharmsol::prelude::simulator::Equation;
use serde::{Deserialize, Serialize};

use super::fit::{FitState, Runner};
use super::solution::Solution;

/// Non-parametric maximum a posteriori (NPMAP) algorithm.
///
/// Reweights the prior support points by their likelihood given the data, in a single pass:
/// the support points themselves are left unchanged.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct NPMAP {}

/// The former name of [`NPMAP`].
#[deprecated(since = "0.31.0", note = "renamed to `NPMAP`")]
pub type NpmapConfig = NPMAP;

impl NPMAP {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Runs [`NPMAP`] in a single cycle.
#[derive(Debug)]
pub(crate) struct NpmapRunner;

impl<E: Equation> Runner<E> for NpmapRunner {
    fn step(&mut self, state: &mut FitState<E>) -> Result<Solution> {
        state.estimate(state.prior().clone(), false)
    }

    /// A single pass: done after one cycle.
    fn converged(&mut self, _state: &FitState<E>, _solution: &Solution) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use crate::algorithms::nonparametric::testing::problem;
    use crate::estimation::nonparametric::burke;
    use crate::prelude::*;

    #[test]
    fn npmap_reports_neg2ll_like_every_other_algorithm() -> anyhow::Result<()> {
        let result = problem()?.fit_with(NPMAP::new())?;

        let (_, log_likelihood) = burke(result.psi())?;
        approx::assert_relative_eq!(result.objf(), -2.0 * log_likelihood, epsilon = 1e-10);
        assert_eq!(result.cycles(), 1);
        assert_eq!(result.cycle_log().cycles().len(), 1);
        assert_eq!(result.cycle_log().cycles()[0].objf(), result.objf());
        assert_eq!(result.cycle_log().cycles()[0].delta_objf(), None);
        Ok(())
    }
}
