use anyhow::Result;
use pharmsol::prelude::simulator::Equation;
use serde::{Deserialize, Serialize};

use super::fit::{FitState, Runner};
use super::solution::Solution;

/// Configuration options for the non-parametric maximum a posteriori (NPMAP) algorithm
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct NpmapConfig {}

impl NpmapConfig {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Non-parametric maximum a posteriori (NPMAP) algorithm.
///
/// Reweights the prior support points by their likelihood given the data, in a single pass:
/// the support points themselves are left unchanged.
#[derive(Debug)]
pub(crate) struct Npmap;

impl<E: Equation> Runner<E> for Npmap {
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
        let result = problem()?.fit_with(NpmapConfig::new())?;

        let (_, log_likelihood) = burke(result.psi())?;
        approx::assert_relative_eq!(result.objf(), -2.0 * log_likelihood, epsilon = 1e-10);
        assert_eq!(result.cycles(), 1);
        assert_eq!(result.cycle_log().cycles().len(), 1);
        assert_eq!(result.cycle_log().cycles()[0].objf(), result.objf());
        assert_eq!(result.cycle_log().cycles()[0].delta_objf(), None);
        Ok(())
    }
}
