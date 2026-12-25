use pharmsol::Equation;

use crate::estimation::nonparametric::NonParametricResult;
use crate::results::{FitSummary, IndividualSummary, PopulationSummary};

/// A shared trait for the output of any estimation algorithm.
pub trait FitResult {
    fn objf(&self) -> f64;
    fn converged(&self) -> bool;
    fn summary(&self) -> FitSummary;
    fn population_summary(&self) -> PopulationSummary;
    fn individual_summaries(&self) -> Vec<IndividualSummary>;
}

use crate::estimation::nonparametric;

impl<E: Equation> FitResult for NonParametricResult<E> {
    fn objf(&self) -> f64 {
        self.objf()
    }

    fn converged(&self) -> bool {
        self.converged()
    }

    fn summary(&self) -> FitSummary {
        nonparametric::fit_summary(self)
    }

    fn population_summary(&self) -> PopulationSummary {
        nonparametric::population_summary(self)
    }

    fn individual_summaries(&self) -> Vec<IndividualSummary> {
        nonparametric::individual_summaries(self)
    }
}
