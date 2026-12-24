//! Parametric algorithm implementations.
//!
//! Parametric algorithms estimate the population distribution as a parametric model (for
//! example a multivariate normal) whose parameters are fitted to the data.
//!
//! # Algorithm Selection
//!
//! Each algorithm is a struct that holds its settings: [`SAEM`]. The [`ParametricAlgorithm`]
//! enum is for choosing one at runtime.
//!
//! Note: the parametric fitting machinery is not yet implemented. Constructing a problem and
//! calling [`fit_with`](crate::estimation::EstimationProblem::fit_with) with an
//! algorithm type-checks today, but running it will panic until the SAEM solver
//! is implemented.

pub mod saem;

#[allow(deprecated)]
pub use saem::SaemConfig;
pub use saem::SAEM;

use crate::algorithms::Algorithm;
use crate::estimation::{EstimationProblem, Parametric};
use crate::results::ParametricResult;
use anyhow::Result;
use pharmsol::prelude::simulator::Equation;

/// The parametric algorithms supported by PMcore.
///
/// To run an algorithm, pass its struct straight to
/// [`fit_with`](crate::estimation::EstimationProblem::fit_with):
///
/// ```no_run
/// use pmcore::prelude::*;
///
/// // SAEM with a custom iteration schedule and seed.
/// let algorithm = SAEM::new()
///     .k1_iterations(500)
///     .k2_iterations(200)
///     .seed(42);
/// // `problem.fit_with(algorithm)` accepts it directly.
/// ```
///
/// Use this enum when the algorithm is only known at runtime. Every algorithm converts into it.
#[derive(Debug, Clone)]
pub enum ParametricAlgorithm {
    /// Stochastic Approximation Expectation-Maximization.
    Saem(SAEM),
}

impl Default for ParametricAlgorithm {
    fn default() -> Self {
        SAEM::default().into()
    }
}

impl From<SAEM> for ParametricAlgorithm {
    fn from(algorithm: SAEM) -> Self {
        Self::Saem(algorithm)
    }
}

/// Every parametric algorithm can be fitted directly.
impl<E, A> Algorithm<E, Parametric> for A
where
    E: Equation,
    A: Into<ParametricAlgorithm>,
{
    type Output = ParametricResult<E>;

    fn fit(self, _problem: EstimationProblem<E, Parametric>) -> Result<Self::Output> {
        match self.into() {
            ParametricAlgorithm::Saem(_) => {
                unimplemented!("SAEM fitting is not yet implemented")
            }
        }
    }
}
