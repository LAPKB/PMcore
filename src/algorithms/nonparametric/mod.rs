//! Non-parametric algorithm implementations
//!
//! These algorithms estimate the population distribution as a discrete set of support points
//! with associated probability weights.
//!
//! # Available Algorithms
//!
//! - [NPAG](npag): Non-Parametric Adaptive Grid
//! - [NPOD](npod): Non-Parametric Optimal Design
//! - [NPMAP](npmap): Maximum a posteriori reweighting
//! - [NCNPAG](ncnpag): Non-collapsing NPAG
//!
//! # Algorithm Selection
//!
//! Each algorithm is a struct that holds its settings, such as [`NPAG`]. Pass it to
//! [`fit_with`](crate::estimation::EstimationProblem::fit_with). When the algorithm is only
//! known at runtime, use the [`NonParametricAlgorithm`] enum.
//!
//! # Structure
//!
//! Every algorithm runs on the same engine (see the `fit` module): the state shared by all
//! algorithms (support points, likelihoods, weights, cycle log) lives in one place, and each
//! algorithm only supplies what a single cycle does to it.
//!
//! # Stopping a running fit
//!
//! A fit started through [`fit_with`](crate::estimation::EstimationProblem::fit_with) or
//! [`fit_controller`](crate::estimation::EstimationProblem::fit_controller) stops after
//! the current cycle if a file named `stop` appears in the working directory, with
//! [`StopReason::StopFile`](crate::algorithms::StopReason::StopFile). A `stop` file left over
//! from an earlier run is removed when the fit starts. This applies to the iterative algorithms
//! (NPAG and NPOD); NPMAP and NCNPAG run a single pass and neither watch nor remove the file.

// Shared error-model factor optimization
pub mod error_optim;

// The engine every algorithm runs on.
mod fit;
mod solution;
#[cfg(test)]
pub(crate) mod testing;

// Algorithm implementations
pub mod ncnpag;
pub mod npag;
pub mod npmap;
pub mod npod;

// Incremental fitting: step a fit cycle by cycle, or run it until a condition holds.
pub mod controller;

// Re-export the algorithms
pub use error_optim::ErrorOptimConfig;
pub use ncnpag::NCNPAG;
pub use npag::NPAG;
pub use npmap::NPMAP;
pub use npod::NPOD;

// The former names of the algorithms
#[allow(deprecated)]
pub use {ncnpag::NcnpagConfig, npag::NpagConfig, npmap::NpmapConfig, npod::NpodConfig};

// Re-export the incremental fitting API
pub use controller::FitController;

use crate::algorithms::Algorithm;
use crate::estimation::nonparametric::NonParametricResult;
use crate::estimation::{EstimationProblem, NonParametric};
use anyhow::Result;
use fit::{Fit, FitState, Runner};
use ncnpag::NcnpagRunner;
use npag::NpagRunner;
use npmap::NpmapRunner;
use npod::NpodRunner;
use pharmsol::prelude::simulator::Equation;

/// The non-parametric algorithms supported by PMcore.
///
/// To run an algorithm, pass its struct straight to
/// [`fit_with`](crate::estimation::EstimationProblem::fit_with) or
/// [`fit_controller`](crate::estimation::EstimationProblem::fit_controller). Each one exposes
/// only the settings valid for its algorithm:
///
/// ```no_run
/// use pmcore::prelude::*;
/// # fn run(problem: EstimationProblem<pmcore::prelude::ODE, NonParametric>) -> Result<()> {
/// let result = problem.fit_with(NPAG::new().eps(0.1).max_cycles(500))?;
/// # let _ = result; Ok(())
/// # }
/// ```
///
/// Use this enum when the algorithm is only known at runtime, for example when it comes from
/// a settings file. Every algorithm converts into it, and it can be passed to the same
/// functions:
///
/// ```no_run
/// use pmcore::prelude::*;
/// # fn run(problem: EstimationProblem<pmcore::prelude::ODE, NonParametric>, use_npod: bool) -> Result<()> {
/// let algorithm: NonParametricAlgorithm = if use_npod {
///     NPOD::new().into()
/// } else {
///     NPAG::new().into()
/// };
/// let result = problem.fit_with(algorithm)?;
/// # let _ = result; Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub enum NonParametricAlgorithm {
    /// Non-Parametric Adaptive Grid.
    Npag(NPAG),
    /// Non-Parametric Optimal Design.
    Npod(NPOD),
    /// Non-parametric maximum a posteriori (posterior probability reweighting).
    Npmap(NPMAP),
    /// Non-collapsing NPAG (single-pass Bayesian reweighting of fixed support points).
    Ncnpag(NCNPAG),
}

impl Default for NonParametricAlgorithm {
    fn default() -> Self {
        NPAG::default().into()
    }
}

impl From<NPAG> for NonParametricAlgorithm {
    fn from(algorithm: NPAG) -> Self {
        Self::Npag(algorithm)
    }
}

impl From<NPOD> for NonParametricAlgorithm {
    fn from(algorithm: NPOD) -> Self {
        Self::Npod(algorithm)
    }
}

impl From<NPMAP> for NonParametricAlgorithm {
    fn from(algorithm: NPMAP) -> Self {
        Self::Npmap(algorithm)
    }
}

impl From<NCNPAG> for NonParametricAlgorithm {
    fn from(algorithm: NCNPAG) -> Self {
        Self::Ncnpag(algorithm)
    }
}

impl NonParametricAlgorithm {
    /// Set up a fit of `problem` with this algorithm, ready to run its first cycle.
    ///
    /// Both [`fit`](Algorithm::fit) and the stepping [`FitController`] build on this.
    pub(crate) fn start<E: Equation>(
        self,
        problem: EstimationProblem<E, NonParametric>,
    ) -> Result<Fit<E>> {
        let state = FitState::new(problem);
        // Only the iterative algorithms watch the stop file: a single pass can't be stopped
        // early, so it shouldn't remove a file meant for another fit either.
        let (runner, max_cycles, iterative): (Box<dyn Runner<E>>, usize, bool) = match self {
            Self::Npag(config) => {
                let max_cycles = config.max_cycles;
                let runner = NpagRunner::new(config, state.prior(), state.error_models());
                (Box::new(runner), max_cycles, true)
            }
            Self::Npod(config) => {
                let max_cycles = config.max_cycles;
                (
                    Box::new(NpodRunner::new(config, state.error_models())),
                    max_cycles,
                    true,
                )
            }
            // Single-pass algorithms.
            Self::Npmap(_) => (Box::new(NpmapRunner), 1, false),
            Self::Ncnpag(config) => (Box::new(NcnpagRunner::new(config)), 1, false),
        };
        let fit = Fit::new(state, runner, max_cycles);
        if iterative {
            fit.watch_stop_file()
        } else {
            Ok(fit)
        }
    }
}

/// Every non-parametric algorithm can be fitted directly.
impl<E, A> Algorithm<E, NonParametric> for A
where
    E: Equation,
    A: Into<NonParametricAlgorithm>,
{
    type Output = NonParametricResult<E>;

    fn fit(self, problem: EstimationProblem<E, NonParametric>) -> Result<Self::Output> {
        let mut fit = self.into().start(problem)?;
        fit.run()?;
        fit.into_result()
    }
}
