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
//! - CNPO: Certifiable Nonparametric Optimization (enable the `cnpo` feature)
//!
//! # Algorithm Selection
//!
//! Each algorithm is a struct that holds its settings, such as [`NPAG`]. Pass it to
//! [`fit_with`](crate::estimation::EstimationProblem::fit_with). When the algorithm is only
//! known at runtime, use the [`NonParametricAlgorithm`] enum.
//!
//! # Writing your own algorithm
//!
//! Implement [`NonParametricRunner`] for a type of your own, and pass it to
//! [`fit_with`](crate::estimation::EstimationProblem::fit_with) or
//! [`fit_controller`](crate::estimation::EstimationProblem::fit_controller) like a built-in
//! one. You write what a single cycle does. The engine, which also runs the built-in
//! algorithms, takes care of the rest. In each cycle you work with a [`FitState`] and return an
//! [`NPSolution`].
//!
//! The [`NonParametricAlgorithm`] enum holds only the built-in algorithms. To choose between
//! those and your own at runtime, start each with
//! [`fit_controller`](crate::estimation::EstimationProblem::fit_controller), which gives the
//! same [`FitController`] for all of them:
//!
//! ```no_run
//! use pmcore::prelude::*;
//!
//! fn fit<E: Equation, Mine: NonParametricRunner>(
//!     problem: EstimationProblem<E, NonParametric>,
//!     mine: Option<Mine>,
//! ) -> Result<NonParametricResult<E>> {
//!     let fit = match mine {
//!         Some(mine) => problem.fit_controller(mine)?,
//!         None => problem.fit_controller(NPAG::new())?,
//!     };
//!     fit.finish()
//! }
//! ```
//!
//! To combine existing algorithms, implement [`Algorithm`](crate::algorithms::Algorithm)
//! instead.
//!
//! # Stopping a running fit
//!
//! A fit started through [`fit_with`](crate::estimation::EstimationProblem::fit_with) or
//! [`fit_controller`](crate::estimation::EstimationProblem::fit_controller) stops after
//! the current cycle if a file named `stop` appears in the working directory, with
//! [`StopReason::StopFile`](crate::algorithms::StopReason::StopFile). A `stop` file left over
//! from an earlier run is removed when the fit starts. A fit limited to a single cycle, as
//! NPMAP and NCNPAG are, can't be stopped early, so it neither watches nor removes the file.
//!
//! With [`chain`](crate::estimation::nonparametric::NonParametricResult::chain), the file stops
//! only the fit that is running, and the next one removes it and starts. Check the
//! [`stop_reason`](crate::estimation::nonparametric::NonParametricResult::stop_reason) before
//! chaining if the file should end everything.

// Shared error-model factor optimization
pub mod error_optim;

// The engine every algorithm runs on.
mod fit;
mod runner;
mod solution;
#[cfg(test)]
pub(crate) mod testing;

// Algorithm implementations
#[cfg(feature = "cnpo")]
pub mod cnpo;
pub mod ncnpag;
pub mod npag;
pub mod npmap;
pub mod npod;

// Incremental fitting: step a fit cycle by cycle, or run it until a condition holds.
pub mod controller;

// Re-export the algorithms
#[cfg(feature = "cnpo")]
pub use cnpo::CNPO;
pub use ncnpag::NCNPAG;
pub use npag::NPAG;
pub use npmap::NPMAP;
pub use npod::NPOD;

// Former names
#[allow(deprecated)]
pub use error_optim::ErrorOptimConfig;
#[allow(deprecated)]
pub use {ncnpag::NcnpagConfig, npag::NpagConfig, npmap::NpmapConfig, npod::NpodConfig};

// Re-export what you need to write your own
pub use error_optim::{ErrorModelOptimizer, ErrorModelOptimizerConfig};
pub use fit::FitState;
pub use runner::{IntoRunner, NonParametricRunner};
pub use solution::NPSolution;

// Re-export the incremental fitting API
pub use controller::FitController;

use crate::estimation::{EstimationProblem, NonParametric};
use anyhow::Result;
use fit::Fit;
use pharmsol::prelude::simulator::Equation;
use runner::sealed::Start;

/// The non-parametric algorithms built into PMcore.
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
    /// Non-collapsing NPAG (Bayesian filtering of the prior points, then NPAG refinement of each).
    Ncnpag(NCNPAG),
    /// Certifiable Nonparametric Optimization.
    #[cfg(feature = "cnpo")]
    Cnpo(CNPO),
    /// CNPO with a starting weight for each row of the prior. See [CNPO::with_weights].
    #[cfg(feature = "cnpo")]
    CnpoWarm(CNPO, crate::estimation::nonparametric::Weights),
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

#[cfg(feature = "cnpo")]
impl From<CNPO> for NonParametricAlgorithm {
    fn from(algorithm: CNPO) -> Self {
        Self::Cnpo(algorithm)
    }
}

impl IntoRunner for NonParametricAlgorithm {}

impl Start for NonParametricAlgorithm {
    fn start<E: Equation>(self, problem: EstimationProblem<E, NonParametric>) -> Result<Fit<E>> {
        match self {
            Self::Npag(algorithm) => algorithm.start(problem),
            Self::Npod(algorithm) => algorithm.start(problem),
            Self::Npmap(algorithm) => algorithm.start(problem),
            Self::Ncnpag(algorithm) => algorithm.start(problem),
            #[cfg(feature = "cnpo")]
            Self::Cnpo(algorithm) => algorithm.start(problem),
            #[cfg(feature = "cnpo")]
            Self::CnpoWarm(algorithm, weights) => algorithm.start_with(problem, Some(weights)),
        }
    }
}
