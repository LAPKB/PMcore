//! Non-parametric algorithm implementations
//!
//! This module contains the trait definition and implementations for non-parametric
//! population pharmacokinetic algorithms. These algorithms estimate the population
//! distribution as a discrete set of support points with associated probability weights.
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
//! Use the [`NonParametricAlgorithm`] enum to select and configure an algorithm. Each
//! variant wraps its algorithm-specific configuration struct (e.g. [`NpagConfig`]).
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

// Re-export per-algorithm configuration structs
pub use error_optim::ErrorOptimConfig;
pub use ncnpag::NcnpagConfig;
pub use npag::NpagConfig;
pub use npmap::NpmapConfig;
pub use npod::NpodConfig;

// Re-export the incremental fitting API
pub use controller::FitController;

use crate::algorithms::Algorithm;
use crate::estimation::nonparametric::NonParametricResult;
use crate::estimation::{EstimationProblem, NonParametric};
use anyhow::Result;
use fit::{Fit, FitState, Runner};
use ncnpag::Ncnpag;
use npag::Npag;
use npmap::Npmap;
use npod::Npod;
use pharmsol::prelude::simulator::Equation;

/// The non-parametric algorithms supported by PMcore.
///
/// To run an algorithm, pass its configuration struct straight to
/// [`fit_with`](crate::estimation::EstimationProblem::fit_with) or
/// [`fit_controller`](crate::estimation::EstimationProblem::fit_controller). Each one exposes
/// only the settings valid for its algorithm:
///
/// ```no_run
/// use pmcore::prelude::*;
/// # fn run(problem: EstimationProblem<pmcore::prelude::ODE, NonParametric>) -> Result<()> {
/// let result = problem.fit_with(NpagConfig::new().eps(0.1).max_cycles(500))?;
/// # let _ = result; Ok(())
/// # }
/// ```
///
/// Use this enum when the algorithm is only known at runtime, for example when it comes from
/// a settings file. Every configuration converts into it, and it can be passed to the same
/// functions:
///
/// ```no_run
/// use pmcore::prelude::*;
/// # fn run(problem: EstimationProblem<pmcore::prelude::ODE, NonParametric>, use_npod: bool) -> Result<()> {
/// let algorithm: NonParametricAlgorithm = if use_npod {
///     NpodConfig::new().into()
/// } else {
///     NpagConfig::new().into()
/// };
/// let result = problem.fit_with(algorithm)?;
/// # let _ = result; Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub enum NonParametricAlgorithm {
    /// Non-Parametric Adaptive Grid.
    Npag(NpagConfig),
    /// Non-Parametric Optimal Design.
    Npod(NpodConfig),
    /// Non-parametric maximum a posteriori (posterior probability reweighting).
    Npmap(NpmapConfig),
    /// Non-collapsing NPAG (single-pass Bayesian reweighting of fixed support points).
    Ncnpag(NcnpagConfig),
}

impl Default for NonParametricAlgorithm {
    fn default() -> Self {
        Self::npag()
    }
}

impl From<NpagConfig> for NonParametricAlgorithm {
    fn from(config: NpagConfig) -> Self {
        Self::Npag(config)
    }
}

impl From<NpodConfig> for NonParametricAlgorithm {
    fn from(config: NpodConfig) -> Self {
        Self::Npod(config)
    }
}

impl From<NpmapConfig> for NonParametricAlgorithm {
    fn from(config: NpmapConfig) -> Self {
        Self::Npmap(config)
    }
}

impl From<NcnpagConfig> for NonParametricAlgorithm {
    fn from(config: NcnpagConfig) -> Self {
        Self::Ncnpag(config)
    }
}

impl NonParametricAlgorithm {
    /// The Non-Parametric Adaptive Grid (NPAG) algorithm with its default configuration.
    pub fn npag() -> Self {
        Self::Npag(NpagConfig::default())
    }

    /// The Non-Parametric Optimal Design (NPOD) algorithm with its default configuration.
    pub fn npod() -> Self {
        Self::Npod(NpodConfig::default())
    }

    /// The non-parametric maximum a posteriori (NPMAP) algorithm with its default
    /// configuration.
    pub fn npmap() -> Self {
        Self::Npmap(NpmapConfig::default())
    }

    /// The non-collapsing NPAG (NCNPAG) algorithm with its default configuration.
    pub fn ncnpag() -> Self {
        Self::Ncnpag(NcnpagConfig::default())
    }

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
                let runner = Npag::new(config, state.solution().theta(), state.error_models());
                (Box::new(runner), max_cycles, true)
            }
            Self::Npod(config) => {
                let max_cycles = config.max_cycles;
                (
                    Box::new(Npod::new(config, state.error_models())),
                    max_cycles,
                    true,
                )
            }
            // Single-pass algorithms.
            Self::Npmap(_) => (Box::new(Npmap), 1, false),
            Self::Ncnpag(config) => (Box::new(Ncnpag::new(config)), 1, false),
        };
        let fit = Fit::new(state, runner, max_cycles);
        if iterative {
            fit.watch_stop_file()
        } else {
            Ok(fit)
        }
    }
}

/// Every non-parametric algorithm (or its configuration) can be fitted directly.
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
