use crate::estimation::{EstimationProblem, Framework};
use crate::results::FitResult;

use anyhow::Result;
use pharmsol::prelude::simulator::Equation;
use serde::{Deserialize, Serialize};

/// Defines an algorithm that can fit an [`EstimationProblem`] to produce a result.
///
/// This is implemented for the built-in algorithms, such as
/// [`NPAG`](crate::algorithms::nonparametric::NPAG), and for every
/// [`NonParametricRunner`](crate::algorithms::nonparametric::NonParametricRunner), which is what
/// to implement for a new algorithm that runs in cycles. Implement this trait yourself to
/// combine algorithms, or for an algorithm that doesn't run in cycles:
///
/// ```no_run
/// use pmcore::prelude::*;
///
/// /// A few cycles of NPAG, then NPOD.
/// struct Hybrid;
///
/// impl<E: Equation + EquationMetadataSource> Algorithm<E, NonParametric> for Hybrid {
///     type Output = NonParametricResult<E>;
///
///     fn fit(self, problem: EstimationProblem<E, NonParametric>) -> Result<Self::Output> {
///         problem
///             .fit_with(NPAG::new().max_cycles(10))?
///             .chain(NPOD::new())
///     }
/// }
/// ```
pub trait Algorithm<E: Equation, F: Framework> {
    /// The specific result struct (e.g. `NonParametricResult<E>`).
    type Output: FitResult;

    /// Consumes the algorithm and the problem, runs the optimization to
    /// completion, and returns the strictly-typed result.
    fn fit(self, problem: EstimationProblem<E, F>) -> Result<Self::Output>;
}

// Module organization for algorithm types
pub mod nonparametric;
pub mod parametric;

impl<E: Equation, F: Framework> EstimationProblem<E, F> {
    /// Consumes the problem and an algorithm, runs the fit to
    /// completion, and returns the result.
    pub fn fit_with<A>(self, algorithm: A) -> Result<A::Output>
    where
        A: Algorithm<E, F>,
    {
        algorithm.fit(self)
    }
}

/// Where a fit stood at the end of a cycle, as recorded in the cycle log: still running, or
/// stopped (and why).
///
/// To find out why a fit stopped, use [`StopReason`] through
/// [`NonParametricResult::stop_reason`](crate::estimation::nonparametric::NonParametricResult::stop_reason)
/// or [`FitController::stop_reason`](crate::algorithms::nonparametric::FitController::stop_reason).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Status {
    Continue,
    Stop(StopReason),
}

impl Status {
    /// Whether the fit is still running.
    pub fn is_continue(&self) -> bool {
        matches!(self, Status::Continue)
    }

    /// Whether the fit has stopped.
    pub fn is_stop(&self) -> bool {
        matches!(self, Status::Stop(_))
    }

    /// Why the fit stopped, or `None` if it's still running.
    pub fn stop_reason(&self) -> Option<StopReason> {
        match self {
            Status::Stop(reason) => Some(*reason),
            Status::Continue => None,
        }
    }

    /// Whether the fit stopped because it converged, rather than being cut short.
    pub fn converged(&self) -> bool {
        matches!(self, Status::Stop(StopReason::Converged))
    }
}

impl std::fmt::Display for Status {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Status::Continue => write!(f, "Continue"),
            Status::Stop(reason) => write!(f, "Stopped ({reason})"),
        }
    }
}

/// Why a fit stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    /// The convergence criteria were met.
    Converged,
    /// Hit the cycle limit before converging.
    MaxCycles,
    /// A `stop` file was found on disk.
    StopFile,
    /// Stopped from code, with
    /// [`FitController::request_stop`](crate::algorithms::nonparametric::FitController::request_stop)
    /// or [`FitController::run_until`](crate::algorithms::nonparametric::FitController::run_until).
    Aborted,
    // Serde formats can identify a variant by its index. Always append
    // feature-specific reasons after the four original stop reasons.
    /// No more new trial locations could be evaluated within the site budget.
    #[cfg(feature = "cnpo")]
    EvaluationLimit,
    /// The enabled proposal mechanisms found no further accepted moves.
    #[cfg(feature = "cnpo")]
    NoImprovement,
    /// An earlier feasible law was recovered after a failed final check.
    #[cfg(feature = "cnpo")]
    VerificationLimit,
}

#[test]
fn legacy_stop_reasons_keep_their_serde_indices() {
    use serde::de::value::{Error, U32Deserializer};
    let original = [
        StopReason::Converged,
        StopReason::MaxCycles,
        StopReason::StopFile,
        StopReason::Aborted,
    ];
    for (index, reason) in original.into_iter().enumerate() {
        let wire = U32Deserializer::<Error>::new(index as u32);
        assert_eq!(StopReason::deserialize(wire).unwrap(), reason);
        assert_eq!(reason as usize, index);
    }
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let reason = match self {
            StopReason::Converged => "converged",
            StopReason::MaxCycles => "maximum cycles reached",
            #[cfg(feature = "cnpo")]
            StopReason::EvaluationLimit => "site evaluation limit reached",
            #[cfg(feature = "cnpo")]
            StopReason::NoImprovement => "no further accepted move",
            #[cfg(feature = "cnpo")]
            StopReason::VerificationLimit => "verification limit reached",
            StopReason::StopFile => "stop file detected",
            StopReason::Aborted => "aborted",
        };
        f.write_str(reason)
    }
}
