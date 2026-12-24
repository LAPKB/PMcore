//! Extension points for experimental estimators. Applications normally import
//! their estimator from the separate pmcore-algorithms crate.
use crate::algorithms::nonparametric::FitState;
pub use crate::algorithms::nonparametric::{
    fit::Fit,
    runner::{sealed::Start, DynRunner},
};
use crate::certification::OdeBound;
use crate::estimation::{nonparametric::NonParametricResult, EstimationProblem, NonParametric};
use crate::regions::Integration;
use anyhow::Result;
use pharmsol::Equation;
use std::any::Any;

/// Construct the runner after the ordinary PMcore problem checks.
/// PMcore owns stepping, cycle logging, cancellation and result construction.
pub fn start<E: Equation, R: DynRunner<E> + 'static>(
    problem: EstimationProblem<E, NonParametric>,
    build: impl FnOnce(&FitState<E>) -> Result<R>,
) -> Result<Fit<E>> {
    let state = FitState::new(problem);
    let runner = build(&state)?;
    Fit::start(state, runner)
}

/// Extra diagnostics from the estimator that produced this result.
pub trait FitReport: Any + std::fmt::Debug + Send + Sync {
    /// Return a bound only if it covers the exact population in the result.
    /// Include the integration settings and input fingerprint used to compute it.
    /// `certify()` can reuse this bound. `certify_with()` always runs a fresh check.
    fn evidence(&self) -> Option<(&OdeBound, Integration, [u8; 32])> {
        None
    }
}

impl<E: Equation> NonParametricResult<E> {
    /// Read diagnostics if the estimator supplied a report of this type.
    pub fn report<R: FitReport>(&self) -> Option<&R> {
        (self.report.as_deref()? as &dyn Any).downcast_ref()
    }
}

/// Population corrections and regional computations shared with estimation.
/// This interface is versioned together with pmcore-algorithms.
pub mod support {
    pub use crate::certification::support::*;
    pub use crate::regions::trial::{
        rounding_supported, Interval, OdeMetric, OdeProposal, OdeResponsePair, OdeScale,
        OdeTrialReading, Responses,
    };
    pub mod trial {
        pub use crate::regions::trial::{
            bands, breaks, fingerprint, fixed_calendar, patch, response_pair, responses, scales,
            slopes, subject_count, values, values_at_target,
        };
    }
    use crate::estimation::nonparametric::{Psi, Theta};
    use anyhow::Result;
    pub fn filter_indices(t: &mut Theta, indices: &[usize]) {
        t.filter_indices(indices)
    }
    pub fn selected_columns(psi: &Psi, indices: &[usize]) -> Psi {
        psi.selected_columns(indices)
    }
    pub fn row_log_scales(psi: &Psi) -> &[f64] {
        psi.row_log_scales()
    }
    pub fn from_log_likelihoods(logs: ndarray::Array2<f64>) -> Result<Psi> {
        Psi::from_log_likelihoods(logs)
    }

    /// Score a subject after the problem has validated the observation models.
    #[inline]
    pub fn evaluate(
        eq: &impl pharmsol::Equation,
        subject: &pharmsol::Subject,
        parameters: &[f64],
        models: &crate::observation::ObservationModels,
    ) -> Result<f64, crate::observation::ObservationError> {
        crate::likelihood::evaluate(eq, subject, parameters, models)
    }
}
