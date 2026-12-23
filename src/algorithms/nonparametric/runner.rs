//! What an algorithm must provide to run cycle by cycle, and what can be passed to
//! [`fit_with`](crate::estimation::EstimationProblem::fit_with) and
//! [`fit_controller`](crate::estimation::EstimationProblem::fit_controller).

use anyhow::Result;
use pharmsol::prelude::simulator::Equation;

use super::fit::{Fit, FitState};
use super::solution::Solution;
use crate::algorithms::{Algorithm, StopReason};
use crate::estimation::nonparametric::NonParametricResult;
use crate::estimation::{EstimationProblem, NonParametric};

/// A non-parametric algorithm that runs in cycles. Implement this to write your own.
///
/// Every cycle turns the previous solution into the next one. You write that
/// [`step`](Self::step) and decide when the fit has [`converged`](Self::converged). The
/// engine does everything else: it stores the solution, keeps the cycle log, applies the cycle
/// limit and the stop file, and builds the result. It also runs the built-in algorithms.
///
/// A type that implements it can be passed to
/// [`fit_with`](crate::estimation::EstimationProblem::fit_with),
/// [`fit_controller`](crate::estimation::EstimationProblem::fit_controller) and
/// [`chain`](NonParametricResult::chain) like any other algorithm. Settings, and anything that
/// must carry over from one cycle to the next, are fields of the type. State that depends on
/// the problem can be an `Option` that the first step fills in.
///
/// ```no_run
/// use pmcore::prelude::*;
///
/// /// Each cycle, tries a point on either side of every support point in each parameter.
/// struct Neighbours {
///     /// Distance to the new points, as a fraction of each parameter's range.
///     step: f64,
/// }
///
/// impl NonParametricRunner for Neighbours {
///     fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<Solution> {
///         let theta = match state.solution() {
///             // The first cycle evaluates the prior.
///             None => state.prior().clone(),
///             // Later cycles add candidates to the previous solution.
///             Some(previous) => {
///                 let mut theta = previous.theta().clone();
///                 let ranges = theta.parameters().finite_ranges();
///                 for point in previous.theta().matrix().row_iter() {
///                     let point: Vec<f64> = point.iter().copied().collect();
///                     for (i, (lower, upper)) in ranges.iter().enumerate() {
///                         for direction in [-1.0, 1.0] {
///                             let mut candidate = point.clone();
///                             candidate[i] += direction * self.step * (upper - lower);
///                             theta.suggest_point(&candidate, 1e-4)?;
///                         }
///                     }
///                 }
///                 theta
///             }
///         };
///         // Compute the likelihoods and weights, then drop the points that don't matter.
///         let estimate = state.estimate(theta, false)?;
///         state.condense(estimate, 1e-3, 1e-8)
///     }
///
///     fn converged<E: Equation>(&mut self, state: &FitState<E>, solution: &Solution) -> bool {
///         // Halve the step each time the fit stalls, until it's small enough.
///         let change = state.log_likelihood_change(solution);
///         if change.is_some_and(|change| change < 1e-2) {
///             self.step /= 2.0;
///         }
///         self.step < 1e-3
///     }
/// }
///
/// # fn run(problem: EstimationProblem<pmcore::prelude::ODE, NonParametric>) -> Result<()> {
/// let result = problem.fit_with(Neighbours { step: 0.1 })?;
/// # let _ = result; Ok(())
/// # }
/// ```
///
/// The cycles of [`NPAG`](super::NPAG) and [`NPOD`](super::NPOD) can't be called from your
/// step. To combine whole algorithms, yours included, implement [`Algorithm`] instead.
pub trait NonParametricRunner: Send + Sync + 'static {
    /// Run one cycle and return its solution.
    ///
    /// [`state.solution()`](FitState::solution) is the previous cycle's solution, or `None` in
    /// the first cycle, when the fit starts from [`state.prior()`](FitState::prior). Most
    /// algorithms choose support points, then call [`estimate`](FitState::estimate) and
    /// [`condense`](FitState::condense) to turn them into a solution. An
    /// [`ErrorModelOptimizer`](super::ErrorModelOptimizer) can then improve the error models.
    ///
    /// If this returns an error, the fit stays at the last completed cycle and can be stepped
    /// again. The error models are restored, but changes made to `self` are kept.
    fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<Solution>;

    /// Whether the fit has converged, judged on the `solution` that [`step`](Self::step) just
    /// returned. `state` still holds the previous cycle's solution, so
    /// [`state.log_likelihood_change(solution)`](FitState::log_likelihood_change) is the
    /// progress this cycle made.
    ///
    /// Called exactly once after each successful step, so it may also update `self` for the
    /// next cycle (NPAG refines its grid here).
    fn converged<E: Equation>(&mut self, state: &FitState<E>, solution: &Solution) -> bool;

    /// The number of cycles after which the fit stops with
    /// [`StopReason::MaxCycles`](crate::algorithms::StopReason::MaxCycles) if it hasn't
    /// converged. Read once, when the fit starts. The default is 1000. At least one cycle always
    /// runs.
    ///
    /// A fit limited to a single cycle ignores the stop file, as it can't be stopped early.
    fn max_cycles(&self) -> usize {
        1000
    }
}

/// [`NonParametricRunner`] for one equation type, so that a fit can hold any runner in a box.
pub(super) trait DynRunner<E: Equation>: Send + Sync {
    fn step(&mut self, state: &mut FitState<E>) -> Result<Solution>;
    fn stop_reason(
        &mut self,
        state: &FitState<E>,
        solution: &Solution,
    ) -> Result<Option<StopReason>>;
    fn cycle_limit(&self) -> usize;
    // The engine builds the result. A runner can attach evidence from its search.
    fn finish(self: Box<Self>, result: NonParametricResult<E>) -> Result<NonParametricResult<E>> {
        Ok(result)
    }
}

impl<E: Equation, R: NonParametricRunner> DynRunner<E> for R {
    fn step(&mut self, state: &mut FitState<E>) -> Result<Solution> {
        NonParametricRunner::step(self, state)
    }

    fn stop_reason(
        &mut self,
        state: &FitState<E>,
        solution: &Solution,
    ) -> Result<Option<StopReason>> {
        Ok(self
            .converged(state, solution)
            .then_some(StopReason::Converged))
    }
    fn cycle_limit(&self) -> usize {
        self.max_cycles()
    }
}

pub(super) mod sealed {
    use super::*;

    /// Sets up a fit, ready to run its first cycle.
    pub trait Start {
        #[doc(hidden)]
        fn start<E: Equation>(self, problem: EstimationProblem<E, NonParametric>)
            -> Result<Fit<E>>;
    }
}
use sealed::Start;

/// A non-parametric algorithm that can be run to the end with
/// [`fit_with`](crate::estimation::EstimationProblem::fit_with) or cycle by cycle with
/// [`fit_controller`](crate::estimation::EstimationProblem::fit_controller).
///
/// These are the built-in algorithms, the
/// [`NonParametricAlgorithm`](super::NonParametricAlgorithm) enum, and every type that
/// implements [`NonParametricRunner`]. This trait can't be implemented directly: implement
/// [`NonParametricRunner`] instead.
pub trait CycleAlgorithm: Start {}

impl<R: NonParametricRunner> CycleAlgorithm for R {}

impl<R: NonParametricRunner> Start for R {
    fn start<E: Equation>(self, problem: EstimationProblem<E, NonParametric>) -> Result<Fit<E>> {
        Fit::start(FitState::new(problem), self)
    }
}

/// Every algorithm that runs in cycles can be fitted.
impl<E: Equation, A: CycleAlgorithm> Algorithm<E, NonParametric> for A {
    type Output = NonParametricResult<E>;

    fn fit(self, problem: EstimationProblem<E, NonParametric>) -> Result<Self::Output> {
        let mut fit = self.start(problem)?;
        fit.run()?;
        fit.into_result()
    }
}
