//! Step through a fit cycle by cycle, rather than running it all at once.
//!
//! [`fit_with`](crate::estimation::EstimationProblem::fit_with) runs to the end and gives back
//! only the final result. For debugging or monitoring, start a [`FitController`] with
//! [`fit_controller`](crate::estimation::EstimationProblem::fit_controller) instead, and either
//! advance it one [`step`](FitController::step) at a time or let it
//! [`run_until`](FitController::run_until) a condition of yours. Every route runs the same fit
//! and ends in the same result.

use crate::observation::{AssayErrorModels, ObservationModels};
use anyhow::Result;
use pharmsol::Equation;

use crate::algorithms::StopReason;
use crate::estimation::nonparametric::{NPCycle, NonParametricResult, Psi};
use crate::estimation::{EstimationProblem, NonParametric};

use super::fit::Fit;
use super::runner::CycleAlgorithm;
use super::solution::Solution;

/// A running fit that you advance one cycle at a time.
///
/// It's ready to go as soon as it's built, so the first [`step`](Self::step) runs cycle 1. Each
/// step returns the [`NPCycle`] it completed, with the support points, weights, objective
/// function and error models at the end of that cycle. A step that fails leaves the fit at the
/// last completed cycle, and stepping again retries from there.
///
/// Once the fit has stopped, whether on its own or through
/// [`request_stop`](Self::request_stop), it stays stopped: further steps do nothing and return
/// `None`. [`finish`](Self::finish), [`run_until`](Self::run_until) and
/// [`into_result`](Self::into_result) turn it into a result.
pub struct FitController<E: Equation> {
    fit: Fit<E>,
}

impl<E: Equation> FitController<E> {
    /// Build a controller and initialize it, ready for the first [`step`](Self::step).
    pub(crate) fn new(
        algorithm: impl CycleAlgorithm,
        problem: EstimationProblem<E, NonParametric>,
    ) -> Result<Self> {
        Ok(Self {
            fit: algorithm.start(problem)?,
        })
    }

    /// Run one cycle and return it, or return `None` if the fit has stopped.
    ///
    /// The last cycle is returned like any other; the step after it returns `None`. So a
    /// `while let` loop sees every cycle:
    ///
    /// ```no_run
    /// use pmcore::prelude::*;
    /// # fn run(problem: EstimationProblem<pmcore::prelude::ODE, NonParametric>) -> Result<()> {
    /// let mut fit = problem.fit_controller(NPAG::new())?;
    /// while let Some(cycle) = fit.step()? {
    ///     println!("cycle {} | -2LL {:.4}", cycle.cycle(), cycle.objf());
    /// }
    /// let result = fit.into_result()?;
    /// # let _ = result; Ok(())
    /// # }
    /// ```
    pub fn step(&mut self) -> Result<Option<&NPCycle>> {
        self.fit.step()
    }

    /// Stop the fit now, as [`Aborted`](StopReason::Aborted).
    ///
    /// Further steps do nothing. A fit that has already stopped keeps its original reason.
    pub fn request_stop(&mut self) {
        self.fit.request_stop();
    }

    /// Why the fit stopped, or `None` while it's still running.
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.fit.state().stop_reason()
    }

    /// The last completed cycle, or `None` before the first one.
    pub fn last_cycle(&self) -> Option<&NPCycle> {
        self.fit.state().last_cycle()
    }

    /// The likelihood matrix of the last completed cycle, or `None` before the first one.
    ///
    /// The only part of the solution that isn't in [`last_cycle`](Self::last_cycle): keeping
    /// Ψ for every cycle would take too much memory. For the same reason,
    /// [`run_until`](Self::run_until) doesn't pass it on. In a loop over [`step`](Self::step),
    /// call this after the last use of the returned cycle, which borrows the controller.
    pub fn psi(&self) -> Option<&Psi> {
        self.fit.state().solution().map(Solution::psi)
    }

    /// All output declarations at the last completed cycle.
    pub fn observation_models(&self) -> &ObservationModels {
        self.fit.state().observation_models()
    }

    /// Legacy assays only. Use [Self::observation_models] for all outputs.
    pub fn error_models(&self) -> &AssayErrorModels {
        self.fit.state().error_models()
    }

    /// Run the fit to completion and return the result.
    ///
    /// Safe to call anytime: if the fit has already stopped, it just returns the result. Fails
    /// if the fit was stopped before its first cycle, as nothing has been evaluated yet.
    pub fn finish(mut self) -> Result<NonParametricResult<E>> {
        self.fit.run()?;
        self.fit.into_result()
    }

    /// Run until the fit stops on its own or `stop` returns `true`, then return the result.
    ///
    /// `stop` is called with every completed cycle, the last one included, so it can also report
    /// progress. If it returns `true` while the fit is still running, the fit stops as
    /// [`Aborted`](StopReason::Aborted).
    ///
    /// ```no_run
    /// use pmcore::prelude::*;
    /// # fn run(problem: EstimationProblem<pmcore::prelude::ODE, NonParametric>) -> Result<()> {
    /// let result = problem
    ///     .fit_controller(NPAG::new())?
    ///     .run_until(|cycle| {
    ///         println!("cycle {} | -2LL {:.4}", cycle.cycle(), cycle.objf());
    ///         cycle.cycle() >= 50
    ///     })?;
    /// # let _ = result; Ok(())
    /// # }
    /// ```
    pub fn run_until(
        mut self,
        mut stop: impl FnMut(&NPCycle) -> bool,
    ) -> Result<NonParametricResult<E>> {
        while let Some(cycle) = self.step()? {
            if stop(cycle) {
                self.request_stop();
            }
        }
        self.into_result()
    }

    /// Turn the current state into a result as-is, without running more cycles.
    ///
    /// Fails before the first [`step`](Self::step), as nothing has been evaluated yet.
    pub fn into_result(self) -> Result<NonParametricResult<E>> {
        self.fit.into_result()
    }
}

impl<E: Equation> EstimationProblem<E, NonParametric> {
    /// Start a fit you drive yourself, one [`step`](FitController::step) at a time.
    ///
    /// Takes the built-in algorithms ([`NPAG`](super::NPAG), [`NPOD`](super::NPOD),
    /// [`NPMAP`](super::NPMAP), [`NCNPAG`](super::NCNPAG)), a
    /// [`NonParametricAlgorithm`](super::NonParametricAlgorithm), or your own
    /// [`NonParametricRunner`](super::NonParametricRunner).
    pub fn fit_controller(self, algorithm: impl CycleAlgorithm) -> Result<FitController<E>> {
        FitController::new(algorithm, self)
    }
}
