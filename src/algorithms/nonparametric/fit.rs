//! The machinery every non-parametric algorithm runs on.
//!
//! A fit is split in two:
//!
//! - [`FitState`] describes the fit at a point in time: the problem (equation, data, error
//!   models, prior), the current [`NPSolution`], and the cycle bookkeeping. It is the same for
//!   every algorithm.
//! - A [`NonParametricRunner`](super::NonParametricRunner) holds only what is specific to one algorithm (its settings and any
//!   adaptive state, such as NPAG's grid resolution) and knows how to run a single cycle.
//!
//! [`Fit`] pairs the two and owns everything around the cycle: the counter, the cycle cap, the
//! stop file, logging, and the cycle log. Both
//! [`fit_with`](crate::estimation::EstimationProblem::fit_with) and the stepping
//! [`FitController`](super::FitController) are thin wrappers around it.

use std::fs;
use std::path::{Path, PathBuf};

use crate::observation::{AssayErrorModels, ObservationModel, ObservationModels};
use anyhow::{bail, ensure, Context, Result};
use pharmsol::prelude::{data::Data, simulator::Equation};
use pharmsol::{OutputLabel, Predictions, Subject};
use rayon::prelude::*;

use super::runner::DynRunner;
#[cfg(test)]
use super::runner::NonParametricRunner;
use super::solution::NPSolution;
use crate::algorithms::{Status, StopReason};
use crate::estimation::nonparametric::{
    calculate_psi, qr, CycleLog, NPCycle, NonParametricResult, Psi, Theta, ZeroProbabilityError,
};
use crate::estimation::{EstimationProblem, NonParametric};

/// A file with this name in the working directory stops a watched fit after the current cycle.
const STOP_FILE: &str = "stop";

/// The state of a non-parametric fit, shared by every algorithm.
///
/// This is what a [`NonParametricRunner`](super::NonParametricRunner) works with in each cycle. It can read everything, but
/// the only thing it changes is the error models, through
/// [`set_error_models`](Self::set_error_models). It returns the new solution, and the engine
/// stores it.
#[derive(Debug)]
pub struct FitState<E: Equation> {
    equation: E,
    data: Data,
    error_models: ObservationModels,
    /// The support points the fit started from.
    prior: Theta,
    /// The solution of the last completed cycle, or `None` before the first one.
    solution: Option<NPSolution>,
    /// The number of cycles completed so far.
    completed_cycles: usize,
    status: Status,
    cycle_log: CycleLog,
}

impl<E: Equation> FitState<E> {
    pub(crate) fn new(problem: EstimationProblem<E, NonParametric>) -> Self {
        Self::from_parts(
            problem.model.equation,
            problem.data,
            problem.error_models,
            problem.prior,
        )
    }

    pub(crate) fn from_parts(
        equation: E,
        data: Data,
        error_models: impl Into<ObservationModels>,
        prior: Theta,
    ) -> Self {
        Self {
            equation,
            data,
            error_models: error_models.into(),
            prior,
            solution: None,
            completed_cycles: 0,
            status: Status::Continue,
            cycle_log: CycleLog::new(),
        }
    }

    /// The model equation.
    pub fn equation(&self) -> &E {
        &self.equation
    }

    /// The data being fitted.
    pub fn data(&self) -> &Data {
        &self.data
    }

    /// All current observation models, including any updated assay factors.
    pub fn observation_models(&self) -> &ObservationModels {
        &self.error_models
    }

    /// Legacy assays only. Use [Self::observation_models] for all outputs.
    pub fn error_models(&self) -> &AssayErrorModels {
        self.observation_models().assays()
    }

    /// Switch to new error models. Solutions computed from now on use them.
    /// The step must preserve the output labels and which outputs are fitted.
    ///
    /// The solution returned from the step must be computed under the error models set last, as
    /// the cycle log and the result record the two together. If the step fails, the fit goes
    /// back to the previous error models.
    pub fn set_error_models(&mut self, error_models: impl Into<ObservationModels>) {
        self.error_models = error_models.into();
    }

    /// The support points the fit started from.
    pub fn prior(&self) -> &Theta {
        &self.prior
    }

    /// The solution of the last completed cycle, or `None` before the first one.
    pub fn solution(&self) -> Option<&NPSolution> {
        self.solution.as_ref()
    }

    /// Why the fit stopped, or `None` while it's still running.
    pub(crate) fn stop_reason(&self) -> Option<StopReason> {
        self.status.stop_reason()
    }

    /// The number of the cycle that is running, starting at 1.
    pub fn cycle(&self) -> usize {
        self.completed_cycles + 1
    }

    /// The last completed cycle, or `None` before the first one.
    pub fn last_cycle(&self) -> Option<&NPCycle> {
        self.cycle_log.cycles().last()
    }

    /// Absolute change in log-likelihood from the stored solution to `next` (`None` if there
    /// is no stored solution yet, as in the first cycle).
    ///
    /// The built-in convergence tolerances compare against this. The cycle log reports the same
    /// change in objective-function units (-2 × log-likelihood), twice this value.
    pub fn log_likelihood_change(&self, next: &NPSolution) -> Option<f64> {
        self.solution
            .as_ref()
            .map(|previous| (previous.log_likelihood() - next.log_likelihood()).abs())
    }

    /// Compute [`Psi`] for `theta` under the current error models.
    ///
    /// If some subjects have zero probability at every support point, likelihood diagnostics
    /// for them are logged before the [`ZeroProbabilityError`] is returned.
    pub fn compute_psi(&self, theta: &Theta, progress: bool) -> Result<Psi> {
        calculate_psi(
            &self.equation,
            &self.data,
            theta,
            &self.error_models,
            progress,
        )
        .inspect_err(|err| {
            if let Some(zero) = err.downcast_ref::<ZeroProbabilityError>() {
                for subject in self.data.subjects() {
                    if zero.subjects().contains(subject.id()) {
                        self.log_zero_probability_subject(subject, theta);
                    }
                }
            }
        })
    }

    /// Compute the likelihoods of the support points `theta` and solve for their optimal weights.
    ///
    /// Shows a progress bar if `progress` is set. Fails with a [`ZeroProbabilityError`] if some
    /// subjects have zero probability at every support point.
    pub fn estimate(&self, theta: Theta, progress: bool) -> Result<NPSolution> {
        let psi = self.compute_psi(&theta, progress)?;
        self.check_zero_probability_subjects(&theta, &psi)?;
        NPSolution::optimal(theta, psi).context("IPM failed during estimation")
    }

    /// Drop support points that carry negligible weight or are linearly dependent, then solve
    /// for the weights of the survivors.
    ///
    /// A point is dropped when its weight in `estimate` is at most `prune_threshold` × the
    /// largest weight, or when its column of [`Psi`] is (numerically) a combination of the
    /// others, as judged by a rank-revealing QR decomposition with tolerance `qr_tolerance`.
    pub fn condense(
        &self,
        estimate: NPSolution,
        prune_threshold: f64,
        qr_tolerance: f64,
    ) -> Result<NPSolution> {
        let (mut theta, mut psi, lambda, _) = self.check(estimate)?.into_parts();

        let max_lambda = lambda.iter().fold(f64::NEG_INFINITY, f64::max);
        let keep: Vec<usize> = lambda
            .iter()
            .enumerate()
            .filter(|&(_, lam)| lam > max_lambda * prune_threshold)
            .map(|(i, _)| i)
            .collect();
        retain_support_points(&mut theta, &mut psi, &keep, "Lambda pruning");
        if theta.nspp() == 0 {
            bail!(
                "Lambda pruning removed every support point (prune_threshold = {prune_threshold})"
            );
        }
        // Pruning can remove a subject's only support point. Catch that here, as the QR
        // decomposition would otherwise fail on the empty row with a less useful error.
        self.check_zero_probability_subjects(&theta, &psi)?;

        let (r, perm) = qr::qrd(&psi)?;
        let rank_bound = psi.matrix().ncols().min(psi.matrix().nrows());
        let keep: Vec<usize> = (0..rank_bound)
            .filter(|&i| (r.get(i, i) / r.col(i).norm_l2()).abs() >= qr_tolerance)
            .map(|i| perm[i])
            .collect();
        retain_support_points(&mut theta, &mut psi, &keep, "QR decomposition");
        if theta.nspp() == 0 {
            bail!("QR decomposition removed every support point (qr_tolerance = {qr_tolerance})");
        }

        self.check_zero_probability_subjects(&theta, &psi)?;
        NPSolution::optimal(theta, psi).context("IPM failed during condensation")
    }

    /// Log the objective function of the cycle's `solution` and the error models, and warn if
    /// the objective got worse since the stored solution.
    fn log_cycle_summary(&self, solution: &NPSolution) {
        tracing::info!("Objective function = {:.4}", solution.objf());
        tracing::debug!("Support points: {}", solution.theta().nspp());

        for (outeq, em) in self.error_models.iter() {
            if let Some(factor) = em.assay_factor() {
                tracing::debug!("Error model for outeq {}: {:.4e}", outeq, factor.value());
            }
        }

        // A falling log-likelihood signals instability or model misspecification.
        if let Some(previous) = &self.solution {
            if previous.log_likelihood() > solution.log_likelihood() + 1e-4 {
                tracing::warn!(
                    "Objective function increased from {:.4} to {:.4} (delta = {})",
                    previous.objf(),
                    solution.objf(),
                    solution.objf() - previous.objf()
                );
            }
        }
    }

    /// Record the cycle that produced `solution` in the cycle log, then store the solution.
    fn complete_cycle(&mut self, solution: NPSolution) {
        // The objective function is -2 × log-likelihood, so it changes by twice as much.
        let delta_objf = self
            .log_likelihood_change(&solution)
            .map(|change| 2.0 * change);
        let theta = solution.theta();
        self.cycle_log.push(NPCycle::new(
            self.completed_cycles,
            solution.objf(),
            self.error_models.clone(),
            theta.clone(),
            solution.weights().clone(),
            delta_objf,
            self.status.clone(),
        ));
        self.solution = Some(solution);
    }

    /// Fails if no cycle has completed: the prior support points have not been evaluated yet.
    fn into_result(self) -> Result<NonParametricResult<E>> {
        // A failed cycle leaves the previous solution in place, so this is `None` only when
        // no cycle has completed.
        let Some(solution) = self.solution else {
            bail!("No cycle has completed, so there is no result to return");
        };
        let objf = solution.objf();
        let (theta, psi, weights, _) = solution.into_parts();
        NonParametricResult::new(
            self.equation,
            self.data,
            self.error_models,
            self.prior,
            theta,
            psi,
            weights,
            objf,
            self.completed_cycles,
            self.status,
            self.cycle_log,
        )
    }

    /// Fail if `solution` doesn't fit this problem.
    fn check(&self, solution: NPSolution) -> Result<NPSolution> {
        let (theta, prior) = (solution.theta(), &self.prior);
        ensure!(
            theta.matrix().ncols() == theta.parameters().len(),
            "The support points have {} values for {} parameters",
            theta.matrix().ncols(),
            theta.parameters().len()
        );
        ensure!(
            theta.parameters() == prior.parameters(),
            "The solution is for other parameters ({:?}) than the prior's ({:?})",
            theta.param_names(),
            prior.param_names()
        );
        let (nsub, expected) = (solution.psi().nsub(), self.data.subjects().len());
        ensure!(
            nsub == expected,
            "The solution is for {nsub} subjects, but the data has {expected}"
        );
        Ok(solution)
    }

    /// Fail if any subject has zero (or non-finite) probability at the support points `theta`.
    ///
    /// Each row of `psi` holds a subject's likelihood across every support point, so a
    /// subject's probability is the sum of its row. When any subject is flagged, per-subject
    /// diagnostics are logged and an error naming the subjects is returned.
    fn check_zero_probability_subjects(&self, theta: &Theta, psi: &Psi) -> Result<()> {
        let psi = psi.matrix();

        // Non-finite entries propagate into the row sums below.
        let nonfinite = psi
            .row_iter()
            .flat_map(|row| row.iter().copied())
            .filter(|v| !v.is_finite())
            .count();
        if nonfinite > 0 {
            tracing::warn!(
                "Psi matrix contains {} non-finite value(s) of {} total",
                nonfinite,
                psi.nrows() * psi.ncols()
            );
        }

        let subjects = self.data.subjects();
        let flagged: Vec<usize> = (0..psi.nrows())
            .filter(|&i| {
                let probability: f64 = psi.row(i).iter().sum();
                !probability.is_finite() || probability == 0.0
            })
            .collect();

        if flagged.is_empty() {
            return Ok(());
        }

        for &i in &flagged {
            self.log_zero_probability_subject(subjects[i], theta);
        }
        let ids = flagged.iter().map(|&i| subjects[i].id().clone()).collect();
        Err(ZeroProbabilityError::new(ids, psi.nrows()).into())
    }

    /// Log likelihood diagnostics for a subject with zero probability at the support points
    /// `theta`.
    fn log_zero_probability_subject(&self, subject: &Subject, theta: &Theta) {
        tracing::debug!("Subject with zero probability: {}", subject.id());

        // Simulate every support point for this subject. Points that fail to simulate count
        // as having no likelihood.
        let mut results: Vec<_> = (0..theta.nspp())
            .into_par_iter()
            .map(|i| {
                let support_point: Vec<f64> = theta.matrix().row(i).iter().copied().collect();
                match crate::likelihood::predict_and_score(
                    &self.equation,
                    subject,
                    &support_point,
                    &self.error_models,
                ) {
                    Ok((pred, ll)) => (i, support_point, pred.get_predictions(), Some(ll)),
                    Err(_) => (i, support_point, Vec::new(), None),
                }
            })
            .collect();

        let (mut nan, mut pos_inf, mut zero, mut valid) = (0, 0, 0, 0);
        for (_, _, _, ll) in &results {
            match ll {
                Some(v) if v.is_nan() => nan += 1,
                Some(v) if v.is_infinite() && v.is_sign_positive() => pos_inf += 1,
                Some(v) if *v == f64::NEG_INFINITY => zero += 1,
                Some(_) => valid += 1,
                None => nan += 1,
            }
        }

        let total = results.len();
        let pct = |n: usize| 100.0 * n as f64 / total as f64;
        tracing::debug!(
            "\tLikelihood analysis for subject {} ({} support points):",
            subject.id(),
            total
        );
        tracing::debug!("\tNaN likelihoods: {} ({:.1}%)", nan, pct(nan));
        tracing::debug!("\t+Inf likelihoods: {} ({:.1}%)", pos_inf, pct(pos_inf));
        tracing::debug!("\tZero likelihoods: {} ({:.1}%)", zero, pct(zero));
        tracing::debug!("\tValid likelihoods: {} ({:.1}%)", valid, pct(valid));

        // Show the most likely support points to aid debugging.
        results.sort_by(|a, b| {
            b.3.unwrap_or(f64::NEG_INFINITY)
                .partial_cmp(&a.3.unwrap_or(f64::NEG_INFINITY))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        const TAKE: usize = 3;
        tracing::debug!("Top {} most likely support points:", TAKE);
        for (i, support_point, preds, ll) in results.iter().take(TAKE) {
            tracing::debug!("\tSupport point #{}: {:?}", i, support_point);
            tracing::debug!("\t\tLikelihood: {:?}", ll);
            tracing::debug!(
                "\t\tTimes: {:?}",
                preds.iter().map(|x| x.time()).collect::<Vec<f64>>()
            );
            tracing::debug!(
                "\t\tObservations: {:?}",
                preds
                    .iter()
                    .map(|x| x.observation())
                    .collect::<Vec<Option<f64>>>()
            );
            tracing::debug!(
                "\t\tPredictions: {:?}",
                preds.iter().map(|x| x.prediction()).collect::<Vec<f64>>()
            );
            tracing::debug!(
                "\t\tOuteqs: {:?}",
                preds
                    .iter()
                    .map(|x| x.outeq().as_str())
                    .collect::<Vec<&str>>()
            );
            tracing::debug!(
                "\t\tStates: {:?}",
                preds
                    .iter()
                    .map(|x| x.state().to_vec())
                    .collect::<Vec<Vec<f64>>>()
            );
        }
        tracing::debug!("=====================");
    }
}

/// Keep only the support points at `keep`, in `theta` and `psi` alike.
fn retain_support_points(theta: &mut Theta, psi: &mut Psi, keep: &[usize], step: &str) {
    let dropped = theta.nspp() - keep.len();
    if dropped > 0 {
        tracing::debug!("{} dropped {} support point(s)", step, dropped);
    }
    theta.filter_indices(keep);
    psi.filter_column_indices(keep);
}

/// A non-parametric fit in progress: the shared [`FitState`] plus the runner that advances it.
pub struct Fit<E: Equation> {
    state: FitState<E>,
    runner: Box<dyn DynRunner<E>>,
    max_cycles: usize,
    /// The stop file this fit watches, if any.
    stop_file: Option<PathBuf>,
}

impl<E: Equation> Fit<E> {
    /// Prepare a fit that stops when `runner` converges or reaches its cycle limit.
    pub(super) fn new(state: FitState<E>, runner: impl DynRunner<E> + 'static) -> Self {
        Self {
            state,
            max_cycles: runner.cycle_limit(),
            runner: Box::new(runner),
            stop_file: None,
        }
    }

    /// Prepare a fit started by the user, which also watches the stop file.
    ///
    /// Except if it runs a single cycle: that can't be stopped early, so it shouldn't remove a
    /// file meant for another fit either.
    pub(crate) fn start(state: FitState<E>, runner: impl DynRunner<E> + 'static) -> Result<Self> {
        let fit = Self::new(state, runner);
        if fit.max_cycles > 1 {
            fit.watch_stop_file_at(STOP_FILE)
        } else {
            Ok(fit)
        }
    }

    /// Also stop after any cycle at which a file exists at `path`.
    ///
    /// A file left over from an earlier run is removed now, so it can't end this one before it
    /// starts.
    fn watch_stop_file_at(mut self, path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if path.exists() {
            tracing::info!("Removing existing stop file prior to run");
            fs::remove_file(&path).context("Unable to remove previous stop file")?;
        }
        self.stop_file = Some(path);
        Ok(self)
    }

    pub(crate) fn state(&self) -> &FitState<E> {
        &self.state
    }

    /// Run the next cycle, record it in the cycle log, and return it.
    ///
    /// Once the fit has stopped, this does nothing and returns `None`.
    pub(crate) fn step(&mut self) -> Result<Option<&NPCycle>> {
        if self.state.status.is_stop() {
            return Ok(None);
        }
        let cycle = self.state.cycle();
        let span = tracing::info_span!("", "{}", format!("Cycle {cycle}"));
        let _enter = span.enter();

        let error_models = self.state.error_models.clone();
        let step = self.runner.step(&mut self.state);
        let (solution, reason) = match step.and_then(|solution| {
            ensure!(
                outputs(&error_models).eq(outputs(&self.state.error_models)),
                "A step cannot change the output labels or the fitted outputs"
            );
            let solution = self.state.check(solution)?;
            let reason = self.runner.stop_reason(&self.state, &solution)?;
            Ok((solution, reason))
        }) {
            Ok(checked) => checked,
            Err(err) => {
                // Go back to the ones the stored solution was computed under.
                self.state.error_models = error_models;
                return Err(err);
            }
        };
        // Only a cycle that succeeds counts, so a retry gets the same number.
        self.state.completed_cycles = cycle;
        self.state.log_cycle_summary(&solution);

        if reason == Some(StopReason::Converged) {
            tracing::info!(
                "The model converged after {} cycles",
                self.state.completed_cycles
            );
        }
        self.state.status = reason
            .or_else(|| self.limit_reached())
            .map_or(Status::Continue, Status::Stop);
        self.state.complete_cycle(solution);
        Ok(self.state.last_cycle())
    }

    /// Why the fit must stop although it has not converged, if it must.
    fn limit_reached(&self) -> Option<StopReason> {
        if self.state.completed_cycles >= self.max_cycles {
            tracing::warn!("Maximum number of cycles reached");
            return Some(StopReason::MaxCycles);
        }
        if self.stop_file.as_deref().is_some_and(Path::exists) {
            tracing::warn!("Stop file detected, stopping after this cycle");
            return Some(StopReason::StopFile);
        }
        None
    }

    /// Run cycles until the fit stops. Does nothing if it already has.
    pub(crate) fn run(&mut self) -> Result<()> {
        while self.step()?.is_some() {}
        Ok(())
    }

    /// Stop a running fit as [`Aborted`](StopReason::Aborted). A fit that has already stopped
    /// keeps its reason.
    pub(crate) fn request_stop(&mut self) {
        if self.state.status.is_continue() {
            self.state.status = Status::Stop(StopReason::Aborted);
            self.state.cycle_log.mark_aborted();
        }
    }

    pub(crate) fn into_result(self) -> Result<NonParametricResult<E>> {
        let result = self.state.into_result()?;
        #[cfg(feature = "experimental")]
        {
            let mut result = result;
            result.report = self.runner.finish(&result)?;
            Ok(result)
        }
        #[cfg(not(feature = "experimental"))]
        Ok(result)
    }
}

// Keep the observations being scored and the cycle log columns consistent across steps.
fn outputs(models: &ObservationModels) -> impl Iterator<Item = (&OutputLabel, bool)> {
    models
        .iter()
        .map(|(label, model)| (label, *model != ObservationModel::PredictOnly))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::nonparametric::runner::sealed::Start;
    use crate::algorithms::nonparametric::testing;
    use crate::algorithms::nonparametric::{NCNPAG, NPAG, NPMAP, NPOD};
    use crate::estimation::nonparametric::Weights;
    use pharmsol::equation::ODE;

    /// A runner that evaluates the prior once, then keeps that solution and never converges.
    struct Idle;

    impl NonParametricRunner for Idle {
        fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
            match state.solution() {
                Some(previous) => Ok(previous.clone()),
                None => state.estimate(state.prior().clone(), false),
            }
        }

        fn converged<E: Equation>(&mut self, _state: &FitState<E>, _solution: &NPSolution) -> bool {
            false
        }
    }

    fn idle_fit() -> Fit<ODE> {
        let state = FitState::new(testing::problem().unwrap());
        Fit::new(state, Idle)
    }

    /// A stop-file path unique to one test, so tests running in parallel can't see each other's.
    fn stop_file(test: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("pmcore-stop-{}-{}", std::process::id(), test));
        let _ = fs::remove_file(&path);
        path
    }

    #[test]
    fn a_watched_fit_stops_once_the_stop_file_appears() -> Result<()> {
        let path = stop_file("appears");
        let mut fit = idle_fit().watch_stop_file_at(&path)?;
        assert!(fit.step()?.is_some());
        assert_eq!(fit.state().stop_reason(), None);

        fs::write(&path, "")?;
        let ran = fit.step().map(|cycle| cycle.is_some());
        fs::remove_file(&path)?;
        assert!(
            ran?,
            "the cycle during which the file appeared still completes"
        );
        assert_eq!(fit.state().stop_reason(), Some(StopReason::StopFile));
        Ok(())
    }

    #[test]
    fn watching_removes_a_stale_stop_file() -> Result<()> {
        let path = stop_file("stale");
        fs::write(&path, "")?;

        let mut fit = idle_fit().watch_stop_file_at(&path)?;
        assert!(!path.exists());
        fit.step()?;
        assert_eq!(fit.state().stop_reason(), None);
        Ok(())
    }

    #[test]
    fn an_unwatched_fit_ignores_the_stop_file() -> Result<()> {
        // NCNPAG runs its nested NPAG fits like this.
        let path = stop_file("unwatched");
        fs::write(&path, "")?;

        let mut fit = idle_fit();
        let ran = fit.step().map(|cycle| cycle.is_some());
        let still_there = path.exists();
        fs::remove_file(&path)?;
        assert!(ran?);
        assert_eq!(fit.state().stop_reason(), None);
        assert!(still_there);
        Ok(())
    }

    /// Pruning a support point can leave a subject with nothing: here subject 4 has likelihood
    /// only at the second point, which carries negligible weight.
    #[test]
    fn pruning_away_a_subjects_only_support_is_a_zero_probability_error() -> Result<()> {
        let state = FitState::new(testing::problem_with(testing::population())?);
        let theta = Theta::sobol(&testing::parameters(), 2)?;
        let psi = Psi::from(faer::mat![[1.0, 0.5], [1.0, 0.5], [1.0, 0.5], [0.0, 1.0]]);
        let weights = Weights::from_vec(vec![1.0, 1e-6]);

        let err = state
            .condense(NPSolution::with_weights(theta, psi, weights)?, 1e-3, 1e-8)
            .expect_err("subject 4 has no support left");
        let zero = err
            .downcast_ref::<ZeroProbabilityError>()
            .unwrap_or_else(|| panic!("expected a ZeroProbabilityError, got: {err:#}"));
        assert_eq!(zero.subjects(), &["4".to_string()]);
        Ok(())
    }

    /// A fit stopped before its first cycle has evaluated nothing, so it has no result.
    #[test]
    fn a_fit_stopped_before_its_first_cycle_has_no_result() {
        let mut fit = idle_fit();
        fit.request_stop();
        assert!(fit.step().unwrap().is_none());
        assert_eq!(fit.state().stop_reason(), Some(StopReason::Aborted));
        assert!(fit.into_result().is_err());

        assert!(idle_fit().into_result().is_err());
    }

    /// A runner whose first cycle fails and whose later cycles evaluate the prior.
    #[derive(Default)]
    struct FailsOnce {
        failed: bool,
    }

    impl NonParametricRunner for FailsOnce {
        fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
            if !self.failed {
                self.failed = true;
                anyhow::bail!("first cycle failed");
            }
            state.estimate(state.prior().clone(), false)
        }

        fn converged<E: Equation>(&mut self, _state: &FitState<E>, _solution: &NPSolution) -> bool {
            true
        }
    }

    /// A failed cycle leaves the fit at the last completed cycle: after a failed first cycle
    /// there is still no solution, so a retry starts from the prior again.
    #[test]
    fn a_retry_after_a_failed_first_cycle_starts_from_the_prior() -> Result<()> {
        let state = FitState::new(testing::problem()?);
        let mut fit = Fit::new(state, FailsOnce::default());

        assert!(fit.step().is_err());
        assert!(fit.state().solution().is_none());

        assert!(fit.step()?.is_some());
        assert_eq!(fit.state().stop_reason(), Some(StopReason::Converged));
        assert_eq!(fit.state().last_cycle().map(NPCycle::cycle), Some(1));
        let result = fit.into_result()?;
        assert_eq!(result.cycles(), 1);
        assert_eq!(result.cycle_log().cycles().len(), 1);
        Ok(())
    }

    #[test]
    fn a_fit_whose_first_cycle_failed_has_no_result() {
        let state = FitState::new(testing::problem().unwrap());
        let mut fit = Fit::new(state, FailsOnce::default());
        assert!(fit.step().is_err());
        assert!(fit.into_result().is_err());
    }

    #[test]
    fn pruning_every_support_point_blames_the_threshold_not_the_subjects() -> Result<()> {
        let state = FitState::new(testing::problem_with(testing::population())?);
        let theta = Theta::sobol(&testing::parameters(), 2)?;
        let psi = Psi::from(faer::mat![[1.0, 0.5], [1.0, 0.5], [1.0, 0.5], [0.5, 1.0]]);
        let weights = Weights::from_vec(vec![0.5, 0.5]);

        let err = state
            .condense(NPSolution::with_weights(theta, psi, weights)?, 1.0, 1e-8)
            .expect_err("a threshold of 1 drops every point");
        assert!(err.downcast_ref::<ZeroProbabilityError>().is_none());
        assert!(err.to_string().contains("prune_threshold"), "{err}");
        Ok(())
    }

    #[test]
    fn only_fits_of_more_than_one_cycle_watch_the_stop_file() -> Result<()> {
        fn watches(algorithm: impl Start) -> Result<bool> {
            Ok(algorithm.start(testing::problem()?)?.stop_file.is_some())
        }
        assert!(watches(NPAG::new())?);
        assert!(watches(NPOD::new())?);
        assert!(!watches(NPMAP::new())?);
        assert!(!watches(NCNPAG::new())?);
        assert!(!watches(NPAG::new().max_cycles(1))?);
        Ok(())
    }
}
