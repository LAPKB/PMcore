//! The machinery every non-parametric algorithm runs on.
//!
//! A fit is split in two:
//!
//! - [`FitState`] describes the fit at a point in time: the problem (equation, data, error
//!   models, prior), the current [`Solution`], and the cycle bookkeeping. It is the same for
//!   every algorithm.
//! - A [`Runner`] holds only what is specific to one algorithm (its configuration and any
//!   adaptive state, such as NPAG's grid resolution) and knows how to run a single cycle.
//!
//! [`Fit`] pairs the two and owns everything around the cycle: the counter, the cycle cap, the
//! stop file, logging, and the cycle log. Both
//! [`fit_with`](crate::estimation::EstimationProblem::fit_with) and the stepping
//! [`FitController`](super::FitController) are thin wrappers around it.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use pharmsol::prelude::{
    data::{AssayErrorModel, AssayErrorModels, Data},
    simulator::Equation,
};
use pharmsol::{Predictions, Subject};
use rayon::prelude::*;

use super::solution::Solution;
use crate::algorithms::{Status, StopReason};
use crate::estimation::nonparametric::{
    calculate_psi, qr, CycleLog, NPCycle, NonParametricResult, Psi, Theta, ZeroProbabilityError,
};
use crate::estimation::{EstimationProblem, NonParametric};

/// A file with this name in the working directory stops a watched fit after the current cycle.
const STOP_FILE: &str = "stop";

/// One non-parametric algorithm: how a single cycle turns the previous solution into the next.
pub(crate) trait Runner<E: Equation>: Send + Sync {
    /// Run one cycle and return its solution.
    ///
    /// [`state.solution()`](FitState::solution) is the previous cycle's solution, or `None` in
    /// the first cycle, when the fit starts from [`state.prior()`](FitState::prior). A runner
    /// that optimizes the error models updates them with
    /// [`set_error_models`](FitState::set_error_models), once nothing in the step can fail
    /// any more: a step that returns an error must leave the state as the last completed
    /// cycle left it, so that the fit can be retried or turned into a result from there.
    ///
    /// Everything else (storing the solution, the cycle cap, the stop file, logging, and the
    /// cycle log) is handled by [`Fit`].
    fn step(&mut self, state: &mut FitState<E>) -> Result<Solution>;

    /// Whether the fit has converged, judged on the `solution` that [`step`](Self::step) just
    /// returned. `state` still holds the previous cycle's solution.
    ///
    /// [`Fit`] calls this exactly once after each successful step, before it stores the
    /// solution, so a runner may update its own adaptive state here (NPAG refines its grid
    /// resolution).
    fn converged(&mut self, state: &FitState<E>, solution: &Solution) -> bool;
}

/// The state of a non-parametric fit, shared by every algorithm.
///
/// Runners can read everything, but the only thing they change is the error models, through
/// [`set_error_models`](Self::set_error_models). The solution and the cycle bookkeeping belong
/// to [`Fit`].
#[derive(Debug)]
pub(crate) struct FitState<E: Equation> {
    equation: E,
    data: Data,
    error_models: AssayErrorModels,
    /// The support points the fit started from.
    prior: Theta,
    /// The solution of the last completed cycle, or `None` before the first one.
    solution: Option<Solution>,
    /// The number of cycles completed so far.
    cycle: usize,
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
        error_models: AssayErrorModels,
        prior: Theta,
    ) -> Self {
        Self {
            equation,
            data,
            error_models,
            prior,
            solution: None,
            cycle: 0,
            status: Status::Continue,
            cycle_log: CycleLog::new(),
        }
    }

    pub(crate) fn equation(&self) -> &E {
        &self.equation
    }

    pub(crate) fn data(&self) -> &Data {
        &self.data
    }

    pub(crate) fn error_models(&self) -> &AssayErrorModels {
        &self.error_models
    }

    /// Switch to new error models. Solutions computed from now on use them.
    pub(crate) fn set_error_models(&mut self, error_models: AssayErrorModels) {
        self.error_models = error_models;
    }

    /// The support points the fit started from.
    pub(crate) fn prior(&self) -> &Theta {
        &self.prior
    }

    /// The solution of the last completed cycle, or `None` before the first one.
    pub(crate) fn solution(&self) -> Option<&Solution> {
        self.solution.as_ref()
    }

    /// Why the fit stopped, or `None` while it's still running.
    pub(crate) fn stop_reason(&self) -> Option<StopReason> {
        self.status.stop_reason()
    }

    /// The last completed cycle, or `None` before the first one.
    pub(crate) fn last_cycle(&self) -> Option<&NPCycle> {
        self.cycle_log.cycles().last()
    }

    /// Absolute change in log-likelihood from the stored solution to `next` (`None` if there
    /// is no stored solution yet, as in the first cycle).
    ///
    /// The convergence tolerances compare against this. The cycle log reports the same change
    /// in objective-function units (-2 × log-likelihood), twice this value.
    pub(crate) fn log_likelihood_change(&self, next: &Solution) -> Option<f64> {
        self.solution
            .as_ref()
            .map(|previous| (previous.log_likelihood() - next.log_likelihood()).abs())
    }

    /// Compute [`Psi`] for `theta` under the current error models.
    ///
    /// If some subjects have zero probability at every support point, likelihood diagnostics
    /// for them are logged before the [`ZeroProbabilityError`] is returned.
    pub(crate) fn compute_psi(&self, theta: &Theta, progress: bool) -> Result<Psi> {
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

    /// Evaluate `theta` and solve for its optimal weights.
    pub(crate) fn estimate(&self, theta: Theta, progress: bool) -> Result<Solution> {
        let psi = self.compute_psi(&theta, progress)?;
        self.check_zero_probability_subjects(&theta, &psi)?;
        Solution::optimal(theta, psi).context("IPM failed during estimation")
    }

    /// Drop support points that carry negligible weight or are linearly dependent, then solve
    /// for the weights of the survivors.
    ///
    /// A point is dropped when its weight in `estimate` is at most `prune_threshold` × the
    /// largest weight, or when its column of [`Psi`] is (numerically) a combination of the
    /// others, as judged by a rank-revealing QR decomposition with tolerance `qr_tolerance`.
    pub(crate) fn condense(
        &self,
        estimate: Solution,
        prune_threshold: f64,
        qr_tolerance: f64,
    ) -> Result<Solution> {
        let (mut theta, mut psi, lambda, _) = estimate.into_parts();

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
        Solution::optimal(theta, psi).context("IPM failed during condensation")
    }

    /// Log the objective function of the cycle's `solution` and the error models, and warn if
    /// the objective got worse since the stored solution.
    fn log_cycle_summary(&self, solution: &Solution) {
        tracing::info!("Objective function = {:.4}", solution.objf());
        tracing::debug!("Support points: {}", solution.theta().nspp());

        for (outeq, em) in self.error_models.iter() {
            if *em != AssayErrorModel::None {
                tracing::debug!(
                    "Error model for outeq {}: {:.4}",
                    outeq,
                    em.factor().unwrap_or_default()
                );
            }
        }

        // A falling log-likelihood signals instability or model misspecification.
        if let Some(previous) = &self.solution {
            if previous.log_likelihood() > solution.log_likelihood() + 1e-4 {
                tracing::warn!(
                    "Objective function decreased from {:.4} to {:.4} (delta = {})",
                    previous.objf(),
                    solution.objf(),
                    previous.objf() - solution.objf()
                );
            }
        }
    }

    /// Record the cycle that produced `solution` in the cycle log, then store the solution.
    fn complete_cycle(&mut self, solution: Solution) {
        // The objective function is -2 × log-likelihood, so it changes by twice as much.
        let delta_objf = self
            .log_likelihood_change(&solution)
            .map(|change| 2.0 * change);
        let theta = solution.theta();
        self.cycle_log.push(NPCycle::new(
            self.cycle,
            solution.objf(),
            self.error_models.clone(),
            theta.clone(),
            solution.weights().clone(),
            theta.nspp(),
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
            bail!("The fit stopped before its first cycle, so there is no result to return");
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
            self.cycle,
            self.status,
            self.cycle_log,
        )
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
                match self
                    .equation
                    .simulate(subject, &support_point, Some(&self.error_models))
                {
                    Ok((pred, ll)) => (i, support_point, pred.get_predictions(), ll),
                    Err(_) => (i, support_point, Vec::new(), None),
                }
            })
            .collect();

        let (mut nan, mut pos_inf, mut neg_inf, mut zero, mut valid) = (0, 0, 0, 0, 0);
        for (_, _, _, ll) in &results {
            match ll {
                Some(v) if v.is_nan() => nan += 1,
                Some(v) if v.is_infinite() && v.is_sign_positive() => pos_inf += 1,
                Some(v) if v.is_infinite() => neg_inf += 1,
                Some(v) if *v == 0.0 => zero += 1,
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
        tracing::debug!("\t-Inf likelihoods: {} ({:.1}%)", neg_inf, pct(neg_inf));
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
            tracing::debug!("\t\tLog-likelihood: {:?}", ll);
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

/// A non-parametric fit in progress: the shared [`FitState`] plus the [`Runner`] that advances it.
pub(crate) struct Fit<E: Equation> {
    state: FitState<E>,
    runner: Box<dyn Runner<E>>,
    max_cycles: usize,
    /// The stop file this fit watches, if any.
    stop_file: Option<PathBuf>,
}

impl<E: Equation> Fit<E> {
    /// Prepare a fit that stops on convergence or after `max_cycles` cycles.
    pub(crate) fn new(state: FitState<E>, runner: Box<dyn Runner<E>>, max_cycles: usize) -> Self {
        Self {
            state,
            runner,
            max_cycles,
            stop_file: None,
        }
    }

    /// Also stop after any cycle at which a [`STOP_FILE`] exists in the working directory.
    ///
    /// A stop file left over from an earlier run is removed now, so it can't end this one
    /// before it starts.
    pub(crate) fn watch_stop_file(self) -> Result<Self> {
        self.watch_stop_file_at(STOP_FILE)
    }

    /// Like [`watch_stop_file`](Self::watch_stop_file), but for a stop file at `path`.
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
        let cycle = self.state.cycle + 1;
        let span = tracing::info_span!("", "{}", format!("Cycle {cycle}"));
        let _enter = span.enter();

        let solution = self.runner.step(&mut self.state)?;
        // Only a cycle that succeeds counts, so a retry gets the same number.
        self.state.cycle = cycle;
        let converged = self.runner.converged(&self.state, &solution);
        self.state.log_cycle_summary(&solution);

        self.state.status = if converged {
            tracing::info!("The model converged after {} cycles", self.state.cycle);
            Status::Stop(StopReason::Converged)
        } else {
            self.limit_reached().map_or(Status::Continue, Status::Stop)
        };
        self.state.complete_cycle(solution);
        Ok(self.state.last_cycle())
    }

    /// Why the fit must stop although it has not converged, if it must.
    fn limit_reached(&self) -> Option<StopReason> {
        if self.state.cycle >= self.max_cycles {
            tracing::warn!("Maximum number of cycles reached");
            return Some(StopReason::MaxCycles);
        }
        if self.stop_file.as_deref().is_some_and(Path::exists) {
            tracing::warn!("Stopfile detected - breaking");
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
        }
    }

    pub(crate) fn into_result(self) -> Result<NonParametricResult<E>> {
        self.state.into_result()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::nonparametric::testing;
    use crate::algorithms::nonparametric::{
        NcnpagConfig, NonParametricAlgorithm, NpagConfig, NpmapConfig, NpodConfig,
    };
    use crate::estimation::nonparametric::Weights;
    use pharmsol::equation::ODE;

    /// A runner that evaluates the prior once, then keeps that solution and never converges.
    struct Idle;

    impl<E: Equation> Runner<E> for Idle {
        fn step(&mut self, state: &mut FitState<E>) -> Result<Solution> {
            match state.solution() {
                Some(previous) => Ok(previous.clone()),
                None => state.estimate(state.prior().clone(), false),
            }
        }

        fn converged(&mut self, _state: &FitState<E>, _solution: &Solution) -> bool {
            false
        }
    }

    fn idle_fit() -> Fit<ODE> {
        let state = FitState::new(testing::problem().unwrap());
        Fit::new(state, Box::new(Idle), 10)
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
            .condense(Solution::with_weights(theta, psi, weights), 1e-3, 1e-8)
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

    /// A runner whose every cycle fails.
    struct Failing;

    impl<E: Equation> Runner<E> for Failing {
        fn step(&mut self, _state: &mut FitState<E>) -> Result<Solution> {
            anyhow::bail!("cycle failed")
        }

        fn converged(&mut self, _state: &FitState<E>, _solution: &Solution) -> bool {
            false
        }
    }

    /// A runner whose first cycle fails and whose later cycles evaluate the prior.
    #[derive(Default)]
    struct FailsOnce {
        failed: bool,
    }

    impl<E: Equation> Runner<E> for FailsOnce {
        fn step(&mut self, state: &mut FitState<E>) -> Result<Solution> {
            if !self.failed {
                self.failed = true;
                anyhow::bail!("first cycle failed");
            }
            state.estimate(state.prior().clone(), false)
        }

        fn converged(&mut self, _state: &FitState<E>, _solution: &Solution) -> bool {
            true
        }
    }

    /// A failed cycle leaves the fit at the last completed cycle: after a failed first cycle
    /// there is still no solution, so a retry starts from the prior again.
    #[test]
    fn a_retry_after_a_failed_first_cycle_starts_from_the_prior() -> Result<()> {
        let state = FitState::new(testing::problem()?);
        let mut fit = Fit::new(state, Box::new(FailsOnce::default()), 10);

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
        let mut fit = Fit::new(state, Box::new(Failing), 10);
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
            .condense(Solution::with_weights(theta, psi, weights), 1.0, 1e-8)
            .expect_err("a threshold of 1 drops every point");
        assert!(err.downcast_ref::<ZeroProbabilityError>().is_none());
        assert!(err.to_string().contains("prune_threshold"), "{err}");
        Ok(())
    }

    #[test]
    fn only_the_iterative_algorithms_watch_the_stop_file() -> Result<()> {
        let watches = |algorithm: NonParametricAlgorithm| -> Result<bool> {
            Ok(algorithm.start(testing::problem()?)?.stop_file.is_some())
        };
        assert!(watches(NpagConfig::new().into())?);
        assert!(watches(NpodConfig::new().into())?);
        assert!(!watches(NpmapConfig::new().into())?);
        assert!(!watches(NcnpagConfig::new().into())?);
        Ok(())
    }
}
