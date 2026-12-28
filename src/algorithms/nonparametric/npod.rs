use anyhow::Result;
use argmin::core::{CostFunction, Executor};
use argmin::solver::neldermead::NelderMead;
use ndarray::Array1;
use pharmsol::prelude::simulator::Equation;
use pharmsol::ParameterOptimizer;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::error_optim::{ErrorModelOptimizer, ErrorModelOptimizerConfig};
use super::fit::{Fit, FitState};
use super::runner::{sealed::Start, IntoRunner, NonParametricRunner};
use super::solution::NPSolution;
use crate::estimation::nonparametric::Theta;
use crate::estimation::{EstimationProblem, NonParametric};

/// The Non-Parametric Optimal Design (NPOD) algorithm and its settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NPOD {
    /// Maximum number of cycles to run the algorithm for.
    pub max_cycles: usize,
    /// Converged once the log-likelihood changes by at most this much in a cycle.
    ///
    /// The cycle log reports the change in -2 × log-likelihood
    /// ([`delta_objf`](crate::estimation::nonparametric::NPCycle::delta_objf)), twice as large.
    pub log_likelihood_tolerance: f64,
    /// Minimum distance between a new candidate point and the existing support points.
    pub min_distance: f64,
    /// Support points with at most this fraction of the largest weight are dropped.
    pub prune_threshold: f64,
    /// Tolerance of the rank-revealing QR decomposition that drops linearly dependent points.
    pub qr_tolerance: f64,
    /// Configuration for the error-model factor (gamma/lambda) optimization.
    pub error_optim: ErrorModelOptimizerConfig,
    /// Whether to print progress information during the first cycle.
    pub progress: bool,
}

/// The former name of [`NPOD`].
#[deprecated(since = "0.31.0", note = "renamed to `NPOD`")]
pub type NpodConfig = NPOD;

impl NPOD {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn max_cycles(mut self, cycles: usize) -> Self {
        self.max_cycles = cycles;
        self
    }

    pub fn log_likelihood_tolerance(mut self, tolerance: f64) -> Self {
        self.log_likelihood_tolerance = tolerance;
        self
    }

    pub fn min_distance(mut self, distance: f64) -> Self {
        self.min_distance = distance;
        self
    }

    pub fn prune_threshold(mut self, threshold: f64) -> Self {
        self.prune_threshold = threshold;
        self
    }

    pub fn qr_tolerance(mut self, tolerance: f64) -> Self {
        self.qr_tolerance = tolerance;
        self
    }

    pub fn error_optim(mut self, config: ErrorModelOptimizerConfig) -> Self {
        self.error_optim = config;
        self
    }

    pub fn progress(mut self, progress: bool) -> Self {
        self.progress = progress;
        self
    }
}

impl Default for NPOD {
    fn default() -> Self {
        Self {
            max_cycles: 100,
            log_likelihood_tolerance: 1e-2,
            min_distance: 1e-4,
            prune_threshold: 1e-3,
            qr_tolerance: 1e-8,
            error_optim: ErrorModelOptimizerConfig::default(),
            progress: true,
        }
    }
}

/// NPOD's own state between cycles: its settings and the error-model optimizer.
#[derive(Debug)]
pub(crate) struct NpodRunner {
    config: NPOD,
    error_optimizer: ErrorModelOptimizer,
}

impl NpodRunner {
    pub(crate) fn new(config: NPOD) -> Self {
        Self {
            error_optimizer: ErrorModelOptimizer::new(config.error_optim.clone()),
            config,
        }
    }
}

impl IntoRunner for NPOD {}

impl Start for NPOD {
    fn start<E: Equation>(self, problem: EstimationProblem<E, NonParametric>) -> Result<Fit<E>> {
        let state = FitState::new(problem);
        let runner = NpodRunner::new(self);
        Fit::start(state, runner)
    }
}

impl NonParametricRunner for NpodRunner {
    fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
        let (theta, progress) = match state.solution() {
            None => (state.prior().theta().clone(), self.config.progress),
            Some(previous) => (expand(state, previous, self.config.min_distance)?, false),
        };

        let estimate = state.estimate(theta, progress)?;
        let solution = state.condense(
            estimate,
            self.config.prune_threshold,
            self.config.qr_tolerance,
        )?;
        self.error_optimizer.optimize(state, solution)
    }

    /// NPOD has converged once the log-likelihood changes by at most `log_likelihood_tolerance`.
    fn converged<E: Equation>(&mut self, state: &FitState<E>, solution: &NPSolution) -> bool {
        state
            .log_likelihood_change(solution)
            .is_some_and(|change| change <= self.config.log_likelihood_tolerance)
    }

    fn max_cycles(&self) -> usize {
        self.config.max_cycles
    }
}

/// Move each support point of `solution` towards a local maximum of the directional
/// derivative of the likelihood, and return the support points with the results added as new
/// candidates.
fn expand<E: Equation>(
    state: &FitState<E>,
    solution: &NPSolution,
    min_distance: f64,
) -> Result<Theta> {
    // The population likelihood of each subject, Ψ·w. `ParameterOptimizer` works with raw
    // likelihoods, so undo the per-subject scaling of Ψ.
    // TODO: Move NPOD and its parameter optimizer fully into log space.
    let pyl: Array1<f64> = (solution.psi().matrix() * solution.weights().weights())
        .iter()
        .zip(solution.psi().row_log_scales())
        .map(|(pyl, row_log_scale)| pyl * row_log_scale.exp())
        .collect();

    let candidates: Vec<Vec<f64>> = solution
        .theta()
        .matrix()
        .row_iter()
        .map(|row| row.iter().copied().collect())
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|point| {
            Direction(ParameterOptimizer::new(
                state.equation(),
                state.data(),
                state.error_models(),
                &pyl,
            ))
            .refine(point)
        })
        .collect::<Result<_>>()?;

    let mut theta = solution.theta().clone();
    for candidate in candidates {
        theta.suggest_point(&candidate, min_distance)?;
    }
    Ok(theta)
}

/// The negative directional derivative of the likelihood, which is infinite at points where the
/// model can't be simulated.
///
/// The search isn't confined to the parameter bounds, so it can try points where the ODE solver
/// fails. [`NelderMead`] panics if the cost of a starting point is an error, and gives up if a
/// later one is. With an infinite cost it moves away from the point instead.
struct Direction<'a, E: Equation>(ParameterOptimizer<'a, E>);

impl<E: Equation> CostFunction for Direction<'_, E> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, point: &Self::Param) -> Result<f64> {
        Ok(self.0.cost(point).unwrap_or_else(|err| {
            tracing::warn!("NPOD skipped a trial point that could not be simulated: {err:#}");
            f64::INFINITY
        }))
    }
}

impl<E: Equation> Direction<'_, E> {
    /// Search for a lower cost in a few steps from `point`, and return the best point found.
    ///
    /// This is the search of [`ParameterOptimizer::optimize_point`], with the same settings.
    fn refine(self, point: Vec<f64>) -> Result<Vec<f64>> {
        let mut simplex = vec![point.clone()];
        for (i, &value) in point.iter().enumerate() {
            let mut vertex = point.clone();
            vertex[i] += if value == 0.0 { 0.00025 } else { 0.008 * value };
            simplex.push(vertex);
        }

        let solver = NelderMead::new(simplex).with_sd_tolerance(1e-2)?;
        let result = Executor::new(self, solver)
            .configure(|state| state.max_iters(5))
            .run()?;
        // There is no best point if no cost was a number. Stay at the starting point then.
        Ok(result.state.best_param.unwrap_or(point))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::nonparametric::testing::{
        data, error_models, metadata, parameters, population, problem, problem_with,
    };
    use crate::algorithms::StopReason;
    use faer::Mat;
    use ndarray::Array2;
    use pharmsol::equation::ODE;
    use pharmsol::prelude::simulator::log_likelihood_matrix;
    use pharmsol::{fa, fetch_params, lag};

    #[test]
    fn log_likelihood_tolerance_decides_convergence() -> anyhow::Result<()> {
        // The objective can't change in the first cycle, so the earliest NPOD can converge is
        // the second.
        let config = NPOD::new()
            .progress(false)
            .log_likelihood_tolerance(f64::INFINITY);
        let result = problem()?.fit_with(config)?;

        assert_eq!(result.cycles(), 2);
        assert_eq!(result.stop_reason(), Some(StopReason::Converged));
        Ok(())
    }

    /// The fixture's model, but simulation fails when `ke` is above its upper bound of 3.
    fn equation_failing_above_ke_bound() -> ODE {
        ODE::new(
            |x, p, _t, dx, b, _rateiv, _cov| {
                fetch_params!(p, ke);
                let ke = if ke > 3.0 { f64::NAN } else { ke };
                dx[0] = -ke * x[0] + b[0];
            },
            |_p, _t, _cov| lag! {},
            |_p, _t, _cov| fa! {},
            |_p, _t, _cov, _x| {},
            |x, p, _t, _cov, y| {
                fetch_params!(p, _ke, v);
                y[0] = x[0] / v;
            },
        )
        .with_nstates(1)
        .with_ndrugs(1)
        .with_nout(1)
        .with_metadata(metadata())
        .expect("metadata attachment should validate")
    }

    #[test]
    fn trial_points_that_cannot_be_simulated_are_skipped() -> anyhow::Result<()> {
        // The search starts by trying `ke` slightly above that of each support point, which is
        // outside the bounds for a point on the upper bound.
        let equation = equation_failing_above_ke_bound();
        let error_models = error_models();
        let prior = Theta::from_parts(Mat::from_fn(1, 2, |_, j| [3.0, 60.0][j]), parameters())?;
        let outside = Array2::from_shape_vec((1, 2), vec![3.0 * 1.008, 60.0])?;
        assert!(
            log_likelihood_matrix(&equation, &data(), &outside, &error_models, false).is_err(),
            "the model should fail outside the bounds"
        );

        let config = NPOD::new().progress(false);
        let result = EstimationProblem::nonparametric(equation, data(), prior, error_models)?
            .fit_with(config)?;

        // The search still found better points, all within the bounds.
        assert!(result.cycles() > 1);
        let moved = result.theta().matrix().row_iter().all(|row| row[0] < 3.0);
        assert!(moved, "{:?}", result.theta().matrix());
        Ok(())
    }

    /// The number of support points left after one NPOD cycle on a small population.
    fn support_points_after_one_cycle(config: NPOD) -> anyhow::Result<usize> {
        let config = config.progress(false).max_cycles(1);
        let result = problem_with(population())?.fit_with(config)?;
        Ok(result.theta().nspp())
    }

    #[test]
    fn prune_threshold_and_qr_tolerance_decide_which_points_survive() -> anyhow::Result<()> {
        let unpruned = support_points_after_one_cycle(NPOD::new().prune_threshold(0.0))?;
        let pruned = support_points_after_one_cycle(NPOD::new())?;
        let coarse_qr =
            support_points_after_one_cycle(NPOD::new().prune_threshold(0.0).qr_tolerance(0.9))?;

        assert!(pruned < unpruned, "{pruned} < {unpruned}");
        assert!(coarse_qr < unpruned, "{coarse_qr} < {unpruned}");
        Ok(())
    }

    #[test]
    fn config_without_the_newer_fields_still_deserializes() -> anyhow::Result<()> {
        let config: NPOD = serde_json::from_str(r#"{"max_cycles": 7, "progress": false}"#)?;

        let defaults = NPOD::default();
        assert_eq!(config.max_cycles, 7);
        assert!(!config.progress);
        assert_eq!(
            config.log_likelihood_tolerance,
            defaults.log_likelihood_tolerance
        );
        assert_eq!(config.min_distance, defaults.min_distance);
        assert_eq!(config.prune_threshold, defaults.prune_threshold);
        assert_eq!(config.qr_tolerance, defaults.qr_tolerance);
        Ok(())
    }
}
