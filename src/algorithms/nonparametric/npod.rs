use crate::observation::ObservationModels;
use anyhow::{bail, Result};
use argmin::{
    core::{CostFunction, Executor},
    solver::neldermead::NelderMead,
};
use pharmsol::prelude::simulator::Equation;
use pharmsol::Data;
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
            None => (state.prior().clone(), self.config.progress),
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
    // Keep the scaled logarithm for underflowed subject likelihoods.
    let pyl = solution.psi().matrix().as_ref() * solution.weights().weights().as_ref();
    let reference: Vec<_> = pyl
        .iter()
        .zip(solution.psi().row_log_scales())
        .map(|(&scaled, &offset)| (scaled * offset.exp(), scaled.ln() + offset))
        .collect();
    let mut points: Vec<Vec<f64>> = solution
        .theta()
        .matrix()
        .row_iter()
        .map(|p| p.iter().copied().collect())
        .collect();
    points.par_iter_mut().try_for_each(|point| -> Result<()> {
        let cost = Direction {
            equation: state.equation(),
            data: state.data(),
            models: state.observation_models(),
            reference: &reference,
        };
        *point = cost.refine(point)?;
        Ok(())
    })?;
    let mut theta = solution.theta().clone();
    for point in points {
        theta.suggest_point(&point, min_distance)?;
    }
    Ok(theta)
}

/// Refine a single point with the same five-step search used by NPOD.
///
/// `log_marginals[i]` is the natural log of subject `i`'s likelihood under the
/// current population, in data order. This step optimizes the direction score
/// only. It neither constrains the point to a box nor reweights the population.
pub fn refine_point(
    equation: &impl Equation,
    data: &Data,
    models: &ObservationModels,
    log_marginals: &[f64],
    point: &[f64],
) -> Result<Vec<f64>> {
    models.validate(equation)?;
    if data.len() != log_marginals.len()
        || log_marginals.is_empty()
        || log_marginals.iter().any(|q| !q.is_finite())
    {
        bail!("NPOD requires one finite log marginal likelihood per subject");
    }
    if point.is_empty()
        || point.iter().any(|p| !p.is_finite())
        || equation
            .metadata()
            .is_some_and(|meta| meta.parameters().len() != point.len())
    {
        bail!("NPOD requires a finite starting point in equation order");
    }
    let reference: Vec<_> = log_marginals.iter().map(|&q| (q.exp(), q)).collect();
    Direction {
        equation,
        data,
        models,
        reference: &reference,
    }
    .refine(point)
}

/// Negative directional derivative of the mixture log likelihood. Score
/// candidates with the same observation model as the current population.
struct Direction<'a, E> {
    equation: &'a E,
    data: &'a Data,
    models: &'a ObservationModels,
    reference: &'a [(f64, f64)],
}

impl<E: Equation> CostFunction for Direction<'_, E> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, point: &Self::Param) -> Result<f64> {
        // Candidate evaluations can differ considerably in cost. Keep work
        // stealable across subjects even while refining points in parallel.
        let mut scores = vec![0.; self.reference.len()];
        scores
            .par_iter_mut()
            .zip(self.data.iter().as_slice())
            .try_for_each(|(score, subject)| -> Result<()> {
                *score = crate::likelihood::evaluate(self.equation, subject, point, self.models)?;
                Ok(())
            })?;
        // Sum in subject order. Use log differences when the original
        // density ratio would lose precision to underflow or overflow.
        let mut sum = -(scores.len() as f64);
        for (score, &(q, log_q)) in scores.into_iter().zip(self.reference) {
            let k = score.exp();
            sum += if q.is_normal() && k.is_normal() {
                k / q
            } else {
                (score - log_q).exp()
            };
        }
        Ok(-sum)
    }
}

impl<E: Equation> Direction<'_, E> {
    fn refine(self, point: &[f64]) -> Result<Vec<f64>> {
        let mut simplex = Vec::with_capacity(point.len() + 1);
        simplex.push(point.to_vec());
        for (i, &v) in point.iter().enumerate() {
            let mut vertex = point.to_vec();
            vertex[i] += if v == 0. { 0.00025 } else { 0.008 * v };
            simplex.push(vertex);
        }
        let solver = NelderMead::new(simplex).with_sd_tolerance(1e-2)?;
        let result = Executor::new(self, solver)
            .configure(|state| state.max_iters(5))
            .run()?;
        result
            .state
            .best_param
            .ok_or_else(|| anyhow::anyhow!("NPOD found no finite candidate"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::nonparametric::testing::{population, problem, problem_with};
    use crate::algorithms::StopReason;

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
