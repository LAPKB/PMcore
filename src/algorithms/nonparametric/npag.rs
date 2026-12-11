use anyhow::Result;
use pharmsol::prelude::{data::AssayErrorModels, simulator::Equation};
use serde::{Deserialize, Serialize};

use super::error_optim::{ErrorModelOptimizer, ErrorOptimConfig};
use super::fit::{FitState, Runner};
use super::solution::Solution;
use crate::estimation::nonparametric::{adaptative_grid, Psi, Theta, Weights};

/// Configuration options for the Non-Parametric Adaptive Grid (NPAG) algorithm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpagConfig {
    pub eps: f64,
    pub min_eps: f64,
    /// The objective stalls once the log-likelihood changes by at most this much in a cycle.
    pub objective_tolerance: f64,
    pub pyl_tolerance: f64,
    pub prune_threshold: f64,
    pub qr_tolerance: f64,
    pub grid_tolerance: f64,
    pub error_optim: ErrorOptimConfig,
    pub max_cycles: usize,
    pub progress: bool,
}

impl Default for NpagConfig {
    fn default() -> Self {
        Self {
            eps: 0.2,
            min_eps: 1e-4,
            objective_tolerance: 1e-4,
            pyl_tolerance: 1e-2,
            prune_threshold: 1e-3,
            qr_tolerance: 1e-8,
            grid_tolerance: 1e-4,
            error_optim: ErrorOptimConfig::default(),
            max_cycles: 1000,
            progress: true,
        }
    }
}

impl NpagConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn min_eps(mut self, min_eps: f64) -> Self {
        self.min_eps = min_eps;
        self
    }

    pub fn objective_tolerance(mut self, tolerance: f64) -> Self {
        self.objective_tolerance = tolerance;
        self
    }

    pub fn pyl_tolerance(mut self, tolerance: f64) -> Self {
        self.pyl_tolerance = tolerance;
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

    pub fn grid_tolerance(mut self, tolerance: f64) -> Self {
        self.grid_tolerance = tolerance;
        self
    }

    pub fn error_optim(mut self, config: ErrorOptimConfig) -> Self {
        self.error_optim = config;
        self
    }

    pub fn max_cycles(mut self, cycles: usize) -> Self {
        self.max_cycles = cycles;
        self
    }

    pub fn progress(mut self, progress: bool) -> Self {
        self.progress = progress;
        self
    }
}

/// NPAG's own state between cycles: its configuration, the adaptive grid resolution, and the
/// bookkeeping for its convergence test.
#[derive(Debug)]
pub(crate) struct Npag {
    config: NpagConfig,
    /// Bounds of each parameter; the grid is refined within them.
    ranges: Vec<(f64, f64)>,
    /// Grid resolution, as a fraction of each parameter's range.
    eps: f64,
    /// `Σ ln(Ψ·w)` the last time `eps` was refined down to `min_eps`. NPAG has converged when
    /// two such values in a row agree to within `pyl_tolerance`.
    last_fine_objective: f64,
    error_optimizer: ErrorModelOptimizer,
}

impl Npag {
    pub(crate) fn new(config: NpagConfig, prior: &Theta, error_models: &AssayErrorModels) -> Self {
        Self {
            ranges: prior.parameters().finite_ranges(),
            eps: config.eps,
            last_fine_objective: -1e30,
            error_optimizer: ErrorModelOptimizer::new(config.error_optim.clone(), error_models),
            config,
        }
    }
}

impl<E: Equation> Runner<E> for Npag {
    fn step(&mut self, state: &mut FitState<E>) -> Result<Solution> {
        let (theta, progress) = match state.solution() {
            None => (state.prior().clone(), self.config.progress),
            Some(previous) => {
                let mut theta = previous.theta().clone();
                adaptative_grid(
                    &mut theta,
                    self.eps,
                    &self.ranges,
                    self.config.grid_tolerance,
                )?;
                (theta, false)
            }
        };

        let estimate = state.estimate(theta, progress)?;
        let solution = state.condense(
            estimate,
            self.config.prune_threshold,
            self.config.qr_tolerance,
        )?;
        self.error_optimizer.optimize(state, solution)
    }

    /// Whether the fit has converged.
    ///
    /// Every time the objective stalls, the grid is refined by halving `eps`. Once `eps`
    /// reaches `min_eps`, the fit has converged if `Σ ln(Ψ·w)` ([`pyl_objective`]) matches its
    /// value at the previous such point; otherwise `eps` is reset to start another round of
    /// refinement.
    fn converged(&mut self, state: &FitState<E>, solution: &Solution) -> bool {
        tracing::debug!("EPS = {:.4}", self.eps);

        let stalled = state
            .log_likelihood_change(solution)
            .is_some_and(|change| change <= self.config.objective_tolerance);
        if !stalled || self.eps <= self.config.min_eps {
            return false;
        }

        self.eps /= 2.0;
        if self.eps > self.config.min_eps {
            return false;
        }

        let objective = pyl_objective(solution.psi(), solution.weights());
        if (objective - self.last_fine_objective).abs() <= self.config.pyl_tolerance {
            return true;
        }
        self.last_fine_objective = objective;
        self.eps = self.config.eps;
        false
    }
}

/// Σ ln(Ψ·w) on the original likelihood scale.
///
/// [Psi] stores each subject's likelihoods divided by that row's maximum, and
/// those row scales change whenever the support points change. Adding
/// [Psi::log_scale] back keeps the value comparable across cycles.
fn pyl_objective(psi: &Psi, w: &Weights) -> f64 {
    let pyl = psi.matrix() * w.weights();
    pyl.iter().map(|x| x.ln()).sum::<f64>() + psi.log_scale()
}

#[cfg(test)]
mod tests {
    use super::{pyl_objective, Psi, Weights};
    use crate::algorithms::nonparametric::testing::{self, problem};
    use crate::algorithms::{Status, StopReason};
    use crate::prelude::*;

    #[test]
    fn npag_runs_without_error() -> anyhow::Result<()> {
        problem()?.fit_with(NpagConfig::new().progress(false))?;
        Ok(())
    }

    #[test]
    fn pyl_objective_is_invariant_to_row_scaling() {
        let log_likelihoods =
            ndarray::Array2::from_shape_vec((2, 3), vec![-1.0, -2.5, -0.5, -3.0, -1.0, -4.0])
                .unwrap();
        let w = Weights::from_vec(vec![0.2, 0.3, 0.5]);

        // Unscaled likelihoods: log_scale() is zero.
        let unscaled = Psi::from(&log_likelihoods.mapv(f64::exp));
        // Same likelihoods, each row divided by its maximum.
        let scaled = Psi::from_log_likelihoods(log_likelihoods.clone()).unwrap();
        assert_ne!(scaled.log_scale(), 0.0);

        let expected: f64 = log_likelihoods
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .zip([0.2, 0.3, 0.5])
                    .map(|(l, w)| l.exp() * w)
                    .sum::<f64>()
                    .ln()
            })
            .sum();

        assert!((pyl_objective(&unscaled, &w) - expected).abs() < 1e-12);
        assert!((pyl_objective(&scaled, &w) - expected).abs() < 1e-12);

        // Shifting a subject's log-likelihoods by a constant leaves the stored
        // matrix unchanged, but the objective must move by exactly that constant.
        let mut shifted_ll = log_likelihoods.clone();
        shifted_ll.row_mut(0).mapv_inplace(|l| l - 1000.0);
        let shifted = Psi::from_log_likelihoods(shifted_ll).unwrap();
        assert_eq!(shifted.matrix(), scaled.matrix());
        assert!((pyl_objective(&shifted, &w) - (expected - 1000.0)).abs() < 1e-9);
    }

    #[test]
    fn controller_exposes_a_consistent_solution_between_steps() -> anyhow::Result<()> {
        let mut controller = problem()?.fit_controller(NpagConfig::new().progress(false))?;
        assert!(controller.theta().is_none());
        assert!(controller.weights().is_none());
        assert!(controller.psi().is_none());
        assert_eq!(controller.log_likelihood(), None);
        assert_eq!(controller.objf(), None);

        for _ in 0..3 {
            controller.step()?;
            let nspp = controller.theta().expect("set after a step").nspp();
            assert_eq!(controller.weights().expect("set after a step").len(), nspp);
            let psi = controller.psi().expect("set after a step");
            assert_eq!(psi.matrix().ncols(), nspp);
            let log_likelihood = controller.log_likelihood().expect("set after a step");
            assert_eq!(controller.objf(), Some(-2.0 * log_likelihood));
        }
        assert_eq!(controller.cycle(), 3);
        Ok(())
    }

    /// `delta_objf` is empty in the first cycle and afterwards measures the change in `objf`
    /// (-2LL), not in log-likelihood.
    #[test]
    fn delta_objf_is_the_change_in_objf_and_empty_in_the_first_cycle() -> anyhow::Result<()> {
        // A sparse prior on a population leaves the later cycles room to improve the objective.
        let problem = EstimationProblem::nonparametric(
            testing::equation(),
            testing::population(),
            Theta::sobol(&testing::parameters(), 3)?,
            testing::error_models(),
        )?;
        let result = problem.fit_with(NpagConfig::new().progress(false).max_cycles(4))?;
        let cycles = result.cycle_log().cycles();
        assert_eq!(cycles.len(), 4);

        assert_eq!(cycles[0].delta_objf(), None);
        let mut changed = false;
        for pair in cycles.windows(2) {
            let expected = (pair[1].objf() - pair[0].objf()).abs();
            let delta = pair[1].delta_objf().expect("set after the first cycle");
            approx::assert_relative_eq!(delta, expected, epsilon = 1e-9, max_relative = 1e-12);
            changed |= delta > 1e-3;
        }
        assert!(changed, "the objective should change after the first cycle");

        let json = serde_json::to_value(result.cycle_log())?;
        assert!(json["cycles"][0]["delta_objf"].is_null());
        assert!(json["cycles"][1]["delta_objf"].is_f64());
        Ok(())
    }

    #[test]
    fn a_stopped_fit_stays_stopped() -> anyhow::Result<()> {
        let mut controller = problem()?.fit_controller(NpagConfig::new().progress(false))?;
        controller.step()?;
        controller.request_stop();
        let aborted = Status::Stop(StopReason::Aborted);

        assert_eq!(controller.step()?, aborted);
        assert_eq!(controller.cycle(), 1);

        let result = controller.finish()?;
        assert_eq!(result.cycles(), 1);
        assert_eq!(result.cycle_log().cycles().len(), 1);
        assert_eq!(result.stop_reason(), Some(&StopReason::Aborted));
        Ok(())
    }

    #[test]
    fn request_stop_keeps_the_reason_of_a_finished_fit() -> anyhow::Result<()> {
        let mut controller =
            problem()?.fit_controller(NpagConfig::new().progress(false).max_cycles(2))?;
        while controller.step()?.is_continue() {}
        controller.request_stop();

        let result = controller.into_result()?;
        assert_eq!(result.status(), &Status::Stop(StopReason::MaxCycles));
        assert_eq!(result.cycles(), 2);
        Ok(())
    }

    #[test]
    fn run_until_sees_every_cycle_and_stops_when_asked() -> anyhow::Result<()> {
        let mut seen = Vec::new();
        let result = problem()?
            .fit_controller(NpagConfig::new().progress(false))?
            .run_until(|fit| {
                seen.push(fit.cycle());
                fit.cycle() >= 5
            })?;

        assert_eq!(seen, vec![1, 2, 3, 4, 5]);
        assert_eq!(result.cycles(), 5);
        assert_eq!(result.stop_reason(), Some(&StopReason::Aborted));
        Ok(())
    }

    #[test]
    fn run_until_ends_with_the_algorithms_own_reason() -> anyhow::Result<()> {
        let mut calls = 0;
        let result = problem()?
            .fit_controller(NpagConfig::new().progress(false).max_cycles(3))?
            .run_until(|_| {
                calls += 1;
                false
            })?;

        assert_eq!(calls, 3);
        assert_eq!(result.stop_reason(), Some(&StopReason::MaxCycles));
        Ok(())
    }
}
