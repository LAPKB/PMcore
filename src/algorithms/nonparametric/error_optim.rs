//! Error-model factor optimization used by non-parametric algorithms.

use anyhow::Result;
use pharmsol::prelude::{data::AssayErrorModels, simulator::Equation};
use pharmsol::OutputLabel;
use serde::{Deserialize, Serialize};

use super::fit::FitState;
use super::solution::Solution;
use crate::estimation::nonparametric::calculate_psi;

/// Configuration for the error-model factor (gamma/lambda) optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorOptimConfig {
    /// Initial and reset perturbation step applied to each error-model factor.
    pub step: f64,
    /// Minimum perturbation step; once the adaptive step reaches this value it is reset to `step`.
    pub min_step: f64,
    /// Factor by which the step grows after a successful improvement.
    pub growth: f64,
    /// Factor by which the step shrinks after each optimization pass.
    pub shrink: f64,
}

impl Default for ErrorOptimConfig {
    fn default() -> Self {
        Self {
            step: 0.1,
            min_step: 0.01,
            growth: 4.0,
            shrink: 0.5,
        }
    }
}

impl ErrorOptimConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn step(mut self, step: f64) -> Self {
        self.step = step;
        self
    }

    pub fn min_step(mut self, min_step: f64) -> Self {
        self.min_step = min_step;
        self
    }

    pub fn growth(mut self, growth: f64) -> Self {
        self.growth = growth;
        self
    }

    pub fn shrink(mut self, shrink: f64) -> Self {
        self.shrink = shrink;
        self
    }
}

/// Optimizes the error-model factors (gamma/lambda) of a fit, one pass per cycle.
///
/// Holds the per-output adaptive step that carries over between cycles.
#[derive(Debug)]
pub(crate) struct ErrorModelOptimizer {
    config: ErrorOptimConfig,
    /// Current relative perturbation step for each error model, in iteration order.
    steps: Vec<f64>,
}

impl ErrorModelOptimizer {
    pub(crate) fn new(config: ErrorOptimConfig, error_models: &AssayErrorModels) -> Self {
        let steps = vec![config.step; error_models.len()];
        Self { config, steps }
    }

    /// Run one optimization pass over every optimizable error model in `state`.
    ///
    /// Each factor is perturbed up and down, and the current support points are re-solved
    /// under both. The direction with the highest log-likelihood is adopted if it improves on
    /// the current one, together with its Ψ and the optimal weights for that Ψ. The step grows
    /// on improvement and shrinks every pass, resetting to `config.step` once it falls to
    /// `config.min_step`.
    ///
    /// An IPM failure in one direction is logged and that direction is skipped; if both fail
    /// the factor is left unchanged for this pass.
    pub(crate) fn optimize<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<()> {
        let targets: Vec<(usize, OutputLabel, f64)> = state
            .error_models()
            .iter()
            .enumerate()
            .filter(|(_, (_, em))| em.optimize())
            .map(|(slot, (outeq, em))| Ok((slot, outeq.clone(), em.factor()?)))
            .collect::<Result<_>>()?;

        for (slot, outeq, factor) in targets {
            let step = &mut self.steps[slot];
            let gamma_up = factor * (1.0 + *step);
            let gamma_down = factor / (1.0 + *step);

            let up = evaluate_factor(state, &outeq, gamma_up, "up")?;
            let down = evaluate_factor(state, &outeq, gamma_down, "down")?;

            // Of the directions that improve on the current log-likelihood, keep the best.
            let current = state.solution().log_likelihood();
            let best = [up, down]
                .into_iter()
                .flatten()
                .filter(|candidate| candidate.solution.log_likelihood() > current)
                .reduce(|best, candidate| {
                    if candidate.solution.log_likelihood() > best.solution.log_likelihood() {
                        candidate
                    } else {
                        best
                    }
                });

            if let Some(best) = best {
                state.adopt_error_models(best.error_models, best.solution);
                *step *= self.config.growth;
            }
            *step *= self.config.shrink;
            if *step <= self.config.min_step {
                *step = self.config.step;
            }
        }
        Ok(())
    }
}

/// The error models with one factor set to a trial value, and the solution they give.
struct Candidate {
    error_models: AssayErrorModels,
    solution: Solution,
}

/// Re-solve the current support points with the factor of `outeq` set to `factor`.
///
/// Returns `None` (after logging a warning) if the IPM fails for this factor.
fn evaluate_factor<E: Equation>(
    state: &FitState<E>,
    outeq: &OutputLabel,
    factor: f64,
    direction: &str,
) -> Result<Option<Candidate>> {
    let mut error_models = state.error_models().clone();
    error_models.set_factor(outeq, factor)?;
    let theta = state.solution().theta();
    let psi = calculate_psi(state.equation(), state.data(), theta, &error_models, false)?;

    match Solution::optimal(theta.clone(), psi) {
        Ok(solution) => Ok(Some(Candidate {
            error_models,
            solution,
        })),
        Err(err) => {
            tracing::warn!(
                "Error in IPM during optim ({}) for outeq {}: {:?}",
                direction,
                outeq,
                err
            );
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::nonparametric::testing::{equation, parameters, population};
    use crate::prelude::*;
    use approx::assert_relative_eq;
    use pharmsol::equation::ODE;

    /// Two support points between the subjects of the shared test population, solved once
    /// under an additive error model with λ = 2. The optimal weights split between the two
    /// points, and the split depends on λ.
    fn state() -> anyhow::Result<FitState<ODE>> {
        let error_models = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive(ErrorPoly::new(0.0, 0.5, 0.0, 0.0), 2.0),
        )?;
        let points = [[0.35, 50.0], [0.6, 120.0]];
        let matrix = faer::Mat::from_fn(2, 2, |i, j| points[i][j]);
        let prior = Theta::from_parts(matrix, parameters())?;

        let mut state = FitState::from_parts(equation(), population(), error_models, prior);
        let theta = state.solution().theta().clone();
        let psi = state.compute_psi(&theta, false)?;
        state.set_solution(Solution::optimal(theta, psi)?);
        Ok(state)
    }

    #[test]
    fn adopted_error_model_comes_with_matching_weights() -> anyhow::Result<()> {
        let mut state = state()?;
        let before: Vec<f64> = state.solution().weights().iter().collect();
        let mut optimizer = ErrorModelOptimizer::new(ErrorOptimConfig::new(), state.error_models());

        optimizer.optimize(&mut state)?;

        let lambda = state.error_models().factor("cp")?;
        assert!(
            lambda < 2.0,
            "the optimizer should adopt a smaller λ, got {lambda}"
        );

        // Re-solve from scratch under the adopted error model: the state must hold the optimal
        // weights for its Ψ, and the log-likelihood those weights give.
        let solution = state.solution();
        let theta = solution.theta().clone();
        let psi = state.compute_psi(&theta, false)?;
        let expected = Solution::optimal(theta.clone(), psi.clone())?;

        // The new error model moves the optimal weights, so weights carried over from before
        // it would fail the checks below.
        let moved = before
            .iter()
            .zip(expected.weights().iter())
            .any(|(old, new)| (old - new).abs() > 1e-2);
        assert!(moved, "the optimal weights should depend on λ");

        assert_eq!(solution.weights().len(), expected.weights().len());
        for (actual, expected) in solution.weights().iter().zip(expected.weights().iter()) {
            assert_relative_eq!(actual, expected, epsilon = 1e-8);
        }
        assert_relative_eq!(
            solution.log_likelihood(),
            expected.log_likelihood(),
            epsilon = 1e-8
        );
        let with_its_weights = Solution::with_weights(theta, psi, solution.weights().clone());
        assert_relative_eq!(
            solution.log_likelihood(),
            with_its_weights.log_likelihood(),
            epsilon = 1e-6
        );
        Ok(())
    }
}
