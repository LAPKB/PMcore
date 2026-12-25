//! Error-model factor optimization used by non-parametric algorithms.

use crate::observation::ObservationModels;
use anyhow::Result;
use pharmsol::Equation;
use pharmsol::OutputLabel;
use serde::{Deserialize, Serialize};

use super::fit::FitState;
use super::solution::NPSolution;
use crate::estimation::nonparametric::{calculate_psi, Theta};

/// The settings of an [`ErrorModelOptimizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorModelOptimizerConfig {
    /// Initial and reset perturbation step applied to each error-model factor.
    pub step: f64,
    /// Minimum perturbation step; once the adaptive step reaches this value it is reset to `step`.
    pub min_step: f64,
    /// Factor by which the step grows after a successful improvement.
    pub growth: f64,
    /// Factor by which the step shrinks after each optimization pass.
    pub shrink: f64,
}

/// The former name of [`ErrorModelOptimizerConfig`].
#[deprecated(since = "0.31.0", note = "renamed to `ErrorModelOptimizerConfig`")]
pub type ErrorOptimConfig = ErrorModelOptimizerConfig;

impl Default for ErrorModelOptimizerConfig {
    fn default() -> Self {
        Self {
            step: 0.1,
            min_step: 0.01,
            growth: 4.0,
            shrink: 0.5,
        }
    }
}

impl ErrorModelOptimizerConfig {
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
/// For use in a [`NonParametricRunner`](super::NonParametricRunner): keep one in your algorithm
/// and call [`optimize`](Self::optimize) at the end of every step. It holds the adaptive step of
/// each error model, which carries over between cycles. Error models that aren't marked for
/// optimization are left alone.
#[derive(Debug, Clone)]
pub struct ErrorModelOptimizer {
    config: ErrorModelOptimizerConfig,
    /// Current relative perturbation step for each error model, in iteration order.
    steps: Vec<f64>,
}

impl ErrorModelOptimizer {
    pub fn new(config: ErrorModelOptimizerConfig) -> Self {
        Self {
            config,
            steps: Vec::new(),
        }
    }

    /// Run one optimization pass over every optimizable error model in `state`, starting from
    /// this cycle's `solution`, and return the solution under the error models it ends with.
    ///
    /// Each factor is perturbed up and down, and the current support points are re-solved
    /// under both. The direction with the highest log-likelihood is adopted if it improves on
    /// the current one, together with its Ψ and the optimal weights for that Ψ. The step grows
    /// on improvement and shrinks every pass, resetting to `config.step` once it falls to
    /// `config.min_step`. The step is relative, so a factor of 0 stays 0.
    ///
    /// An IPM failure in one direction is logged and that direction is skipped; if both fail
    /// the factor is left unchanged for this pass.
    ///
    /// Each adopted factor is used when trying the next one, and the error models are written
    /// to `state` once the pass has finished.
    pub fn optimize<E: Equation>(
        &mut self,
        state: &mut FitState<E>,
        mut solution: NPSolution,
    ) -> Result<NPSolution> {
        let models = state.observation_models();
        let targets: Vec<_> = models
            .iter()
            .enumerate()
            .filter_map(|(slot, (label, model))| {
                let factor = model.assay_factor().filter(|v| v.is_estimated())?;
                Some((slot, label.clone(), factor.value()))
            })
            .collect();
        if targets.is_empty() {
            return Ok(solution);
        }
        self.steps.resize(models.iter().len(), self.config.step);
        let mut observation_models = models.clone();

        for (slot, outeq, factor) in targets {
            let step = &mut self.steps[slot];
            let gamma_up = factor * (1.0 + *step);
            let gamma_down = factor / (1.0 + *step);

            let theta = solution.theta();
            let up = evaluate_factor(state, &observation_models, theta, &outeq, gamma_up, "up")?;
            let down = evaluate_factor(
                state,
                &observation_models,
                theta,
                &outeq,
                gamma_down,
                "down",
            )?;

            // Of the directions that improve on the current log-likelihood, keep the best.
            let current = solution.log_likelihood();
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
                observation_models = best.observation_models;
                solution = best.solution;
                *step *= self.config.growth;
            }
            *step *= self.config.shrink;
            if *step <= self.config.min_step {
                *step = self.config.step;
            }
        }
        state.set_observation_models(observation_models);
        Ok(solution)
    }
}

/// The error models with one factor set to a trial value, and the solution they give.
struct Candidate {
    observation_models: ObservationModels,
    solution: NPSolution,
}

/// Re-solve the support points `theta` under `observation_models` with the factor of `outeq` set to
/// `factor`.
///
/// Returns `None` (after logging a warning) if the IPM fails for this factor.
fn evaluate_factor<E: Equation>(
    state: &FitState<E>,
    observation_models: &ObservationModels,
    theta: &Theta,
    outeq: &OutputLabel,
    factor: f64,
    direction: &str,
) -> Result<Option<Candidate>> {
    let observation_models = observation_models.with_assay_factor(outeq.as_str(), factor)?;
    let psi = calculate_psi(
        state.equation(),
        state.data(),
        theta,
        &observation_models,
        false,
    )?;

    match NPSolution::optimal(theta.clone(), psi) {
        Ok(solution) => Ok(Some(Candidate {
            observation_models,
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
    use crate::algorithms::nonparametric::{NPAG, NPOD};
    use crate::estimation::nonparametric::NonParametricResult;
    use crate::estimation::EstimationProblem;
    use crate::observation::{Coefficient, ObservationModel, ObservationModels};
    use approx::assert_relative_eq;
    use pharmsol::equation::ODE;
    use pharmsol::ErrorPoly;

    /// An additive error model with λ = 2, which the optimizer should lower.
    fn observation_models() -> Result<ObservationModels> {
        Ok(ObservationModels::new().add(
            "cp",
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(0.0, 0.5, 0.0, 0.0),
                lambda: Coefficient::Estimate(2.0),
            },
        )?)
    }

    /// Two support points between the subjects of the shared test population, so that the
    /// optimal weights split between them and the split depends on λ. (With the default prior,
    /// a single point is left after the first cycle, and its weight is 1 whatever λ is.)
    fn two_points() -> Result<Theta> {
        let points = [[0.35, 50.0], [0.6, 120.0]];
        Theta::from_parts(faer::Mat::from_fn(2, 2, |i, j| points[i][j]), parameters())
    }

    /// Check that `weights` are the optimal ones for `theta` under `observation_models`, and that
    /// they give `log_likelihood`.
    fn assert_optimal(
        state: &FitState<ODE>,
        weights: &[f64],
        log_likelihood: f64,
        theta: &Theta,
    ) -> Result<()> {
        let psi = state.compute_psi(theta, false)?;
        let expected = NPSolution::optimal(theta.clone(), psi)?;
        assert_eq!(weights.len(), expected.weights().len());
        for (actual, expected) in weights.iter().zip(expected.weights().iter()) {
            assert_relative_eq!(*actual, expected, epsilon = 1e-8);
        }
        assert_relative_eq!(log_likelihood, expected.log_likelihood(), epsilon = 1e-8);
        Ok(())
    }

    #[test]
    fn adopted_error_model_comes_with_matching_weights() -> Result<()> {
        let mut state = FitState::from_parts(
            equation(),
            population(),
            observation_models()?,
            two_points()?,
        );
        let before = state.estimate(two_points()?, false)?;
        let old_weights = before.weights().to_vec();

        let mut optimizer = ErrorModelOptimizer::new(ErrorModelOptimizerConfig::new());
        let after = optimizer.optimize(&mut state, before)?;

        let lambda = state
            .observation_models()
            .get("cp")
            .unwrap()
            .assay_factor()
            .unwrap()
            .value();
        assert!(lambda < 2.0, "should adopt a smaller λ, got {lambda}");
        // The weights must move, or the check below would also accept the old ones.
        assert!((old_weights[0] - after.weights()[0]).abs() > 1e-2);
        assert_optimal(
            &state,
            &after.weights().to_vec(),
            after.log_likelihood(),
            after.theta(),
        )
    }

    /// A fit can end in a cycle that adopts a better error model. No later cycle solves for the
    /// weights again, so the result has to hold the right ones already.
    #[test]
    fn a_fit_that_ends_on_a_better_error_model_reports_matching_weights() -> Result<()> {
        fn check(result: NonParametricResult<ODE>) -> Result<()> {
            let lambda = result
                .observation_models()
                .get("cp")
                .unwrap()
                .assay_factor()
                .unwrap()
                .value();
            assert!(lambda < 2.0, "should adopt a smaller λ, got {lambda}");
            let state = FitState::from_parts(
                equation(),
                population(),
                result.observation_models().clone(),
                two_points()?,
            );
            assert_optimal(
                &state,
                &result.weights().to_vec(),
                -0.5 * result.objf(),
                result.theta(),
            )
        }
        let problem = || {
            EstimationProblem::nonparametric(
                equation(),
                population(),
                two_points()?,
                observation_models()?,
            )
        };
        check(problem()?.fit_with(NPAG::new().progress(false).max_cycles(1))?)?;
        check(problem()?.fit_with(NPOD::new().progress(false).max_cycles(1))?)
    }
}
