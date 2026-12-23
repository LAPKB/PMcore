//! Error-model factor optimization used by non-parametric algorithms.
use crate::observation::ObservationModels;

use anyhow::Result;
use pharmsol::prelude::{data::Data, simulator::Equation};
use serde::{Deserialize, Serialize};

use crate::estimation::nonparametric::{calculate_psi, ipm::burke, Psi, Theta, Weights};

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

/// Perform one pass of the error-model factor (gamma/lambda) optimization.
///
/// For each optimizable error model, the factor is perturbed up and down,
/// `psi` is recomputed for each perturbation, and the IPM ([`burke`]) is run.
/// The direction with the highest objective function that also improves on the
/// current `objf` is adopted, updating `error_models`, `objf`, `lambda`, and
/// `psi` in place. The per-output adaptive step in `gamma_delta` is grown on
/// improvement and shrunk every pass, resetting once it falls to `config.min_step`.
///
/// A failure of the IPM for one perturbation direction is treated as a warning
/// (that direction is skipped); if both directions fail the factor is left
/// unchanged for this pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_error_models<E: Equation + Send + 'static>(
    equation: &E,
    data: &Data,
    theta: &Theta,
    error_models: &mut ObservationModels,
    gamma_delta: &mut [f64],
    objf: &mut f64,
    lambda: &mut Weights,
    psi: &mut Psi,
    config: &ErrorOptimConfig,
) -> Result<()> {
    // Snapshot only the variable coefficients. Fixed-error fits allocate nothing here.
    let factors: Vec<_> = error_models
        .iter()
        .enumerate()
        .filter_map(|(slot, (label, model))| {
            let factor = model.assay_factor().filter(|c| c.is_estimated())?;
            Some((slot, label.clone(), factor.value()))
        })
        .collect();
    for (slot, label, factor) in factors {
        let step = 1.0 + gamma_delta[slot];
        let mut threshold = *objf;
        let mut best = None;
        for (direction, value) in [("up", factor * step), ("down", factor / step)] {
            let candidate = error_models.with_factor(label.as_str(), value)?;
            let matrix = calculate_psi(equation, data, theta, &candidate, false)?;
            match burke(&matrix) {
                Ok((weights, ll)) if ll > threshold => {
                    threshold = ll;
                    best = Some((candidate, matrix, weights));
                }
                Ok(_) => {}
                Err(err) => tracing::warn!("IPM failed for {label} ({direction}): {err:?}"),
            }
        }
        if let Some((models, matrix, weights)) = best {
            *error_models = models;
            *objf = threshold;
            *lambda = weights;
            *psi = matrix;
            gamma_delta[slot] *= config.growth;
        }
        gamma_delta[slot] *= config.shrink;
        if gamma_delta[slot] <= config.min_step {
            gamma_delta[slot] = config.step;
        }
    }

    Ok(())
}
