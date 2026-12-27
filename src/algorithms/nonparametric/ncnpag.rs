use anyhow::Result;
use faer::Mat;
use pharmsol::prelude::simulator::Equation;
use serde::{Deserialize, Serialize};

use super::fit::{Fit, FitState};
use super::npag::{NpagRunner, NPAG};
use super::runner::NonParametricRunner;
use super::solution::NPSolution;
use crate::estimation::nonparametric::{Theta, Weights};

/// Non-collapsing NPAG (NCNPAG) algorithm.
///
/// Individualizes a set of prior support points to a subject's data in two
/// steps, without collapsing (merging) the points:
///
/// 1. **Bayesian filtering.** Evaluate the likelihood `P(data | θⱼ)` for each
///    prior support point, apply a flat (uniform) prior so the posterior weight
///    is proportional to the likelihood (`postⱼ ∝ ∏ᵢ P(dataᵢ | θⱼ)`), drop
///    points whose normalized weight falls below `1e-100 × max`, and renormalize
///    the survivors. Any weights in the [`Prior`](crate::estimation::nonparametric::Prior)
///    are ignored.
/// 2. **Per-point NPAG refinement.** When `cycles > 0`, seed a full NPAG run
///    from each surviving point and replace it with the resulting daughter
///    point, preserving its filter weight. Points whose refinement fails
///    are kept at their original location.
///
/// The fit produces a standard
/// [`NonParametricResult`](crate::estimation::nonparametric::NonParametricResult), so the
/// `(theta, weights)` can be used as a distribution like those of any other fit.
///
/// The [`weights`](crate::estimation::nonparametric::NonParametricResult::weights) are already
/// the posterior given the data. Calling
/// [`posterior`](crate::estimation::nonparametric::NonParametricResult::posterior) on the
/// result, or chaining it into [`NPMAP`](super::NPMAP), would apply the same data again. So do
/// the outputs that are based on it: `posterior.csv`, the posterior predictions and the
/// individual summaries. The population predictions use the weights as they are.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NCNPAG {
    /// Number of NPAG cycles used to refine each surviving support point.
    ///
    /// `0` disables refinement, leaving a pure Bayesian reweighting of the input
    /// grid. The default (`500`) matches the historical NPAGFULL behavior.
    pub cycles: usize,
    /// Whether to show NPAG progress output during refinement.
    pub progress: bool,
}

/// The former name of [`NCNPAG`].
#[deprecated(since = "0.31.0", note = "renamed to `NCNPAG`")]
pub type NcnpagConfig = NCNPAG;

impl Default for NCNPAG {
    fn default() -> Self {
        Self {
            cycles: 500,
            progress: false,
        }
    }
}

impl NCNPAG {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of NPAG refinement cycles per support point (`0` to skip).
    pub fn cycles(mut self, cycles: usize) -> Self {
        self.cycles = cycles;
        self
    }

    /// Enable or disable NPAG progress output during refinement.
    pub fn progress(mut self, progress: bool) -> Self {
        self.progress = progress;
        self
    }
}

/// Refine each support point with a full NPAG seeded from that single point,
/// preserving the point's filter weight (NPAGFULL). Points whose refinement
/// fails are kept at their original location.
fn refine_points<E: Equation>(
    state: &FitState<E>,
    theta: &Theta,
    weights: &Weights,
    cycles: usize,
    progress: bool,
) -> Result<(Theta, Weights)> {
    let parameter_space = theta.parameters().clone();
    let n_points = theta.matrix().nrows();
    let mut refined_points: Vec<Vec<f64>> = Vec::with_capacity(n_points);
    let mut kept_weights: Vec<f64> = Vec::with_capacity(n_points);

    for i in 0..n_points {
        let point: Vec<f64> = theta.matrix().row(i).iter().copied().collect();
        let single = Mat::from_fn(1, point.len(), |_r, c| point[c]);
        let single_theta = Theta::from_parts(single, parameter_space.clone())?;

        let npag_config = NPAG {
            max_cycles: cycles,
            progress,
            ..Default::default()
        };
        let npag = NpagRunner::new(npag_config, &single_theta);
        let nested = FitState::from_parts(
            state.equation().clone(),
            state.data().clone(),
            state.error_models().clone(),
            single_theta,
        );
        let mut fit = Fit::new(nested, npag);
        match fit.run().and_then(|()| fit.into_result()) {
            Ok(result) => {
                refined_points.push(result.theta().matrix().row(0).iter().copied().collect())
            }
            Err(e) => {
                tracing::warn!(
                    "NCNPAG: refinement failed for support point {}: {:#} — keeping original",
                    i + 1,
                    e
                );
                refined_points.push(point);
            }
        }
        kept_weights.push(weights[i]);
    }

    let n_params = parameter_space.len();
    let matrix = Mat::from_fn(refined_points.len(), n_params, |r, c| refined_points[r][c]);
    let refined_theta = Theta::from_parts(matrix, parameter_space)?;

    let weight_sum: f64 = kept_weights.iter().sum();
    let refined_weights = if weight_sum > 0.0 {
        Weights::from_vec(kept_weights.iter().map(|w| w / weight_sum).collect())
    } else {
        Weights::uniform(refined_points.len())
    };

    Ok((refined_theta, refined_weights))
}

impl NonParametricRunner for NCNPAG {
    fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
        // Likelihood of each fixed support point for the data.
        let mut theta = state.prior().theta().clone();
        let psi = state.compute_psi(&theta, false)?;

        // Flat (uniform) prior: postⱼ ∝ ∏ᵢ P(dataᵢ | θⱼ). Accumulate in log space.
        let n_points = theta.nspp();
        let mut log_weights = vec![f64::NEG_INFINITY; n_points];
        for (j, slot) in log_weights.iter_mut().enumerate() {
            let mut log_weight = 0.0; // ln(uniform prior) is constant, drops out on normalization
            let mut is_zero = false;
            for s in 0..psi.matrix().nrows() {
                let likelihood = psi.matrix()[(s, j)];
                if likelihood <= 0.0 {
                    is_zero = true;
                    break;
                }
                log_weight += likelihood.ln();
            }
            if !is_zero {
                *slot = log_weight;
            }
        }

        let max_log_weight = log_weights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if !max_log_weight.is_finite() {
            anyhow::bail!("NCNPAG: every support point has zero joint likelihood for the data");
        }

        let mut weights: Vec<f64> = log_weights
            .iter()
            .map(|&lw| {
                if lw.is_finite() {
                    (lw - max_log_weight).exp()
                } else {
                    0.0
                }
            })
            .collect();
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            anyhow::bail!("NCNPAG: filtering produced non-positive posterior mass");
        }
        for w in &mut weights {
            *w /= total;
        }

        // Non-collapsing filter: keep points within 1e-100 of the maximum weight.
        let max_weight = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let threshold = 1e-100;
        let keep: Vec<usize> = weights
            .iter()
            .enumerate()
            .filter(|(_, w)| **w > threshold * max_weight)
            .map(|(i, _)| i)
            .collect();

        // Filter theta and renormalize the surviving weights (NPAGFULL11).
        theta.filter_indices(&keep);
        let kept: Vec<f64> = keep.iter().map(|&i| weights[i]).collect();
        let sum: f64 = kept.iter().sum();
        let mut weights = Weights::from_vec(kept.iter().map(|w| w / sum).collect());

        // NPAGFULL: refine each surviving point with a full NPAG seeded from it.
        if self.cycles > 0 {
            (theta, weights) = refine_points(state, &theta, &weights, self.cycles, self.progress)?;
        }

        // Recompute psi over the final support points so psi/weights stay aligned.
        let psi = state.compute_psi(&theta, false)?;
        NPSolution::with_weights(theta, psi, weights)
    }

    /// A single pass: done after one cycle.
    fn converged<E: Equation>(&mut self, _state: &FitState<E>, _solution: &NPSolution) -> bool {
        true
    }

    fn max_cycles(&self) -> usize {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::super::solution::NPSolution;
    use crate::algorithms::nonparametric::testing::problem;
    use crate::prelude::*;

    /// NCNPAG reports a single cycle whose objective is -2LL of the weights it returns, whether
    /// or not it refines the points with nested NPAG runs.
    #[test]
    fn ncnpag_reports_one_cycle_with_neg2ll() -> anyhow::Result<()> {
        for cycles in [0, 2] {
            let result = problem()?.fit_with(NCNPAG::new().cycles(cycles).progress(false))?;

            let log_likelihood = NPSolution::with_weights(
                result.theta().clone(),
                result.psi().clone(),
                result.weights().clone(),
            )?
            .log_likelihood();
            approx::assert_relative_eq!(result.objf(), -2.0 * log_likelihood, epsilon = 1e-10);
            assert_eq!(result.cycles(), 1);
            assert_eq!(result.cycle_log().cycles().len(), 1);
            assert_eq!(result.cycle_log().cycles()[0].objf(), result.objf());
            assert_eq!(result.cycle_log().cycles()[0].delta_objf(), None);
        }
        Ok(())
    }
}
