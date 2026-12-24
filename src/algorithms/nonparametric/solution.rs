//! A set of support points together with everything derived from them.

use anyhow::{bail, ensure, Result};

use crate::estimation::nonparametric::{ipm::burke, Psi, Theta, Weights};

/// Support points with their likelihoods, weights, and the log-likelihood those give.
///
/// The four parts always describe the same fit. An `NPSolution` is built either by
/// solving for the optimal weights ([`optimal`](Self::optimal)) or by computing the
/// log-likelihood of given weights ([`with_weights`](Self::with_weights)), and the fit only ever
/// replaces it as a whole. The one exception is a solution returned by
/// [`ErrorModelOptimizer::optimize`](super::ErrorModelOptimizer::optimize), which keeps the
/// weights from before the error models changed.
///
/// A [`NonParametricRunner`](super::NonParametricRunner) usually gets its solutions from
/// [`FitState::estimate`](super::FitState::estimate) and
/// [`FitState::condense`](super::FitState::condense).
#[derive(Debug, Clone)]
pub struct NPSolution {
    theta: Theta,
    /// Likelihood of each subject (row) at each support point (column) of `theta`.
    psi: Psi,
    /// Probability of each support point in `theta`.
    weights: Weights,
    /// Log-likelihood of the data given `theta` and `weights`.
    log_likelihood: f64,
}

impl NPSolution {
    // The regional evaluator has already replayed the law. Keep its exact score.
    #[cfg(feature = "cnpo")]
    pub(super) fn from_checkpoint(fit: super::cnpo::CurrentFit<'_>) -> Self {
        Self {
            theta: fit.theta.clone(),
            psi: fit.psi.clone(),
            weights: fit.weights.clone(),
            log_likelihood: fit.ll,
        }
    }

    /// Solve for the weights that maximize the likelihood, using Burke's interior point method.
    ///
    /// Each row of `psi` must have one finite, nonnegative likelihood per support point
    /// and at least one positive likelihood.
    pub fn optimal(theta: Theta, psi: Psi) -> Result<Self> {
        check_psi(&theta, &psi)?;
        let (weights, log_likelihood) = burke(&psi)?;
        Ok(Self {
            theta,
            psi,
            weights,
            log_likelihood,
        })
    }

    /// Normalize weights within `1e-5` of unit mass and compute their log-likelihood.
    ///
    /// Fails if there isn't one weight, and one column of `psi`, for each support point, if the
    /// weights aren't probabilities that sum to 1, or if they give a subject zero probability.
    pub fn with_weights(theta: Theta, psi: Psi, mut weights: Weights) -> Result<Self> {
        check_psi(&theta, &psi)?;
        ensure!(
            weights.len() == theta.nspp(),
            "There are {} weights for {} support points",
            weights.len(),
            theta.nspp()
        );
        let sum: f64 = weights.iter().sum();
        ensure!(
            weights.iter().all(|weight| weight >= 0.0) && (sum - 1.0).abs() <= 1e-5,
            "The weights must be probabilities that sum to 1, but they sum to {sum}"
        );
        weights.normalize();
        let log_likelihood = marginal_log_likelihood(&psi, &weights)?;
        Ok(Self {
            theta,
            psi,
            weights,
            log_likelihood,
        })
    }

    /// Keep only the support points at the indices `points`, with new `weights` for them.
    ///
    /// Use this to drop points without computing Ψ again. Don't build the smaller [`Psi`]
    /// yourself: its values are scaled for each subject, and the scale would be lost.
    /// [`FitState::condense`](super::FitState::condense) drops points for you and solves for
    /// the optimal weights.
    pub fn select(&self, points: &[usize], weights: Weights) -> Result<Self> {
        let nspp = self.theta.nspp();
        if let Some(point) = points.iter().find(|&&point| point >= nspp) {
            bail!("There is no support point {point}: the solution has {nspp}");
        }
        let (mut theta, mut psi) = (self.theta.clone(), self.psi.clone());
        theta.filter_indices(points);
        psi.filter_column_indices(points);
        Self::with_weights(theta, psi, weights)
    }

    /// Replace the weights, keeping this solution's Ψ and log-likelihood.
    ///
    /// This breaks the invariant on purpose, so that results match earlier versions: the
    /// error-model optimization adopts a better Ψ but keeps the weights from before it.
    /// LAPKB/PMcore#341 changes that.
    pub(crate) fn with_stale_weights(self, weights: Weights) -> Self {
        Self { weights, ..self }
    }

    /// The support points.
    pub fn theta(&self) -> &Theta {
        &self.theta
    }

    /// The likelihood of each subject (row) at each support point (column), relative to the
    /// subject's largest: see [`Psi`].
    pub fn psi(&self) -> &Psi {
        &self.psi
    }

    /// The probability of each support point.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// The log-likelihood of the data.
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The objective function, -2 × log-likelihood.
    pub fn objf(&self) -> f64 {
        -2.0 * self.log_likelihood
    }

    pub(crate) fn into_parts(self) -> (Theta, Psi, Weights, f64) {
        (self.theta, self.psi, self.weights, self.log_likelihood)
    }
}

fn check_psi(theta: &Theta, psi: &Psi) -> Result<()> {
    ensure!(theta.nspp() > 0, "The solution has no support points");
    ensure!(psi.nsub() > 0, "Psi has no subjects");
    ensure!(
        psi.nspp() == theta.nspp(),
        "Psi has {} columns for {} support points",
        psi.nspp(),
        theta.nspp()
    );
    for (i, row) in psi.matrix().row_iter().enumerate() {
        ensure!(
            row.iter().all(|&x| x.is_finite() && x >= 0.0),
            "Psi row {i} contains a negative or non-finite likelihood"
        );
        ensure!(row.iter().any(|&x| x > 0.0), "Psi row {i} is all zero");
    }
    Ok(())
}

/// Log-likelihood of the data under a discrete `(psi, weights)` model.
fn marginal_log_likelihood(psi: &Psi, weights: &Weights) -> Result<f64> {
    let m = psi.matrix();
    let mut sum = 0.0;
    for s in 0..m.nrows() {
        let probability: f64 = (0..m.ncols()).map(|j| *m.get(s, j) * weights[j]).sum();
        ensure!(
            probability > 0.0 && probability.is_finite(),
            "The weights give the subject in row {s} of Psi a probability of {probability}"
        );
        sum += probability.ln();
    }
    Ok(sum + psi.log_scale())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::Array2;

    use crate::model::ParameterSpace;

    #[test]
    fn both_constructors_reject_invalid_likelihoods() -> Result<()> {
        let theta = Theta::sobol(&ParameterSpace::bounded().add("ke", 0.1, 1.0), 2)?;
        for row in [
            [-1.0, 3.0],
            [0.0, 0.0],
            [f64::NAN, 1.0],
            [1.0, f64::INFINITY],
        ] {
            let psi = Psi::from(ndarray::arr2(&[row]));
            assert!(
                NPSolution::with_weights(theta.clone(), psi.clone(), Weights::uniform(2)).is_err()
            );
            assert!(NPSolution::optimal(theta.clone(), psi).is_err());
        }
        Ok(())
    }

    #[test]
    fn supplied_weights_are_normalized_before_scoring() -> Result<()> {
        let theta = Theta::sobol(&ParameterSpace::bounded().add("ke", 0.1, 1.0), 2)?;
        let psi = Psi::from(ndarray::arr2(&[[1.0, 1.0]]));
        let weights = Weights::from_vec(vec![0.500004, 0.500004]);
        let solution = NPSolution::with_weights(theta, psi, weights)?;
        assert_eq!(solution.weights().to_vec(), [0.5, 0.5]);
        assert_eq!(solution.log_likelihood(), 0.0);
        Ok(())
    }

    #[test]
    fn marginal_log_likelihood_restores_subject_scaling() -> anyhow::Result<()> {
        let log_likelihoods = Array2::from_shape_vec((2, 2), vec![-1000.0, -1001.0, -2.0, -4.0])?;
        let psi = Psi::from_log_likelihoods(log_likelihoods)?;
        let weights = Weights::from_vec(vec![0.6, 0.4]);

        let expected = -1000.0 + (0.6 + 0.4 * (-1.0_f64).exp()).ln() - 2.0
            + (0.6 + 0.4 * (-2.0_f64).exp()).ln();

        assert_relative_eq!(
            marginal_log_likelihood(&psi, &weights)?,
            expected,
            epsilon = 1e-12
        );
        Ok(())
    }

    #[test]
    fn optimal_weights_give_the_reported_log_likelihood() -> anyhow::Result<()> {
        let log_likelihoods = Array2::from_shape_vec((2, 2), vec![-1.0, -3.0, -4.0, -2.0])?;
        let psi = Psi::from_log_likelihoods(log_likelihoods)?;

        let theta = Theta::sobol(&ParameterSpace::bounded().add("ke", 0.1, 1.0), 2)?;
        assert!(NPSolution::optimal(Theta::new(), psi.clone()).is_err());
        for bad in [
            vec![1.0],
            vec![1.0, 1.0],
            vec![2.0, -1.0],
            vec![0.0, 0.0],
            vec![f64::NAN, 1.0],
        ] {
            let weights = Weights::from_vec(bad.clone());
            let solution = NPSolution::with_weights(theta.clone(), psi.clone(), weights);
            assert!(solution.is_err(), "{bad:?}");
        }

        let solution = NPSolution::optimal(theta, psi)?;
        let recomputed = marginal_log_likelihood(solution.psi(), solution.weights())?;

        assert_relative_eq!(solution.log_likelihood(), recomputed, epsilon = 1e-8);
        Ok(())
    }

    #[test]
    fn selecting_points_keeps_the_scale_of_psi() -> anyhow::Result<()> {
        let log_likelihoods =
            Array2::from_shape_vec((2, 3), vec![-1000.0, -1001.0, -1003.0, -2.0, -4.0, -3.0])?;
        let psi = Psi::from_log_likelihoods(log_likelihoods)?;
        let theta = Theta::sobol(&ParameterSpace::bounded().add("ke", 0.1, 1.0), 3)?;
        let all = NPSolution::optimal(theta, psi)?;

        let one = all.select(&[1], Weights::from_vec(vec![1.0]))?;
        assert_eq!(one.theta().nspp(), 1);
        assert_eq!(one.theta().matrix()[(0, 0)], all.theta().matrix()[(1, 0)]);
        assert_relative_eq!(one.log_likelihood(), -1001.0 - 4.0, epsilon = 1e-9);

        assert!(all.select(&[3], Weights::from_vec(vec![1.0])).is_err());
        assert!(all.select(&[], Weights::from_vec(vec![])).is_err());
        Ok(())
    }
}
