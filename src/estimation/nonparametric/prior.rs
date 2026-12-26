use std::path::Path;

use anyhow::{ensure, Result};
use pharmsol::Equation;

use super::{NonParametricResult, Theta, Weights};
use crate::model::{BoundedParameter, ParameterSpace};

/// What a non-parametric fit starts from: support points and, optionally, their probabilities.
///
/// [`EstimationProblem::nonparametric`](crate::estimation::EstimationProblem::nonparametric)
/// takes anything that converts into a `Prior`:
///
/// - A [`Theta`] gives support points without weights. This is all that algorithms which
///   estimate the weights themselves, such as [`NPAG`](crate::estimation::NPAG), need.
/// - A reference to a [`NonParametricResult`] gives the distribution that fit estimated.
/// - [`Prior::new`] pairs support points with weights of your own, and [`Prior::from_file`]
///   reads both from a file.
///
/// [`NPMAP`](crate::estimation::NPMAP) needs the weights. Points without weights are not taken
/// as equally likely: use [`Prior::uniform`] to say that they are.
///
/// ```no_run
/// use pmcore::prelude::*;
///
/// # fn run(eq: pmcore::prelude::ODE, population: Data, new_patients: Data, grid: Theta, error_models: AssayErrorModels) -> Result<()> {
/// let fit = EstimationProblem::nonparametric(eq.clone(), population, grid, error_models.clone())?
///     .fit_with(NPAG::new())?;
///
/// // Use the estimated distribution as the prior for new patients, with the error models that
/// // were estimated along with it.
/// let error_models = fit.error_models().clone();
/// let map = EstimationProblem::nonparametric(eq, new_patients, &fit, error_models)?
///     .fit_with(NPMAP::new())?;
/// let posterior = map.posterior()?;
/// # let _ = posterior; Ok(())
/// # }
/// ```
///
/// A `Prior` holds only the distribution of the parameters. The error models are passed
/// separately, also when they were estimated by an earlier fit.
///
/// The weights are kept here and not in [`Theta`], as algorithms add, move and drop support
/// points freely, which would leave weights stored with them out of date. A `Prior` can't be
/// modified, so its weights always match its points.
#[derive(Debug, Clone)]
pub struct Prior {
    theta: Theta,
    /// One probability per support point, summing to 1.
    weights: Option<Weights>,
}

impl Prior {
    /// Support points with a weight for each.
    ///
    /// The weights are normalized to sum to 1. Fails if there isn't one weight for each support
    /// point, if a weight is negative or not finite, or if they are all zero.
    pub fn new(theta: Theta, weights: impl Into<Weights>) -> Result<Self> {
        let mut weights = weights.into();
        ensure!(
            weights.len() == theta.nspp(),
            "The prior has {} weights for {} support points",
            weights.len(),
            theta.nspp()
        );
        if let Some(weight) = weights.iter().find(|w| !w.is_finite() || *w < 0.0) {
            anyhow::bail!("The prior has a weight of {weight}, which is not a probability");
        }
        let sum: f64 = weights.iter().sum();
        ensure!(
            sum > 0.0 && sum.is_finite(),
            "The weights of the prior sum to {sum}, so they can't be normalized"
        );
        weights.normalize();
        Ok(Self {
            theta,
            weights: Some(weights),
        })
    }

    /// Support points that are all equally likely.
    pub fn uniform(theta: Theta) -> Self {
        let weights = Some(Weights::uniform(theta.nspp()));
        Self { theta, weights }
    }

    /// Read a prior from a CSV file with a column for each parameter and, optionally, a column
    /// `prob` with the weights.
    ///
    /// Without that column, the prior has no weights. This reads the `theta.csv` written by
    /// [`NonParametricResult::write_theta`], unless a parameter is itself named `prob`: that is
    /// an error, as the two columns can't be told apart.
    pub fn from_file(
        path: impl AsRef<Path>,
        parameters: &ParameterSpace<BoundedParameter>,
    ) -> Result<Self> {
        match Theta::from_file(path, parameters)? {
            (theta, Some(weights)) => Self::new(theta, weights),
            (theta, None) => Ok(theta.into()),
        }
    }

    /// Put the parameters in the order of `names`. The weights belong to the points, so they are
    /// not affected.
    pub(crate) fn reorder_parameters(&mut self, names: &[String]) -> Result<()> {
        self.theta.reorder_parameters(names)
    }

    /// The support points.
    pub fn theta(&self) -> &Theta {
        &self.theta
    }

    /// The probability of each support point, or `None` if the prior was made from support
    /// points alone.
    pub fn weights(&self) -> Option<&Weights> {
        self.weights.as_ref()
    }

    /// The parameter space of the support points.
    pub fn parameters(&self) -> &ParameterSpace<BoundedParameter> {
        self.theta.parameters()
    }

    /// The number of support points.
    pub fn nspp(&self) -> usize {
        self.theta.nspp()
    }
}

/// Support points without weights.
impl From<Theta> for Prior {
    fn from(theta: Theta) -> Self {
        Self {
            theta,
            weights: None,
        }
    }
}

/// The distribution estimated by a fit: its support points and their weights. Its error models
/// are not included: get them from [`NonParametricResult::error_models`].
impl<E: Equation> From<&NonParametricResult<E>> for Prior {
    fn from(result: &NonParametricResult<E>) -> Self {
        Self {
            theta: result.theta().clone(),
            weights: Some(result.weights().clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::nonparametric::testing::{
        equation, error_models, parameters, population, problem_with,
    };
    use crate::estimation::{EstimationProblem, NPAG};

    fn theta(points: usize) -> Theta {
        Theta::sobol(&parameters(), points).unwrap()
    }

    #[test]
    fn weights_are_normalized() -> Result<()> {
        let prior = Prior::new(theta(2), vec![1.0, 3.0])?;
        assert_eq!(prior.weights().unwrap().to_vec(), [0.25, 0.75]);
        Ok(())
    }

    #[test]
    fn weights_must_be_probabilities_of_the_support_points() {
        for weights in [
            vec![1.0],
            vec![0.5, 0.25, 0.25],
            vec![1.5, -0.5],
            vec![f64::NAN, 1.0],
            vec![f64::INFINITY, 1.0],
            vec![f64::MAX, f64::MAX],
            vec![0.0, 0.0],
        ] {
            assert!(
                Prior::new(theta(2), weights.clone()).is_err(),
                "{weights:?}"
            );
        }
    }

    #[test]
    fn an_empty_prior_is_an_error() -> Result<()> {
        let mut empty = theta(1);
        empty.filter_indices(&[]);
        let error =
            EstimationProblem::nonparametric(equation(), population(), empty, error_models())
                .unwrap_err();
        assert!(error.to_string().contains("no support points"), "{error}");
        Ok(())
    }

    #[test]
    fn support_points_alone_have_no_weights() {
        assert!(Prior::from(theta(2)).weights().is_none());
        let uniform = Prior::uniform(theta(4));
        assert_eq!(uniform.weights().unwrap().to_vec(), [0.25; 4]);
    }

    /// A fit written to `theta.csv` can be read back as a prior.
    #[test]
    fn a_written_fit_can_be_read_back() -> Result<()> {
        let fit = problem_with(population())?.fit_with(NPAG::new().max_cycles(3))?;
        let dir = std::env::temp_dir().join(format!("pmcore-theta-{}", std::process::id()));
        let path = dir.join("theta.csv");
        fit.write_theta(&path)?;
        let prior = Prior::from_file(&path, &parameters());
        std::fs::remove_dir_all(&dir)?;

        let prior = prior?;
        assert!(
            prior.nspp() > 1,
            "one point can't show that weights are paired up"
        );
        assert_eq!(prior.theta(), fit.theta());
        for (read, written) in prior.weights().unwrap().iter().zip(fit.weights().iter()) {
            approx::assert_relative_eq!(read, written, epsilon = 1e-12);
        }
        Ok(())
    }

    #[test]
    fn a_file_gives_weights_only_if_it_has_them() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("pmcore-prior-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("prior.csv");

        // Rounded probabilities are fine.
        std::fs::write(&path, "v,ke,prob\n50,0.5,0.33\n60,0.7,0.66\n")?;
        let with = Prior::from_file(&path, &parameters());
        std::fs::write(&path, "v,ke\n50,0.5\n60,0.7\n")?;
        let without = Prior::from_file(&path, &parameters());
        std::fs::write(&path, "v,ke,prob\n50,NA,1\n")?;
        let malformed = Prior::from_file(&path, &parameters());
        std::fs::remove_dir_all(&dir)?;

        let error = format!("{:#}", malformed.unwrap_err());
        assert!(
            error.contains("line 2") && error.contains("'ke'"),
            "{error}"
        );
        let with = with?;
        assert_eq!(with.theta().matrix()[(0, 0)], 0.5);
        let weights = with.weights().unwrap();
        approx::assert_relative_eq!(weights[1], 2.0 / 3.0, epsilon = 1e-12);
        assert!(without?.weights().is_none());
        Ok(())
    }
}
