use anyhow::{Context, Result};
use pharmsol::prelude::simulator::Equation;
use serde::{Deserialize, Serialize};

use super::fit::FitState;
use super::runner::NonParametricRunner;
use super::solution::NPSolution;

/// Posterior probabilities of a fixed prior (NPMAP).
///
/// Computes the probability of each prior support point for each subject with Bayes' theorem,
/// from the weight of the point in the [`Prior`](crate::estimation::nonparametric::Prior) and
/// the likelihood of the subject's data. Nothing is estimated: the support points, their
/// weights and the error models all stay as they are.
///
/// Read the probabilities from
/// [`NonParametricResult::posterior`](crate::estimation::nonparametric::NonParametricResult::posterior),
/// which has a row for each subject. The
/// [`weights`](crate::estimation::nonparametric::NonParametricResult::weights) of the result
/// are those of the prior, as they describe the population and not a subject, and the objective
/// function is -2 × the log-likelihood of the data under the prior.
///
/// Support points with a weight of zero stay in the result, but their likelihoods are not
/// computed: they are zero in [`psi`](crate::estimation::nonparametric::NonParametricResult::psi).
///
/// The prior must have weights, or the fit fails. For support points that are equally likely,
/// use [`Prior::uniform`](crate::estimation::nonparametric::Prior::uniform).
///
/// ```no_run
/// use pmcore::prelude::*;
///
/// # fn run(eq: pmcore::prelude::ODE, patient: Data, parameters: ParameterSpace<BoundedParameter>, error_models: AssayErrorModels) -> Result<()> {
/// let prior = Prior::from_file("theta.csv", &parameters)?;
/// let result = EstimationProblem::nonparametric(eq, patient, prior, error_models)?
///     .fit_with(NPMAP::new())?;
///
/// // The distribution for the first (here, the only) patient.
/// let weights = result.posterior()?.subject_weights(0);
/// # let _ = weights; Ok(())
/// # }
/// ```
///
/// # Optimal weights
///
/// NPMAP used to replace the weights with those that maximize the likelihood of the data, by
/// calling [`burke`](crate::estimation::nonparametric::burke). To do that, estimate the prior's
/// support points in an algorithm of your own:
///
/// ```no_run
/// use pmcore::prelude::*;
///
/// /// Finds the most likely weights for the support points of the prior.
/// struct OptimalWeights;
///
/// impl NonParametricRunner for OptimalWeights {
///     fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
///         state.estimate(state.prior().theta().clone(), false)
///     }
///
///     fn converged<E: Equation>(&mut self, _: &FitState<E>, _: &NPSolution) -> bool {
///         true
///     }
///
///     fn max_cycles(&self) -> usize {
///         1
///     }
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct NPMAP {}

/// The former name of [`NPMAP`].
#[deprecated(since = "0.31.0", note = "renamed to `NPMAP`")]
pub type NpmapConfig = NPMAP;

impl NPMAP {
    pub fn new() -> Self {
        Self::default()
    }
}

impl NonParametricRunner for NPMAP {
    fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
        let prior = state.prior();
        let weights = prior.weights().context(
            "NPMAP needs a prior with weights, but was given only support points. \
             Use `Prior::new` to add weights, or `Prior::uniform` if the points are equally likely. The probabilities for each \
             subject are then in `result.posterior()`, and `result.weights()` stays as the prior",
        )?;
        // Leave out the points without weight. Ψ is scaled by the largest likelihood in each row,
        // so one that fits far better than the others would make those vanish.
        let weighted: Vec<usize> = (0..weights.len()).filter(|&i| weights[i] > 0.0).collect();
        let mut theta = prior.theta().clone();
        theta.filter_indices(&weighted);
        let mut psi = state.compute_psi(&theta, false)?;
        psi.expand_column_indices(&weighted, weights.len());
        // The posterior follows from Ψ and the prior weights, so the result must keep those:
        // updating the weights here would apply the data twice.
        NPSolution::with_weights(prior.theta().clone(), psi, weights.clone())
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
    use approx::assert_relative_eq;

    use crate::algorithms::nonparametric::testing::{
        data, equation, error_models, parameters, population, problem, problem_with,
    };
    use crate::prelude::*;

    fn fit(data: Data, prior: impl Into<Prior>) -> Result<NonParametricResult<ODE>> {
        EstimationProblem::nonparametric(equation(), data, prior, error_models())?
            .fit_with(NPMAP::new())
    }

    /// The times and values of a subject's observations.
    fn observations(subject: &Subject) -> impl Iterator<Item = (f64, f64)> + '_ {
        subject
            .occasions()
            .iter()
            .flat_map(|occasion| occasion.events())
            .filter_map(|event| match event {
                Event::Observation(obs) => Some((obs.time(), obs.value()?)),
                _ => None,
            })
    }

    /// Checks the posterior and the objective against likelihoods worked out by hand, for several
    /// subjects and a prior that is far from uniform.
    #[test]
    fn the_posterior_follows_bayes_theorem() -> Result<()> {
        let theta = Theta::sobol(&parameters(), 4)?;
        let weights = [0.1, 0.6, 0.0, 0.3];
        let result = fit(population(), Prior::new(theta.clone(), weights.to_vec())?)?;

        assert_eq!(result.theta(), &theta);
        assert_eq!(result.weights().to_vec(), weights);

        let posterior = result.posterior()?;
        let mut log_likelihood = 0.0;
        for (i, subject) in population().subjects().into_iter().enumerate() {
            let joint: Vec<f64> = (0..theta.nspp())
                .map(|j| {
                    let (ke, v) = (theta.matrix()[(j, 0)], theta.matrix()[(j, 1)]);
                    // Normal errors with a standard deviation of half the observation.
                    let log_likelihood: f64 = observations(subject)
                        .map(|(t, observed)| {
                            let predicted = 100.0 / v * (-ke * t).exp();
                            let sd = 0.5 * observed;
                            let z = (observed - predicted) / sd;
                            -0.5 * z * z - (sd * std::f64::consts::TAU.sqrt()).ln()
                        })
                        .sum();
                    weights[j] * log_likelihood.exp()
                })
                .collect();
            let evidence: f64 = joint.iter().sum();
            log_likelihood += evidence.ln();

            let row = posterior.subject_weights(i).expect("one row per subject");
            for (actual, joint) in row.iter().zip(&joint) {
                assert_relative_eq!(actual, joint / evidence, epsilon = 1e-3);
            }
        }
        assert_relative_eq!(result.objf(), -2.0 * log_likelihood, epsilon = 1e-2);
        Ok(())
    }

    /// The most likely point must not take all the weight, as it does if the weights are
    /// optimized for a single subject.
    #[test]
    fn identical_points_keep_their_prior_odds() -> Result<()> {
        let mut theta = Theta::sobol(&parameters(), 1)?;
        let point: Vec<f64> = theta.matrix().row(0).iter().copied().collect();
        theta.add_point(&point)?;

        let result = fit(data(), Prior::new(theta, vec![0.2, 0.8])?)?;
        let posterior = result.posterior()?.subject_weights(0).unwrap();
        assert_relative_eq!(posterior[0], 0.2, epsilon = 1e-12);
        assert_relative_eq!(posterior[1], 0.8, epsilon = 1e-12);
        Ok(())
    }

    /// A point without prior weight can't affect the posterior, even if it fits so much better
    /// that the likelihoods of the others vanish next to it.
    #[test]
    fn points_without_weight_do_not_affect_the_others() -> Result<()> {
        let fit = |points: &[[f64; 2]], weights: Vec<f64>| {
            let mut theta = Theta::sobol(&parameters(), 1)?;
            theta.filter_indices(&[]);
            for point in points {
                theta.add_point(point)?;
            }
            let precise = AssayErrorModels::new().add(
                "cp",
                AssayErrorModel::additive(ErrorPoly::new(0.01, 0.0, 0.0, 0.0), 0.0),
            )?;
            // The data of the first subject of the population, with `ke` = 0.2 and `v` = 50.
            let data = Data::new(vec![population().subjects()[0].clone()]);
            EstimationProblem::nonparametric(
                equation(),
                data,
                Prior::new(theta, weights)?,
                precise,
            )?
            .fit_with(NPMAP::new())
        };
        let (matching, near, far) = ([0.2, 50.0], [0.5, 80.0], [0.5001, 80.0]);
        let without = fit(&[near, far], vec![0.5, 0.5])?;
        let with = fit(&[matching, near, far], vec![0.0, 0.5, 0.5])?;

        assert_relative_eq!(with.objf(), without.objf(), epsilon = 1e-9);
        assert_eq!(with.theta().nspp(), 3);
        assert_eq!(with.weights().to_vec(), [0.0, 0.5, 0.5]);
        let without = without.posterior()?.subject_weights(0).unwrap().to_vec();
        assert!(
            without.iter().all(|p| *p > 1e-3),
            "both must matter: {without:?}"
        );
        let with = with.posterior()?.subject_weights(0).unwrap().to_vec();
        assert_eq!(with[0], 0.0);
        assert_relative_eq!(with[1], without[0], epsilon = 1e-9);
        assert_relative_eq!(with[2], without[1], epsilon = 1e-9);
        Ok(())
    }

    /// The model reads its parameters by position, so a prior that lists them in another order
    /// must be matched to it by name.
    #[test]
    fn the_order_of_the_parameters_does_not_matter() -> Result<()> {
        let theta = Theta::sobol(&parameters(), 4)?;
        let weights = vec![0.1, 0.6, 0.1, 0.2];
        let reversed = Theta::from_parts(
            faer::Mat::from_fn(4, 2, |i, j| theta.matrix()[(i, 1 - j)]),
            parameters().into_iter().rev().collect(),
        )?;
        assert_eq!(reversed.param_names(), ["v", "ke"]);

        let expected = fit(population(), Prior::new(theta.clone(), weights.clone())?)?;
        let result = fit(population(), Prior::new(reversed, weights.clone())?)?;

        assert_eq!(result.theta(), &theta);
        assert_eq!(result.prior().theta(), &theta);
        assert_eq!(result.weights().to_vec(), expected.weights().to_vec());
        assert_eq!(result.objf(), expected.objf());
        assert_eq!(result.posterior()?.matrix(), expected.posterior()?.matrix());
        Ok(())
    }

    /// A point without weight is still simulated, but adds nothing to the predictions, even if
    /// its own prediction is infinite or not a number.
    #[test]
    fn points_without_weight_do_not_affect_the_predictions() -> Result<()> {
        // A volume of zero gives infinite concentrations, and NaN once the dose is gone.
        for ke in [0.2, 1e6] {
            let mut theta = Theta::sobol(&parameters(), 1)?;
            theta.filter_indices(&[]);
            theta.add_point(&[ke, 0.0])?;
            theta.add_point(&[0.2, 50.0])?;
            let result = fit(data(), Prior::new(theta, vec![0.0, 1.0])?)?;

            let rows = result.predictions(PredictionGrid::new())?;
            assert_eq!(rows.predictions().len(), 2);
            for row in rows.predictions() {
                let expected = 100.0 / 50.0 * (-0.2 * row.time()).exp();
                for value in [
                    row.pop_mean(),
                    row.pop_median(),
                    row.post_mean(),
                    row.post_median(),
                ] {
                    assert_relative_eq!(value, expected, epsilon = 1e-3);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_support_point_that_is_not_finite_is_an_error() -> Result<()> {
        for value in [f64::NAN, f64::INFINITY] {
            let mut theta = Theta::sobol(&parameters(), 1)?;
            theta.add_point(&[value, 50.0])?;
            let error = fit(data(), Prior::new(theta, vec![1.0, 0.0])?).unwrap_err();
            assert!(error.to_string().contains("'ke'"), "{error}");
        }
        Ok(())
    }

    /// The weights are normalized again by the fit, and that rounding must not move the median.
    #[test]
    fn the_median_of_a_uniform_prior_is_its_midpoint() -> Result<()> {
        for points in 1..=60 {
            let mut theta = Theta::sobol(&parameters(), 1)?;
            theta.filter_indices(&[]);
            for i in 1..=points {
                theta.add_point(&[0.2, 25.0 + i as f64])?;
            }
            let result = fit(data(), Prior::uniform(theta))?;
            let summary = crate::estimation::nonparametric::population_summary(&result);
            let expected = 25.0 + (points + 1) as f64 / 2.0;
            assert_eq!(summary.parameters[1].median, expected, "{points} points");
        }
        Ok(())
    }

    #[test]
    fn a_prior_without_weights_is_an_error() -> Result<()> {
        let error = problem()?.fit_with(NPMAP::new()).unwrap_err();
        assert!(error.to_string().contains("Prior::uniform"), "{error}");
        assert!(fit(data(), Prior::uniform(Theta::sobol(&parameters(), 5)?)).is_ok());
        Ok(())
    }

    /// A fit passes on its weights, both to a chained fit and to a new problem.
    #[test]
    fn an_earlier_fit_can_be_the_prior() -> Result<()> {
        let npag = problem_with(population())?.fit_with(NPAG::new().max_cycles(3))?;
        let new = fit(population(), &npag)?;
        let (objf, posterior) = (npag.objf(), npag.posterior()?);
        let chained = npag.chain(NPMAP::new())?;

        for result in [new, chained] {
            assert_relative_eq!(result.objf(), objf, epsilon = 1e-6);
            let same = result.posterior()?;
            for (a, b) in same.matrix().row_iter().zip(posterior.matrix().row_iter()) {
                for (a, b) in a.iter().zip(b.iter()) {
                    assert_relative_eq!(a, b, epsilon = 1e-6);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn npmap_reports_a_single_cycle() -> Result<()> {
        let result = fit(data(), Prior::uniform(Theta::sobol_default(&parameters())?))?;
        assert_eq!(result.cycles(), 1);
        assert_eq!(result.cycle_log().cycles().len(), 1);
        assert_eq!(result.cycle_log().cycles()[0].objf(), result.objf());
        assert_eq!(result.cycle_log().cycles()[0].delta_objf(), None);
        Ok(())
    }
}
