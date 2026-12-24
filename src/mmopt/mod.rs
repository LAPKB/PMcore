//! # MMopt: optimal sampling times
//!
//! MMopt finds the times at which to sample a patient so that the samples say as much as possible
//! about which support point describes that patient.
//!
//! The distribution over the model parameters is supplied by the caller as support points
//! ([`Theta`](crate::estimation::nonparametric::Theta)) and probability
//! [`Weights`](crate::estimation::nonparametric::Weights). It typically comes from a population
//! fit.
//!
//! # Flow
//!
//! ```rust,no_run
//! use pmcore::mmopt::MmoptProblem;
//! use pmcore::prelude::*;
//!
//! # fn example(fit: NonParametricResult<ODE>) -> Result<()> {
//! // 1. Take the model, distribution and error models from a fit.
//! let problem = MmoptProblem::new(
//!     fit.equation().clone(),
//!     fit.theta().clone(),
//!     fit.weights().clone(),
//!     fit.error_models().clone(),
//! )?;
//!
//! // 2. Describe the dosing, and the times at which samples could be taken.
//! let mut candidates = Subject::builder("candidates").infusion(0.0, 500.0, "iv", 0.5);
//! for hour in 1..=24 {
//!     candidates = candidates.missing_observation(hour as f64, "cp");
//! }
//!
//! // 3. Find the best two of them.
//! let result = problem.optimize(&candidates.build(), 2)?;
//! println!("Sample at {:?}", result.times());
//!
//! // 4. Estimate how often such samples would point to the wrong support point.
//! let risk = problem.bayes_risk(result.subject(), 100_000, 1)?;
//! # Ok(())
//! # }
//! ```
//!
//! # A patient with earlier samples
//!
//! If the patient has been sampled before, update the weights with what those samples say. The
//! right weights are the patient's posterior probabilities, which combine the likelihood of the
//! samples with the population weights:
//!
//! ```rust,no_run
//! # use pmcore::prelude::*;
//! # fn example(fit: NonParametricResult<ODE>, patient: Subject) -> Result<Weights> {
//! let data = Data::new(vec![patient]);
//! let (equation, error_models) = (fit.equation().clone(), fit.error_models().clone());
//! let likelihoods =
//!     EstimationProblem::nonparametric(equation, data, fit.theta().clone(), error_models)?
//!         .fit_with(NPMAP::new())?;
//! let posterior = Posterior::calculate(likelihoods.psi(), fit.weights())?;
//! let weights = Weights::from_vec(posterior.matrix().row(0).iter().copied().collect());
//! # Ok(weights)
//! # }
//! ```
//!
//! Don't use the weights of the NPMAP result itself. They ignore the population weights, and for a
//! single patient they put everything on the one support point that fits best. Then there is
//! nothing left to tell apart.
//!
//! # What is minimized
//!
//! Suppose the patient is classified as the support point that is most probable given the samples.
//! The *Bayes risk* is the probability that this is the wrong one. It has no closed form, so MMopt
//! minimizes an upper bound on it instead:
//!
//! ```text
//! bound  = Σᵢ Σⱼ﹥ᵢ √(pᵢ pⱼ) exp(−κᵢⱼ)
//! κᵢⱼ    = Σₖ ¼ (μᵢₖ − μⱼₖ)² / (σ²ᵢₖ + σ²ⱼₖ) + ½ ln((σ²ᵢₖ + σ²ⱼₖ) / (2 σᵢₖ σⱼₖ))
//! ```
//!
//! where pᵢ is the weight of support point i, μᵢₖ its prediction for observation k, and σᵢₖ the
//! assay error at that prediction. The bound can be far above the risk itself, and even above 1.
//! Use [`MmoptProblem::bayes_risk`](crate::mmopt::MmoptProblem::bayes_risk) to estimate the risk of
//! a design.
//!
//! # Assumptions
//!
//! - The assay errors are independent and normally distributed, and they are the only reason why a
//!   sample differs from the prediction. Stochastic models (SDEs) are therefore not supported.
//! - The error models hold at every candidate time. If the error only shrinks with the
//!   concentration, very late samples look very precise, and MMopt will choose them. Use an error
//!   model with a realistic constant part, or leave out times at which concentrations may be below
//!   the limit of quantification.
//!
//! # Reference
//!
//! Bayard DS, Neely M. Experiment design for nonparametric models based on minimizing Bayes risk:
//! application to voriconazole. J Pharmacokinet Pharmacodyn 2017;44(2):95-111.
//! <https://doi.org/10.1007/s10928-016-9498-5>

use std::cmp::Ordering;

use anyhow::{bail, ensure, Context, Result};
use pharmsol::{AssayErrorModels, Equation, Event, ModelKind, Predictions, Subject};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use crate::estimation::nonparametric::{Theta, Weights};

/// The largest number of designs [`MmoptProblem::optimize`] will compare.
const MAX_DESIGNS: u128 = 100_000_000;

/// The largest number of samples in a design found by [`MmoptProblem::optimize`].
const MAX_SAMPLES: usize = 1_000;

/// The number of simulated patients that share a random number generator.
const SIMULATIONS_PER_CHUNK: usize = 1_000;

/// A search for optimal sampling times over a parameter distribution.
///
/// Pairs a model and its assay error with a distribution over the model parameters. Call
/// [`optimize`](Self::optimize) to find the best sampling times, or [`bound`](Self::bound) and
/// [`bayes_risk`](Self::bayes_risk) to judge a design of your own.
///
/// In all of them, a [`Subject`] describes the dosing and the observations to make. The values of
/// its observations are not used, so `missing_observation` is the natural way to add them. The
/// subject must have a single occasion.
#[derive(Debug, Clone)]
pub struct MmoptProblem<E: Equation> {
    equation: E,
    theta: Theta,
    weights: Weights,
    error_models: AssayErrorModels,
    allow_repeats: bool,
}

impl<E: Equation> MmoptProblem<E> {
    /// Create a problem from a model, a distribution over its parameters, and its error models.
    ///
    /// Support points without weight are dropped, as they don't matter.
    ///
    /// Fails unless there is one weight for each support point, the weights are probabilities that
    /// sum to 1, and at least two of them are positive. Also fails if `theta` doesn't have the
    /// parameters of the model in the model's order, or if the model is stochastic.
    pub fn new(
        equation: E,
        mut theta: Theta,
        weights: Weights,
        error_models: AssayErrorModels,
    ) -> Result<Self> {
        if let Some(metadata) = equation.metadata() {
            ensure!(
                metadata.kind() != ModelKind::Sde,
                "MMopt doesn't support stochastic models, as it only accounts for assay error"
            );
            ensure!(
                metadata.parameter_names() == theta.param_names(),
                "The support points have the parameters {:?}, but the model has {:?}",
                theta.param_names(),
                metadata.parameter_names()
            );
        }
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
        let positive: Vec<usize> = (0..weights.len()).filter(|&i| weights[i] > 0.0).collect();
        ensure!(
            positive.len() >= 2,
            "At least two support points must have a positive weight, or there is nothing to tell \
             apart"
        );
        theta.filter_indices(&positive);
        let mut weights = Weights::from_vec(positive.iter().map(|&i| weights[i]).collect());
        weights.normalize();
        Ok(Self {
            equation,
            theta,
            weights,
            error_models,
            allow_repeats: false,
        })
    }

    /// Whether [`optimize`](Self::optimize) may choose the same time more than once (default:
    /// `false`).
    ///
    /// A repeated time stands for several samples taken together, each with its own assay error.
    pub fn allow_repeats(mut self, allow_repeats: bool) -> Self {
        self.allow_repeats = allow_repeats;
        self
    }

    /// Find the `samples` sampling times with the lowest [`bound`](Self::bound) on the Bayes risk.
    ///
    /// The candidate times are those of the observations in `candidates`. A sample measures every
    /// output that `candidates` observes at its time. Every combination of times is compared, so
    /// the result is the best there is among the candidates.
    ///
    /// Fails if there are more than 100 million combinations or 1000 samples, or if the assay error
    /// of a candidate observation isn't positive for some support point. The latter can happen with
    /// an error that depends on the prediction, at times when that is zero.
    pub fn optimize(&self, candidates: &Subject, samples: usize) -> Result<MmoptResult> {
        ensure!(
            (1..=MAX_SAMPLES).contains(&samples),
            "The number of samples must be at least 1 and at most {MAX_SAMPLES}"
        );
        let observations = self.observations(candidates)?;

        // One set of factors for each time, over all the outputs observed then.
        let priors = self.pair_priors();
        let mut times: Vec<f64> = Vec::new();
        let mut factors: Vec<Vec<f64>> = Vec::new();
        for observation in &observations {
            let new = self.pair_factors(observation);
            match times.last() {
                Some(&time) if time == observation.time => {
                    let factors = factors.last_mut().expect("one for each time");
                    factors.iter_mut().zip(new).for_each(|(f, new)| *f *= new);
                }
                _ => {
                    times.push(observation.time);
                    factors.push(new);
                }
            }
        }

        ensure!(
            self.allow_repeats || samples <= times.len(),
            "Can't choose {samples} different sampling times from {} candidates",
            times.len()
        );
        let designs = if self.allow_repeats {
            binomial(times.len() + samples - 1, samples)
        } else {
            binomial(times.len(), samples)
        };
        if designs.is_none_or(|designs| designs > MAX_DESIGNS) {
            bail!(
                "There are more than {MAX_DESIGNS} ways to choose {samples} of {} sampling times. \
                 Use fewer candidate times or fewer samples.",
                times.len()
            );
        }

        let search = Search {
            factors: &factors,
            samples,
            allow_repeats: self.allow_repeats,
        };
        let best = (0..times.len())
            .into_par_iter()
            .filter_map(|first| search.best_starting_with(first, &priors))
            .min_by(Design::cmp)
            .context("There are no designs to compare")?;

        let times: Vec<f64> = best.picks.iter().map(|&pick| times[pick]).collect();
        Ok(MmoptResult {
            subject: with_observations_at(candidates, &times),
            times,
            bound: best.bound,
        })
    }

    /// The upper bound on the Bayes risk of a design: see the [module documentation](self).
    ///
    /// The design consists of all the observations in `design`.
    pub fn bound(&self, design: &Subject) -> Result<f64> {
        let mut terms = self.pair_priors();
        for observation in self.observations(design)? {
            let factors = self.pair_factors(&observation);
            terms.iter_mut().zip(factors).for_each(|(t, f)| *t *= f);
        }
        Ok(terms.iter().sum())
    }

    /// Estimate the Bayes risk of a design: the probability that the support point that is most
    /// probable given the samples isn't the one they came from.
    ///
    /// The design consists of all the observations in `design`. The estimate is the mean over
    /// `simulations` simulated patients, and its standard error is at most `0.5 / √simulations`.
    /// The same `seed` gives the same estimate.
    pub fn bayes_risk(&self, design: &Subject, simulations: usize, seed: u64) -> Result<f64> {
        ensure!(
            simulations > 0,
            "The number of simulations must be positive"
        );
        let observations = self.observations(design)?;
        let weights = self.weights.to_vec();

        // Draw the seed of each chunk, so that different values of `seed` share no simulations.
        let mut seeds = StdRng::seed_from_u64(seed);
        let chunks = simulations.div_ceil(SIMULATIONS_PER_CHUNK);
        let seeds: Vec<u64> = (0..chunks).map(|_| seeds.random()).collect();
        let totals: Vec<f64> = seeds
            .into_par_iter()
            .enumerate()
            .map(|(chunk, seed)| {
                let mut rng = StdRng::seed_from_u64(seed);
                let done = chunk * SIMULATIONS_PER_CHUNK;
                let simulations = SIMULATIONS_PER_CHUNK.min(simulations - done);
                (0..simulations)
                    .map(|_| simulate_misclassification(&observations, &weights, &mut rng))
                    .sum()
            })
            .collect();
        // Summed in order, so that the estimate doesn't depend on the number of threads.
        Ok(totals.iter().sum::<f64>() / simulations as f64)
    }

    /// The support points of the distribution that have a positive weight.
    pub fn theta(&self) -> &Theta {
        &self.theta
    }

    /// The weights of those support points.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// What each support point predicts for the observations in `subject`, ordered by time.
    fn observations(&self, subject: &Subject) -> Result<Vec<PredictedObservation>> {
        ensure!(
            subject.occasions().len() == 1,
            "The subject must have a single occasion, but it has {}",
            subject.occasions().len()
        );

        let mut observations: Vec<PredictedObservation> = Vec::new();
        for (i, point) in self.theta.matrix().row_iter().enumerate() {
            let point: Vec<f64> = point.iter().copied().collect();
            let (predictions, _) = self
                .equation
                .simulate(subject, &point, None)
                .with_context(|| format!("Failed to simulate support point {i} ({point:?})"))?;

            for (k, prediction) in predictions.get_predictions().iter().enumerate() {
                let (time, outeq) = (prediction.time(), prediction.outeq());
                let mean = prediction.prediction();
                let context = || {
                    format!(
                        "Can't use the observation of {outeq} at time {time}, where support point \
                         {i} predicts {mean}"
                    )
                };
                ensure!(mean.is_finite(), context());
                // As in a fit, an observation's own error polynomial comes first.
                let sd = match prediction.errorpoly() {
                    Some(poly) => {
                        let mut error_models = self.error_models.clone();
                        error_models
                            .set_errorpoly(outeq, poly)
                            .and_then(|()| error_models.sigma_from_value(outeq, mean))
                    }
                    None => self.error_models.sigma_from_value(outeq, mean),
                }
                .with_context(context)?;
                if i == 0 {
                    observations.push(PredictedObservation::new(time));
                }
                observations[k].means.push(mean);
                observations[k].sds.push(sd);
            }
        }
        ensure!(!observations.is_empty(), "The subject has no observations");
        // `optimize` groups neighbours with the same time.
        observations.sort_by(|a, b| a.time.total_cmp(&b.time));
        Ok(observations)
    }

    /// √(pᵢ pⱼ) for every pair of support points.
    fn pair_priors(&self) -> Vec<f64> {
        let p = self.weights.to_vec();
        pairs(p.len()).map(|(i, j)| (p[i] * p[j]).sqrt()).collect()
    }

    /// exp(−κᵢⱼ) of a single observation for every pair of support points. It is 1 if the
    /// observation can't tell the two apart, and 0 if it always can.
    fn pair_factors(&self, observation: &PredictedObservation) -> Vec<f64> {
        let (means, sds) = (&observation.means, &observation.sds);
        pairs(means.len())
            .map(|(i, j)| {
                let variances = sds[i].powi(2) + sds[j].powi(2);
                let distance = 0.25 * (means[i] - means[j]).powi(2) / variances
                    + 0.5 * (variances / (2.0 * sds[i] * sds[j])).ln();
                (-distance).exp()
            })
            .collect()
    }
}

/// The best design found by [`MmoptProblem::optimize`].
#[derive(Debug, Clone)]
pub struct MmoptResult {
    subject: Subject,
    times: Vec<f64>,
    bound: f64,
}

impl MmoptResult {
    /// The optimal sampling times, in increasing order.
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The upper bound on the Bayes risk at these times: see the [module documentation](self).
    ///
    /// This is not the risk itself, which [`MmoptProblem::bayes_risk`] estimates.
    pub fn bound(&self) -> f64 {
        self.bound
    }

    /// The candidate subject with only the observations at the optimal times.
    pub fn subject(&self) -> &Subject {
        &self.subject
    }
}

/// An observation, and what each support point predicts for it.
struct PredictedObservation {
    time: f64,
    /// The prediction of each support point.
    means: Vec<f64>,
    /// The standard deviation of the assay error at each prediction.
    sds: Vec<f64>,
}

impl PredictedObservation {
    fn new(time: f64) -> Self {
        Self {
            time,
            means: Vec::new(),
            sds: Vec::new(),
        }
    }
}

/// Every pair of `n` support points once.
fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)))
}

/// `subject` with only the observations at `times`, as many of each as the time is repeated.
fn with_observations_at(subject: &Subject, times: &[f64]) -> Subject {
    let mut subject = subject.clone();
    for occasion in subject.iter_mut() {
        let events = occasion.events_mut();
        *events = std::mem::take(events)
            .into_iter()
            .flat_map(|event| {
                let copies = match &event {
                    Event::Observation(observation) => {
                        times.iter().filter(|&&t| t == observation.time()).count()
                    }
                    _ => 1,
                };
                vec![event; copies]
            })
            .collect();
    }
    subject
}

/// Simulate a patient, and return the probability that the support point that is most probable
/// given the patient's samples is the wrong one.
///
/// The mean of this probability is the Bayes risk. It varies less than counting the patients
/// that are misclassified.
fn simulate_misclassification(
    observations: &[PredictedObservation],
    weights: &[f64],
    rng: &mut StdRng,
) -> f64 {
    let mut remaining: f64 = rng.random();
    let truth = weights
        .iter()
        .position(|weight| {
            remaining -= weight;
            remaining < 0.0
        })
        // The weights can sum to slightly less than 1.
        .or_else(|| weights.iter().rposition(|&weight| weight > 0.0))
        .expect("some weights are positive");

    let mut log_posterior: Vec<f64> = weights.iter().map(|weight| weight.ln()).collect();
    for observation in observations {
        let (means, sds) = (&observation.means, &observation.sds);
        let sample = means[truth] + sds[truth] * standard_normal(rng);
        for ((posterior, mean), sd) in log_posterior.iter_mut().zip(means).zip(sds) {
            *posterior -= 0.5 * ((sample - mean) / sd).powi(2) + sd.ln();
        }
    }
    let max = log_posterior.iter().copied().fold(f64::MIN, f64::max);
    let sum: f64 = log_posterior.iter().map(|p| (p - max).exp()).sum();
    1.0 - 1.0 / sum
}

/// A draw from the standard normal distribution, by the Box-Muller transform.
fn standard_normal(rng: &mut StdRng) -> f64 {
    // `random` can return 0 but not 1.
    let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
    radius * (std::f64::consts::TAU * rng.random::<f64>()).cos()
}

/// A choice of candidate times, by index, and its bound.
#[derive(Debug, Clone)]
struct Design {
    picks: Vec<usize>,
    bound: f64,
}

impl Design {
    /// Order by the bound, and then by the earliest times.
    fn cmp(&self, other: &Self) -> Ordering {
        let bounds = self.bound.total_cmp(&other.bound);
        bounds.then_with(|| self.picks.cmp(&other.picks))
    }
}

/// An exhaustive search over the ways to choose `samples` candidates.
struct Search<'a> {
    /// For each candidate, the factor it multiplies the term of each pair with.
    factors: &'a [Vec<f64>],
    samples: usize,
    allow_repeats: bool,
}

impl Search<'_> {
    /// The best design whose first pick is `first`, or `None` if there are too few candidates
    /// after it.
    fn best_starting_with(&self, first: usize, priors: &[f64]) -> Option<Design> {
        // The terms of the pairs after each pick but the last, so that designs that start with the
        // same picks share the work.
        let mut terms = vec![vec![0.0; priors.len()]; self.samples];
        let mut picks = Vec::with_capacity(self.samples);
        let mut best = None;
        terms[0].copy_from_slice(priors);
        self.extend(first..first + 1, &mut picks, &mut terms, &mut best);
        best
    }

    /// Try every candidate in `next` as the next pick. `terms[0]` holds the terms of `picks`.
    fn extend(
        &self,
        next: std::ops::Range<usize>,
        picks: &mut Vec<usize>,
        terms: &mut [Vec<f64>],
        best: &mut Option<Design>,
    ) {
        let (current, rest) = terms.split_first_mut().expect("one for each pick left");
        for pick in next {
            let pairs = current.iter().zip(&self.factors[pick]);
            picks.push(pick);
            if picks.len() == self.samples {
                let bound = pairs.map(|(term, factor)| term * factor).sum();
                // Designs come in order, so the earliest of equally good ones is kept.
                if best.as_ref().is_none_or(|best| bound < best.bound) {
                    *best = Some(Design {
                        picks: picks.clone(),
                        bound,
                    });
                }
            } else {
                for (new, (term, factor)) in rest[0].iter_mut().zip(pairs) {
                    *new = term * factor;
                }
                let start = if self.allow_repeats { pick } else { pick + 1 };
                self.extend(start..self.factors.len(), picks, rest, best);
            }
            picks.pop();
        }
    }
}

/// The number of ways to choose `k` of `n`, or `None` if it is too large to represent.
fn binomial(n: usize, k: usize) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k) as u128;
    (0..k).try_fold(1u128, |product, i| {
        Some(product.checked_mul(n as u128 - i)? / (i + 1))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomial_counts_combinations() {
        assert_eq!(binomial(5, 3), Some(10));
        assert_eq!(binomial(4, 4), Some(1));
        assert_eq!(binomial(96, 3), Some(142_880));
        assert_eq!(binomial(2, 3), Some(0));
        assert_eq!(binomial(1_000, 500), None);
    }

    #[test]
    fn the_search_finds_the_earliest_of_the_best_designs() {
        // Each candidate multiplies its own pair by 0, so the best designs are those with the most
        // different candidates, and the bound counts the pairs that are left.
        let factors: Vec<Vec<f64>> = (0..4)
            .map(|i| (0..4).map(|j| if i == j { 0.0 } else { 1.0 }).collect())
            .collect();
        for (samples, allow_repeats) in [(1, false), (2, false), (4, false), (2, true), (4, true)] {
            let search = Search {
                factors: &factors,
                samples,
                allow_repeats,
            };
            let best = (0..4)
                .filter_map(|first| search.best_starting_with(first, &[1.0; 4]))
                .min_by(Design::cmp)
                .unwrap();
            assert_eq!(best.picks, (0..samples).collect::<Vec<_>>());
            assert_eq!(best.bound, 4.0 - samples as f64);
        }
    }

    #[test]
    fn standard_normal_has_mean_0_and_variance_1() {
        let mut rng = StdRng::seed_from_u64(1);
        let draws: Vec<f64> = (0..100_000).map(|_| standard_normal(&mut rng)).collect();
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        let variance = draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / draws.len() as f64;
        assert!(mean.abs() < 0.02, "{mean}");
        assert!((variance - 1.0).abs() < 0.03, "{variance}");
    }
}
