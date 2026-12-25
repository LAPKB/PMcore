//! # MMopt: optimal sampling times
//!
//! MMopt finds the times at which to sample patients so that the samples say as much as possible
//! about which support point describes each patient, or about a quantity that follows from it, such
//! as the AUC.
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
//! // 2. Describe the dosing, and the times at which samples could be taken. Several subjects can be
//! //    given, to find times that suit all of them.
//! let mut candidates = Subject::builder("candidates").infusion(0.0, 500.0, "iv", 0.5);
//! for hour in 1..=24 {
//!     candidates = candidates.missing_observation(hour as f64, "cp");
//! }
//!
//! // 3. Find the best two of them.
//! let result = problem.optimize(&candidates.build().into(), 2)?;
//! println!("Sample at {:?}", result.times());
//!
//! // 4. Estimate how often such samples would point to the wrong support point.
//! let risk = problem.bayes_risk(result.data(), 100_000, 1)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Several regimens or covariates
//!
//! The support points describe how patients differ in their parameters, but not in their doses or
//! covariates. For that, give [`optimize`](crate::mmopt::MmoptProblem::optimize) a subject for each
//! regimen and set of covariates to expect. It finds the one schedule with the lowest bound on
//! average over the subjects:
//!
//! ```rust,no_run
//! # use pmcore::mmopt::MmoptProblem;
//! # use pmcore::prelude::*;
//! # fn example(problem: MmoptProblem<ODE>) -> Result<()> {
//! let regimens = [("low", 250.0), ("high", 1000.0)].map(|(id, dose)| {
//!     let subject = Subject::builder(id).infusion(0.0, dose, "iv", 0.5);
//!     (1..=24)
//!         .fold(subject, |s, hour| s.missing_observation(hour as f64, "cp"))
//!         .build()
//! });
//! let result = problem.optimize(&Data::new(regimens.to_vec()), 2)?;
//!
//! // How well the schedule suits each of them.
//! for subject in result.data() {
//!     let risk = problem.bayes_risk(&subject.clone().into(), 100_000, 1)?;
//!     println!("{}: {risk}", subject.id());
//! }
//! # Ok(())
//! # }
//! ```
//!
//! - Every subject counts equally. To count one twice, include it twice.
//! - The subjects whose bound changes the most with the times have the most say in the schedule. A
//!   subject has little say if its samples tell the support points apart at almost any times, or at
//!   none.
//! - All subjects must have the same candidate times, so each time must be practical for all of them.
//!   For example, leave out times at which some of them still receive an infusion.
//! - The weights of the support points apply to every subject. Patients with their own posterior need
//!   a problem each.
//! - To choose between regimens, optimize each by itself and compare their Bayes risks. The bounds are
//!   not precise enough for that.
//!
//! # Weighting by what matters
//!
//! By default it is equally bad to mistake a support point for any other, even if the two would lead
//! to the same dose. If the samples are meant to determine something in particular, such as the
//! exposure, set it with [`quantity`](crate::mmopt::MmoptProblem::quantity). Mistakes then cost the
//! squared error in that quantity:
//!
//! ```rust,no_run
//! # use pmcore::mmopt::MmoptProblem;
//! # use pmcore::prelude::*;
//! # fn example(problem: MmoptProblem<ODE>, candidates: Data) -> Result<()> {
//! // The parameters are ke and v, so ke * v is the clearance. With linear kinetics the AUC is the
//! // dose divided by the clearance, so to know the logarithm of one is to know that of the other.
//! let problem = problem.quantity(|_subject, point| Ok((point[0] * point[1]).ln()));
//! let result = problem.optimize(&candidates, 2)?;
//!
//! // The remaining uncertainty in ln(AUC), as a standard deviation.
//! let sd = problem.bayes_risk(result.data(), 100_000, 1)?.sqrt();
//! # Ok(())
//! # }
//! ```
//!
//! Prefer the logarithm of an exposure when the subjects differ in dose or clearance, or when
//! comparing regimens. Otherwise those with the highest exposure can decide the schedule alone, and a
//! higher dose has a higher risk just because the exposure is higher.
//!
//! For other models, the exposure can be simulated: see
//! [`quantity`](crate::mmopt::MmoptProblem::quantity).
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
//! The *Bayes risk* is the expected cost of the best decision that can be made from the samples:
//!
//! - By default, the decision is which support point the patient is, and it costs 1 to be wrong. The
//!   risk is then the probability that the most probable support point is the wrong one.
//! - With a [`quantity`](crate::mmopt::MmoptProblem::quantity), the decision is its value, and the
//!   cost is the squared error. The risk is then the expected posterior variance of the quantity.
//!
//! It has no closed form, so MMopt minimizes an upper bound on it instead:
//!
//! ```text
//! bound = mean over subjects of Σᵢ Σⱼ﹥ᵢ cᵢⱼ √(pᵢ pⱼ) exp(−κᵢⱼ)
//! cᵢⱼ   = 1, or ½ (gᵢ − gⱼ)² with a quantity
//! κᵢⱼ   = Σₖ ¼ (μᵢₖ − μⱼₖ)² / (σ²ᵢₖ + σ²ⱼₖ) + ½ ln((σ²ᵢₖ + σ²ⱼₖ) / (2 σᵢₖ σⱼₖ))
//! ```
//!
//! where pᵢ is the weight of support point i, gᵢ its value of the quantity, μᵢₖ its prediction for
//! observation k, and σᵢₖ the assay error at that prediction. All but the weights can differ between
//! the subjects.
//!
//! The bound can be far above the risk itself, and even above 1. The times with the lowest bound are
//! usually good, but don't always have the lowest risk, least of all when the samples are few and
//! imprecise. Use [`MmoptProblem::bayes_risk`](crate::mmopt::MmoptProblem::bayes_risk) to estimate
//! the risk of a design, and to compare it with others you have in mind.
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
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use pharmsol::{AssayErrorModels, Data, Equation, Event, ModelKind, Predictions, Subject};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use crate::estimation::nonparametric::{Theta, Weights};

/// The largest number of designs [`MmoptProblem::optimize`] will compare, times the number of
/// subjects it compares them for.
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
/// In all of them, each [`Subject`] in the [`Data`] describes the dosing, the covariates and the
/// observations to make for a patient drawn from the distribution. The values of its observations are
/// not used, so `missing_observation` is the natural way to add them. Each subject must have a single
/// occasion. Results are averages over the subjects. For a single subject, use `&subject.into()`.
#[derive(Debug, Clone)]
pub struct MmoptProblem<E: Equation> {
    equation: E,
    theta: Theta,
    weights: Weights,
    error_models: AssayErrorModels,
    allow_repeats: bool,
    quantity: Option<Quantity>,
}

type QuantityFn = dyn Fn(&Subject, &[f64]) -> Result<f64> + Send + Sync;

/// The value of a quantity of interest for a subject and a support point.
#[derive(Clone)]
struct Quantity(Arc<QuantityFn>);

impl std::fmt::Debug for Quantity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Quantity")
    }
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
            quantity: None,
        })
    }

    /// Find sampling times that determine this quantity, instead of the support point itself.
    ///
    /// Each pair of support points then counts by the squared difference in the quantity, so no
    /// samples are spent on telling apart those that agree on it. The [`bound`](Self::bound) and the
    /// [`bayes_risk`](Self::bayes_risk) are then about the variance of the quantity, in its squared
    /// units: see the [module documentation](self).
    ///
    /// `quantity` is called with a subject and the parameters of a support point, in the model's
    /// order. The subject has its doses and covariates, but no observations, so that the quantity
    /// can't depend on when samples are taken. To compute it from predictions, add observations to a
    /// copy of the subject and simulate that:
    ///
    /// ```rust,no_run
    /// # use pmcore::mmopt::MmoptProblem;
    /// # use pmcore::prelude::*;
    /// # fn example(fit: NonParametricResult<ODE>, problem: MmoptProblem<ODE>) -> Result<()> {
    /// // ln(AUC) over the first 24 hours, by the trapezoidal rule with steps of 0.1 h.
    /// let equation = fit.equation().clone();
    /// let problem = problem.quantity(move |subject, point| {
    ///     let mut subject = subject.clone();
    ///     for i in 0..=240 {
    ///         subject.occasions_mut()[0].add_missing_observation(i as f64 * 0.1, "cp");
    ///     }
    ///     let (predictions, _) = equation.simulate(&subject, point, None)?;
    ///     let curve = predictions.get_predictions();
    ///     let auc: f64 = curve
    ///         .windows(2)
    ///         .map(|pair| 0.1 * (pair[0].prediction() + pair[1].prediction()) / 2.0)
    ///         .sum();
    ///     Ok(auc.ln())
    /// });
    /// # Ok(())
    /// # }
    /// ```
    pub fn quantity(
        mut self,
        quantity: impl Fn(&Subject, &[f64]) -> Result<f64> + Send + Sync + 'static,
    ) -> Self {
        self.quantity = Some(Quantity(Arc::new(quantity)));
        self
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
    /// The candidate times are those of the observations in `candidates`, and must be the same for
    /// all subjects. A sample measures every output that the subject observes at its time. Every
    /// combination of times is compared, so no other choice among the candidates has a lower bound.
    ///
    /// Fails if there are more than 1000 samples, if the number of combinations times the number of
    /// subjects is above 100 million, or if the [`quantity`](Self::quantity) is the same for all
    /// support points. Also fails if the assay error of a candidate observation isn't positive for
    /// some support point. That can happen with an error that depends on the prediction, at times
    /// when that is zero.
    pub fn optimize(&self, candidates: &Data, samples: usize) -> Result<MmoptResult> {
        ensure!(
            (1..=MAX_SAMPLES).contains(&samples),
            "The number of samples must be at least 1 and at most {MAX_SAMPLES}"
        );

        // The terms of all pairs of support points, one subject after another. The subjects share
        // the times, so the search doesn't need to know which subject a term belongs to.
        let priors = self.priors(candidates)?;
        ensure!(
            priors.iter().any(|&prior| prior > 0.0),
            "The quantity is the same for all support points, so there is nothing to determine"
        );
        let mut times: Vec<f64> = Vec::new();
        let mut factors: Vec<Vec<f64>> = Vec::new();
        for (s, subject) in candidates.iter().enumerate() {
            let (subject_times, subject_factors) = self.time_factors(subject)?;
            if s == 0 {
                times = subject_times;
                factors = vec![Vec::with_capacity(priors.len()); times.len()];
            } else if let Some(time) = first_difference(&times, &subject_times) {
                bail!(
                    "All subjects must have the same candidate times, but only one of the subjects \
                     {} and {} has time {time}",
                    candidates.subjects()[0].id(),
                    subject.id()
                );
            }
            for (all, new) in factors.iter_mut().zip(subject_factors) {
                all.extend(new);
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
        let subjects = candidates.len();
        if designs.is_none_or(|designs| designs > MAX_DESIGNS / subjects as u128) {
            bail!(
                "There are more than {} ways to choose {samples} of {} sampling times, which is the \
                 limit for {subjects} subject(s). Use fewer candidate times, samples or subjects.",
                MAX_DESIGNS / subjects as u128,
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
            data: Data::new(
                candidates
                    .iter()
                    .map(|subject| with_observations_at(subject, &times))
                    .collect(),
            ),
            times,
            bound: best.bound,
        })
    }

    /// The upper bound on the Bayes risk of a design: see the [module documentation](self).
    ///
    /// The design consists of all the observations in `design`. The subjects may have different
    /// ones.
    pub fn bound(&self, design: &Data) -> Result<f64> {
        let mut terms = self.priors(design)?;
        let pairs = terms.len() / design.len();
        for (subject, terms) in design.iter().zip(terms.chunks_mut(pairs)) {
            for observation in self.observations(subject)? {
                let factors = self.pair_factors(&observation);
                terms.iter_mut().zip(factors).for_each(|(t, f)| *t *= f);
            }
        }
        Ok(terms.iter().sum())
    }

    /// Estimate the Bayes risk of a design: the probability that the support point that is most
    /// probable given the samples isn't the one they came from or, with a
    /// [`quantity`](Self::quantity), the expected variance of the quantity given the samples.
    ///
    /// The design consists of all the observations in `design`. The subjects may have different
    /// ones. The estimate is the mean over `simulations` simulated patients for each subject. The
    /// standard error of the probability is at most `0.5 / √simulations`. The same `seed` gives the
    /// same estimate.
    pub fn bayes_risk(&self, design: &Data, simulations: usize, seed: u64) -> Result<f64> {
        ensure!(
            simulations > 0,
            "The number of simulations must be positive"
        );
        ensure!(!design.is_empty(), "There are no subjects");
        let weights = self.weights.to_vec();

        // Draw the seed of each chunk, so that different values of `seed` share no simulations.
        let mut seeds = StdRng::seed_from_u64(seed);
        let chunks = simulations.div_ceil(SIMULATIONS_PER_CHUNK);
        let mut risk = 0.0;
        for subject in design.iter() {
            let observations = self.observations(subject)?;
            let quantity = self.quantities(subject)?;
            let seeds: Vec<u64> = (0..chunks).map(|_| seeds.random()).collect();
            let totals: Vec<f64> = seeds
                .into_par_iter()
                .enumerate()
                .map(|(chunk, seed)| {
                    let mut rng = StdRng::seed_from_u64(seed);
                    let done = chunk * SIMULATIONS_PER_CHUNK;
                    let simulations = SIMULATIONS_PER_CHUNK.min(simulations - done);
                    (0..simulations)
                        .map(|_| {
                            simulate_patient(&observations, &weights, quantity.as_deref(), &mut rng)
                        })
                        .sum()
                })
                .collect();
            // Summed in order, so that the estimate doesn't depend on the number of threads.
            risk += totals.iter().sum::<f64>() / simulations as f64;
        }
        Ok(risk / design.len() as f64)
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
            "Subject {} must have a single occasion, but it has {}",
            subject.id(),
            subject.occasions().len()
        );

        let mut observations: Vec<PredictedObservation> = Vec::new();
        for (i, point) in self.theta.matrix().row_iter().enumerate() {
            let point: Vec<f64> = point.iter().copied().collect();
            let (predictions, _) =
                self.equation
                    .simulate(subject, &point, None)
                    .with_context(|| {
                        format!(
                            "Failed to simulate support point {i} ({point:?}) for subject {}",
                            subject.id()
                        )
                    })?;

            for (k, prediction) in predictions.get_predictions().iter().enumerate() {
                let (time, outeq) = (prediction.time(), prediction.outeq());
                let mean = prediction.prediction();
                let context = || {
                    format!(
                        "Can't use the observation of {outeq} at time {time} in subject {}, where \
                         support point {i} predicts {mean}",
                        subject.id()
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
        ensure!(
            !observations.is_empty(),
            "Subject {} has no observations",
            subject.id()
        );
        // `optimize` groups neighbours with the same time.
        observations.sort_by(|a, b| a.time.total_cmp(&b.time));
        Ok(observations)
    }

    /// The terms of the bound before any observations: cᵢⱼ √(pᵢ pⱼ) / S for every pair of support
    /// points of each of the S subjects.
    fn priors(&self, data: &Data) -> Result<Vec<f64>> {
        ensure!(!data.is_empty(), "There are no subjects");
        let p = self.weights.to_vec();
        let mut priors = Vec::with_capacity(data.len() * p.len() * (p.len() - 1) / 2);
        for subject in data.iter() {
            let quantities = self.quantities(subject)?;
            priors.extend(pairs(p.len()).map(|(i, j)| {
                let cost = match &quantities {
                    Some(g) => 0.5 * (g[i] - g[j]).powi(2),
                    None => 1.0,
                };
                cost * (p[i] * p[j]).sqrt() / data.len() as f64
            }));
        }
        Ok(priors)
    }

    /// The quantity of interest for each support point, if there is one.
    fn quantities(&self, subject: &Subject) -> Result<Option<Vec<f64>>> {
        let Some(Quantity(quantity)) = &self.quantity else {
            return Ok(None);
        };
        let unobserved = with_observations_at(subject, &[]);
        let points = self.theta.matrix().row_iter().enumerate();
        let values = points.map(|(i, point)| {
            let point: Vec<f64> = point.iter().copied().collect();
            let context = || {
                format!(
                    "Can't compute the quantity of support point {i} ({point:?}) for subject {}",
                    subject.id()
                )
            };
            let value = quantity(&unobserved, &point).with_context(context)?;
            ensure!(value.is_finite(), "{}: it is {value}", context());
            Ok(value)
        });
        let values: Vec<f64> = values.collect::<Result<_>>()?;
        let max = values.iter().copied().fold(f64::MIN, f64::max);
        let min = values.iter().copied().fold(f64::MAX, f64::min);
        ensure!(
            (max - min).powi(2).is_finite(),
            "The quantity ranges from {min:e} to {max:e} for subject {}, which is too much to compare",
            subject.id()
        );
        Ok(Some(values))
    }

    /// The candidate times of a subject, and the factors of each over all the outputs observed
    /// then.
    fn time_factors(&self, subject: &Subject) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let mut times: Vec<f64> = Vec::new();
        let mut factors: Vec<Vec<f64>> = Vec::new();
        for observation in &self.observations(subject)? {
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
        Ok((times, factors))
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
    data: Data,
    times: Vec<f64>,
    bound: f64,
}

impl MmoptResult {
    /// The optimal sampling times, in increasing order.
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The upper bound on the Bayes risk at these times, on average over the subjects: see the
    /// [module documentation](self).
    ///
    /// This is not the risk itself, which [`MmoptProblem::bayes_risk`] estimates.
    pub fn bound(&self) -> f64 {
        self.bound
    }

    /// The candidates with only the observations at the optimal times.
    pub fn data(&self) -> &Data {
        &self.data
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

/// The earliest time that is in only one of two increasing lists.
fn first_difference(a: &[f64], b: &[f64]) -> Option<f64> {
    let same = a.iter().zip(b).take_while(|(a, b)| a == b).count();
    match (a.get(same), b.get(same)) {
        (Some(a), Some(b)) => Some(a.min(*b)),
        (a, b) => a.or(b).copied(),
    }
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

/// Simulate a patient, and return what is left to doubt given the patient's samples: the variance of
/// the quantity or, without one, the probability that the most probable support point is wrong.
///
/// The mean of this is the Bayes risk. It varies less than the cost of the mistakes themselves.
fn simulate_patient(
    observations: &[PredictedObservation],
    weights: &[f64],
    quantity: Option<&[f64]>,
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
    match quantity {
        None => 1.0 - 1.0 / sum,
        Some(quantity) => {
            let posterior = log_posterior.iter().map(|p| (p - max).exp() / sum);
            let terms = posterior.zip(quantity);
            let mean: f64 = terms.clone().map(|(p, g)| p * g).sum();
            terms.map(|(p, g)| p * (g - mean).powi(2)).sum()
        }
    }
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
