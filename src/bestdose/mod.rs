//! # BestDose: dose forecasting and optimization
//!
//! BestDose finds dosing regimens that hit target drug concentrations or AUC
//! values for a given distribution over model parameters.
//!
//! The distribution is supplied by the caller as support points
//! ([`Theta`](crate::estimation::nonparametric::Theta)) and probability
//! [`Weights`](crate::estimation::nonparametric::Weights). It typically comes from a
//! population fit, optionally
//! updated to a patient-specific posterior with the NPMAP or NCNPAG algorithms. NPMAP updates
//! the probabilities of the population's support points. NCNPAG also moves the points, but
//! ignores their population weights.
//!
//! The two give the patient's probabilities in different places. With NPMAP, they are in
//! `result.posterior()?.subject_weights(0)`, as `result.weights()` is still the population's.
//! With NCNPAG, `result.weights()` is already the patient's posterior.
//!
//! # Flow
//!
//! ```rust,no_run,ignore
//! use pmcore::bestdose::{BestDoseProblem, BestDoseOptions, DoseRange, Target};
//! use pmcore::prelude::*;
//!
//! # fn example(eq: pharmsol::prelude::ODE, pop_data: pharmsol::prelude::Data,
//! #            prior_theta: pmcore::estimation::nonparametric::Theta,
//! #            ems: pharmsol::prelude::AssayErrorModels,
//! #            past_data: Option<pharmsol::prelude::Subject>,
//! #            target: pharmsol::prelude::Subject) -> anyhow::Result<()> {
//! // 1. Fit the population model with any algorithm.
//! let fit = EstimationProblem::nonparametric(eq.clone(), pop_data, prior_theta, ems.clone())?
//!     .fit_with(NPAG::default())?;
//!
//! // 2. Choose the distribution: patient-specific posterior (past data) or population.
//! let (theta, weights) = match past_data {
//!     Some(past) => {
//!         let post = EstimationProblem::nonparametric(
//!                 eq.clone(), data::Data::new(vec![past]), &fit, fit.error_models().clone())?
//!             .fit_with(NPMAP::new())?;
//!         let weights = post.posterior()?.subject_weights(0).expect("there is one patient");
//!         (post.theta().clone(), weights)
//!     }
//!     None => (fit.theta().clone(), fit.weights().clone()),
//! };
//!
//! // 3. Optimize doses.
//! let problem = BestDoseProblem::new(eq, theta, weights)?;
//! let result = problem.optimize(
//!     target,
//!     Target::Concentration,
//!     DoseRange::new(0.0, 300.0),
//!     0.5, // bias λ: 0 = personalized, 1 = population-typical
//!     BestDoseOptions::default(),
//! )?;
//!
//! let optimal_subject = result.subject();
//! let cost = result.cost();
//! # Ok(())
//! # }
//! ```
//!
//! # Cost function
//!
//! `optimize` minimizes, over the optimizable doses, a hybrid objective computed
//! from the single distribution `(theta, weights)`:
//!
//! ```text
//! Cost = (1-λ) × Variance + λ × Bias²
//! Variance = Σᵢ wᵢ Σⱼ (targetⱼ − pred[i,j])²      (expected squared error)
//! Bias²    = Σⱼ (targetⱼ − Σᵢ wᵢ pred[i,j])²       (error of the weighted mean)
//! ```

pub mod cost;
mod optimization;
pub mod predictions;
mod types;

pub use types::{Achievement, BestDoseOptions, BestDoseProblem, BestDoseResult, DoseRange, Target};
