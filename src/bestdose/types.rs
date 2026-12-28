//! Core data types for the BestDose algorithm
//!
//! - [`BestDoseProblem`]: a dose-optimization problem over a parameter distribution.
//! - [`BestDoseOptions`]: optional forecasting settings.
//! - [`BestDoseResult`]: the optimal dosing subject and its cost.
//! - [`Target`]: concentration or AUC target.
//! - [`DoseRange`]: dose constraint specification.

use anyhow::Context;

use crate::estimation::nonparametric::{Prior, Theta, Weights};
use crate::estimation::problem::match_prior_to_model;
use crate::model::{EquationMetadataSource, Model};
use pharmsol::prelude::*;
use pharmsol::Equation;
use serde::{Deserialize, Serialize};

/// Target type for dose optimization.
///
/// Specifies whether the optimization targets drug concentrations at specific
/// times or Area Under the Curve (AUC) values.
///
/// # AUC Calculation Methods
///
/// - [`Target::AUCFromZero`]: integrates from time 0 to the observation time.
/// - [`Target::AUCFromLastDose`]: integrates from the most recent dose before
///   each observation to the observation time (e.g. steady-state AUCτ).
///
/// Both AUC methods use the trapezoidal rule on a dense time grid controlled by
/// [`BestDoseOptions::prediction_interval`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Target {
    /// Target concentrations at observation times.
    ///
    /// The optimizer finds doses to achieve specified concentration values at
    /// the observation times in the target subject.
    Concentration,

    /// Target cumulative AUC values from time 0.
    ///
    /// The optimizer finds doses to achieve specified cumulative AUC values
    /// calculated from the beginning of the dosing regimen (time 0).
    AUCFromZero,

    /// Target interval AUC values from the last dose to each observation.
    ///
    /// For each observation at time `t`, finds the most recent bolus/infusion
    /// before `t` and integrates from that dose time to `t`. If no dose exists
    /// before `t`, integrates from time 0.
    AUCFromLastDose,
}

/// Allowable dose range for optimization.
///
/// Doses outside `[min, max]` are penalized by the cost function, constraining
/// the optimizer to search within the range. The default range is
/// `[0.0, f64::MAX]` (effectively unbounded).
#[derive(Debug, Clone)]
pub struct DoseRange {
    pub(crate) min: f64,
    pub(crate) max: f64,
}

impl DoseRange {
    pub fn new(min: f64, max: f64) -> Self {
        DoseRange { min, max }
    }

    pub fn min(&self) -> f64 {
        self.min
    }

    pub fn max(&self) -> f64 {
        self.max
    }
}

impl Default for DoseRange {
    fn default() -> Self {
        DoseRange {
            min: 0.0,
            max: f64::MAX,
        }
    }
}

/// Optional forecasting settings for [`BestDoseProblem::optimize`].
///
/// Constructed with [`Default`] and overridden field-by-field, e.g.
/// `BestDoseOptions { prediction_interval: 0.1 }`.
#[derive(Debug, Clone)]
pub struct BestDoseOptions {
    /// Spacing of the dense grid used for AUC integration, in the model's time
    /// units (the same units as observation times and dose times).
    ///
    /// Smaller values give more accurate trapezoidal AUC at higher cost. Only
    /// used for the AUC targets; ignored for [`Target::Concentration`].
    pub prediction_interval: f64,
}

impl Default for BestDoseOptions {
    fn default() -> Self {
        Self {
            prediction_interval: 0.1,
        }
    }
}

/// A dose-optimization problem over a parameter distribution.
///
/// A `BestDoseProblem` pairs a model with a distribution over its parameters: a
/// [`Prior`] with weights. The distribution is supplied by the caller: it may be
/// a population fit, or a patient-specific posterior computed with NPMAP or
/// NCNPAG from past data.
///
/// Call [`optimize`](Self::optimize) to solve for the doses that best hit a
/// target profile.
///
/// # Example
/// ```no_run
/// use pmcore::bestdose::{BestDoseOptions, BestDoseProblem, DoseRange, Target};
/// use pmcore::prelude::*;
///
/// # fn run(eq: ODE, parameters: ParameterSpace<BoundedParameter>, target: Subject) -> Result<()> {
/// let population = Prior::from_file("theta.csv", &parameters)?;
/// let problem = BestDoseProblem::new(eq, population)?;
/// let result = problem.optimize(
///     target,
///     Target::Concentration,
///     DoseRange::new(0.0, 300.0),
///     0.5,
///     BestDoseOptions::default(),
/// )?;
/// let optimal_subject = result.subject();
/// let cost = result.cost();
/// # Ok(())
/// # }
/// ```
///
/// # Doses for one patient
///
/// After [`NPMAP`](crate::estimation::NPMAP), a reference to the result is **not** the
/// patient's distribution. It converts into the weights of the result, and those are still the
/// prior, so the doses would be for the population. Nothing fails if they are mixed up. Pair the
/// support points with the patient's own probabilities instead:
///
/// ```no_run
/// use pmcore::bestdose::BestDoseProblem;
/// use pmcore::prelude::*;
///
/// # fn run(eq: ODE, population: Prior, patient: Data, error_models: AssayErrorModels) -> Result<()> {
/// let result = EstimationProblem::nonparametric(eq.clone(), patient, population, error_models)?
///     .fit_with(NPMAP::new())?;
/// let weights = result
///     .posterior()?
///     .subject_weights(0)
///     .expect("there is one patient");
/// let problem = BestDoseProblem::new(eq, Prior::new(result.theta().clone(), weights)?)?;
/// # let _ = problem; Ok(())
/// # }
/// ```
///
/// An [`NCNPAG`](crate::estimation::NCNPAG) fit of a single patient is different: its weights
/// are already the patient's posterior, so `&result` is right.
#[derive(Clone)]
pub struct BestDoseProblem<E: Equation> {
    pub(crate) eq: E,
    pub(crate) theta: Theta,
    pub(crate) weights: Weights,
}

impl<E: Equation + EquationMetadataSource> BestDoseProblem<E> {
    /// Creates a dose-optimization problem from a model and a parameter
    /// distribution.
    ///
    /// The `prior` is anything that converts into a [`Prior`] with weights:
    ///
    /// - [`Prior::new`] pairs support points with weights, such as a patient's posterior.
    /// - [`Prior::from_file`] reads both from a file.
    /// - A reference to a fit gives the distribution of the population. After NPMAP that is
    ///   still the prior, and not the patient's posterior: see
    ///   [Doses for one patient](Self#doses-for-one-patient).
    ///
    /// The parameters of the prior are matched to those of the model by name, and put in the
    /// order of the model.
    ///
    /// Fails if the prior has no weights: for support points that are equally likely, use
    /// [`Prior::uniform`]. Also fails if its parameters are not those of the model, if it has no
    /// support points, or if one has a value that is not finite.
    pub fn new(eq: E, prior: impl Into<Prior>) -> anyhow::Result<Self> {
        let model = Model::builder(eq);
        let prior = match_prior_to_model(&model, prior.into())?;
        let weights = prior.weights().cloned().context(
            "BestDose needs a prior with weights, but was given only support points. \
             Use `Prior::new` to add weights, or `Prior::uniform` if the points are equally likely",
        )?;
        Ok(Self {
            eq: model.build()?.equation,
            theta: prior.theta().clone(),
            weights,
        })
    }
}

impl<E: Equation> BestDoseProblem<E> {
    /// Solves for the optimal doses that hit `target`.
    ///
    /// Doses in the `target` subject with amount `0.0` are optimized; non-zero
    /// doses stay fixed. `bias` (λ ∈ [0, 1]) trades off minimizing the expected
    /// squared error over the distribution (λ = 0) against minimizing the error
    /// of the weighted-mean prediction (λ = 1).
    ///
    /// Returns the optimal dosing [`Subject`] and its cost. Predictions can be
    /// generated afterwards by simulating the returned subject.
    pub fn optimize(
        &self,
        target: Subject,
        target_type: Target,
        dose_range: DoseRange,
        bias: f64,
        options: BestDoseOptions,
    ) -> anyhow::Result<BestDoseResult> {
        let objective = BestDoseObjective {
            eq: self.eq.clone(),
            theta: self.theta.clone(),
            weights: self.weights.clone(),
            target,
            target_type,
            doserange: dose_range,
            bias_weight: bias,
            prediction_interval: options.prediction_interval,
        };
        crate::bestdose::optimization::optimize(&objective)
    }

    /// The support points of the distribution, with the parameters in the order of the model.
    pub fn theta(&self) -> &Theta {
        &self.theta
    }

    /// The probability weights of the distribution.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }
}

/// Internal objective assembled by [`BestDoseProblem::optimize`]. Holds
/// everything the Nelder-Mead cost function needs to evaluate a candidate dose
/// regimen.
#[derive(Clone)]
pub(crate) struct BestDoseObjective<E: Equation> {
    pub(crate) eq: E,
    pub(crate) theta: Theta,
    pub(crate) weights: Weights,
    pub(crate) target: Subject,
    pub(crate) target_type: Target,
    pub(crate) doserange: DoseRange,
    pub(crate) bias_weight: f64,
    pub(crate) prediction_interval: f64,
}

/// How well the optimal doses hit a single target observation.
///
/// `achieved` is the expected value under the distribution (the weighted mean
/// prediction across support points) — a concentration for
/// [`Target::Concentration`] or an AUC for the AUC targets.
#[derive(Debug, Clone)]
pub struct Achievement {
    /// Observation time.
    pub time: f64,
    /// Output label of the observation.
    pub outeq: OutputLabel,
    /// The requested target value at this observation.
    pub target: f64,
    /// The expected achieved value at the optimal doses.
    pub achieved: f64,
}

/// Result of a BestDose optimization: the optimal dosing subject, its cost, and
/// how well each target was achieved.
#[derive(Debug, Clone)]
pub struct BestDoseResult {
    pub(crate) subject: Subject,
    pub(crate) cost: f64,
    pub(crate) achievements: Vec<Achievement>,
}

impl BestDoseResult {
    /// The subject with optimal dose amounts substituted in.
    pub fn subject(&self) -> &Subject {
        &self.subject
    }

    /// The final cost function value (lower is better).
    pub fn cost(&self) -> f64 {
        self.cost
    }

    /// Per-observation targets and their expected achieved values at the optimal
    /// doses, in observation order.
    pub fn achievements(&self) -> &[Achievement] {
        &self.achievements
    }

    /// The optimal dose amounts, in the order they appear in the subject.
    pub fn doses(&self) -> Vec<f64> {
        self.subject
            .iter()
            .flat_map(|occ| {
                occ.events()
                    .iter()
                    .filter_map(|event| match event {
                        Event::Bolus(bolus) => Some(bolus.amount()),
                        Event::Infusion(infusion) => Some(infusion.amount()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }
}
