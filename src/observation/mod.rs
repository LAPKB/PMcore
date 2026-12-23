//! How measurements depend on a model prediction.
//!
//! Declare one model for each observed output. The same declaration can be
//! passed to either estimation framework. NPAG and NPOD can estimate assay
//! factors. Supply fixed residual coefficients for nonparametric fits.
//!
//! ```
//! use pmcore::prelude::*;
//! use Coefficient::Fixed;
//!
//! let equation = analytical! {
//!     name: "decay", params: [ke, v], states: [central], outputs: [cp],
//!     routes: [bolus(iv) -> central],
//!     structure: one_compartment,
//!     out: |x, _t, y| { y[cp] = x[central] / v; },
//! };
//! let data = Data::new(vec![Subject::builder("p1")
//!     .bolus(0., 100., "iv").observation(1., 4.5, "cp").build()]);
//! let models = ObservationModels::new().add("cp", ObservationModel::Combined {
//!     additive: Fixed(0.2),
//!     proportional: Fixed(0.1),
//! })?;
//! let bounds = ParameterSpace::bounded().add("ke", 0.05, 1.).add("v", 10., 30.);
//! let prior = Theta::sobol_with_seed(&bounds, 16, 42)?;
//! let problem = EstimationProblem::nonparametric(
//!     equation.clone(), data.clone(), prior, models.clone(),
//! )?;
//! let fit = problem.fit_with(NpagConfig::new().progress(false).max_cycles(3))?;
//! assert_eq!(fit.observation_models(), &models);
//!
//! // This builds the declaration only. The parametric solver is separate.
//! let parametric = EstimationProblem::parametric(equation, data)
//!     .parameters([Parameter::log("ke"), Parameter::log("v")])
//!     .observation_models(models)
//!     .build()?;
//! # Ok::<(), anyhow::Error>(())
//! ```

mod assay;
mod residual;
pub use assay::{AssayErrorModel, AssayErrorModels, ErrorModelError, Factor};
pub use residual::{ResidualErrorModel, ResidualErrorModels};

mod compat;
mod normal;

use pharmsol::{prelude::Prediction, Censor, ErrorPoly, OutputLabel, PharmsolError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

/// A known coefficient or a starting value to estimate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Coefficient {
    Fixed(f64),
    Estimate(f64),
}

impl Coefficient {
    pub fn value(self) -> f64 {
        match self {
            Self::Fixed(x) | Self::Estimate(x) => x,
        }
    }

    pub fn is_estimated(self) -> bool {
        matches!(self, Self::Estimate(_))
    }
}

/// How to score one output given its prediction.
///
/// Assay models evaluate the polynomial at the recorded concentration (or
/// censoring limit). Residual models use the prediction and apply the existing
/// residual SD floor of `sqrt(f64::EPSILON)`. Assay SDs must be strictly positive.
/// Only [Self::LogNormal] takes a standard deviation in log units.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ObservationModel {
    /// SD = sqrt(P(y)^2 + lambda^2). An observation's own polynomial wins.
    AssayAdditive {
        poly: ErrorPoly,
        lambda: Coefficient,
    },
    /// SD = gamma * P(y). An observation's own polynomial wins.
    AssayProportional { poly: ErrorPoly, gamma: Coefficient },
    /// Normal error with a constant positive standard deviation.
    Constant { sd: Coefficient },
    /// SD = fraction * abs(prediction).
    Proportional { fraction: Coefficient },
    /// Independent errors with variance `a² + (b f)²` at prediction `f`.
    Combined {
        additive: Coefficient,
        proportional: Coefficient,
    },
    /// Correlation between two error components of the same measurement.
    /// The variance is `a² + 2 ρ a b f + (b f)²`, with `a, b > 0` and `-1 < ρ < 1`.
    CorrelatedCombined {
        additive: Coefficient,
        proportional: Coefficient,
        correlation: Coefficient,
    },
    /// Both inputs are on the original scale. The prediction is the median.
    LogNormal { log_sd: Coefficient },
    /// Simulate this output and exclude it from the likelihood.
    PredictOnly,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ObservationError {
    #[error("duplicate observation model for output '{0}'")]
    DuplicateOutput(OutputLabel),
    #[error(
        "no observation model for output '{0}'. Add a model or use ObservationModel::PredictOnly"
    )]
    MissingModel(OutputLabel),
    #[error("invalid observation model coefficients for {0}")]
    InvalidCoefficient(&'static str),
    #[error("expected a positive finite standard deviation, got {0}")]
    InvalidScale(f64),
    #[error("nonfinite observation for output '{0}'")]
    InvalidObservation(OutputLabel),
    #[error("prediction outside the observation model domain or invalid score for output '{0}'")]
    InvalidPrediction(OutputLabel),
    #[error("a particle observation needs at least one prediction")]
    EmptyCloud,
    #[error("expected one parameter row per subject ({subjects}), got {rows}")]
    Shape { subjects: usize, rows: usize },
    #[error(transparent)]
    Simulation(#[from] PharmsolError),
}

type Result<T> = std::result::Result<T, ObservationError>;

pub(crate) fn validate_output_labels<'a>(
    eq: &impl pharmsol::Equation,
    labels: impl IntoIterator<Item = &'a OutputLabel>,
) -> Result<()> {
    for label in labels {
        if let Some(metadata) = eq.metadata() {
            if metadata.output_for_label(label.as_str()).is_none() {
                return Err(
                    PharmsolError::unknown_output_label(label, &metadata.output_labels()).into(),
                );
            }
        } else if !label.index().is_some_and(|slot| slot < eq.nouteqs()) {
            return Err(PharmsolError::unknown_output_label(label, &[]).into());
        }
    }
    Ok(())
}

impl ObservationModel {
    pub(crate) fn assay_factor(&self) -> Option<Coefficient> {
        match *self {
            Self::AssayAdditive { lambda, .. } => Some(lambda),
            Self::AssayProportional { gamma, .. } => Some(gamma),
            _ => None,
        }
    }

    // Only the two assay factors have an update rule in the current NP fitters.
    pub(crate) fn estimates_residual(&self) -> bool {
        match *self {
            Self::Constant { sd }
            | Self::LogNormal { log_sd: sd }
            | Self::Proportional { fraction: sd } => sd.is_estimated(),
            Self::Combined {
                additive,
                proportional,
            } => additive.is_estimated() || proportional.is_estimated(),
            Self::CorrelatedCombined {
                additive,
                proportional,
                correlation,
            } => {
                additive.is_estimated() || proportional.is_estimated() || correlation.is_estimated()
            }
            Self::AssayAdditive { .. } | Self::AssayProportional { .. } | Self::PredictOnly => {
                false
            }
        }
    }

    fn check(&self) -> Result<()> {
        use ObservationModel::*;
        let valid_poly = |p: ErrorPoly| {
            let (a, b, c, d) = p.coefficients();
            [a, b, c, d].iter().all(|v| v.is_finite())
        };
        let positive = |p: Coefficient| p.value().is_finite() && p.value() > 0.;
        let nonnegative = |p: Coefficient| p.value().is_finite() && p.value() >= 0.;
        let (valid, name) = match *self {
            AssayAdditive { poly, lambda } => {
                (valid_poly(poly) && nonnegative(lambda), "additive assay")
            }
            AssayProportional { poly, gamma } => {
                (valid_poly(poly) && positive(gamma), "proportional assay")
            }
            Constant { sd } => (positive(sd), "constant SD"),
            Proportional { fraction } => (positive(fraction), "proportional SD"),
            Combined {
                additive: a,
                proportional: b,
            } => (
                nonnegative(a) && nonnegative(b) && (positive(a) || positive(b)),
                "combined SD",
            ),
            CorrelatedCombined {
                additive: a,
                proportional: b,
                correlation: r,
            } => (
                positive(a) && positive(b) && r.value().abs() < 1.,
                "correlated SD",
            ),
            LogNormal { log_sd } => (positive(log_sd), "log SD"),
            PredictOnly => return Ok(()),
        };
        if !valid {
            return Err(ObservationError::InvalidCoefficient(name));
        }
        Ok(())
    }

    // Only the current values affect a conditional score, regardless of
    // whether the estimator may vary them at its next step.
    fn hash_policy(&self, h: &mut impl Hasher) {
        use ObservationModel::*;
        std::mem::discriminant(self).hash(h);
        match *self {
            AssayAdditive { poly, lambda: p } | AssayProportional { poly, gamma: p } => {
                let (a, b, c, d) = poly.coefficients();
                [a, b, c, d, p.value()].map(f64::to_bits).hash(h);
            }
            Constant { sd } | Proportional { fraction: sd } | LogNormal { log_sd: sd } => {
                sd.value().to_bits().hash(h)
            }
            Combined {
                additive: a,
                proportional: b,
            } => [a.value(), b.value()].map(f64::to_bits).hash(h),
            CorrelatedCombined {
                additive: a,
                proportional: b,
                correlation: r,
            } => [a.value(), b.value(), r.value()].map(f64::to_bits).hash(h),
            PredictOnly => {}
        }
    }

    /// The standard deviation used when scoring this record. A missing
    /// measurement or an explicitly excluded output has no associated score.
    pub fn sigma(&self, row: &Prediction) -> Result<Option<f64>> {
        self.check()?;
        let Some(y) = row.observation() else {
            return Ok(None);
        };
        if matches!(self, Self::PredictOnly) {
            return Ok(None);
        }
        self.validate_values(row, y)?;
        self.scale(row, y, row.prediction()).map(Some)
    }

    #[inline]
    fn validate_values(&self, row: &Prediction, y: f64) -> Result<()> {
        if !y.is_finite() {
            return Err(ObservationError::InvalidObservation(row.outeq().clone()));
        }
        let f = row.prediction();
        if !f.is_finite() || (matches!(self, Self::LogNormal { .. }) && f <= 0.) {
            return Err(ObservationError::InvalidPrediction(row.outeq().clone()));
        }
        Ok(())
    }

    // A row override takes precedence over the output's default coefficients.
    // Use this same expression for the fitted likelihood and frozen regional SDs.
    #[inline]
    fn assay_scale(&self, record: Option<ErrorPoly>, y: f64) -> Option<f64> {
        let polynomial = |poly| {
            let (a, b, c, d) = record.unwrap_or(poly).coefficients();
            a + b * y + c * y.powi(2) + d * y.powi(3)
        };
        match *self {
            Self::AssayAdditive { poly, lambda } => {
                let (p, l) = (polynomial(poly), lambda.value());
                let variance = p * p + l * l;
                // Preserve rounding for ordinary assays. Squaring can lose a
                // representable SD at either end of the floating-point range.
                Some(if variance.is_normal() {
                    variance.sqrt()
                } else {
                    p.hypot(l)
                })
            }
            Self::AssayProportional { poly, gamma } => Some(polynomial(poly) * gamma.value()),
            _ => None,
        }
    }

    #[inline]
    fn residual_scale(&self, f: f64) -> f64 {
        use ObservationModel::*;
        match *self {
            Constant { sd } | LogNormal { log_sd: sd } => sd.value(),
            Proportional { fraction } => fraction.value() * f.abs(),
            Combined {
                additive,
                proportional,
            } => {
                let (a, b) = (additive.value(), proportional.value());
                let variance = a.powi(2) + b.powi(2) * f.powi(2);
                if variance.is_finite() {
                    variance.sqrt()
                } else {
                    a.hypot(b * f)
                }
            }
            CorrelatedCombined {
                additive,
                proportional,
                correlation,
            } => {
                let (a, b, r) = (
                    additive.value(),
                    proportional.value() * f,
                    correlation.value(),
                );
                (a + r * b).hypot((1. - r * r).sqrt() * b)
            }
            AssayAdditive { .. } | AssayProportional { .. } | PredictOnly => unreachable!(),
        }
    }

    #[inline(always)]
    fn scale(&self, row: &Prediction, y: f64, f: f64) -> Result<f64> {
        if let Some(sd) = self.assay_scale(row.errorpoly(), y) {
            if !sd.is_finite() || sd <= 0. {
                return Err(ObservationError::InvalidScale(sd));
            }
            return Ok(sd);
        }
        let sd = self.residual_scale(f);
        if !sd.is_finite() {
            return Err(ObservationError::InvalidScale(sd));
        }
        Ok(sd.max(f64::EPSILON.sqrt()))
    }

    // A prediction report evaluates variance at a summary prediction on
    // the original scale. Scoring an assay instead uses the observed value.
    pub(crate) fn prediction_variance(&self, row: &Prediction, value: f64) -> Option<f64> {
        if matches!(self, Self::PredictOnly) || !value.is_finite() {
            return None;
        }
        let variance = self.scale(row, value, value).ok()?.powi(2);
        let variance = if matches!(self, Self::LogNormal { .. }) {
            if value <= 0. {
                return None;
            }
            value.powi(2) * variance.exp() * variance.exp_m1()
        } else {
            variance
        };
        variance.is_finite().then_some(variance)
    }

    /// Natural log density for a measurement, or log tail probability for a limit.
    pub fn log_likelihood(&self, row: &Prediction) -> Result<f64> {
        self.check()?;
        self.score(row)
    }

    #[inline(always)]
    pub(crate) fn score(&self, row: &Prediction) -> Result<f64> {
        let Some(y) = row.observation() else {
            return Ok(0.);
        };
        if matches!(self, Self::PredictOnly) {
            return Ok(0.);
        }
        self.validate_values(row, y)?;
        let f = row.prediction();
        let sd = self.scale(row, y, row.prediction())?;
        let censor = row.censoring();
        let ll = if matches!(self, Self::LogNormal { .. }) {
            if y <= 0. {
                return Ok(if censor == Censor::ALOQ {
                    0.
                } else {
                    f64::NEG_INFINITY
                });
            }
            // Only densities change units. Tail probabilities have no Jacobian.
            let log_y = y.ln();
            let jacobian = if censor == Censor::None { log_y } else { 0. };
            normal::score(log_y, f.ln(), sd, censor) - jacobian
        } else if censor == Censor::None
            && matches!(
                self,
                Self::AssayAdditive { .. } | Self::AssayProportional { .. }
            )
        {
            normal::assay_density(y, f, sd)
        } else {
            normal::score(y, f, sd, censor)
        };
        if ll.is_finite() || ll == f64::NEG_INFINITY {
            Ok(ll)
        } else {
            Err(ObservationError::InvalidPrediction(row.outeq().clone()))
        }
    }
}

/// Observation models keyed by exact output labels. Omitting an observed
/// output is an error. Use [ObservationModel::PredictOnly] to exclude one.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(transparent)]
pub struct ObservationModels {
    models: BTreeMap<OutputLabel, ObservationModel>,
    #[serde(skip)]
    pub(crate) policy_key: u64,
    // Built only for the old assay getter, file format or regional engine.
    #[serde(skip)]
    assays: std::sync::OnceLock<AssayErrorModels>,
}

impl PartialEq for ObservationModels {
    fn eq(&self, other: &Self) -> bool {
        self.models == other.models
    }
}

// Read entries one at a time so a duplicated label cannot silently replace
// a model. Loading and building a model enforce the same invariants.
impl<'de> Deserialize<'de> for ObservationModels {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Models;
        impl<'de> serde::de::Visitor<'de> for Models {
            type Value = ObservationModels;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("one observation model per output label")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut models = ObservationModels::new();
                while let Some((label, model)) = map.next_entry::<String, ObservationModel>()? {
                    models = models.add(label, model).map_err(serde::de::Error::custom)?;
                }
                Ok(models)
            }
        }
        deserializer.deserialize_map(Models)
    }
}

impl ObservationModels {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(mut self, label: impl ToString, model: ObservationModel) -> Result<Self> {
        let key = OutputLabel::new(label);
        model.check()?;
        if self.models.insert(key.clone(), model).is_some() {
            return Err(ObservationError::DuplicateOutput(key));
        }
        self.refresh();
        Ok(self)
    }

    fn refresh(&mut self) {
        self.assays.take();
        // Compute this once when the immutable set changes, never per particle.
        let mut hash = DefaultHasher::new();
        "pmcore::observation".hash(&mut hash);
        for (label, model) in &self.models {
            label.hash(&mut hash);
            model.hash_policy(&mut hash);
        }
        self.policy_key = hash.finish();
    }

    pub fn get(&self, label: &str) -> Option<&ObservationModel> {
        self.models.get(label)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&OutputLabel, &ObservationModel)> {
        self.models.iter()
    }

    pub(crate) fn is_fitted(&self, label: &str) -> bool {
        matches!(self.get(label), Some(m) if *m != ObservationModel::PredictOnly)
    }

    pub(crate) fn with_factor(&self, label: &str, value: f64) -> Result<Self> {
        let mut next = self.clone();
        let model = next
            .models
            .get_mut(label)
            .ok_or_else(|| ObservationError::MissingModel(OutputLabel::new(label)))?;
        match model {
            ObservationModel::AssayAdditive { lambda, .. }
            | ObservationModel::AssayProportional { gamma: lambda, .. }
                if lambda.is_estimated() =>
            {
                *lambda = Coefficient::Estimate(value)
            }
            _ => {
                return Err(ObservationError::InvalidCoefficient(
                    "estimated assay factor",
                ))
            }
        }
        model.check()?;
        next.refresh();
        Ok(next)
    }

    /// Check coefficients and output declarations without running a simulation.
    /// A missing model for an observed output is detected when scoring its record.
    pub fn validate(&self, eq: &impl pharmsol::Equation) -> Result<()> {
        self.check()?;
        validate_output_labels(eq, self.models.keys())
    }

    #[inline]
    pub(crate) fn for_row(&self, row: &Prediction) -> Result<&ObservationModel> {
        self.models
            .get(row.outeq())
            .ok_or_else(|| ObservationError::MissingModel(row.outeq().clone()))
    }

    /// Score a deterministic trajectory. For particles, use the filtering
    /// interface in [crate::likelihood] at each observation instead.
    pub fn log_likelihood(&self, predictions: &[Prediction]) -> Result<f64> {
        self.check()?;
        self.score_trajectory(predictions)
    }

    fn check(&self) -> Result<()> {
        self.models.values().try_for_each(ObservationModel::check)
    }

    pub(crate) fn score_trajectory(&self, predictions: &[Prediction]) -> Result<f64> {
        let mut total = 0.;
        let mut current = None;
        for row in predictions {
            if row.observation().is_none() {
                continue;
            }
            // Reuse a label lookup across consecutive observations of an output.
            let model = match current {
                Some((label, model)) if row.outeq() == label => model,
                _ => {
                    let model = self.for_row(row)?;
                    current = Some((row.outeq(), model));
                    model
                }
            };
            total += model.score(row)?;
        }
        Ok(total)
    }
}
