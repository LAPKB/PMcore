use crate::observation::{ObservationModel, ObservationModels};
use anyhow::{anyhow, Result};
use pharmsol::{Data, Equation, Event};
use std::collections::{BTreeSet, HashSet};

use crate::estimation::nonparametric::Theta;
use crate::model::parameter_space::{BoundedParameter, ParameterSpace, UnboundedParameter};
use crate::model::{EquationMetadataSource, Model, ModelBuilder};

pub trait Framework {
    type ErrorModels;
    /// The prior that seeds the algorithm.
    ///
    /// For the non-parametric framework this is a [`Theta`] (a discrete prior
    /// distribution that also carries the parameter space). For the parametric
    /// framework it is the [`ParameterSpace`] of unbounded parameters.
    type Prior;
}

#[derive(Debug, Clone, Copy)]
pub struct Parametric;

impl Framework for Parametric {
    type ErrorModels = ObservationModels;
    type Prior = ParameterSpace<UnboundedParameter>;
}

#[derive(Debug, Clone, Copy)]
pub struct NonParametric;

impl Framework for NonParametric {
    type ErrorModels = ObservationModels;
    type Prior = Theta;
}

#[derive(Debug, Clone)]
pub struct EstimationProblem<E: Equation, F: Framework> {
    pub(crate) model: Model<E>,
    pub(crate) data: Data,
    pub(crate) error_models: F::ErrorModels,
    /// The prior that seeds the algorithm.
    ///
    /// For the non-parametric framework this is the prior [`Theta`], which also
    /// carries the parameter space. The parameter space is therefore not stored
    /// separately.
    pub(crate) prior: F::Prior,
}

impl<E: Equation, F: Framework<ErrorModels = ObservationModels>> EstimationProblem<E, F> {
    /// The observation model declared for each output.
    pub fn observation_models(&self) -> &ObservationModels {
        &self.error_models
    }
}

impl<E: Equation + EquationMetadataSource> EstimationProblem<E, NonParametric> {
    /// Creates a non-parametric estimation problem.
    ///
    /// The `prior` is a [`Theta`] holding the prior distribution (the initial
    /// set of support points) together with the [`ParameterSpace`] it was built
    /// from. The parameter space is taken directly from the prior, so there is
    /// no separate parameter-declaration step.
    ///
    /// Pass [ObservationModels] or an existing [crate::observation::AssayErrorModels].
    /// NPAG and NPOD can estimate assay factors. Residual coefficients must
    /// be fixed. CNPO requires fixed assay models for all fitted outputs.
    pub fn nonparametric(
        equation: E,
        data: Data,
        prior: Theta,
        error_models: impl Into<ObservationModels>,
    ) -> Result<Self> {
        let model_builder = Model::builder(equation);

        validate_nonparametric_parameters(&model_builder, prior.parameters())?;

        let model = model_builder.build()?;

        let error_models = error_models.into();
        validate_observations(&model, &data, &error_models)?;
        for (label, observation) in error_models.iter() {
            if observation.estimates_residual() {
                anyhow::bail!("nonparametric estimation requires fixed residual coefficients for output '{label}'");
            }
        }

        Ok(EstimationProblem {
            model,
            data,
            error_models,
            prior,
        })
    }
}

impl<E: Equation, F: Framework> EstimationProblem<E, F> {
    /// The model equation.
    pub fn equation(&self) -> &E {
        &self.model.equation
    }

    /// The data to fit.
    pub fn data(&self) -> &Data {
        &self.data
    }

    /// The error models.
    pub fn error_models(&self) -> &F::ErrorModels {
        &self.error_models
    }

    /// The prior that seeds the algorithm: a [`Theta`] in the non-parametric framework.
    pub fn prior(&self) -> &F::Prior {
        &self.prior
    }
}

impl<E: Equation> EstimationProblem<E, Parametric> {
    /// Begins building a parametric estimation problem.
    pub fn parametric(equation: E, data: Data) -> ParametricBuilder<E> {
        ParametricBuilder {
            model: Model::builder(equation),
            data,
            parameters: ParameterSpace::<UnboundedParameter>::new(),
            error_models: Vec::new(),
        }
    }

    /// Returns the parameter space defined for this problem.
    pub fn parameters(&self) -> &ParameterSpace<UnboundedParameter> {
        &self.prior
    }
}

impl<E: Equation> EstimationProblem<E, NonParametric> {
    /// Returns the parameter space carried by the prior [`Theta`].
    pub fn parameters(&self) -> &ParameterSpace<BoundedParameter> {
        self.prior.parameters()
    }
}

pub struct ParametricBuilder<E: Equation> {
    model: ModelBuilder<E>,
    data: Data,
    parameters: ParameterSpace<UnboundedParameter>,
    error_models: Vec<(String, ObservationModel)>,
}

impl<E: Equation> ParametricBuilder<E> {
    pub fn parameter(mut self, parameter: impl Into<UnboundedParameter>) -> Self {
        self.parameters.push(parameter.into());
        self
    }

    pub fn parameters<P, I>(mut self, parameters: I) -> Self
    where
        P: Into<UnboundedParameter>,
        I: IntoIterator<Item = P>,
    {
        for param in parameters {
            self.parameters.push(param.into());
        }
        self
    }

    /// Declare an output, accepting either a common model or a legacy residual model.
    pub fn error_model(
        mut self,
        name: impl Into<String>,
        model: impl Into<ObservationModel>,
    ) -> Self {
        self.error_models.push((name.into(), model.into()));
        self
    }

    /// Add the same declarations used by a nonparametric problem. Duplicate
    /// output names are rejected at build time, including across calls.
    pub fn observation_models(mut self, models: ObservationModels) -> Self {
        self.error_models.extend(
            models
                .iter()
                .map(|(name, model)| (name.to_string(), *model)),
        );
        self
    }
}

impl<E: Equation + EquationMetadataSource> ParametricBuilder<E> {
    pub fn build(self) -> Result<EstimationProblem<E, Parametric>> {
        validate_parametric_parameters(&self.model, &self.parameters)?;
        if self.error_models.is_empty() {
            anyhow::bail!("at least one residual error model is required");
        }
        let model = self.model.build()?;
        let mut error_models = ObservationModels::new();
        for (name, observation) in self.error_models {
            error_models = error_models.add(name, observation)?;
        }
        validate_observations(&model, &self.data, &error_models)?;

        Ok(EstimationProblem {
            model,
            data: self.data,
            error_models,
            prior: self.parameters,
        })
    }
}

fn validate_nonparametric_parameters<E: Equation + EquationMetadataSource>(
    model: &ModelBuilder<E>,
    parameters: &ParameterSpace<BoundedParameter>,
) -> Result<()> {
    if parameters.is_empty() {
        anyhow::bail!("at least one parameter is required for non-parametric models");
    }

    for parameter in parameters.iter() {
        if !parameter.lower.is_finite() || !parameter.upper.is_finite() {
            anyhow::bail!(
                "invalid bounds for parameter '{}': bounds must be finite numbers",
                parameter.name
            );
        }

        if parameter.lower >= parameter.upper {
            anyhow::bail!(
                "invalid bounds for parameter '{}': lower bound ({}) must be strictly less than upper bound ({})",
                parameter.name,
                parameter.lower,
                parameter.upper
            );
        }
    }

    let names: Vec<String> = parameters
        .iter()
        .map(|parameter| parameter.name.clone())
        .collect();
    validate_parameter_declarations(model, &names)
}

fn validate_parametric_parameters<E: Equation + EquationMetadataSource>(
    model: &ModelBuilder<E>,
    parameters: &ParameterSpace<UnboundedParameter>,
) -> Result<()> {
    if parameters.is_empty() {
        anyhow::bail!("at least one parameter is required for parametric models");
    }

    let names: Vec<String> = parameters
        .iter()
        .map(|parameter| parameter.name.clone())
        .collect();
    validate_parameter_declarations(model, &names)
}

fn validate_parameter_declarations<E: Equation + EquationMetadataSource>(
    model: &ModelBuilder<E>,
    provided_names: &[String],
) -> Result<()> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut duplicates: Vec<String> = Vec::new();
    for name in provided_names {
        if !seen.insert(name.as_str()) {
            duplicates.push(name.clone());
        }
    }

    if !duplicates.is_empty() {
        duplicates.sort();
        duplicates.dedup();
        anyhow::bail!(
            "duplicate parameter declarations found: {}",
            duplicates.join(", ")
        );
    }

    let declared = model.parameter_names();

    let unknown: Vec<String> = provided_names
        .iter()
        .filter(|name| model.parameter_index(name).is_none())
        .cloned()
        .collect();
    if !unknown.is_empty() {
        anyhow::bail!(
            "unknown parameter name(s): {}. Valid parameters are: {}",
            unknown.join(", "),
            declared.join(", ")
        );
    }

    let provided: HashSet<&str> = provided_names.iter().map(|name| name.as_str()).collect();
    let missing: Vec<String> = declared
        .iter()
        .filter(|name| !provided.contains(name.as_str()))
        .cloned()
        .collect();

    if !missing.is_empty() {
        anyhow::bail!("missing parameter declaration(s): {}", missing.join(", "));
    }

    Ok(())
}

fn validate_observations<E: Equation + EquationMetadataSource>(
    model: &Model<E>,
    data: &Data,
    error_models: &ObservationModels,
) -> Result<()> {
    // Every error model must be keyed by one of the model's declared outputs.
    error_models
        .validate(&model.equation)
        .map_err(|e| anyhow!("invalid observation model: {e}"))?;

    // Collect the output labels that appear in the data, resolving each one the
    // same way the simulator does (exact output name).
    let mut observed_outputs: BTreeSet<String> = BTreeSet::new();
    let mut unresolved_labels: BTreeSet<String> = BTreeSet::new();
    let mut fitted_observations = 0usize;
    for subject in data.subjects() {
        for occasion in subject.occasions() {
            for event in occasion.events() {
                if let Event::Observation(obs) = event {
                    let label = obs.outeq().to_string();
                    if model.output_index(&label).is_none() {
                        unresolved_labels.insert(label);
                        continue;
                    }
                    if obs.value().is_some() && error_models.is_fitted(&label) {
                        fitted_observations += 1;
                    }
                    observed_outputs.insert(label);
                }
            }
        }
    }

    if !unresolved_labels.is_empty() {
        let labels: Vec<String> = unresolved_labels.into_iter().collect();
        anyhow::bail!(
            "the data references output label(s) that are not defined by the model: {}",
            labels.join(", ")
        );
    }

    // Every observed output needs an entry. An output marked
    // `ObservationModel::PredictOnly` is predicted but not fitted. An output with no
    // entry at all is an error, so a misspelled label cannot silently drop out
    // of the fit.
    let unmodeled: Vec<&str> = observed_outputs
        .iter()
        .filter(|label| error_models.get(label.as_str()).is_none())
        .map(String::as_str)
        .collect();
    if !unmodeled.is_empty() {
        anyhow::bail!(
            "no observation model for observed output(s) {}. Add a model or use `ObservationModel::PredictOnly` (legacy `AssayErrorModel::None`) to predict without fitting",
            unmodeled.join(", ")
        );
    }

    if fitted_observations == 0 {
        anyhow::bail!(
            "the data contains no measurements for the modeled outputs, so there is nothing to fit"
        );
    }

    let unfitted: Vec<&str> = observed_outputs
        .iter()
        .filter(|label| !error_models.is_fitted(label.as_str()))
        .map(String::as_str)
        .collect();
    if !unfitted.is_empty() {
        tracing::info!(
            "output(s) marked `ObservationModel::PredictOnly` are predicted but not fitted: {}",
            unfitted.join(", ")
        );
    }

    Ok(())
}
