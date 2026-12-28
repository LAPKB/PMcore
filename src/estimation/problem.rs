use anyhow::{anyhow, Result};
use pharmsol::{AssayErrorModels, Data, Equation, Event, ResidualErrorModel, ResidualErrorModels};
use std::collections::{BTreeSet, HashSet};

use crate::estimation::nonparametric::{Prior, Theta};
use crate::model::parameter_space::{BoundedParameter, ParameterSpace, UnboundedParameter};
use crate::model::{EquationMetadataSource, Model, ModelBuilder};

pub trait Framework {
    type ErrorModels;
    /// The prior that seeds the algorithm.
    ///
    /// For the non-parametric framework this is a [`Prior`] (support points,
    /// which also carry the parameter space, and optionally their weights). For the parametric
    /// framework it is the [`ParameterSpace`] of unbounded parameters.
    type Prior;
}

#[derive(Debug, Clone, Copy)]
pub struct Parametric;

impl Framework for Parametric {
    type ErrorModels = ResidualErrorModels;
    type Prior = ParameterSpace<UnboundedParameter>;
}

#[derive(Debug, Clone, Copy)]
pub struct NonParametric;

impl Framework for NonParametric {
    type ErrorModels = AssayErrorModels;
    type Prior = Prior;
}

#[derive(Debug, Clone)]
pub struct EstimationProblem<E: Equation, F: Framework> {
    pub(crate) model: Model<E>,
    pub(crate) data: Data,
    pub(crate) error_models: F::ErrorModels,
    /// The prior that seeds the algorithm.
    ///
    /// For the non-parametric framework this is a [`Prior`], which also
    /// carries the parameter space. The parameter space is therefore not stored
    /// separately.
    pub(crate) prior: F::Prior,
}

impl<E: Equation + EquationMetadataSource> EstimationProblem<E, NonParametric> {
    /// Creates a non-parametric estimation problem.
    ///
    /// The `prior` is anything that converts into a [`Prior`]. A
    /// [`Theta`] gives the initial set of
    /// support points, a reference to an earlier result gives the distribution it
    /// estimated, and [`Prior::new`] pairs support points with weights. The
    /// [`ParameterSpace`] is taken directly from the prior, so there is no separate
    /// parameter-declaration step.
    ///
    /// The parameters of the prior are matched to those of the model by name, and put in the
    /// order of the model. Fails if the prior has no support points, or one with a value that is
    /// not finite.
    pub fn nonparametric(
        equation: E,
        data: Data,
        prior: impl Into<Prior>,
        error_models: AssayErrorModels,
    ) -> Result<Self> {
        let model_builder = Model::builder(equation);
        let prior = match_prior_to_model(&model_builder, prior.into())?;
        let model = model_builder.build()?;

        validate_nonparametric_error_models(&model, &data, &error_models)?;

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

    /// The prior that seeds the algorithm: a [`Prior`] in the non-parametric framework.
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
    /// Returns the parameter space carried by the [`Prior`].
    pub fn parameters(&self) -> &ParameterSpace<BoundedParameter> {
        self.prior.parameters()
    }
}

pub struct ParametricBuilder<E: Equation> {
    model: ModelBuilder<E>,
    data: Data,
    parameters: ParameterSpace<UnboundedParameter>,
    error_models: Vec<(String, ResidualErrorModel)>,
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

    pub fn error_model(mut self, name: impl Into<String>, model: ResidualErrorModel) -> Self {
        self.error_models.push((name.into(), model));
        self
    }
}

impl<E: Equation + EquationMetadataSource> ParametricBuilder<E> {
    pub fn build(self) -> Result<EstimationProblem<E, Parametric>> {
        validate_parametric_parameters(&self.model, &self.parameters)?;
        validate_parametric_error_models(&self.model, &self.error_models)?;

        let mut all_errors = ResidualErrorModels::new();
        for (name, error_model) in self.error_models {
            // Residual error models are keyed by output label, matching the
            // labels carried by observations and predictions.
            all_errors = all_errors.add(name, error_model);
        }

        Ok(EstimationProblem {
            model: self.model.build()?,
            data: self.data,
            error_models: all_errors,
            prior: self.parameters,
        })
    }
}

/// Checks that `prior` can be used with `model`, and puts its parameters in the order of the
/// model.
///
/// The model reads the parameters of a support point by position, not by name, so everything
/// that simulates support points from a caller must do this first.
pub(crate) fn match_prior_to_model<E: Equation + EquationMetadataSource>(
    model: &ModelBuilder<E>,
    mut prior: Prior,
) -> Result<Prior> {
    anyhow::ensure!(prior.nspp() > 0, "the prior has no support points");
    validate_nonparametric_parameters(model, prior.parameters())?;
    prior.reorder_parameters(&model.parameter_names())?;
    validate_support_points(prior.theta())?;
    Ok(prior)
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

fn validate_support_points(theta: &Theta) -> Result<()> {
    for (point, row) in theta.matrix().row_iter().enumerate() {
        for (parameter, value) in theta.parameters().iter().zip(row.iter()) {
            anyhow::ensure!(
                value.is_finite(),
                "support point {point} of the prior has a value of {value} for '{}'",
                parameter.name
            );
        }
    }
    Ok(())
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

fn validate_nonparametric_error_models<E: Equation + EquationMetadataSource>(
    model: &Model<E>,
    data: &Data,
    error_models: &AssayErrorModels,
) -> Result<()> {
    // Every error model must be keyed by one of the model's declared outputs.
    model
        .equation
        .validate_error_models(error_models)
        .map_err(|e| anyhow!("invalid assay error model output(s): {e}"))?;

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
    // `AssayErrorModel::None` is predicted but not fitted; an output with no
    // entry at all is an error, so a misspelled label cannot silently drop out
    // of the fit.
    let unmodeled: Vec<&str> = observed_outputs
        .iter()
        .filter(|label| !error_models.contains(label.as_str()))
        .map(String::as_str)
        .collect();
    if !unmodeled.is_empty() {
        anyhow::bail!(
            "no assay error model for observed output(s) {}; add one, or mark the output `AssayErrorModel::None` to predict it without fitting it",
            unmodeled.join(", ")
        );
    }

    if fitted_observations == 0 {
        anyhow::bail!(
            "the data contains no observations of an output with an assay error model, so there is nothing to fit"
        );
    }

    let unfitted: Vec<&str> = observed_outputs
        .iter()
        .filter(|label| !error_models.is_fitted(label.as_str()))
        .map(String::as_str)
        .collect();
    if !unfitted.is_empty() {
        tracing::info!(
            "output(s) marked `AssayErrorModel::None` are predicted but not fitted: {}",
            unfitted.join(", ")
        );
    }

    Ok(())
}

fn validate_parametric_error_models<E: Equation + EquationMetadataSource>(
    model: &ModelBuilder<E>,
    error_models: &[(String, ResidualErrorModel)],
) -> Result<()> {
    if error_models.is_empty() {
        anyhow::bail!("at least one residual error model is required");
    }

    validate_error_model_labels(model, error_models.iter().map(|(name, _)| name.as_str()))
}

fn validate_error_model_labels<'a, E, I>(model: &ModelBuilder<E>, labels: I) -> Result<()>
where
    E: Equation + EquationMetadataSource,
    I: IntoIterator<Item = &'a str>,
{
    let valid_outputs = model.output_names();
    let mut seen_output_indexes: HashSet<usize> = HashSet::new();

    for name in labels {
        let outeq = model.output_index(name).ok_or_else(|| {
            anyhow!(
                "unknown equation output label: {}. Valid outputs are: {}",
                name,
                valid_outputs.join(", ")
            )
        })?;

        if !seen_output_indexes.insert(outeq) {
            anyhow::bail!(
                "duplicate error model declaration for output '{}' (index {})",
                name,
                outeq
            );
        }
    }

    Ok(())
}
