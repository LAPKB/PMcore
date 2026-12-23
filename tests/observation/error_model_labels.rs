//! Error models are addressed by output label, end to end.
//!
//! NPAG optimizes gamma/lambda by iterating the error models and updating each
//! one it finds. A model added by label used to live in a separate store that
//! iteration and the accessors could not see, so its factor was never
//! optimized. Error models are now keyed by label only, and predictions keep
//! the label of the observation they came from.

use pharmsol::prelude::*;
use pmcore::{
    likelihood::{log_likelihood_batch, log_likelihood_subject},
    observation::{
        AssayErrorModel, AssayErrorModels, ErrorModelError, ObservationError, ObservationModels,
        ResidualErrorModel, ResidualErrorModels,
    },
};

fn two_output_ode() -> equation::ODE {
    ode! {
        name: "two_output",
        params: [ke, v],
        states: [central],
        outputs: [cp, effect],
        diffeq: |x, _t, dx| {
            dx[central] = bolus[iv] - ke * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
            y[effect] = 2.0 * x[central] / v;
        },
    }
}

fn observed_data() -> Data {
    let subject = Subject::builder("1")
        .bolus(0.0, 100.0, "iv")
        .observation(1.0, 4.0, "cp")
        .observation(2.0, 3.5, "cp")
        .observation(1.0, 8.0, "effect")
        .observation(2.0, 7.0, "effect")
        .build();
    Data::new(vec![subject])
}

fn parameters(model: &equation::ODE) -> Parameters {
    Parameters::with_model(model, [("ke", 0.2), ("v", 20.0)]).expect("valid named parameters")
}

#[test]
fn label_keyed_error_models_are_optimized_by_npag_style_loop() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = &data.subjects()[0];
    let parameters = parameters(&ode);

    let mut error_models = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 0.5),
        )?
        .add(
            "effect",
            AssayErrorModel::proportional(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 1.0),
        )?;

    // The same iteration NPAG does when it optimizes gamma/lambda.
    let optimizable: Vec<OutputLabel> = error_models
        .iter_mut()
        .filter_map(|(label, model)| model.optimize().then(|| label.clone()))
        .collect();
    assert_eq!(
        optimizable,
        vec![OutputLabel::new("cp"), OutputLabel::new("effect")],
        "every label-keyed model must be visible to the optimizer"
    );

    let before = log_likelihood_subject(
        &ode,
        subject,
        &parameters,
        &ObservationModels::try_from(&error_models)?,
    )?;
    for label in &optimizable {
        let updated = error_models.factor(label)? * 2.0;
        error_models.set_factor(label, updated)?;
    }
    let after = log_likelihood_subject(
        &ode,
        subject,
        &parameters,
        &ObservationModels::try_from(&error_models)?,
    )?;

    assert_eq!(error_models.factor("cp")?, 1.0);
    assert_eq!(error_models.factor("effect")?, 2.0);
    assert!(
        (before - after).abs() > f64::EPSILON,
        "updating gamma/lambda must change the likelihood"
    );
    Ok(())
}

#[test]
fn error_models_bind_by_label_not_insertion_order() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = &data.subjects()[0];
    let parameters = parameters(&ode);

    let cp = AssayErrorModel::additive(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 0.5);
    let effect = AssayErrorModel::proportional(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 3.0);

    // Added in the opposite order to the declared outputs on purpose.
    let reversed = AssayErrorModels::new()
        .add("effect", effect.clone())?
        .add("cp", cp.clone())?;
    let declared = AssayErrorModels::new()
        .add("cp", cp)?
        .add("effect", effect)?;

    assert_eq!(reversed, declared);
    assert_eq!(
        log_likelihood_subject(
            &ode,
            subject,
            &parameters,
            &ObservationModels::try_from(&reversed)?
        )?,
        log_likelihood_subject(
            &ode,
            subject,
            &parameters,
            &ObservationModels::try_from(&declared)?
        )?,
    );
    Ok(())
}

#[test]
fn bound_and_label_likelihood_paths_agree() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = &data.subjects()[0];
    let parameters = parameters(&ode);
    let error_models = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 0.5),
        )?
        .add(
            "effect",
            AssayErrorModel::proportional(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 1.0),
        )?;

    // The simulator scores against error models bound to output slots; a
    // caller scores the same predictions by label.
    let models = ObservationModels::try_from(&error_models)?;
    let bound = log_likelihood_subject(&ode, subject, &parameters, &models)?;
    let predicted = ode.predict(subject, &parameters)?;
    assert_eq!(bound, models.log_likelihood(predicted.predictions())?);
    Ok(())
}

#[test]
fn predictions_keep_their_output_label() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = &data.subjects()[0];
    let predictions = ode.predict(subject, &parameters(&ode))?;

    let mut labels: Vec<&str> = predictions
        .predictions()
        .iter()
        .map(|prediction| prediction.outeq().as_str())
        .collect();
    labels.sort_unstable();
    assert_eq!(labels, vec!["cp", "cp", "effect", "effect"]);

    // Turning a prediction back into an observation (e.g. to build simulated
    // data) keeps the label, so the observation resolves to the same output.
    for prediction in predictions.predictions() {
        assert_eq!(prediction.to_observation().outeq(), prediction.outeq());
    }
    Ok(())
}

#[test]
fn an_observed_output_with_a_none_error_model_is_not_fitted() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = &data.subjects()[0];
    let parameters = parameters(&ode);

    // `effect` is observed, but explicitly has no error model.
    let mut error_models = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 0.5),
        )?
        .add("effect", AssayErrorModel::None)?;

    // Its observations are predicted but skipped in the likelihood.
    assert!(!error_models.is_fitted("effect"));
    let with_none = log_likelihood_subject(
        &ode,
        subject,
        &parameters,
        &ObservationModels::try_from(&error_models)?,
    )?;
    let cp_only_data = Data::new(vec![Subject::builder("1")
        .bolus(0.0, 100.0, "iv")
        .observation(1.0, 4.0, "cp")
        .observation(2.0, 3.5, "cp")
        .build()]);
    let cp_only = log_likelihood_subject(
        &ode,
        cp_only_data.subjects()[0],
        &parameters,
        &ObservationModels::try_from(&error_models)?,
    )?;
    assert!((with_none - cp_only).abs() <= 1e-6 * cp_only.abs());

    // An optimizer cannot read or move a factor that does not exist.
    let none_for_effect = |error: &ErrorModelError| matches!(error, ErrorModelError::NoneErrorModel(label) if label == "effect");
    assert!(matches!(error_models.factor("effect"), Err(e) if none_for_effect(&e)));
    assert!(matches!(error_models.set_factor("effect", 1.0), Err(e) if none_for_effect(&e)));
    assert_eq!(error_models.factor("cp")?, 0.5);
    Ok(())
}

#[test]
fn an_observed_output_without_an_error_model_is_reported_by_label() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = &data.subjects()[0];

    // `effect` is observed, but has no entry: it must be marked
    // `AssayErrorModel::None` to be skipped, so a misspelled label cannot
    // silently drop out of the fit.
    let error_models = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 0.5),
    )?;

    match log_likelihood_subject(
        &ode,
        subject,
        &parameters(&ode),
        &ObservationModels::try_from(&error_models)?,
    ) {
        Err(ObservationError::MissingModel(label)) if label.as_str() == "effect" => {}
        other => panic!("expected MissingModel(`effect`), got {other:?}"),
    }
    Ok(())
}

#[test]
fn error_model_for_undeclared_output_is_rejected() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = &data.subjects()[0];
    let error_models = AssayErrorModels::new().add(
        "concentration",
        AssayErrorModel::additive(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 0.5),
    )?;

    let result = log_likelihood_subject(
        &ode,
        subject,
        &parameters(&ode),
        &ObservationModels::try_from(&error_models)?,
    );
    assert!(
        matches!(&result, Err(error) if error.to_string().contains("concentration")),
        "an unknown label must be reported by name, got {result:?}"
    );
    Ok(())
}

#[test]
fn residual_error_models_score_by_label() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let parameters = parameters(&ode);

    let residual_error_models = ResidualErrorModels::new()
        .add("effect", ResidualErrorModel::proportional(0.1))
        .add("cp", ResidualErrorModel::constant(0.5));

    let batch = log_likelihood_batch(
        &ode,
        &data,
        &ndarray::Array2::from_shape_vec((1, 2), parameters.as_slice().to_vec()).unwrap(),
        &ObservationModels::try_from(&residual_error_models)?,
    )?;

    // The same score, computed by hand from labeled predictions.
    let predictions = ode.predict(data.subjects()[0], &parameters)?;
    let expected = residual_error_models.total_log_likelihood(
        predictions.predictions().iter().filter_map(|prediction| {
            prediction
                .observation()
                .map(|obs| (prediction.outeq(), obs, prediction.prediction()))
        }),
    );

    assert!(expected.is_finite());
    assert!((batch[0] - expected).abs() < 1e-12);
    Ok(())
}

#[test]
fn single_subject_residual_scoring_matches_the_batch() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = data.subjects()[0];
    let parameters = parameters(&ode);
    let parameter_matrix =
        ndarray::Array2::from_shape_vec((1, 2), parameters.as_slice().to_vec()).unwrap();

    let mut residual_error_models = ResidualErrorModels::new()
        .add("cp", ResidualErrorModel::constant(0.5))
        .add("effect", ResidualErrorModel::proportional(0.1));

    let models = ObservationModels::try_from(&residual_error_models)?;
    let single = log_likelihood_subject(&ode, subject, &parameters, &models)?;
    assert!(single.is_finite());
    assert_eq!(
        vec![single],
        log_likelihood_batch(&ode, &data, &parameter_matrix, &models)?
    );
    for (_, model) in residual_error_models.iter_mut() {
        *model = model.with_updated_sigma(model.primary_parameter() * 2.0);
    }
    let models = ObservationModels::try_from(&residual_error_models)?;
    let updated = log_likelihood_subject(&ode, subject, &parameters, &models)?;
    assert_ne!(updated, single);
    assert_eq!(
        vec![updated],
        log_likelihood_batch(&ode, &data, &parameter_matrix, &models)?
    );
    let undeclared =
        ResidualErrorModels::new().add("concentration", ResidualErrorModel::constant(0.5));
    assert!(matches!(
        log_likelihood_subject(
            &ode,
            subject,
            &parameters,
            &ObservationModels::try_from(&undeclared)?
        ),
        Err(ObservationError::Simulation(
            PharmsolError::UnknownOutputLabel { .. }
        ))
    ));
    Ok(())
}

#[test]
fn error_models_serialize_as_a_label_map() -> anyhow::Result<()> {
    let error_models = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive(ErrorPoly::new(1.0, 0.0, 0.0, 0.0), 0.5),
    )?;

    let json = serde_json::to_value(&error_models).expect("serializes");
    assert!(json.get("cp").is_some(), "keyed by label, got {json}");

    let round_trip: AssayErrorModels = serde_json::from_value(json).expect("deserializes");
    assert_eq!(round_trip, error_models);

    let label: OutputLabel = serde_json::from_str("\"cp\"").expect("label deserializes");
    assert_eq!(serde_json::to_string(&label).unwrap(), "\"cp\"");
    Ok(())
}
