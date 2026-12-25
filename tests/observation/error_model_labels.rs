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
    observation::{Coefficient, ObservationError, ObservationModel, ObservationModels},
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

    let mut observation_models = ObservationModels::new()
        .add(
            "cp",
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
                lambda: Coefficient::Estimate(0.5),
            },
        )?
        .add(
            "effect",
            ObservationModel::AssayProportional {
                poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
                gamma: Coefficient::Estimate(1.0),
            },
        )?;

    // The same iteration NPAG does when it optimizes gamma/lambda.
    let optimizable: Vec<OutputLabel> = observation_models
        .iter()
        .filter(|(_, model)| model.assay_factor().is_some_and(Coefficient::is_estimated))
        .map(|(label, _)| label.clone())
        .collect();
    assert_eq!(
        optimizable,
        vec![OutputLabel::new("cp"), OutputLabel::new("effect")],
        "every label-keyed model must be visible to the optimizer"
    );

    let before = log_likelihood_subject(&ode, subject, &parameters, &observation_models)?;
    for label in &optimizable {
        let updated = observation_models
            .get(label.as_str())
            .unwrap()
            .assay_factor()
            .unwrap()
            .value()
            * 2.0;
        observation_models = observation_models.with_assay_factor(label.as_str(), updated)?;
    }
    let after = log_likelihood_subject(&ode, subject, &parameters, &observation_models)?;

    assert_eq!(
        observation_models
            .get("cp")
            .unwrap()
            .assay_factor()
            .unwrap()
            .value(),
        1.0
    );
    assert_eq!(
        observation_models
            .get("effect")
            .unwrap()
            .assay_factor()
            .unwrap()
            .value(),
        2.0
    );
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

    let cp = ObservationModel::AssayAdditive {
        poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
        lambda: Coefficient::Estimate(0.5),
    };
    let effect = ObservationModel::AssayProportional {
        poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
        gamma: Coefficient::Estimate(3.0),
    };

    // Added in the opposite order to the declared outputs on purpose.
    let reversed = ObservationModels::new()
        .add("effect", effect)?
        .add("cp", cp)?;
    let declared = ObservationModels::new()
        .add("cp", cp)?
        .add("effect", effect)?;

    assert_eq!(reversed, declared);
    assert_eq!(
        log_likelihood_subject(&ode, subject, &parameters, &reversed)?,
        log_likelihood_subject(&ode, subject, &parameters, &declared)?,
    );
    Ok(())
}

#[test]
fn bound_and_label_likelihood_paths_agree() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = &data.subjects()[0];
    let parameters = parameters(&ode);
    let observation_models = ObservationModels::new()
        .add(
            "cp",
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
                lambda: Coefficient::Estimate(0.5),
            },
        )?
        .add(
            "effect",
            ObservationModel::AssayProportional {
                poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
                gamma: Coefficient::Estimate(1.0),
            },
        )?;

    // The joint API and a two-step simulation must score the same records.
    let models = observation_models;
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
    let observation_models = ObservationModels::new()
        .add(
            "cp",
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
                lambda: Coefficient::Estimate(0.5),
            },
        )?
        .add("effect", ObservationModel::PredictOnly)?;

    // Its observations are predicted but skipped in the likelihood.
    assert_eq!(
        observation_models.get("effect"),
        Some(&ObservationModel::PredictOnly)
    );
    let with_none = log_likelihood_subject(&ode, subject, &parameters, &observation_models)?;
    let cp_only_data = Data::new(vec![Subject::builder("1")
        .bolus(0.0, 100.0, "iv")
        .observation(1.0, 4.0, "cp")
        .observation(2.0, 3.5, "cp")
        .build()]);
    let cp_only = log_likelihood_subject(
        &ode,
        cp_only_data.subjects()[0],
        &parameters,
        &observation_models,
    )?;
    assert!((with_none - cp_only).abs() <= 1e-6 * cp_only.abs());

    // An optimizer cannot read or move a factor that does not exist.
    assert_eq!(
        observation_models.get("effect").unwrap().assay_factor(),
        None
    );
    assert!(observation_models.with_assay_factor("effect", 1.).is_err());
    assert_eq!(
        observation_models
            .get("cp")
            .unwrap()
            .assay_factor()
            .unwrap()
            .value(),
        0.5
    );
    Ok(())
}

#[test]
fn an_observed_output_without_an_error_model_is_reported_by_label() -> anyhow::Result<()> {
    let ode = two_output_ode();
    let data = observed_data();
    let subject = &data.subjects()[0];

    // `effect` is observed, but has no entry: it must be marked
    // `ObservationModel::PredictOnly` to be skipped, so a misspelled label cannot
    // silently drop out of the fit.
    let observation_models = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
            lambda: Coefficient::Estimate(0.5),
        },
    )?;

    match log_likelihood_subject(&ode, subject, &parameters(&ode), &observation_models) {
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
    let observation_models = ObservationModels::new().add(
        "concentration",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
            lambda: Coefficient::Estimate(0.5),
        },
    )?;

    let result = log_likelihood_subject(&ode, subject, &parameters(&ode), &observation_models);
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

    let residual_error_models = ObservationModels::new()
        .add(
            "effect",
            ObservationModel::Proportional {
                fraction: Coefficient::Fixed(0.1),
            },
        )?
        .add(
            "cp",
            ObservationModel::Constant {
                sd: Coefficient::Fixed(0.5),
            },
        )?;

    let batch = log_likelihood_batch(
        &ode,
        &data,
        &ndarray::Array2::from_shape_vec((1, 2), parameters.as_slice().to_vec()).unwrap(),
        &residual_error_models,
    )?;

    // The same score, computed by hand from labeled predictions.
    let predictions = ode.predict(data.subjects()[0], &parameters)?;
    let expected: f64 = predictions
        .predictions()
        .iter()
        .filter_map(|p| {
            let y = p.observation()?;
            let sd = match p.outeq().as_str() {
                "cp" => 0.5,
                "effect" => 0.1 * p.prediction().abs(),
                _ => unreachable!(),
            };
            Some(
                -sd.ln() - 0.5 * (std::f64::consts::TAU.ln() + ((y - p.prediction()) / sd).powi(2)),
            )
        })
        .sum();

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

    let models_at = |x: f64| {
        ObservationModels::new()
            .add(
                "cp",
                ObservationModel::Constant {
                    sd: Coefficient::Fixed(0.5 * x),
                },
            )?
            .add(
                "effect",
                ObservationModel::Proportional {
                    fraction: Coefficient::Fixed(0.1 * x),
                },
            )
    };
    let models = models_at(1.)?;
    let single = log_likelihood_subject(&ode, subject, &parameters, &models)?;
    assert!(single.is_finite());
    assert_eq!(
        vec![single],
        log_likelihood_batch(&ode, &data, &parameter_matrix, &models)?
    );
    let models = models_at(2.)?;
    let updated = log_likelihood_subject(&ode, subject, &parameters, &models)?;
    assert_ne!(updated, single);
    assert_eq!(
        vec![updated],
        log_likelihood_batch(&ode, &data, &parameter_matrix, &models)?
    );
    let undeclared = ObservationModels::new().add(
        "concentration",
        ObservationModel::Constant {
            sd: Coefficient::Fixed(0.5),
        },
    )?;
    assert!(matches!(
        log_likelihood_subject(&ode, subject, &parameters, &undeclared),
        Err(ObservationError::Simulation(
            PharmsolError::UnknownOutputLabel { .. }
        ))
    ));
    Ok(())
}

#[test]
fn error_models_serialize_as_a_label_map() -> anyhow::Result<()> {
    let observation_models = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
            lambda: Coefficient::Estimate(0.5),
        },
    )?;

    let json = serde_json::to_value(&observation_models).expect("serializes");
    assert!(json.get("cp").is_some(), "keyed by label, got {json}");

    let round_trip: ObservationModels = serde_json::from_value(json).expect("deserializes");
    assert_eq!(round_trip, observation_models);

    let label: OutputLabel = serde_json::from_str("\"cp\"").expect("label deserializes");
    assert_eq!(serde_json::to_string(&label).unwrap(), "\"cp\"");
    Ok(())
}
