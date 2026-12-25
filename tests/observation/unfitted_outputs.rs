//! Outputs marked [`ObservationModel::PredictOnly`] are predicted but not fitted.
//!
//! A dataset can keep observations of outputs that are not being fitted, such
//! as a metabolite that will be added later or an AUC output without an error
//! polynomial. When the output is explicitly marked [`ObservationModel::PredictOnly`],
//! those observations are still predicted and returned, but contribute nothing
//! to the likelihood. An observed output with no entry at all is an error, so a
//! misspelled or renamed label cannot silently drop out of the fit.

use approx::assert_relative_eq;
use pharmsol::prelude::*;
use pharmsol::Predictions;
use pmcore::{
    likelihood::{log_likelihood_matrix, log_likelihood_subject, predict_and_score},
    observation::{Coefficient, ObservationError, ObservationModel, ObservationModels},
};

fn cp_auc_ode() -> equation::ODE {
    ode! {
        name: "cp_auc",
        params: [ke, v],
        states: [central, area],
        outputs: [cp, auc],
        diffeq: |x, _t, dx| {
            dx[central] = bolus[iv] - ke * x[central];
            dx[area] = x[central] / v;
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
            y[auc] = x[area];
        },
    }
}

/// A subject with `cp` observations, plus `auc` observations with the given
/// values when `auc` is `Some`.
fn subject(auc: Option<[f64; 2]>) -> Subject {
    let builder = Subject::builder("1")
        .bolus(0.0, 100.0, "iv")
        .observation(1.0, 4.0, "cp")
        .observation(2.0, 3.5, "cp")
        .observation(4.0, 2.0, "cp");
    match auc {
        Some([first, second]) => builder
            .observation(1.5, first, "auc")
            .observation(3.0, second, "auc")
            .build(),
        None => builder.build(),
    }
}

fn cp_error_model() -> ObservationModel {
    ObservationModel::AssayAdditive {
        poly: ErrorPoly::new(0.5, 0.1, 0.0, 0.0),
        lambda: Coefficient::Estimate(0.0),
    }
}

/// Only `cp` has an error model; `auc` has no entry.
fn cp_only() -> ObservationModels {
    ObservationModels::new()
        .add("cp", cp_error_model())
        .expect("cp error model")
}

/// `cp` has an error model; `auc` is explicitly [`ObservationModel::PredictOnly`].
fn auc_none() -> ObservationModels {
    cp_only()
        .add("auc", ObservationModel::PredictOnly)
        .expect("auc error model")
}

fn ode_parameters(model: &equation::ODE) -> Parameters {
    Parameters::with_model(model, [("ke", 0.2), ("v", 20.0)]).expect("valid named parameters")
}

/// The log-likelihood of the `cp` observations alone, scored by hand.
fn cp_log_likelihood(predictions: &[Prediction]) -> f64 {
    let fitted = cp_error_model();
    predictions
        .iter()
        .filter(|prediction| prediction.outeq().as_str() == "cp")
        .map(|prediction| {
            let observation = prediction.observation().expect("cp is observed");
            let sigma = fitted.sigma(prediction).unwrap().expect("cp is fitted");
            let z = (observation - prediction.prediction()) / sigma;
            -0.5 * z * z - sigma.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
        })
        .sum()
}

#[test]
fn predicted_only_output_is_returned_and_contributes_zero() -> anyhow::Result<()> {
    let ode = cp_auc_ode();
    let parameters = ode_parameters(&ode);
    let patient = subject(Some([30., 60.]));
    let models = auc_none();
    let (predictions, ll) = predict_and_score(&ode, &patient, &parameters, &models)?;
    let rows = predictions.predictions();
    assert_eq!(rows.len(), 5);
    assert_relative_eq!(cp_log_likelihood(rows), ll, max_relative = 1e-12);
    assert_eq!(models.log_likelihood(rows)?, ll);
    let area: Vec<_> = rows
        .iter()
        .filter(|p| p.outeq().as_str() == "auc")
        .collect();
    assert_eq!(area.len(), 2);
    assert!(area[1].prediction() > area[0].prediction() && area[0].prediction() > 0.);
    for row in area {
        assert_eq!(models.log_likelihood(std::slice::from_ref(row))?, 0.);
    }
    let sites = ndarray::Array2::from_shape_vec((1, 2), parameters.as_slice().to_vec())?;
    assert_eq!(
        log_likelihood_matrix(&ode, &Data::new(vec![patient]), &sites, &models, false)?[[0, 0]],
        ll
    );
    let without = log_likelihood_subject(&ode, &subject(None), &parameters, &cp_only())?;
    assert_relative_eq!(without, ll, max_relative = 1e-5);
    Ok(())
}

#[test]
fn undeclared_outputs_and_observed_outputs_without_models_are_distinct_errors() -> anyhow::Result<()>
{
    fn check<E: Equation>(eq: &E, parameters: &Parameters) -> anyhow::Result<()> {
        let patient = subject(Some([30., 60.]));
        let only = cp_only();
        let missing = |res: Result<f64, ObservationError>| {
            assert!(
                matches!(res,Err(ObservationError::MissingModel(ref label)) if label.as_str()=="auc"),
                "{res:?}"
            );
            assert!(res.unwrap_err().to_string().contains("PredictOnly"));
        };
        missing(log_likelihood_subject(eq, &patient, parameters, &only));
        missing(predict_and_score(eq, &patient, parameters, &only).map(|p| p.1));
        let predictions = eq.predict(&patient, parameters)?.get_predictions();
        missing(only.log_likelihood(&predictions));
        let sites = ndarray::Array2::from_shape_vec(
            (1, parameters.as_slice().len()),
            parameters.as_slice().to_vec(),
        )?;
        missing(
            log_likelihood_matrix(eq, &Data::new(vec![patient.clone()]), &sites, &only, false)
                .map(|m| m[[0, 0]]),
        );
        let missing_auc = Subject::builder("p")
            .bolus(0., 100., "iv")
            .observation(1., 4., "cp")
            .missing_observation(1.5, "auc")
            .build();
        assert!(log_likelihood_subject(eq, &missing_auc, parameters, &only)?.is_finite());
        let undeclared = auc_none().add("metabolite", cp_error_model())?;
        assert!(
            matches!(log_likelihood_subject(eq,&patient,parameters,&undeclared),
            Err(ObservationError::Simulation(PharmsolError::UnknownOutputLabel{label,..})) if label=="metabolite")
        );
        Ok(())
    }
    let ode = cp_auc_ode();
    check(&ode, &ode_parameters(&ode))
}
