//! Outputs marked `ObservationModel::PredictOnly` are predicted but not fitted.
//!
//! The model has a concentration output `cp` and an AUC output `auc`. Only `cp`
//! has an error model, so `auc` observations must not change the fit, while
//! still being predicted and reported.

use anyhow::Result;
use pmcore::prelude::*;

fn model() -> ODE {
    ode! {
        name: "one_compartment_with_auc",
        params: [ke, v],
        states: [central, auc_amount],
        outputs: [cp, auc],
        diffeq: |x, _t, dx| {
            dx[central] = bolus[iv] - ke * x[central];
            dx[auc_amount] = x[central] / v;
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
            y[auc] = x[auc_amount];
        },
    }
}

/// Three subjects with `cp` observations, and `auc` observations when
/// `with_auc` is set.
fn data(with_auc: bool) -> Data {
    let dose = 100.0;
    let subjects = [(0.85, 12.0), (0.52, 5.0), (0.15, 3.0)]
        .iter()
        .enumerate()
        .map(|(index, &(ke, v))| {
            let mut builder = Subject::builder(index.to_string()).bolus(0.0, dose, "iv");
            for t in [1.0, 2.0, 4.0, 8.0] {
                let cp = dose * f64::exp(-ke * t) / v;
                builder = builder.observation(t, cp, "cp");
                if with_auc {
                    let auc = dose / (ke * v) * (1.0 - f64::exp(-ke * t));
                    builder = builder.observation(t, auc, "auc");
                }
            }
            builder.build()
        })
        .collect();
    Data::new(subjects)
}

fn prior() -> Result<Theta> {
    let parameters = ParameterSpace::<BoundedParameter>::new()
        .add("ke", 0.1, 1.0)
        .add("v", 1.0, 20.0);
    Theta::sobol(&parameters, 100)
}

fn cp_error_model() -> ObservationModel {
    ObservationModel::AssayAdditive {
        poly: ErrorPoly::new(0.0, 0.10, 0.0, 0.0),
        lambda: Coefficient::Estimate(2.0),
    }
}

fn fit(data: Data, observation_models: ObservationModels) -> Result<NonParametricResult<ODE>> {
    EstimationProblem::nonparametric(model(), data, prior()?, observation_models)?
        .fit_with(NPAG::new().max_cycles(20))
}

#[test]
fn outputs_marked_none_do_not_change_the_fit() -> Result<()> {
    let cp_only = ObservationModels::new().add("cp", cp_error_model())?;
    let with_auc_none = ObservationModels::new()
        .add("cp", cp_error_model())?
        .add("auc", ObservationModel::PredictOnly)?;

    let without_auc = fit(data(false), cp_only)?;
    let with_auc = fit(data(true), with_auc_none)?;

    assert!(
        (without_auc.objf() - with_auc.objf()).abs() < 1e-9,
        "objf without auc data {} != objf with unfitted auc data {}",
        without_auc.objf(),
        with_auc.objf()
    );
    assert_eq!(without_auc.cycles(), with_auc.cycles());
    Ok(())
}

#[test]
fn outputs_marked_none_are_still_predicted_with_their_observations() -> Result<()> {
    let observation_models = ObservationModels::new()
        .add("cp", cp_error_model())?
        .add("auc", ObservationModel::PredictOnly)?;
    let result = fit(data(true), observation_models)?;

    let predictions = result.predictions(PredictionGrid::new())?;
    let auc_rows: Vec<_> = predictions
        .predictions()
        .iter()
        .filter(|row| row.outeq().as_str() == "auc")
        .collect();

    assert_eq!(auc_rows.len(), 3 * 4, "one auc row per auc observation");
    assert!(auc_rows.iter().all(|row| row.obs().is_some()));
    assert!(auc_rows.iter().all(|row| row.post_mean() > 0.0));
    Ok(())
}

#[test]
fn observed_output_without_an_error_model_is_rejected() -> Result<()> {
    let observation_models = ObservationModels::new().add("cp", cp_error_model())?;
    let error = EstimationProblem::nonparametric(model(), data(true), prior()?, observation_models)
        .expect_err("an observed output with no error model must be rejected");

    let message = error.to_string();
    assert!(message.contains("auc"), "{message}");
    assert!(
        message.contains("ObservationModel::PredictOnly"),
        "{message}"
    );
    Ok(())
}

#[test]
fn data_with_only_unfitted_outputs_is_rejected() -> Result<()> {
    let observation_models = ObservationModels::new()
        .add("cp", ObservationModel::PredictOnly)?
        .add("auc", ObservationModel::PredictOnly)?;
    let error = EstimationProblem::nonparametric(model(), data(true), prior()?, observation_models)
        .expect_err("data with nothing to fit must be rejected");

    assert!(error.to_string().contains("nothing to fit"), "{error}");
    Ok(())
}
