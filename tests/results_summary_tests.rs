use anyhow::Result;
use pharmsol::ErrorPoly;
use pmcore::observation::ObservationModel;
use pmcore::prelude::*;

fn simple_equation() -> equation::ODE {
    equation::ODE::new(
        |x, p, _t, dx, b, _rateiv, _cov| {
            fetch_params!(p, ke);
            dx[0] = -ke * x[0] + b[0];
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ke, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(1)
    .with_ndrugs(1)
    .with_nout(1)
    .with_metadata(
        equation::metadata::new("results_summary")
            .parameters(["ke", "v"])
            .states(["central"])
            .outputs(["cp"])
            .route(equation::Route::bolus("iv").to_state("central")),
    )
    .expect("metadata attachment should validate")
}

fn simple_data() -> Data {
    let subject = Subject::builder("1")
        .bolus(0.0, 100.0, "iv")
        .observation(1.0, 10.0, "cp")
        .observation(2.0, 8.0, "cp")
        .build();

    Data::new(vec![subject])
}

#[test]
fn test_nonparametric_fit_result_summary_surface() -> Result<()> {
    let assay_error = ObservationModel::AssayAdditive {
        poly: ErrorPoly::new(0.0, 0.10, 0.0, 0.0),
        lambda: Coefficient::Estimate(2.0),
    };
    let parameters = ParameterSpace::bounded()
        .add("ke", 0.1, 1.0)
        .add("v", 1.0, 20.0);
    let prior = Theta::sobol_default(&parameters)?;
    let observation_models = ObservationModels::new().add("cp", assay_error)?;
    let result = EstimationProblem::nonparametric(
        simple_equation(),
        simple_data(),
        prior,
        observation_models,
    )?
    .fit_with(NPAG::new())?;

    let summary = result.summary();

    assert_eq!(summary.parameter_count, 2);
    assert_eq!(summary.subject_count, 1);
    assert_eq!(summary.observation_count, 2);
    assert_eq!(result.population_summary().parameters.len(), 2);
    assert_eq!(result.individual_summaries().len(), 1);

    Ok(())
}
