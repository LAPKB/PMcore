use pharmsol::equation::{metadata, Analytical, AnalyticalKernel, ModelKind, Route, ODE};
use pharmsol::prelude::models::one_compartment;
use pharmsol::{fa, fetch_params, lag, Equation, Parameters, SubjectBuilderExt};
use pmcore::{AssayErrorModel, AssayErrorModels, ErrorPoly};

/// Scientific check that analytical and ODE predictions score to matching
/// likelihoods.
#[test]
fn likelihood_calculation_matches_analytical() {
    let subject = pharmsol::Subject::builder("likelihood")
        .bolus(0.0, 100.0, "iv_bolus")
        .observation(1.0, 1.8, "cp")
        .observation(2.0, 1.6, "cp")
        .observation(4.0, 1.3, "cp")
        .observation(8.0, 0.8, "cp")
        .build();

    let analytical = Analytical::new(
        one_compartment,
        |_p, _t, _cov| {},
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            fetch_params!(p, _ke, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(1)
    .with_nout(1)
    .with_ndrugs(1)
    .with_metadata(
        metadata::new("likelihood_calculation")
            .kind(ModelKind::Analytical)
            .parameters(["ke", "v"])
            .states(["central"])
            .outputs(["cp"])
            .routes([
                Route::bolus("iv_bolus").to_state("central"),
                Route::infusion("iv").to_state("central"),
            ])
            .analytical_kernel(AnalyticalKernel::OneCompartment),
    )
    .unwrap();

    let ode = ODE::new(
        |x, p, _t, dx, b, _rateiv, _cov| {
            fetch_params!(p, ke, _v);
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
    .with_nout(1)
    .with_ndrugs(1)
    .with_metadata(
        metadata::new("likelihood_calculation")
            .parameters(["ke", "v"])
            .states(["central"])
            .outputs(["cp"])
            .routes([
                Route::bolus("iv_bolus")
                    .to_state("central")
                    .expect_explicit_input(),
                Route::infusion("iv")
                    .to_state("central")
                    .expect_explicit_input(),
            ]),
    )
    .unwrap();

    let analytical_params = Parameters::with_model(&analytical, [("ke", 0.1), ("v", 50.0)])
        .expect("analytical parameters should validate");
    let ode_params = Parameters::with_model(&ode, [("ke", 0.1), ("v", 50.0)])
        .expect("ODE parameters should validate");

    let named_error_models = AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive(ErrorPoly::new(0.0, 0.1, 0.0, 0.0), 0.0),
        )
        .expect("named cp assay model");
    let a = analytical.predict(&subject, &analytical_params).unwrap();
    let b = ode.predict(&subject, &ode_params).unwrap();
    let ll_a = analytical
        .log_likelihood(&subject, &analytical_params, &named_error_models)
        .unwrap();
    let ll_b = ode
        .log_likelihood(&subject, &ode_params, &named_error_models)
        .unwrap();
    assert_eq!(a.log_likelihood(&named_error_models).unwrap(), ll_a);
    assert_eq!(b.log_likelihood(&named_error_models).unwrap(), ll_b);
    assert!(ll_a.is_finite() && ll_b.is_finite());
    assert!(
        (ll_b - ll_a).exp_m1().abs() < 0.01,
        "analytical={ll_a} ode={ll_b}"
    );
}
