use pharmsol::equation::{metadata, ModelKind, Route, SDE};
use pharmsol::{fa, lag, Equation, Parameters, Subject, SubjectBuilderExt};
use pmcore::{AssayErrorModel, AssayErrorModels, ErrorPoly};

const N: usize = 128;

fn model() -> SDE {
    SDE::new(
        |x, p, _t, dx, _rateiv, _cov| {
            dx[0] = -x[0] * x[1];
            dx[1] = -x[1] + p[0];
        },
        |_p, diffusion| {
            diffusion[0] = 1.0;
            diffusion[1] = 0.05;
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, x| x[1] = 1.0,
        |x, _p, _t, _cov, y| y[0] = x[0],
        N,
    )
    .with_nstates(2)
    .with_ndrugs(1)
    .with_nout(1)
    .with_metadata(
        metadata::new("sde_filter_test")
            .kind(ModelKind::Sde)
            .parameters(["ke0"])
            .states(["central", "ke_latent"])
            .outputs(["cp"])
            .route(Route::bolus("dose").to_state("central"))
            .particles(N),
    )
    .unwrap()
}

fn parameters(model: &SDE) -> Parameters {
    Parameters::with_model(model, [("ke0", 1.0)]).unwrap()
}

fn assay(sigma: f64) -> AssayErrorModels {
    AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive(ErrorPoly::new(sigma, 0.0, 0.0, 0.0), 0.0),
        )
        .unwrap()
}

fn observed_subject() -> Subject {
    Subject::builder("id1")
        .bolus(0.0, 20.0, "dose")
        .observation(0.2, 16.6434, "cp")
        .observation(0.4, 14.3233, "cp")
        .observation(0.6, 9.8468, "cp")
        .observation(0.8, 9.4177, "cp")
        .observation(1.0, 7.5170, "cp")
        .build()
}

// pharmsol 0.31 owns particle propagation, weighting and resampling.
#[test]
fn same_seeds_are_exactly_reproducible() {
    let model = model().with_seed(7123);
    let params = parameters(&model);
    let subject = observed_subject();
    let errors = assay(0.5);
    let first = model.log_likelihood(&subject, &params, &errors).unwrap();
    let second = model.log_likelihood(&subject, &params, &errors).unwrap();
    assert!(first.is_finite());
    assert_eq!(first, second);
}

#[test]
fn tiny_densities_remain_finite() {
    let model = model().with_seed(991);
    let subject = Subject::builder("tail")
        .bolus(0.0, 20.0, "dose")
        .observation(0.2, 1e5, "cp")
        .build();
    let ll = model
        .log_likelihood(&subject, &parameters(&model), &assay(0.5))
        .unwrap();
    assert!(ll.is_finite() && ll < -1000.0);
}
