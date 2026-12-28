//! A small one-compartment problem shared by the unit tests of the non-parametric algorithms.

use pharmsol::equation::{ModelMetadata, ODE};
use pharmsol::{fa, fetch_params, lag, Subject, SubjectBuilderExt};

use crate::prelude::*;

/// One-compartment model with elimination rate `ke`, volume `v`, a bolus route `iv` and an
/// output `cp`.
pub(crate) fn equation() -> ODE {
    ODE::new(
        |x, p, _t, dx, b, _rateiv, _cov| {
            fetch_params!(p, ke);
            dx[0] = -ke * x[0] + b[0];
        },
        |_p, _t, _cov| lag! {},
        |_p, _t, _cov| fa! {},
        |_p, _t, _cov, _x| {},
        |x, p, _t, _cov, y| {
            // `fetch_params!` binds by position, so `ke` must be named to reach `v`.
            fetch_params!(p, _ke, v);
            y[0] = x[0] / v;
        },
    )
    .with_nstates(1)
    .with_ndrugs(1)
    .with_nout(1)
    .with_metadata(metadata())
    .expect("metadata attachment should validate")
}

/// The names of the parameters, state, output and route of [`equation`].
pub(crate) fn metadata() -> ModelMetadata {
    pharmsol::equation::metadata::new("nonparametric_test")
        .parameters(["ke", "v"])
        .states(["central"])
        .outputs(["cp"])
        .route(pharmsol::equation::Route::bolus("iv").to_state("central"))
}

/// A single subject with a 100-unit bolus and two `cp` observations.
pub(crate) fn data() -> Data {
    let subject = Subject::builder("1")
        .bolus(0.0, 100.0, "iv")
        .observation(1.0, 10.0, "cp")
        .observation(2.0, 8.0, "cp")
        .build();
    Data::new(vec![subject])
}

/// Four subjects whose observations follow different `ke` and `v`, so the fit needs several
/// support points.
pub(crate) fn population() -> Data {
    let subjects = [(0.2, 50.0), (0.5, 50.0), (0.2, 150.0), (1.0, 100.0)]
        .into_iter()
        .enumerate()
        .map(|(i, (ke, v)): (usize, (f64, f64))| {
            let cp = |t: f64| 100.0 / v * (-ke * t).exp();
            Subject::builder(format!("{}", i + 1))
                .bolus(0.0, 100.0, "iv")
                .observation(1.0, cp(1.0), "cp")
                .observation(2.0, cp(2.0), "cp")
                .observation(4.0, cp(4.0), "cp")
                .build()
        })
        .collect();
    Data::new(subjects)
}

pub(crate) fn parameters() -> ParameterSpace<crate::model::BoundedParameter> {
    ParameterSpace::bounded()
        .add("ke", 0.001, 3.0)
        .add("v", 25.0, 250.0)
}

pub(crate) fn error_models() -> AssayErrorModels {
    AssayErrorModels::new()
        .add(
            "cp",
            AssayErrorModel::additive(ErrorPoly::new(0.0, 0.5, 0.0, 0.0), 0.0),
        )
        .expect("error models should build")
}

/// The fixture's problem with `data` in place of its own, starting from the default Sobol prior.
pub(crate) fn problem_with(data: Data) -> anyhow::Result<EstimationProblem<ODE, NonParametric>> {
    EstimationProblem::nonparametric(
        equation(),
        data,
        Theta::sobol_default(&parameters())?,
        error_models(),
    )
}

/// The fixture's problem, starting from the default Sobol prior.
pub(crate) fn problem() -> anyhow::Result<EstimationProblem<ODE, NonParametric>> {
    problem_with(data())
}
