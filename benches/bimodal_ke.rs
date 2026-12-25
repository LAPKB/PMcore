use anyhow::Result;
use criterion::{criterion_group, criterion_main, Criterion};
use pmcore::{algorithms::Algorithm, prelude::*};

use std::hint::black_box;

fn create_equation() -> equation::ODE {
    ode! {
        name: "bimodal_ke",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = infusion[iv] - ke * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    }
}

fn load_data() -> Result<data::Data> {
    Ok(data::read_pmetrics("examples/bimodal_ke/bimodal_ke.csv")?)
}

fn setup_npag() -> Result<EstimationProblem<equation::ODE, NonParametric>> {
    let data = load_data()?;
    let parameters = ParameterSpace::bounded()
        .add("ke", 0.001, 3.0)
        .add("v", 25.0, 250.0);
    let prior = Theta::sobol_default(&parameters)?;
    let observation_models = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(0.0, 0.5, 0.0, 0.0),
            lambda: Coefficient::Estimate(0.0),
        },
    )?;
    EstimationProblem::nonparametric(create_equation(), data, prior, observation_models)
}

fn setup_npod() -> Result<EstimationProblem<equation::ODE, NonParametric>> {
    let data = load_data()?;
    let parameters = ParameterSpace::bounded()
        .add("ke", 0.001, 3.0)
        .add("v", 25.0, 250.0);
    let prior = Theta::sobol_default(&parameters)?;
    let observation_models = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(0.0, 0.5, 0.0, 0.0),
            lambda: Coefficient::Estimate(0.0),
        },
    )?;
    EstimationProblem::nonparametric(create_equation(), data, prior, observation_models)
}

fn setup_postprob() -> Result<EstimationProblem<equation::ODE, NonParametric>> {
    let data = load_data()?;
    let parameters = ParameterSpace::bounded()
        .add("ke", 0.001, 3.0)
        .add("v", 25.0, 250.0);
    let prior = Theta::sobol_default(&parameters)?;
    let observation_models = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(0.0, 0.5, 0.0, 0.0),
            lambda: Coefficient::Estimate(0.0),
        },
    )?;
    EstimationProblem::nonparametric(create_equation(), data, prior, observation_models)
}

fn benchmark_algorithm<F, A>(c: &mut Criterion, bench_name: &str, setup_fn: F, config: A)
where
    F: Fn() -> Result<EstimationProblem<equation::ODE, NonParametric>>,
    A: Algorithm<equation::ODE, NonParametric> + Clone,
{
    c.bench_function(bench_name, |b| {
        b.iter_with_setup(
            || setup_fn().unwrap(),
            |problem| black_box(problem.fit_with(config.clone()).unwrap()),
        )
    });
}

fn benchmark_bimodal_ke_npag(c: &mut Criterion) {
    benchmark_algorithm(c, "bimodal_ke_npag", setup_npag, NPAG::new());
}

fn benchmark_bimodal_ke_npod(c: &mut Criterion) {
    benchmark_algorithm(c, "bimodal_ke_npod", setup_npod, NPOD::new());
}

fn benchmark_bimodal_ke_postprob(c: &mut Criterion) {
    benchmark_algorithm(c, "bimodal_ke_postprob", setup_postprob, NPMAP::new());
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10);
    targets = benchmark_bimodal_ke_npag, benchmark_bimodal_ke_npod, benchmark_bimodal_ke_postprob
}
criterion_main!(benches);
