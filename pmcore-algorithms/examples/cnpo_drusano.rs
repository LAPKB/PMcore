//! Use the native solver for a model that calls estimate_effect_2.
//! The fit has a numerical likelihood and no global certificate.
#[path = "../../examples/drusano/model.rs"]
mod model;
use anyhow::Result;
use pmcore::prelude::*;
use pmcore_algorithms::CNPO;

fn main() -> Result<()> {
    let seed: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(42);
    let eq = model::equation()
        .with_solver(OdeSolver::ExplicitRk(ExplicitRkTableau::Tsit45))
        .with_tolerances(1e-4, 1e-4);
    let data = data::read_pmetrics(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../examples/drusano/data.csv"
    ))?;
    let prior = Theta::sobol_with_seed(&model::parameters(), 2028, seed)?;
    let error_models = model::errors(AssayErrorModel::proportional_fixed(
        ErrorPoly::new(0.1, 0.1, 0.0, 0.0),
        1.0,
    ))?;
    let fit = EstimationProblem::nonparametric(eq, data, prior, error_models)?
        .fit_with(CNPO::new().numerical(true))?;
    let positive = fit.weights().iter().filter(|w| *w > 0.).count();
    println!(
        "seed={} LL={:.10} K+={} cycles={} status={:?}",
        seed,
        -0.5 * fit.objf(),
        positive,
        fit.cycles(),
        fit.stop_reason()
    );
    Ok(())
}
