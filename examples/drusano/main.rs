mod model;
use anyhow::Result;
use pmcore::prelude::*;

fn main() -> Result<()> {
    let data = data::read_pmetrics("examples/drusano/data.csv")?;
    let prior = Theta::sobol_default(&model::parameters())?;
    let errors = model::errors(AssayErrorModel::proportional(
        ErrorPoly::new(0.1, 0.1, 0.0, 0.0),
        1.0,
    ))?;
    EstimationProblem::nonparametric(model::equation(), data, prior, errors)?
        .fit_with(NonParametricAlgorithm::npag())?;
    Ok(())
}
