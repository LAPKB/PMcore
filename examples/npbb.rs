//! Fit eight synthetic subjects through the standard PMcore API.
//! cargo run --release --features npbb --example npbb

use pmcore::prelude::*;

type Record = (f64, f64, f64, f64); // first time, value, later time, value

fn data(records: &[Record], group: &str) -> Data {
    Data::new(
        records
            .iter()
            .enumerate()
            .map(|(i, &(t, y, later, z))| {
                let b = Subject::builder(format!("{group}-{i}")).bolus(0., 100., "iv");
                b.observation(t, y, "cp")
                    .observation(later, z, "cp")
                    .build()
            })
            .collect(),
    )
}

fn main() -> Result<()> {
    let (equation, _) = npbb::ode_with_source! {
        name: "example",
        params: [clearance, volume],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = bolus[iv] - (clearance/volume)*x[central];
        },
        out: |x, _t, y| { y[cp] = x[central]/volume; },
    };
    let assays = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.35, 0., 0., 0.), 0.),
    )?;
    let training = [
        (0.50, 9.40, 4.0, 6.70),
        (0.25, 4.70, 3.0, 2.50),
        (0.75, 9.45, 3.5, 7.15),
        (0.50, 4.35, 4.0, 1.80),
        (0.25, 9.80, 5.0, 5.90),
        (0.75, 4.10, 4.5, 1.70),
        (0.50, 9.55, 3.0, 7.35),
        (0.50, 4.55, 5.0, 1.40),
    ];
    let training = data(&training, "train");
    let domain = ParameterSpace::bounded()
        .add("clearance", 0.5, 6.)
        .add("volume", 8., 24.);
    let grid = Theta::sobol_with_seed(&domain, 64, 42)?;
    let problem = EstimationProblem::nonparametric(equation, training, grid, assays)?;

    // For a deeper search, pass NpbbConfig::new().branching(true) instead.
    let fit = problem.fit_with(NonParametricAlgorithm::npbb())?;
    println!("Log likelihood = {:.8}", -0.5 * fit.objf());
    println!("Support points = {}", fit.get_theta().nspp());

    // Optional. Leave out this call when you only need the fitted population.
    let proof = fit.certify()?;
    println!("Verified log likelihood in {:?}", proof.likelihood_interval);
    match proof.gap_upper {
        Some(gap) => println!("Remaining gain at most {gap} log-likelihood units"),
        None => println!("No finite global upper bound was established"),
    }
    println!(
        "Proved within 0.001 LL of the global maximum? {}",
        proof.is_certified()
    );
    Ok(())
}
