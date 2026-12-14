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
    let config = NpbbConfig::new().max_new_sites(512).local_steps(10);
    let problem = EstimationProblem::nonparametric(equation, training, grid, assays)?;
    let result = problem.fit_with(config)?;
    let fit = result.npbb().expect("NPBB diagnostics");
    let bound = fit.bound();
    println!(
        "Cycles = {}, support points = {}, new trial sites = {}",
        result.cycles(),
        result.get_theta().nspp(),
        fit.work().new_sites
    );
    println!("Log likelihood = {:.8}", -0.5 * result.objf());
    println!("Verified log likelihood in {:?}", bound.likelihood_interval);
    if let (Some(upper), Some(gap)) = (bound.global_upper, bound.gap_upper) {
        println!("Global upper bound = {upper:?}, remaining gain at most {gap:?}");
    } else {
        println!("No finite global upper bound was established");
    }
    println!(
        "Search {:?}, verification {:?}",
        fit.search_stop(),
        bound.stop
    );

    // Check the saved population and its witness against this exact problem.
    let model = npbb::RegionalModel::new(
        result.equation().regional_source().expect("source"),
        result.data(),
        result.error_models(),
        config.integration,
    )?;
    let saved = fit.snapshot()?;
    let checked = saved.recheck(&model, &domain, config.verification)?;
    anyhow::ensure!(
        checked.likelihood_interval == bound.likelihood_interval
            && checked.global_upper == bound.global_upper
            && checked.gap_upper == bound.gap_upper,
        "verification changed on replay"
    );
    Ok(())
}
