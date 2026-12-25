//! Write your own algorithm, and compare it with NPAG.
//!
//! `RandomSearch` looks for better support points by trying random points near the current ones.
//! It provides only `step` and `converged`; PMcore handles the cycle log, the cycle limit, the
//! stop file and the result.

use pmcore::prelude::*;
use rand::{rngs::StdRng, RngExt, SeedableRng};

/// Tries random points around each support point, closer and closer.
struct RandomSearch {
    /// Points to try around each support point in every cycle.
    tries: usize,
    /// How far to look, as a fraction of each parameter's range.
    spread: f64,
    rng: StdRng,
    error_optimizer: ErrorModelOptimizer,
}

impl RandomSearch {
    fn new(seed: u64) -> Self {
        Self {
            tries: 5,
            spread: 0.2,
            rng: StdRng::seed_from_u64(seed),
            error_optimizer: ErrorModelOptimizer::new(ErrorModelOptimizerConfig::new()),
        }
    }

    /// The support points of `solution`, and random points near them.
    fn explore(&mut self, solution: &NPSolution) -> Result<Theta> {
        let mut theta = solution.theta().clone();
        let ranges = theta.parameters().finite_ranges();
        for point in solution.theta().matrix().row_iter() {
            for _ in 0..self.tries {
                let candidate: Vec<f64> = point
                    .iter()
                    .zip(&ranges)
                    .map(|(value, (lower, upper))| {
                        value + self.spread * (upper - lower) * self.rng.random_range(-1.0..1.0)
                    })
                    .collect();
                // Keeps the point within the bounds, and skips it if it's too close to another.
                theta.suggest_point(&candidate, 1e-4)?;
            }
        }
        Ok(theta)
    }
}

impl NonParametricRunner for RandomSearch {
    fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
        let theta = match state.solution() {
            None => state.prior().clone(),
            Some(previous) => self.explore(previous)?,
        };
        let estimate = state.estimate(theta, false)?;
        let solution = state.condense(estimate, 1e-3, 1e-8)?;
        self.error_optimizer.optimize(state, solution)
    }

    fn converged<E: Equation>(&mut self, state: &FitState<E>, solution: &NPSolution) -> bool {
        // Look closer by when a cycle brings little.
        if state
            .log_likelihood_change(solution)
            .is_some_and(|change| change < 0.1)
        {
            self.spread *= 0.7;
        }
        self.spread < 1e-3
    }
}

fn main() -> Result<()> {
    let equation = ode! {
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
    };
    let data = data::read_pmetrics("examples/bimodal_ke/bimodal_ke.csv")?;
    let parameters = ParameterSpace::bounded()
        .add("ke", 0.001, 3.0)
        .add("v", 25.0, 250.0);
    let observation_models = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(0.0, 0.5, 0.0, 0.0),
            lambda: Coefficient::Estimate(0.5),
        },
    )?;
    let problem = EstimationProblem::nonparametric(
        equation,
        data,
        Theta::sobol(&parameters, 500)?,
        observation_models,
    )?;

    // A custom algorithm is used like a built-in one.
    let npag = problem.clone().fit_with(NPAG::new().progress(false))?;
    let custom = problem.clone().fit_with(RandomSearch::new(42))?;
    for (name, result) in [("NPAG", &npag), ("RandomSearch", &custom)] {
        let Some(ObservationModel::AssayAdditive { lambda, .. }) =
            result.observation_models().get("cp")
        else {
            anyhow::bail!("expected an additive CP assay");
        };
        println!(
            "{name:>12}: -2LL {:.2}, {} support points, {} cycles, lambda {:.1e}, {:?}",
            result.objf(),
            result.theta().nspp(),
            result.cycles(),
            lambda.value(),
            result.stop_reason(),
        );
    }

    // It can be watched, stopped, and continued with another algorithm too.
    let result = problem
        .fit_controller(RandomSearch::new(42))?
        .run_until(|cycle| cycle.cycle() >= 20)?
        .chain(NPOD::new().progress(false))?;
    println!(
        "20 cycles of RandomSearch, then NPOD: -2LL {:.2}",
        result.objf()
    );

    Ok(())
}
