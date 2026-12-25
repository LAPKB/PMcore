//! Algorithms written outside the crate, with only what the prelude exports.

use pmcore::prelude::*;

fn problem() -> Result<EstimationProblem<ODE, NonParametric>> {
    problem_with_error(0.0)
}

/// The same problem, with `lambda` added to an assay error of 0.1.
fn problem_with_error(lambda: f64) -> Result<EstimationProblem<ODE, NonParametric>> {
    let equation = ode! {
        name: "custom_algorithm",
        params: [ke, v],
        states: [central],
        outputs: [cp],
        diffeq: |x, _t, dx| {
            dx[central] = bolus[iv] - ke * x[central];
        },
        out: |x, _t, y| {
            y[cp] = x[central] / v;
        },
    };
    let subjects = [(0.2, 50.0), (0.5, 80.0), (1.0, 120.0)]
        .into_iter()
        .enumerate()
        .map(|(i, (ke, v)): (usize, (f64, f64))| {
            let cp = |t: f64| 100.0 / v * (-ke * t).exp();
            Subject::builder(format!("{i}"))
                .bolus(0.0, 100.0, "iv")
                .observation(1.0, cp(1.0), "cp")
                .observation(2.0, cp(2.0), "cp")
                .observation(4.0, cp(4.0), "cp")
                .build()
        })
        .collect();
    let parameters = ParameterSpace::bounded()
        .add("ke", 0.001, 3.0)
        .add("v", 25.0, 250.0);
    let observation_models = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(0.1, 0.0, 0.0, 0.0),
            lambda: Coefficient::Estimate(lambda),
        },
    )?;
    EstimationProblem::nonparametric(
        equation,
        Data::new(subjects),
        Theta::sobol(&parameters, 20)?,
        observation_models,
    )
}

/// Tries a point on either side of every support point, in each parameter.
struct Neighbors {
    step: f64,
    max_cycles: usize,
}

impl Neighbors {
    fn new() -> Self {
        Self {
            step: 0.1,
            max_cycles: 200,
        }
    }
}

impl NonParametricRunner for Neighbors {
    fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
        let theta = match state.solution() {
            None => state.prior().clone(),
            Some(previous) => {
                let mut theta = previous.theta().clone();
                let ranges = theta.parameters().finite_ranges();
                for point in previous.theta().matrix().row_iter() {
                    let point: Vec<f64> = point.iter().copied().collect();
                    for (i, (lower, upper)) in ranges.iter().enumerate() {
                        for direction in [-1.0, 1.0] {
                            let mut candidate = point.clone();
                            candidate[i] += direction * self.step * (upper - lower);
                            theta.suggest_point(&candidate, 1e-4)?;
                        }
                    }
                }
                theta
            }
        };
        let estimate = state.estimate(theta, false)?;
        state.condense(estimate, 1e-3, 1e-8)
    }

    fn converged<E: Equation>(&mut self, state: &FitState<E>, solution: &NPSolution) -> bool {
        if state
            .log_likelihood_change(solution)
            .is_some_and(|change| change < 1e-2)
        {
            self.step /= 2.0;
        }
        self.step < 1e-3
    }

    fn max_cycles(&self) -> usize {
        self.max_cycles
    }
}

#[test]
fn external_estimators_can_use_the_same_prediction_grid() -> Result<()> {
    let problem = problem()?;
    let data = problem.data();
    let events = |d: &Data| d.subjects()[0].occasions()[0].events().len();

    let observed = PredictionGrid::new().expand(data)?;
    let expanded = PredictionGrid::every(0.5).tad(2.0).expand(data)?;
    assert_eq!(events(&observed), events(data));
    assert!(events(&expanded) > events(data));
    assert!(PredictionGrid::every(0.0).expand(data).is_err());
    assert!(PredictionGrid::new().tad(2.0).expand(data).is_err());
    Ok(())
}

#[test]
fn a_custom_runner_gets_the_whole_engine() -> Result<()> {
    let result = problem()?.fit_with(Neighbors::new())?;
    assert_eq!(result.stop_reason(), Some(StopReason::Converged));

    // It's a sound algorithm, so it finds a fit about as good as NPAG's.
    let npag = problem()?.fit_with(NPAG::new().progress(false))?;
    assert!(
        (result.objf() - npag.objf()).abs() < 0.5,
        "{} and {}",
        result.objf(),
        npag.objf()
    );
    assert_eq!(result.cycle_log().cycles().len(), result.cycles());
    assert_eq!(result.cycle_log().cycles()[0].delta_objf(), None);
    assert_eq!(
        result
            .predictions(PredictionGrid::new())?
            .predictions()
            .len(),
        9
    );

    let capped = Neighbors {
        max_cycles: 2,
        ..Neighbors::new()
    };
    let result = problem()?.fit_with(capped)?;
    assert_eq!(result.cycles(), 2);
    assert_eq!(result.stop_reason(), Some(StopReason::MaxCycles));
    Ok(())
}

#[test]
fn a_custom_runner_can_be_stepped_stopped_and_chained() -> Result<()> {
    let mut fit = problem()?.fit_controller(Neighbors::new())?;
    let mut seen = 0;
    while let Some(cycle) = fit.step()? {
        seen = cycle.cycle();
        if seen == 3 {
            fit.request_stop();
        }
    }
    assert_eq!(seen, 3);
    assert_eq!(fit.stop_reason(), Some(StopReason::Aborted));
    assert_eq!(
        fit.last_cycle().unwrap().status().stop_reason(),
        fit.stop_reason()
    );

    let first = fit.into_result()?;
    let objf = first.objf();
    let second = first.chain(Neighbors::new())?;
    assert!(second.objf() <= objf + 1e-6);
    Ok(())
}

/// A combination of algorithms, alongside the custom runners.
struct Combined;

impl<E: Equation + EquationMetadataSource> Algorithm<E, NonParametric> for Combined {
    type Output = NonParametricResult<E>;

    fn fit(self, problem: EstimationProblem<E, NonParametric>) -> Result<Self::Output> {
        assert_eq!(problem.data().subjects().len(), 3);
        assert_eq!(problem.prior().nspp(), 20);
        problem
            .fit_with(NPAG::new().progress(false).max_cycles(3))?
            .chain(Neighbors::new())
    }
}

#[test]
fn algorithms_can_be_combined() -> Result<()> {
    let result = problem()?.fit_with(Combined)?;
    assert_eq!(result.stop_reason(), Some(StopReason::Converged));
    Ok(())
}

/// Changes the error models, then fails in the given way once `fail_at` is reached.
struct Faulty {
    fail_at: usize,
    calls: usize,
    fault: Fault,
}

enum Fault {
    Error,
    NoFittedOutputs,
    NoPoints,
    WrongSubjects,
    WrongParameters,
}

impl NonParametricRunner for Faulty {
    fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
        self.calls += 1;
        let good = state.estimate(state.prior().clone(), false)?;
        if self.calls != self.fail_at {
            return Ok(good);
        }

        let changed = state.observation_models().with_assay_factor("cp", 50.0)?;
        state.set_observation_models(changed);
        let nspp = good.theta().nspp();
        match self.fault {
            Fault::Error => anyhow::bail!("on purpose"),
            Fault::NoFittedOutputs => {
                state.set_observation_models(
                    ObservationModels::new().add("cp", ObservationModel::PredictOnly)?,
                );
                state.estimate(state.prior().clone(), false)
            }
            Fault::NoPoints => {
                let none =
                    Theta::from_parts(faer::Mat::zeros(0, 2), good.theta().parameters().clone())?;
                let psi = Psi::from(faer::Mat::<f64>::zeros(3, 0));
                NPSolution::optimal(none, psi)
            }
            Fault::WrongSubjects => NPSolution::optimal(
                good.theta().clone(),
                Psi::from(faer::Mat::<f64>::from_fn(2, nspp, |_, _| 1.0)),
            ),
            Fault::WrongParameters => {
                let other = ParameterSpace::bounded()
                    .add("a", 0.0, 1.0)
                    .add("b", 0.0, 1.0);
                let theta = Theta::from_parts(good.theta().matrix().clone(), other)?;
                NPSolution::optimal(theta, good.psi().clone())
            }
        }
    }

    fn converged<E: Equation>(&mut self, _state: &FitState<E>, _solution: &NPSolution) -> bool {
        false
    }

    fn max_cycles(&self) -> usize {
        3
    }
}

#[test]
fn a_faulty_step_is_reported_and_leaves_the_fit_as_it_was() -> Result<()> {
    for (fault, message) in [
        (Fault::Error, "on purpose"),
        (Fault::NoFittedOutputs, "fitted outputs"),
        (Fault::NoPoints, "solution has no support points"),
        (Fault::WrongSubjects, "2 subjects, but the data has 3"),
        (Fault::WrongParameters, "other parameters"),
    ] {
        let mut fit = problem()?.fit_controller(Faulty {
            fail_at: 2,
            calls: 0,
            fault,
        })?;
        fit.step()?;
        let before = fit.observation_models().clone();

        let err = fit.step().map(|_| ()).expect_err(message);
        assert!(err.to_string().contains(message), "{err}");
        assert_eq!(fit.observation_models(), &before);
        assert_eq!(fit.last_cycle().map(NPCycle::cycle), Some(1));

        // Stepping again retries the same cycle.
        assert_eq!(fit.step()?.map(NPCycle::cycle), Some(2));
        assert_eq!(fit.finish()?.cycles(), 3);
    }
    Ok(())
}

/// Optimizes the error models, which start from a factor that is far too large.
struct OptimizesErrors(ErrorModelOptimizer);

impl NonParametricRunner for OptimizesErrors {
    fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
        let estimate = state.estimate(state.prior().clone(), false)?;
        self.0.optimize(state, estimate)
    }

    fn converged<E: Equation>(&mut self, _state: &FitState<E>, _solution: &NPSolution) -> bool {
        false
    }

    fn max_cycles(&self) -> usize {
        5
    }
}

#[test]
fn a_custom_runner_can_optimize_the_error_models() -> Result<()> {
    let optimizer = ErrorModelOptimizer::new(ErrorModelOptimizerConfig::new());
    let result = problem_with_error(1.0)?.fit_with(OptimizesErrors(optimizer))?;

    let factor = |cycle: &NPCycle| {
        cycle
            .observation_models()
            .get("cp")
            .unwrap()
            .assay_factor()
            .unwrap()
    };
    let cycles = result.cycle_log().cycles();
    assert_ne!(factor(&cycles[0]), factor(&cycles[4]));
    assert!(cycles[4].objf() < cycles[0].objf());
    Ok(())
}

/// Leaves the support points where they are and finds their weights by expectation-maximization.
/// Computes Ψ once, and drops the points that end up with no weight.
struct Em;

impl NonParametricRunner for Em {
    fn step<E: Equation>(&mut self, state: &mut FitState<E>) -> Result<NPSolution> {
        let Some(previous) = state.solution() else {
            assert_eq!(state.cycle(), 1);
            let theta = state.prior().clone();
            let psi = state.compute_psi(&theta, false)?;
            let weights = Weights::uniform(theta.nspp());
            return NPSolution::with_weights(theta, psi, weights);
        };
        assert_eq!(
            Some(state.cycle()),
            state.last_cycle().map(|last| last.cycle() + 1)
        );

        // The new weight of a point is its mean posterior probability.
        let posterior = Posterior::calculate(previous.psi(), previous.weights())?;
        let nsub = posterior.matrix().nrows() as f64;
        let weights: Vec<f64> = posterior
            .matrix()
            .col_iter()
            .map(|point| point.iter().sum::<f64>() / nsub)
            .collect();

        let keep: Vec<usize> = (0..weights.len()).filter(|&i| weights[i] > 1e-8).collect();
        let sum: f64 = keep.iter().map(|&i| weights[i]).sum();
        let weights = keep.iter().map(|&i| weights[i] / sum).collect();
        previous.select(&keep, Weights::from_vec(weights))
    }

    fn converged<E: Equation>(&mut self, state: &FitState<E>, solution: &NPSolution) -> bool {
        // Still the cycle that `step` just ran.
        assert_eq!(
            state.cycle(),
            state.last_cycle().map_or(0, NPCycle::cycle) + 1
        );
        state
            .log_likelihood_change(solution)
            .is_some_and(|change| change < 1e-6)
    }
}

/// EM and Burke's method solve the same problem for a fixed set of points. The objective only
/// agrees if dropping points keeps the scale of Ψ.
#[test]
fn a_custom_runner_can_use_its_own_weights_and_reuse_psi() -> Result<()> {
    let optimal = problem_with_error(1.0)?.fit_with(NPMAP::new())?;
    let em = problem_with_error(1.0)?.fit_with(Em)?;

    assert_eq!(em.stop_reason(), Some(StopReason::Converged));
    assert!(em.theta().nspp() < optimal.theta().nspp());
    assert!(
        (em.objf() - optimal.objf()).abs() < 1e-2,
        "{} and {}",
        em.objf(),
        optimal.objf()
    );
    Ok(())
}
