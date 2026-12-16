//! A terminal NPBB callback must describe a law PMcore can return.
use faer::Mat;
use pharmsol::dsl::{
    compile_module_source_to_runtime, CompiledRuntimeModel, RuntimeAnalyticalModel,
};
use pmcore::algorithms::{Status, StopReason};
use pmcore::prelude::*;

fn oral(
    ka: f64,
    missing: bool,
) -> Result<EstimationProblem<RuntimeAnalyticalModel, NonParametric>> {
    let source = r#"
name = oral
kind = analytical
params = ke, ka
states = depot, central
outputs = cp
bolus(oral) -> depot
structure = one_compartment_with_absorption
out(cp) = central
"#;
    let CompiledRuntimeModel::Analytical(runtime) =
        compile_module_source_to_runtime(source, None, |_, _| {})?
    else {
        panic!("expected analytical driver")
    };
    let ke = 0.25_f64;
    let p = Subject::builder("p").bolus(0., 6., "oral");
    let p = if missing {
        p.observation(0., 0., "cp").missing_observation(2., "cp")
    } else {
        p.observation(2., 12. * ke * (-2. * ke).exp(), "cp")
    };
    let theta = Theta::from_parts(
        Mat::from_fn(1, 2, |_, j| [ke, ka][j]),
        ParameterSpace::bounded()
            .add("ke", 0.1, 0.4)
            .add("ka", 0.2, 1.),
    )?;
    let assay = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.2, 0., 0., 0.), 0.),
    )?;
    EstimationProblem::nonparametric(runtime, Data::new(vec![p.build()]), theta, assay)
}

#[test]
fn singular_nominal_predictions_fail_before_terminal_notification() -> Result<()> {
    // The pinned nominal absorption kernel divides by ka - ke. The directed
    // matrix exponential has a finite limit, even at a missing sample.
    let cfg = NpbbConfig::new().max_cycles(1).max_new_sites(0);
    for (missing, cfg) in [(false, cfg.replay_only()), (true, cfg.cover_budget(1, 1))] {
        let problem = oral(0.25, missing)?;
        let mut c = problem.clone().fit_controller(cfg)?;
        let error = c.step().unwrap_err();
        assert!(error.to_string().contains("analytical"), "{error:?}");
        assert_eq!(c.status(), &Status::Continue);
        assert!(c.into_result().is_err());

        let mut calls = 0;
        let result = problem.fit_with_observer(cfg, |_: &FitController<_>| {
            calls += 1;
            CycleFlow::Continue
        });
        assert!(result.is_err());
        assert_eq!(calls, 0);
    }
    Ok(())
}

#[test]
fn checked_terminal_step_is_stable_through_collection() -> Result<()> {
    let problem = oral(0.5, true)?;
    let cfg = NpbbConfig::new()
        .max_cycles(1)
        .max_new_sites(0)
        .cover_budget(1, 1);
    let mut c = problem.clone().fit_controller(cfg)?;
    let status = c.step()?;
    assert_eq!(status, Status::Stop(StopReason::Converged));
    assert_eq!(c.step()?, status);
    assert_eq!(c.cycle(), 1);
    let fit = c.finish()?;
    let mut seen = Vec::new();
    let observed = problem.fit_with_observer(cfg, |c: &FitController<_>| {
        seen.push((c.status().clone(), c.n2ll()));
        CycleFlow::Continue
    })?;
    assert_eq!(seen, [(status, fit.objf())]);
    assert_eq!(observed.objf(), fit.objf());
    assert_eq!(observed.psi(), fit.psi());
    assert_eq!(
        serde_json::to_vec(observed.cycle_log())?,
        serde_json::to_vec(fit.cycle_log())?
    );
    assert_eq!(fit.npbb().unwrap().work().analytical_checks, 1);
    assert_eq!(observed.npbb().unwrap().work(), fit.npbb().unwrap().work());
    Ok(())
}

#[test]
fn interrupted_analytical_collection_still_checks_the_checkpoint() -> Result<()> {
    let problem = oral(0.9, false)?;
    let cfg = NpbbConfig::new()
        .max_cycles(2)
        .local_steps(0)
        .max_new_sites(1)
        .replay_only();
    let mut c = problem.clone().fit_controller(cfg)?;
    assert_eq!(c.step()?, Status::Continue);
    let snapshot = c.into_result()?;
    let stopped = problem.fit_with_observer(cfg, |_: &FitController<_>| CycleFlow::Stop)?;
    assert_eq!(snapshot.status(), &Status::Continue);
    assert_eq!(stopped.status(), &Status::Stop(StopReason::Aborted));
    assert_eq!(snapshot.objf(), stopped.objf());
    assert_eq!(snapshot.psi(), stopped.psi());
    assert_eq!(snapshot.weights().to_vec(), stopped.weights().to_vec());
    assert_eq!(snapshot.get_theta().matrix(), stopped.get_theta().matrix());
    for fit in [&snapshot, &stopped] {
        let last = fit.cycle_log().cycles().last().unwrap();
        assert_eq!(last.status(), fit.status());
        assert_eq!(last.objf(), fit.objf());
        assert_eq!(last.theta().matrix(), fit.get_theta().matrix());
        assert_eq!(last.weights().to_vec(), fit.weights().to_vec());
        let report = fit.npbb().unwrap();
        assert_eq!(report.search_stop(), npbb::OdeSearchStop::Interrupted);
        assert_eq!(report.work().analytical_checks, 1);
        report.snapshot()?;
    }
    Ok(())
}
