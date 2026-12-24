//! A terminal CNPO callback must describe a law PMcore can return.
use super::support;
use faer::Mat;
use pharmsol::dsl::RuntimeAnalyticalModel;
use pmcore::algorithms::{Status, StopReason};
use pmcore::prelude::*;
use pmcore_algorithms::{cnpo, CnpoResult, CNPO};

fn oral(
    ka: f64,
    missing: bool,
) -> Result<EstimationProblem<RuntimeAnalyticalModel, NonParametric>> {
    let runtime = support::analytical(support::ORAL)?;
    let theta = Theta::from_parts(
        Mat::from_fn(1, 2, |_, j| [support::KE, ka][j]),
        ParameterSpace::bounded()
            .add("ke", 0.1, 0.4)
            .add("ka", 0.2, 1.),
    )?;
    let assay = support::assay(0.2)?;
    EstimationProblem::nonparametric(runtime, support::oral_data(missing), theta, assay)
}

#[test]
fn singular_nominal_predictions_fail_before_terminal_notification() -> Result<()> {
    // The pinned nominal absorption kernel divides by ka - ke. The directed
    // matrix exponential has a finite limit, even at a missing sample.
    let cfg = CNPO::new().max_cycles(1).max_new_sites(0);
    for (missing, cfg) in [
        (false, cfg),
        (true, cfg.verification(support::budget(1, 1))),
    ] {
        let problem = oral(0.25, missing)?;
        let mut c = problem.clone().fit_controller(cfg)?;
        let error = c.step().unwrap_err();
        assert!(error.to_string().contains("analytical"), "{error:?}");
        assert!(c.stop_reason().is_none());
        assert!(c.last_cycle().is_none());
        assert!(c.into_result().is_err());

        let mut calls = 0;
        let result = problem.fit_controller(cfg)?.run_until(|_| {
            calls += 1;
            false
        });
        assert!(result.is_err());
        assert_eq!(calls, 0);
    }
    Ok(())
}

#[test]
fn checked_terminal_step_is_stable_through_collection() -> Result<()> {
    let problem = oral(0.5, true)?;
    let cfg = CNPO::new()
        .max_cycles(1)
        .max_new_sites(0)
        .verification(support::budget(1, 1));
    let mut c = problem.clone().fit_controller(cfg)?;
    let status = c.step()?.unwrap().status().clone();
    assert_eq!(status, Status::Stop(StopReason::Converged));
    assert!(c.step()?.is_none());
    assert_eq!(c.last_cycle().unwrap().cycle(), 1);
    let fit = c.finish()?;
    let mut seen = Vec::new();
    let observed = problem.fit_controller(cfg)?.run_until(|cycle| {
        seen.push((cycle.status().clone(), cycle.objf()));
        false
    })?;
    assert_eq!(seen, [(status, fit.objf())]);
    assert_eq!(observed.objf(), fit.objf());
    assert_eq!(observed.psi(), fit.psi());
    assert_eq!(
        serde_json::to_vec(observed.cycle_log())?,
        serde_json::to_vec(fit.cycle_log())?
    );
    assert_eq!(fit.cnpo().unwrap().work().analytical_checks, 1);
    assert_eq!(observed.cnpo().unwrap().work(), fit.cnpo().unwrap().work());
    Ok(())
}

#[test]
fn interrupted_analytical_collection_still_checks_the_checkpoint() -> Result<()> {
    let problem = oral(0.9, false)?;
    let cfg = CNPO::new().max_cycles(2).local_steps(0).max_new_sites(1);
    let mut c = problem.clone().fit_controller(cfg)?;
    assert!(c.step()?.unwrap().status().is_continue());
    let snapshot = c.into_result()?;
    let stopped = problem.fit_controller(cfg)?.run_until(|_| true)?;
    assert!(snapshot.stop_reason().is_none());
    assert_eq!(stopped.stop_reason(), Some(StopReason::Aborted));
    assert_eq!(snapshot.objf(), stopped.objf());
    assert_eq!(snapshot.psi(), stopped.psi());
    assert_eq!(snapshot.weights().to_vec(), stopped.weights().to_vec());
    assert_eq!(snapshot.theta().matrix(), stopped.theta().matrix());
    for fit in [&snapshot, &stopped] {
        let last = fit.cycle_log().cycles().last().unwrap();
        assert_eq!(last.status().stop_reason(), fit.stop_reason());
        assert_eq!(last.objf(), fit.objf());
        assert_eq!(last.theta().matrix(), fit.theta().matrix());
        assert_eq!(last.weights().to_vec(), fit.weights().to_vec());
        let report = fit.cnpo().unwrap();
        assert_eq!(report.search_stop(), cnpo::OdeSearchStop::Interrupted);
        assert_eq!(report.work().analytical_checks, 1);
        report.snapshot()?;
    }
    Ok(())
}
