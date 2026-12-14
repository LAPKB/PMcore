//! Use the same public fit, step, stop and reporting path as NPAG.
#![cfg(feature = "npbb")]
use faer::Mat;
use pmcore::algorithms::{Status, StopReason};
use pmcore::prelude::*;
use std::f64::consts::TAU;

fn location() -> ODE {
    let (native, _) = npbb::ode_with_source! {
        name: "location",
        params: [u],
        states: [central],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.0; },
        out: |_x, _t, y| { y[cp] = u; },
    };
    native
}

fn problem(eq: ODE, free: bool) -> Result<EstimationProblem<ODE, NonParametric>> {
    let data = Data::new(vec![
        Subject::builder("A").observation(0., 0.5, "cp").build(),
        Subject::builder("B").observation(0., 1., "cp").build(),
    ]);
    let prior = Theta::from_parts(
        Mat::from_fn(1, 1, |_, _| 0.),
        ParameterSpace::bounded().add("u", 0., 1.),
    )?;
    let poly = ErrorPoly::new(0.1, 0., 0., 0.);
    let err = if free {
        AssayErrorModel::additive(poly, 0.1)
    } else {
        AssayErrorModel::additive_fixed(poly, 0.)
    };
    let assay = AssayErrorModels::new().add("cp", err)?;
    EstimationProblem::nonparametric(eq, data, prior, assay)
}
fn config() -> NpbbConfig {
    NpbbConfig::new()
        .max_cycles(2)
        .max_new_sites(3)
        .local_steps(0)
        .verification(npbb::OdeOptions {
            max_patches: 128,
            max_boxes: 2047,
            ..Default::default()
        })
}

fn confirm(result: &NonParametricResult<ODE>) -> Result<()> {
    let f = result.npbb().unwrap();
    let theta = result.get_theta();
    assert_eq!(f.theta().matrix(), theta.matrix());
    assert_eq!(f.weights().to_vec(), result.weights().to_vec());
    assert_eq!(result.cycle_log().cycles().len(), result.cycles());
    let last = result.cycle_log().cycles().last().unwrap();
    assert_eq!(last.objf(), result.objf());
    assert_eq!(last.theta().matrix(), theta.matrix());
    assert_eq!(last.weights().to_vec(), result.weights().to_vec());
    assert_eq!(last.status(), result.status());
    assert!(theta.nspp() <= result.data().subjects().len());
    assert_eq!(
        result.psi().matrix().nrows(),
        result.data().subjects().len()
    );
    assert_eq!(result.psi().matrix().ncols(), theta.nspp());
    let (lo, hi) = f.bound().likelihood_interval;
    assert!(lo <= -0.5 * result.objf() && -0.5 * result.objf() <= hi);
    let summary = result.summary();
    assert_eq!(summary.objective_function, result.objf());
    assert_eq!(summary.iterations, result.cycles());
    assert_eq!(result.population_summary().parameters.len(), 1);
    assert_eq!(result.individual_summaries().len(), 2);
    let post = result.posterior()?;
    for (i, y) in [0.5_f64, 1.].into_iter().enumerate() {
        let terms = (0..theta.nspp())
            .map(|j| {
                let u = theta.matrix()[(j, 0)];
                result.weights()[j] * (-0.5 * ((y - u) / 0.1).powi(2)).exp()
            })
            .collect::<Vec<_>>();
        let z = terms.iter().sum::<f64>();
        for (j, a) in terms.iter().enumerate() {
            assert!((post.matrix()[(i, j)] - a / z).abs() < 2e-12);
        }
    }
    Ok(())
}

#[test]
fn one_algorithm_through_fit_config_enum_observer_and_controller() -> Result<()> {
    for directed in [false, true] {
        let cfg = config().directed(directed);
        let make = || problem(location(), false);
        let fit = make()?.fit_with(cfg)?;
        let via_enum = make()?.fit_with(NonParametricAlgorithm::from(cfg))?;
        let mut rows = Vec::new();
        let observed = make()?.fit_with_observer(cfg, |c: &FitController<ODE>| {
            rows.push((c.cycle(), c.n2ll(), c.status().clone()));
            CycleFlow::Continue
        })?;
        let mut c = make()?.fit_controller(cfg)?;
        assert_eq!(c.cycle(), 0);
        assert!(c.step()?.is_continue());
        assert_eq!(c.cycle(), 1);
        assert_eq!(c.psi().matrix().ncols(), c.theta().nspp());
        let next = c.step()?;
        assert_eq!(next, Status::Stop(StopReason::Converged));
        assert_eq!(c.step()?, next);
        assert_eq!(c.cycle(), 2);
        let stepped = c.finish()?;
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1], (2, fit.objf(), next));
        let expected = -TAU.ln() - 2. * 0.1_f64.ln() + 2. * ((1. + (-12.5_f64).exp()) * 0.5).ln();
        assert!((fit.objf() + 2. * expected).abs() < 1e-10);
        let f = fit.npbb().unwrap();
        assert_eq!(f.bound().stop, npbb::OdeStop::Certified);
        assert!(f.bound().gap_upper.unwrap() < 0.00014);
        assert_eq!(f.work().cached_batches, 1);
        assert_eq!(f.work().exchanges, 1);
        assert_eq!(f.work().new_sites, if directed { 3 } else { 2 });
        let model = npbb::RegionalModel::new(
            fit.equation().regional_source().unwrap(),
            fit.data(),
            fit.error_models(),
            cfg.integration,
        )?;
        let saved = serde_json::to_vec(&f.snapshot()?)?;
        for r in [&fit, &observed, &via_enum, &stepped] {
            confirm(r)?;
            assert_eq!(r.objf(), fit.objf());
            assert!(r.converged());
            let diag = r.npbb().unwrap();
            assert_eq!(diag.work(), f.work());
            assert_eq!(diag.search_stop(), f.search_stop());
            assert_eq!(serde_json::to_vec(&diag.snapshot()?)?, saved);
            let fresh =
                diag.snapshot()?
                    .recheck(&model, r.prior().parameters(), cfg.verification)?;
            assert_eq!(fresh.likelihood_interval, diag.bound().likelihood_interval);
            assert_eq!(fresh.global_upper, diag.bound().global_upper);
        }
    }
    Ok(())
}

#[test]
fn abort_or_collect_between_cycles_does_not_run_another_exchange() -> Result<()> {
    let cfg = config();
    let mut c = problem(location(), false)?.fit_controller(cfg)?;
    assert!(c.step()?.is_continue());
    let reported = (
        c.n2ll(),
        c.theta().matrix().to_owned(),
        c.psi().matrix().to_owned(),
    );
    c.request_stop();
    let partial = c.finish()?;
    assert_eq!(partial.objf(), reported.0);
    assert_eq!(partial.get_theta().matrix(), &reported.1);
    assert_eq!(partial.psi().matrix(), &reported.2);
    let stop = problem(location(), false)?
        .fit_with_observer(cfg, |_: &FitController<ODE>| CycleFlow::Stop)?;
    let mut c = problem(location(), false)?.fit_controller(cfg)?;
    c.step()?;
    let early = c.into_result()?;
    assert_eq!(early.status(), &Status::Continue);
    assert_eq!(stop.status(), &Status::Stop(StopReason::Aborted));
    assert_eq!(stop.status(), partial.status());
    for r in [&partial, &early, &stop] {
        confirm(r)?;
        assert!(!r.converged());
        assert_eq!(r.cycles(), 1);
        assert_eq!(r.objf(), stop.objf());
        let d = r.npbb().unwrap();
        assert_eq!(d.search_stop(), npbb::OdeSearchStop::Interrupted);
        assert_eq!(d.work().cached_batches, 0);
        assert_eq!(d.work().boxes, 0);
        assert_eq!(d.bound().global_upper, None);
    }
    Ok(())
}

#[test]
fn explicit_step_resumes_an_abort_but_not_a_completed_fit() -> Result<()> {
    for after in [0, 1] {
        let mut c = problem(location(), false)?.fit_controller(config())?;
        for _ in 0..after {
            assert!(c.step()?.is_continue());
        }
        c.request_stop();
        assert_eq!(c.status(), &Status::Stop(StopReason::Aborted));
        c.step()?;
        assert_eq!(c.cycle(), after + 1);
        while c.status().is_continue() {
            c.step()?;
        }
        let done = Status::Stop(StopReason::Converged);
        assert_eq!(c.status(), &done);
        c.request_stop();
        assert_eq!(c.step()?, done);
        assert_eq!(c.cycle(), 2);
        let result = c.into_result()?;
        confirm(&result)?;
        assert!(result.converged());
    }
    Ok(())
}

#[test]
fn limits_do_not_imply_convergence_and_proofs_do_not_cross_chains() -> Result<()> {
    for (cfg, reason) in [
        (config().max_new_sites(0), StopReason::EvaluationLimit),
        (config().max_cycles(1), StopReason::MaxCycles),
    ] {
        let result = problem(location(), false)?.fit_with(cfg.replay_only())?;
        confirm(&result)?;
        assert_eq!(result.status(), &Status::Stop(reason));
        assert!(!result.converged());
        assert_eq!(result.npbb().unwrap().bound().gap_upper, None);
    }
    let first = problem(location(), false)?.fit_with(config())?;
    let sites = first.get_theta().matrix().to_owned();
    let second = first.chain(NpagConfig::new().max_cycles(1).progress(false))?;
    assert_eq!(second.prior().matrix(), &sites);
    assert!(second.npbb().is_none());
    let third = second.chain(config())?;
    confirm(&third)?;
    Ok(())
}

#[test]
fn mismatched_inputs_fail_before_the_first_cycle() -> Result<()> {
    let opaque = pharmsol::ode! {
        name: "opaque", params:[u],states:[central],outputs:[cp],
        diffeq: |_x,_t,dx| {dx[central]=0.0;},
        out: |_x,_t,y| {y[cp]=u;},
    };
    for (eq, free, cfg, msg) in [
        (opaque, false, config(), "ode_with_source"),
        (location(), true, config(), "fixed assay"),
        (location(), false, config().max_cycles(0), "one cycle"),
        (
            location(),
            false,
            config().verification(npbb::OdeOptions {
                max_boxes: 0,
                ..Default::default()
            }),
            "budget",
        ),
    ] {
        let err = problem(eq, free)?.fit_controller(cfg).err().unwrap();
        assert!(err.to_string().contains(msg), "{err}");
    }
    Ok(())
}

#[test]
fn a_misspecified_curve_can_be_maximized_exactly() -> Result<()> {
    // At every u the model predicts the same concentration at both times.
    // The pointwise assay ceiling allows predictions 0 and 2, separately.
    // Shared u gives log k(u) = -log(2*pi) - 1 - (u-1)^2.
    let subject = Subject::builder("A")
        .observation(0., 0., "cp")
        .observation(1., 2., "cp")
        .build();
    let data = Data::new(vec![subject]);
    let prior = Theta::from_parts(
        Mat::from_fn(1, 1, |_, _| 1.),
        ParameterSpace::bounded().add("u", 0., 2.),
    )?;
    let errors = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
    )?;
    let result = EstimationProblem::nonparametric(location(), data, prior, errors)?
        .fit_with(NonParametricAlgorithm::npbb())?;
    let opt = -TAU.ln() - 1.;
    let diag = result.npbb().unwrap().bound();
    assert!(diag.likelihood_interval.0 <= opt && opt <= diag.likelihood_interval.1);
    assert!((result.objf() + 2. * opt).abs() < 1e-10);
    assert_eq!(diag.stop, npbb::OdeStop::Certified);
    let u = diag.global_upper.unwrap();
    assert!(opt <= u && u <= opt + 0.001);
    assert!((-TAU.ln() - u) >= 0.999);
    Ok(())
}

#[cfg(feature = "dsl")]
#[test]
fn single_source_dsl_uses_the_same_fit_as_the_native_declaration() -> Result<()> {
    use pharmsol::dsl::{compile_module_source_to_runtime, CompiledRuntimeModel};
    let text = "name = location\nkind = ode\nparams = u\nstates = central\noutputs = cp\ndx(central) = 0\nout(cp) = u\n";
    let compiled = compile_module_source_to_runtime(text, None, |_, _| {})?;
    let CompiledRuntimeModel::Ode(model) = compiled else {
        anyhow::bail!("expected an ODE");
    };
    let reference = problem(location(), false)?.fit_with(config())?;
    let fitted = EstimationProblem::nonparametric(
        model,
        reference.data().clone(),
        reference.prior().clone(),
        reference.error_models().clone(),
    )?
    .fit_with(config())?;
    assert_eq!(fitted.equation().regional_source(), Some(text));
    assert_eq!(reference.objf(), fitted.objf());
    assert_eq!(reference.get_theta().matrix(), fitted.get_theta().matrix());
    assert_eq!(reference.weights().to_vec(), fitted.weights().to_vec());
    assert_eq!(reference.status(), fitted.status());
    assert_eq!(
        reference.npbb().unwrap().bound().likelihood_interval,
        fitted.npbb().unwrap().bound().likelihood_interval
    );
    Ok(())
}

#[test]
fn posterior_uses_patient_order_even_when_raw_likelihoods_underflow() -> Result<()> {
    let obs = [("Z", 7.), ("A", -6.), ("C", 7.)];
    let data = Data::new(
        obs.iter()
            .map(|&(id, y)| Subject::builder(id).observation(0., y, "cp").build())
            .collect(),
    );
    let prior = Theta::from_parts(
        Mat::from_fn(2, 1, |i, _| i as f64),
        ParameterSpace::bounded().add("u", 0., 1.),
    )?;
    let assay = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.1, 0., 0., 0.), 0.),
    )?;
    let fit = EstimationProblem::nonparametric(location(), data, prior, assay)?
        .fit_with(config().max_new_sites(0).replay_only())?;
    // The highest conditional density in every row is below exp(-1798).
    // Only the opposite component has negligible posterior mass.
    assert!(fit.objf().is_finite() && fit.objf() > 10_000.);
    let theta = fit.get_theta();
    let post = fit.posterior()?;
    assert_eq!(post.matrix().nrows(), 3);
    assert_eq!(post.matrix().ncols(), 2);
    for (i, patient) in fit.data().subjects().into_iter().enumerate() {
        let target = if patient.id() == "A" { 0. } else { 1. };
        let j = (0..2).find(|&j| theta.matrix()[(j, 0)] == target).unwrap();
        assert!((post.matrix()[(i, j)] - 1.).abs() < 1e-12);
    }
    let optimum =
        3. * (-1800. - 0.5 * TAU.ln() - 0.1_f64.ln()) + 2. * (2_f64 / 3.).ln() - 3_f64.ln();
    assert!((-0.5 * fit.objf() - optimum).abs() < 1e-8);
    Ok(())
}

#[test]
fn paired_censoring_uses_both_tails_and_one_shared_parameter() -> Result<()> {
    use pharmsol::Censor;
    let subject = Subject::builder("p")
        .censored_observation(0., 0.5, "cp", Censor::BLOQ)
        .censored_observation(1., 0.5, "cp", Censor::ALOQ)
        .build();
    let prior = Theta::from_parts(
        Mat::from_fn(1, 1, |_, _| 0.5),
        ParameterSpace::bounded().add("u", 0., 1.),
    )?;
    let errors = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
    )?;
    let fitted =
        EstimationProblem::nonparametric(location(), Data::new(vec![subject]), prior, errors)?
            .fit_with(NpbbConfig::new())?;
    // For one subject each location contributes p*(1-p) <= 1/4. The
    // support at the threshold attains this for any fixed positive SD.
    let opt = 0.25_f64.ln();
    let b = fitted.npbb().unwrap().bound();
    assert!(b.likelihood_interval.0 <= opt && opt <= b.likelihood_interval.1);
    assert!((-0.5 * fitted.objf() - opt).abs() < 1e-10);
    assert!(b.global_upper.is_some_and(|upper| upper >= opt));
    assert_eq!(b.stop, npbb::OdeStop::Certified);
    Ok(())
}
