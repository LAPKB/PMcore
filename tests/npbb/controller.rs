//! Use the same public fit, step, stop and reporting path as NPAG.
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
    assert_eq!(result.npbb_work(), Some(f.work()));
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
        let proof = fit.certify()?;
        assert!(proof.is_certified());
        assert_eq!(proof.gap_upper, f.bound().gap_upper);
        assert_eq!(proof.work, f.bound().work);
        assert_eq!(
            serde_json::to_vec(proof.witness())?,
            serde_json::to_vec(f.bound().witness())?
        );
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
    assert_eq!(diag.stop, npbb::OdeStop::ReplayOnly);
    assert_eq!(result.status(), &Status::Stop(StopReason::NoImprovement));
    assert!(diag.global_upper.is_none());
    let proof = result.certify()?;
    assert_eq!(proof.likelihood_interval, diag.likelihood_interval);
    assert!(proof.is_certified());
    assert_eq!(
        result.npbb().unwrap().bound().stop,
        npbb::OdeStop::ReplayOnly
    );
    let u = proof.global_upper.unwrap();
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
            .fit_with(NpbbConfig::new().branching(true))?;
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

#[test]
fn a_wide_replay_reports_the_refined_law_and_keeps_the_raw_witness() -> Result<()> {
    let (native, src) = npbb::ode_with_source! {
        name: "decay",
        params: [k],
        states: [amount],
        outputs: [cp],
        diffeq: |x, _t, dx| { dx[amount] = bolus[iv] - k*x[amount]*x[amount]; },
        out: |x, _t, y| { y[cp] = x[amount]; },
    };
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0., 2., "iv")
        .observation(1., 0.9, "cp")
        .build()]);
    let space = ParameterSpace::bounded().add("k", 0.25, 2.);
    let grid = Theta::from_parts(Mat::from_fn(1, 1, |_, _| 1.), space.clone())?;
    let errors = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.1, 0., 0., 0.), 0.),
    )?;
    let cfg = config()
        .max_new_sites(0)
        .max_cycles(1)
        .replay_only()
        .integration(npbb::Integration {
            order: 6,
            remainder_target: 1e-4,
            ..Default::default()
        });
    let model = npbb::RegionalModel::new(src, &data, &errors, cfg.integration)?;
    let result = EstimationProblem::nonparametric(native, data, grid, errors)?.fit_with(cfg)?;
    let fit = result.npbb().unwrap();
    let raw = fit.bound().likelihood_interval;
    let report = fit.report_interval();
    let nominal = -result.objf() * 0.5;
    let expected =
        -(0.1 * std::f64::consts::TAU.sqrt()).ln() - 0.5 * ((0.9 - 2.0_f64 / 3.0) / 0.1).powi(2);
    assert!(fit.work().accuracy_sites > 0, "{raw:?} {report:?}");
    assert!(raw.0 <= report.0 && report.1 <= raw.1 && report.1 - report.0 < raw.1 - raw.0);
    assert!(
        report.0 <= nominal && nominal <= report.1 && report.0 <= expected && expected <= report.1
    );
    let snap = fit.snapshot()?;
    assert_eq!(
        snap.recheck(&model, &space, cfg.verification)?
            .likelihood_interval,
        raw
    );
    Ok(())
}

#[cfg(feature = "dsl")]
#[test]
fn regional_search_finds_a_narrow_peak_with_ordinary_starts_enabled() -> Result<()> {
    use pharmsol::dsl::{compile_module_source_to_runtime, CompiledRuntimeModel};

    // The total predicted density for these two patients, relative to
    // prediction 1, is exp(-z²/2) cosh(z/2) <= 1, z = 1 - prediction.
    // This also bounds the mixture average. The product is maximized
    // when both patient densities attain their common value at z = 0.
    let text = concat!(
        "name = peak\nkind = ode\nparams = k\nstates = x\noutputs = cp\n",
        "dx(x) = bolus(iv)\n",
        "out(cp) = x*exp(-(131072.0*(k-0.31415926))*(131072.0*(k-0.31415926)))\n",
    );
    let CompiledRuntimeModel::Ode(eq) = compile_module_source_to_runtime(text, None, |_, _| {})?
    else {
        anyhow::bail!("expected an ODE");
    };
    let data = Data::new(
        [0.5, 1.5]
            .into_iter()
            .enumerate()
            .map(|(i, y)| {
                Subject::builder(i.to_string())
                    .bolus(0., 1., "iv")
                    .observation(1., y, "cp")
                    .build()
            })
            .collect(),
    );
    let errors = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
    )?;
    let domain = ParameterSpace::bounded().add("k", 0., 1.);
    let grid = Theta::sobol_with_seed(&domain, 2028, 42)?;
    assert!(grid
        .matrix()
        .row_iter()
        .all(|r| (r[0] - 0.31415926).abs() * 131072. > 20.));
    let local =
        EstimationProblem::nonparametric(eq.clone(), data.clone(), grid.clone(), errors.clone())?
            .fit_with(NonParametricAlgorithm::npbb())?;
    let result = EstimationProblem::nonparametric(eq, data, grid, errors)?
        .fit_with(NpbbConfig::new().branching(true))?;
    let plain = local.npbb().unwrap().bound();
    let proof = result.npbb().unwrap().bound();
    let opt = -TAU.ln() - 0.25;
    assert!(plain.global_upper.is_none());
    assert_eq!(plain.stop, npbb::OdeStop::ReplayOnly);
    // Checking a missed peak can expose uncertainty. It must not
    // silently start a new search or certify the suboptimal law.
    let original = serde_json::to_vec(&local.npbb().unwrap().snapshot()?)?;
    let checked = local.certify()?;
    assert!(!checked.is_certified());
    assert!(checked.gap_upper.is_none_or(|u| u > 0.99));
    assert_eq!(checked.likelihood_interval, plain.likelihood_interval);
    assert_eq!(
        serde_json::to_vec(&local.npbb().unwrap().snapshot()?)?,
        original
    );
    assert_eq!(proof.stop, npbb::OdeStop::Certified);
    assert!(proof.gap_upper.is_some_and(|gap| gap <= 1e-3));
    assert!(proof.global_upper.is_some_and(|upper| upper >= opt - 2e-13));
    assert!(proof.likelihood_interval.0 >= opt - 1e-3);
    assert!(proof.likelihood_interval.0 > plain.likelihood_interval.1 + 0.99);
    Ok(())
}

/// A deliberately reachable narrow maximum tests the restart and return
/// path, including a second Sobol round at the 32-bit seed boundary.
/// This checks a constructed corner case, not typical search performance.
#[cfg(feature = "dsl")]
#[test]
fn protected_restart_and_interruption_keep_a_verified_population() -> Result<()> {
    use pharmsol::dsl::{compile_module_source_to_runtime, CompiledRuntimeModel};
    use sha2::{Digest, Sha256};
    let names = ["a", "b", "c", "z"];
    let domain = names
        .iter()
        .fold(ParameterSpace::bounded(), |s, &p| s.add(p, 0., 1.));
    let first = Theta::sobol_with_seed(&domain, 1, u32::MAX as usize)?;
    let offset = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let c = first.matrix()[(0, i)];
            format!("({name}-{c:.17})*({name}-{c:.17})")
        })
        .collect::<Vec<_>>()
        .join("+");
    let source = format!("name = restart\nkind = ode\nparams = a,b,c,z\nstates = x\noutputs = cp\ndx(x) = 0\nout(cp) = exp(-1000000.0*({offset}))\n");
    let CompiledRuntimeModel::Ode(eq) = compile_module_source_to_runtime(&source, None, |_, _| {})?
    else {
        anyhow::bail!("expected an ODE")
    };
    let problem = || {
        EstimationProblem::nonparametric(
            eq.clone(),
            Data::new(vec![Subject::builder("p")
                .observation(0., 1., "cp")
                .build()]),
            Theta::sobol_with_seed(&domain, 16, 42)?,
            AssayErrorModels::new().add(
                "cp",
                AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )?,
        )
    };
    let cfg = NpbbConfig::new().replay_only();
    let base = problem()?.fit_with(cfg)?;
    let mut sha = Sha256::new();
    for (row, w) in base
        .get_theta()
        .matrix()
        .row_iter()
        .zip(base.weights().iter())
    {
        for v in row.iter() {
            sha.update(v.to_le_bytes());
        }
        sha.update(w.to_le_bytes());
    }
    let baseline: [u8; 32] = sha.finalize().into();
    let opt = -0.5 * TAU.ln();
    let old = base.npbb().unwrap();
    assert!(old.bound().likelihood_interval.1 < opt - 0.49);
    assert_eq!(old.work().polish_baseline, None);
    let cfg = cfg.polish(u32::MAX);
    assert!(problem()?.fit_controller(cfg.directed(true)).is_err());

    let result = problem()?.fit_with(cfg)?;
    let fit = result.npbb().unwrap();
    assert_eq!(fit.work().polish_baseline, Some(baseline));
    assert_eq!(fit.work().restart_batches, 2);
    assert_eq!(fit.work().restart_moves, 1);
    assert!(fit.work().new_sites <= cfg.max_new_sites);
    assert!(fit.report_interval().0 > old.report_interval().1 + 0.49);
    assert!((-0.5 * result.objf() - opt).abs() < 1e-12);
    assert_eq!(
        result.cycle_log().cycles().last().unwrap().objf(),
        result.objf()
    );
    assert!(fit.bound().global_upper.is_none());
    assert!(!result.converged());

    let mut running = problem()?.fit_controller(cfg)?;
    for _ in 0..base.cycles() {
        assert!(running.step()?.is_continue());
    }
    let ll = running.likelihood();
    running.request_stop();
    let aborted = running.finish()?;
    let kept = aborted.npbb().unwrap();
    assert_eq!(kept.work().polish_baseline, Some(baseline));
    assert_eq!(kept.search_stop(), npbb::OdeSearchStop::Interrupted);
    assert_eq!(ll, -0.5 * aborted.objf());
    assert!(aborted.objf() <= base.objf());
    assert!(kept.bound().likelihood_interval.0 >= old.bound().likelihood_interval.0);
    Ok(())
}

#[test]
fn certify_is_a_separate_operation_on_the_returned_population() -> Result<()> {
    let custom = npbb::Integration {
        remainder_target: 2e-10,
        ..config().integration
    };
    let result =
        problem(location(), false)?.fit_with(config().integration(custom).replay_only())?;
    let fit = result.npbb().unwrap();
    let snapshot = serde_json::to_vec(&fit.snapshot()?)?;
    let before = serde_json::to_vec(result.cycle_log())?;
    let objective = result.objf().to_bits();
    let status = result.status().clone();
    assert_eq!(fit.bound().stop, npbb::OdeStop::ReplayOnly);
    let proof = result.certify()?;
    assert_eq!(proof.likelihood_interval, fit.bound().likelihood_interval);
    assert!(proof.global_upper.is_some());
    assert_eq!(
        proof.is_certified(),
        proof.gap_upper.is_some_and(|g| g <= 0.001)
    );
    let limited = result.certify_with(npbb::OdeOptions::replay_only())?;
    assert_eq!(limited.stop, npbb::OdeStop::ReplayOnly);
    assert!(!limited.is_certified());
    assert!(limited.global_upper.is_none());
    assert_eq!(limited.likelihood_interval, proof.likelihood_interval);
    assert_eq!(snapshot, serde_json::to_vec(&fit.snapshot()?)?);
    assert_eq!(before, serde_json::to_vec(result.cycle_log())?);
    assert_eq!(result.objf().to_bits(), objective);
    assert_eq!(result.status(), &status);
    confirm(&result)
}

#[test]
fn certify_rechecks_reference_populations_on_the_same_domain() -> Result<()> {
    let first = problem(location(), false)?.fit_with(config().replay_only())?;
    let npag = first.chain(NpagConfig::new().max_cycles(1).progress(false))?;
    let npod =
        problem(location(), false)?.fit_with(NpodConfig::new().max_cycles(1).progress(false))?;
    for result in [npag, npod] {
        assert!(result.npbb().is_none());
        let proof = result.certify()?;
        let (lo, hi) = proof.likelihood_interval;
        assert!(lo.is_finite() && lo <= hi);
        assert!(proof.global_upper.is_some_and(|v| v >= lo));
        let weights = result.weights().to_vec();
        let sum = weights.iter().sum::<f64>();
        let exact = [0.5_f64, 1.]
            .into_iter()
            .map(|y| {
                let mixture = weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        let x = result.get_theta().matrix()[(i, 0)];
                        w * (-0.5 * ((x - y) / 0.1).powi(2)).exp()
                    })
                    .sum::<f64>()
                    / sum;
                (mixture / (0.1 * TAU.sqrt())).ln()
            })
            .sum::<f64>();
        assert!(lo <= exact + 1e-12 && exact - 1e-12 <= hi);
        assert!(proof.work.sites > 0 && proof.work.sites <= result.get_theta().nspp());
        let invalid = npbb::OdeOptions {
            max_boxes: 0,
            ..Default::default()
        };
        assert!(result.certify_with(invalid).is_err());
    }
    let free =
        problem(location(), true)?.fit_with(NpagConfig::new().max_cycles(1).progress(false))?;
    assert!(free
        .certify()
        .unwrap_err()
        .to_string()
        .contains("fixed assay"));
    Ok(())
}

#[test]
fn certify_applies_its_own_tolerance_to_an_earlier_bound() -> Result<()> {
    // The initial population is far from optimal. A deliberately loose goal
    // can certify it during estimation, but the normal post-fit check cannot.
    let loose = npbb::OdeOptions {
        tolerance: 1e6,
        ..Default::default()
    };
    let result =
        problem(location(), false)?.fit_with(config().max_cycles(1).verification(loose))?;
    let original = result.npbb().unwrap().bound();
    assert!(original.is_certified());
    let original_upper = original.global_upper.unwrap();
    let proof = result.certify()?;
    assert!(!proof.is_certified());
    assert!(proof.gap_upper.is_some_and(|g| g > 0.001));
    let fresh = result.certify_with(npbb::OdeOptions::default())?;
    assert_eq!(
        proof.global_upper,
        Some(original_upper.min(fresh.global_upper.unwrap()))
    );
    assert_eq!(proof.likelihood_interval, original.likelihood_interval);
    assert!(result.npbb().unwrap().bound().is_certified());
    Ok(())
}

#[test]
fn an_exhausted_physical_search_records_its_exact_replay_budget() -> Result<()> {
    // At a=b there is a rate in (0.05, 1) giving the optimal common mean -0.2.
    // The opposed readings make a per-reading screen too loose to prove it.
    let (eq, src) = npbb::ode_with_source! {
        name: "two_rates",
        params: [a, b, c],
        states: [dummy],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[dummy] = 0.0; },
        out: |_x, _t, y| {
            y[cp] = (c*(1.0-(-a).exp())/a + (1.0-c)*(1.0-(-b).exp())/b).ln();
        },
    };
    let data = Data::new(vec![Subject::builder("p")
        .observation(1., -1.2, "cp")
        .observation(2., 0.8, "cp")
        .build()]);
    let grid = Theta::from_parts(
        Mat::from_fn(1, 3, |_, j| [0.12, 0.75, 0.4][j]),
        ParameterSpace::bounded()
            .add("a", 0.001, 20.)
            .add("b", 0.05, 40.)
            .add("c", 0.05, 0.95),
    )?;
    let sd = 0.15;
    let errors = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(sd, 0., 0., 0.), 0.),
    )?;
    let cfg = NpbbConfig::new()
        .max_cycles(1)
        .local_steps(0)
        .max_new_sites(0)
        .cover_budget(32, 4095);
    let result = EstimationProblem::nonparametric(eq, data, grid, errors)?.fit_with(cfg)?;
    let diag = result.npbb().unwrap();
    let initial = diag.bound();
    let full = result.certify_with(cfg.verification)?;
    let recorded = initial.witness().recorded_options();
    assert_eq!(initial.work.cover, npbb::OdeCover::Physical);
    assert_eq!(initial.work.patches, cfg.verification.max_patches);
    assert!(initial.work.failed_patches > 0 && initial.work.regional_steps > 0);
    assert_eq!(recorded.max_boxes, initial.work.boxes);
    assert!(recorded.max_boxes < full.work.boxes);
    assert_eq!(full.witness().recorded_options(), cfg.verification);
    let offer = |proof: &npbb::OdeBound| {
        proof
            .proposal
            .as_ref()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(offer(initial), offer(&full));
    let rate = |k: f64| -(-k).exp_m1() / k;
    let mean = (0.4 * rate(0.12) + 0.6 * rate(0.75)).ln();
    let optimum = -TAU.ln() - 2. * sd.ln() - sd.recip().powi(2);
    let exact = optimum - ((mean + 0.2) / sd).powi(2);
    for proof in [initial, &full] {
        assert!(proof.global_upper.unwrap() >= optimum);
        assert!(proof.likelihood_interval.0 <= exact && exact <= proof.likelihood_interval.1);
    }
    let saved = diag.snapshot()?;
    let domain = result.get_theta().parameters();
    let model =
        npbb::RegionalModel::new(src, result.data(), result.error_models(), cfg.integration)?;
    for opts in [recorded, cfg.verification] {
        let replay = saved.recheck(&model, domain, opts)?;
        assert_eq!(replay.work, initial.work);
        assert_eq!(replay.stop, initial.stop);
        assert_eq!(replay.price_upper, initial.price_upper);
        assert_eq!(offer(&replay), offer(initial));
        assert_eq!(replay.first_failure, initial.first_failure);
    }
    let low = npbb::OdeOptions {
        max_boxes: recorded.max_boxes - 1,
        ..recorded
    };
    assert!(saved.recheck(&model, domain, low).is_err());
    Ok(())
}
