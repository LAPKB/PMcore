use super::support::{assay, location, unit_grid};
use pmcore::prelude::*;
use pmcore::regions;
use pmcore_algorithms::{cnpo, CnpoResult, CNPO};

fn data() -> Data {
    Data::new(vec![
        Subject::builder("A").observation(0., 0., "cp").build(),
        Subject::builder("B").observation(0., 1., "cp").build(),
    ])
}

fn fixed_grid() -> CNPO {
    CNPO::new().max_cycles(1).local_steps(0).max_new_sites(0)
}

#[test]
fn native_rows_preserve_both_signs_of_zero() -> Result<()> {
    use pharmsol::Cache;
    // Isolate PMcore's cache from the callback's own prediction cache.
    let eq = ode! {
        name: "sign",
        params: [u],
        states: [central],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.; },
        out: |_x, _t, y| { y[cp] = if u.is_sign_negative() { 1. } else { 0. }; },
    }
    .disable_cache();
    let cfg = fixed_grid().numerical(true);
    let peak = -0.5 * (std::f64::consts::TAU * 0.01).ln();
    for (x, w) in [([-0., 0.], [0., 1.]), ([0., -0.], [1., 0.])] {
        let t = unit_grid(&x)?;
        let one = Data::new(vec![Subject::builder("p")
            .observation(0., 0., "cp")
            .build()]);
        let f = EstimationProblem::nonparametric(eq.clone(), one, t.clone(), assay(0.1)?)?
            .fit_with(cfg.with_weights(Weights::from_vec(w.to_vec())))?;
        assert!((-0.5 * f.objf() - peak).abs() < 1e-10);
        assert_eq!(f.theta().matrix()[(0, 0)].to_bits(), 0);
        assert_eq!(f.cnpo_work().unwrap().initial_sites, 2);
        let mixed =
            EstimationProblem::nonparametric(eq.clone(), data(), t, assay(0.1)?)?.fit_with(cfg)?;
        assert_eq!(mixed.weights().len(), 2);
        assert!((-0.5 * mixed.objf() - 2. * (peak - 2_f64.ln())).abs() < 1e-9);
    }
    Ok(())
}

#[test]
fn overcomplete_native_starts_keep_the_better_reduced_population() -> Result<()> {
    for (sites, observed) in [([0., 0.], 0.), ([0., 1e-6], 2e-6), ([0., 1e-16], 1e8)] {
        let d = Data::new(vec![Subject::builder("p")
            .observation(0., observed, "cp")
            .build()]);
        let p = EstimationProblem::nonparametric(location(), d, unit_grid(&sites)?, assay(1.)?)?;
        let mut runner = p.fit_controller(
            fixed_grid()
                .numerical(true)
                .with_weights(Weights::from_vec(vec![0.11, 0.89])),
        )?;
        assert!(runner.step()?.unwrap().status().is_stop());
        let f = runner.finish()?;
        assert_eq!(f.weights().len(), 1);
        let peak = -0.5 * (std::f64::consts::TAU.ln() + (observed - sites[1]).powi(2));
        assert!(-0.5 * f.objf() >= peak - 1e-8);
        if sites[0] == sites[1] {
            // Before QR the duplicate law can look one ulp better. After
            // QR the alternatives tie, so no replacement should be reported.
            assert!(!f.cnpo_work().unwrap().retained_initial);
        }
    }
    Ok(())
}

#[test]
fn weighted_numerical_checkpoints_are_returnable_after_each_pass() -> Result<()> {
    let t = unit_grid(&[0., 0., 0.])?;
    let p = EstimationProblem::nonparametric(location(), data(), t, assay(0.1)?)?;
    let cfg = CNPO::new()
        .numerical(true)
        .local_steps(0)
        .max_cycles(3)
        .with_weights(Weights::uniform(3));
    for passes in 1..=2 {
        let mut runner = p.clone().fit_controller(cfg.clone())?;
        for _ in 0..passes {
            runner.step()?;
        }
        let ll = -0.5 * runner.last_cycle().unwrap().objf();
        let partial = runner.into_result()?;
        assert_eq!(partial.cycles(), passes);
        assert_eq!(-0.5 * partial.objf(), ll);
        assert!(partial.weights().len() <= 2 && ll > 1.);
    }
    Ok(())
}

#[test]
fn supplied_masses_define_the_baseline_before_offering_new_sites() -> Result<()> {
    let eq = location();
    let prior = unit_grid(&[-0., 0., 1.])?;
    let problem = EstimationProblem::nonparametric(eq.clone(), data(), prior.clone(), assay(0.1)?)?;
    let cfg = fixed_grid();
    let model = regions::RegionalModel::from_equation(&eq, &data(), &assay(0.1)?, cfg.integration)?;
    for mass in [1., f64::MAX, f64::from_bits(1)] {
        let w = Weights::from_vec(vec![mass, mass, 0.]);
        let before = cnpo::certify_ode(&model, &prior, &w, cfg.verification)?;
        for directed in [false, true] {
            let mut runner = problem
                .clone()
                .fit_controller(cfg.directed(directed).with_weights(w.clone()))?;
            assert!(runner.step()?.unwrap().status().is_stop());
            let result = runner.finish()?;
            let fit = result.cnpo().unwrap();
            assert_eq!(fit.initial_interval(), before.likelihood_interval);
            assert!(fit.improvement_interval().0 > 48.);
            assert_eq!(fit.work().initial_sites, 2);
            assert_eq!(fit.work().new_sites, 0);
            assert!(fit.weights().iter().all(|w| (w - 0.5).abs() < 1e-8));
            let (t, weights) = fit.snapshot()?.population(prior.parameters())?;
            let restarted = EstimationProblem::nonparametric(eq.clone(), data(), t, assay(0.1)?)?
                .fit_with(cfg.with_weights(weights))?;
            let restart = restarted.cnpo().unwrap();
            assert_eq!(restart.initial_interval(), fit.bound().likelihood_interval);
            assert!(restart.improvement_interval().0 >= -1e-8);
        }
    }
    Ok(())
}

#[test]
fn invalid_mass_is_rejected() -> Result<()> {
    let p =
        EstimationProblem::nonparametric(location(), data(), unit_grid(&[0., 1.])?, assay(0.1)?)?;
    let cfg = fixed_grid();
    for w in [
        vec![1.],
        vec![0., 0.],
        vec![1., -1.],
        vec![1., f64::NAN],
        vec![f64::MAX, f64::from_bits(1)],
    ] {
        for config in [cfg, cfg.numerical(true)] {
            assert!(p
                .clone()
                .fit_with(config.with_weights(Weights::from_vec(w.clone())))
                .is_err());
        }
    }
    Ok(())
}

#[test]
fn only_unoccupied_sites_may_fail() -> Result<()> {
    let eq = ode! {
        name: "singular",
        params: [u],
        states: [central],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.; },
        out: |_x, _t, y| { y[cp] = 1. / u; },
    };
    let p = EstimationProblem::nonparametric(eq, data(), unit_grid(&[0., 1.])?, assay(0.1)?)?;
    for cfg in [
        fixed_grid(),
        fixed_grid().directed(true),
        fixed_grid().numerical(true),
    ] {
        let fit = p
            .clone()
            .fit_with(cfg.with_weights(Weights::from_vec(vec![0., 1.])))?;
        assert_eq!(fit.cnpo_work().unwrap().skipped_initial_offers, 1);
        assert!(p
            .clone()
            .fit_with(cfg.with_weights(Weights::uniform(2)))
            .is_err());
        assert!(p.clone().fit_with(cfg).is_err());
    }
    Ok(())
}

#[test]
fn numerical_warm_start_protects_the_native_score_even_after_pruning() -> Result<()> {
    let eq = ode! {
        name: "opaque",
        params: [u],
        states: [central],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.; },
        out: |_x, _t, y| { y[cp] = std::hint::black_box(u); },
    };
    let cfg = fixed_grid().numerical(true);
    let make =
        |d| EstimationProblem::nonparametric(eq.clone(), d, unit_grid(&[0., 1.])?, assay(0.1)?);
    let improved = make(data())?.fit_with(cfg.with_weights(Weights::from_vec(vec![1., 0.])))?;
    assert!(improved.weights().iter().all(|w| (w - 0.5).abs() < 1e-8));
    assert!(improved.cnpo().is_none() && improved.certify().is_err());

    // At the second observation the likelihood ratio is just over two.
    // The optimum has mass near 5e-5 and beats the first site by ~2.5e-9,
    // small enough to pass ordinary 1e-8 pruning without the warm floor.
    let r = 2.0001_f64;
    let y = 0.5 + 0.01 * r.ln();
    let d = Data::new(vec![
        Subject::builder("A").observation(0., 0., "cp").build(),
        Subject::builder("B").observation(0., y, "cp").build(),
    ]);
    let p = (r - 2.) / (2. * (r - 1.));
    let mut runner =
        make(d)?.fit_controller(cfg.with_weights(Weights::from_vec(vec![1. - p, p])))?;
    assert!(runner.step()?.unwrap().status().is_stop());
    let result = runner.finish()?;
    let one = -(std::f64::consts::TAU * 0.01).ln() - 0.5 * (y / 0.1).powi(2);
    assert!(-0.5 * result.objf() > one + 2e-9);
    assert_eq!(result.weights().len(), 2);
    assert!(result.cnpo_work().unwrap().retained_initial);
    Ok(())
}

#[test]
fn high_dimensional_warm_restart_skips_patient_and_block_starts() -> Result<()> {
    let eq = ode! {
        name: "joint",
        params: [a, b, c, d],
        states: [central],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.; },
        out: |_x, _t, y| { y[cp] = a + b + c + d; },
    };
    let space = ["a", "b", "c", "d"]
        .into_iter()
        .fold(ParameterSpace::bounded(), |s, name| s.add(name, 0., 1.));
    let prior = Theta::from_parts(faer::Mat::zeros(1, 4), space)?;
    let cfg = CNPO::new()
        .max_cycles(2)
        .max_new_sites(10)
        .local_steps(1)
        .trust_region(true);
    let p = EstimationProblem::nonparametric(eq, data(), prior, assay(0.1)?)?;
    let cold = p.clone().fit_with(cfg)?;
    let warm = p.fit_with(cfg.with_weights(Weights::uniform(1)))?;
    let work = warm.cnpo_work().unwrap();
    assert!(cold.cnpo_work().unwrap().patient_calls > 0);
    assert!(work.warm_start && work.patient_calls == 0 && work.block_rounds == 0);
    Ok(())
}
