//! A wider absolute interval can accompany a proved improvement.
use faer::Mat;
use pmcore::prelude::*;

// Omit the same patient-specific constant for each law. Subtracting
// absolute log likelihoods near -5e15 would erase the gain being tested.
fn log_mix(fit: &npbb::OdeFit, kernel: impl Fn(f64) -> f64) -> f64 {
    fit.theta()
        .matrix()
        .row_iter()
        .zip(fit.weights().iter())
        .map(|(x, w)| w * kernel(x[0]).exp())
        .sum::<f64>()
        .ln()
}

#[test]
fn paired_gain_survives_checkpoint_and_terminal_selection() -> Result<()> {
    let (eq, src) = npbb::ode_with_source! {
        name: "location",
        params: [u],
        states: [central],
        outputs: [cp],
        diffeq: |_x, _t, dx| { dx[central] = 0.0; },
        out: |_x, _t, y| { y[cp] = u; },
    };
    let data = Data::new(vec![
        Subject::builder("A").observation(0., -1e8, "cp").build(),
        Subject::builder("B").observation(0., 1.5, "cp").build(),
    ]);
    let assay = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
    )?;
    let grid = |n| {
        Theta::from_parts(
            Mat::from_fn(n, 1, |i, _| i as f64),
            ParameterSpace::bounded().add("u", 0., 1.),
        )
    };
    let cfg = NpbbConfig::new()
        .directed(true)
        .local_steps(0)
        .max_cycles(2)
        .max_new_sites(2)
        .prune_at_end(false)
        .replay_only();
    let model = npbb::RegionalModel::new(src, &data, &assay, cfg.integration)?;
    let old = grid(1)?;
    let old_w = Weights::uniform(1);
    // Ratios of the endpoint kernels are exp(-1e8 - 0.5) and e.
    // Ignoring the negligible first ratio gives this optimal second mass.
    let e = std::f64::consts::E;
    let p = (e - 2.) / (2. * (e - 1.));
    let next = grid(2)?;
    let next_w = Weights::from_vec(vec![1. - p, p]);
    let replay = npbb::OdeOptions::replay_only();
    let a = npbb::certify_ode(&model, &old, &old_w, replay)?.likelihood_interval;
    let b = npbb::certify_ode(&model, &next, &next_w, replay)?.likelihood_interval;
    let gain = (-p).ln_1p() + (p * (e - 1.)).ln_1p();
    assert!(
        b.0 < a.0 && (0.072..0.073).contains(&gain),
        "{a:?} {b:?} {gain}"
    );

    let problem = EstimationProblem::nonparametric(eq, data, old, assay)?;
    let mut controller = problem.clone().fit_controller(cfg)?;
    assert!(controller.step()?.is_continue());
    let checkpoint = controller.into_result()?;
    let terminal = problem.fit_with(cfg)?;
    for result in [&terminal, &checkpoint] {
        let fit = result.npbb().unwrap();
        let (lo, hi) = fit.improvement_interval();
        assert_eq!(fit.work().exchanges, 1);
        assert!(lo > 0.072 && hi < 0.073, "expected {gain}, got {lo}..{hi}");
        let score = npbb::certify_ode(&model, fit.theta(), fit.weights(), replay)?;
        assert_eq!(fit.bound().likelihood_interval, score.likelihood_interval);
        assert_eq!(fit.bound().stop, npbb::OdeStop::ReplayOnly);
        assert!(fit.bound().gap_upper.is_none() && !result.converged());
    }
    Ok(())
}

#[test]
fn a_fixed_shift_recovers_a_terminal_gain_with_or_without_shared_sites() -> Result<()> {
    let (eq, _) = npbb::ode_with_source! {
        name: "disjoint",
        params: [u],
        states: [central],
        outputs: [cp, target],
        diffeq: |_x, _t, dx| { dx[central] = 0.0; },
        out: |_x, _t, y| { y[cp] = u; y[target] = u + 4000000.0 * u * (1.0 - u); },
    };
    let fixed = || AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.);
    let assay = AssayErrorModels::new()
        .add("cp", fixed())?
        .add("target", fixed())?;
    let grid = |rows: &[f64]| {
        Theta::from_parts(
            Mat::from_fn(rows.len(), 1, |i, _| rows[i]),
            ParameterSpace::bounded().add("u", 0., 1.),
        )
    };
    let cfg = NpbbConfig::new().max_new_sites(1);
    // In the second example the two populations share the site 0.5.
    // It fits C perfectly but contributes almost nothing to A and B.
    for (v, shared) in [(1.0058283805847168e-7, false), (1.5e-7, true)] {
        let mut patients = vec![
            Subject::builder("A").observation(0., -1e8, "cp").build(),
            Subject::builder("B").observation(0., 1.5, "target").build(),
        ];
        let mut sites = vec![v];
        if shared {
            patients.push(
                Subject::builder("C")
                    .observation(0., 1_000_000.5, "target")
                    .build(),
            );
            sites.push(0.5);
        }
        sites.push(1.);
        let data = Data::new(patients);
        let problem =
            EstimationProblem::nonparametric(eq.clone(), data, grid(&sites)?, assay.clone())?;
        for directed in [true, false] {
            let cfg = cfg.directed(directed);
            let moved = problem.clone().fit_with(cfg.max_cycles(1))?;
            let fit = problem.clone().fit_with(cfg)?;
            let a = fit.npbb().unwrap();
            // The first patient's raw score cannot resolve one log weight.
            // Reconstruct the change analytically without that subtraction.
            let target = v + 4e6 * v * (1. - v);
            let move_gain = 1e8 * v + v * v / 2. + target * (target / 2. - 1.5);
            let e = std::f64::consts::E;
            let p = (e - 2.) / (2. * (e - 1.));
            // Omitted terms have exponents below -1e7.
            let known = move_gain + (-p).ln_1p() + (p * (e - 1.)).ln_1p();
            let (lo, hi) = a.improvement_interval();
            assert!(lo < known && known < hi, "{lo} {known} {hi}");
            let score = |fit: &npbb::OdeFit| {
                let b = |u: f64| u + 4e6 * u * (1. - u);
                let ab = log_mix(fit, |u| -u * (1e8 + u / 2.))
                    + log_mix(fit, |u| -0.5 * (1.5 - b(u)).powi(2));
                if shared {
                    ab + log_mix(fit, |u| -0.5 * (1_000_000.5 - b(u)).powi(2))
                } else {
                    ab
                }
            };
            let extra = score(a) - score(moved.npbb().unwrap());
            assert!((0.072..0.073).contains(&extra), "{extra}");
            assert_eq!(a.work().new_sites, 1);
            assert_eq!(a.work().cached_batches, 1);
            assert_eq!(a.theta().nspp(), sites.len());
            assert!(!a.work().retained_initial && !a.work().retained_verified);
        }
    }
    Ok(())
}

#[test]
fn adjacent_proofs_retain_the_gain_from_the_final_exchange() -> Result<()> {
    let (eq, src) = npbb::ode_with_source! {
        name: "location",
        params: [u],
        states: [central],
        outputs: [extreme, old, new, fixed],
        diffeq: |_x, _t, dx| { dx[central] = 0.0; },
        out: |_x, _t, y| {
            y[extreme] = 4e-8 * u * (u - 0.875);
            y[old] = 20.0 * u * u * u * (1.0 - u);
            y[new] = u * (u-0.75) * (0.375 - 0.5*(u-0.75) + 136.0*(u-0.75)*(u-0.75));
            y[fixed] = 100.0 * u;
        },
    };
    let mut pts = vec![
        Subject::builder("A")
            .observation(0., -13e6, "extreme")
            .build(),
        Subject::builder("B")
            .observation(0., 2.109375, "old")
            .build(),
        Subject::builder("C").observation(0., 2.1875, "new").build(),
    ];
    for j in 0..6 {
        pts.push(
            Subject::builder(j.to_string())
                .observation(0., 0., "fixed")
                .build(),
        );
    }
    let data = Data::new(pts);
    let mut assay = AssayErrorModels::new();
    for output in ["extreme", "old", "new", "fixed"] {
        assay = assay.add(
            output,
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )?;
    }
    let grid = |rows: &[f64]| {
        Theta::from_parts(
            Mat::from_fn(rows.len(), 1, |i, _| rows[i]),
            ParameterSpace::bounded().add("u", 0., 1.),
        )
    };
    let cfg = NpbbConfig::new()
        .max_new_sites(1)
        .replay_only()
        .directed(true);
    let model = npbb::RegionalModel::new(src, &data, &assay, cfg.integration)?;
    let problem = EstimationProblem::nonparametric(eq, data, grid(&[0., 0.75])?, assay)?;
    let initial = problem.clone().fit_with(cfg.max_new_sites(0))?;
    let short = problem.clone().fit_with(cfg.max_cycles(1))?;
    let mut controller = problem.fit_controller(cfg)?;
    assert!(controller.step()?.is_stop());
    let result = controller.into_result()?;
    let p = initial.npbb().unwrap();
    let q = short.npbb().unwrap();
    let r = result.npbb().unwrap();
    // P={0,0.75}, Q={0,1}, R={0,0.75,1}. Both adjacent comparisons can
    // cancel site 0. For the first subject P versus R prefers site 0.75
    // by unweighted log kernel, despite its much smaller mass.
    assert_eq!(p.theta().matrix(), grid(&[0., 0.75])?.matrix());
    assert_eq!(q.theta().matrix(), grid(&[0., 1.])?.matrix());
    assert!(q.improvement_interval().0 > 0.035);
    assert_eq!(r.work().cached_batches, 1);
    assert_eq!(r.search_stop(), npbb::OdeSearchStop::Sites);
    assert_eq!(r.theta().matrix(), grid(&[0., 0.75, 1.])?.matrix());
    let score = |fit: &npbb::OdeFit| {
        log_mix(fit, |u| {
            let z = 4e-8 * u * (u - 0.875);
            -z * (13e6 + z / 2.)
        }) + log_mix(fit, |u| {
            -0.5 * (2.109375 - 20. * u.powi(3) * (1. - u)).powi(2)
        }) + log_mix(fit, |u| {
            let d = u - 0.75;
            -0.5 * (2.1875 - u * d * (0.375 - 0.5 * d + 136. * d * d)).powi(2)
        }) + 6. * log_mix(fit, |u| -0.5 * (100. * u).powi(2))
    };
    let (lo, hi) = r.improvement_interval();
    let gain = score(r) - score(p);
    assert!(lo > 0.045 && lo <= gain && gain <= hi, "{lo} {gain} {hi}");
    assert!(score(r) - score(q) > 0.01);
    let score = npbb::certify_ode(
        &model,
        r.theta(),
        r.weights(),
        npbb::OdeOptions::replay_only(),
    )?;
    assert_eq!(r.bound().likelihood_interval, score.likelihood_interval);
    assert!(r.bound().gap_upper.is_none());
    assert!(!result.converged());
    Ok(())
}
