use super::support::{assay, location, unit_grid};
use pmcore::prelude::*;

#[test]
fn pool_only_changes_weights_and_replays_the_complete_union() -> Result<()> {
    let (eq, src) = location();
    let data = Data::new(vec![
        Subject::builder("A").observation(0., 0., "cp").build(),
        Subject::builder("B").observation(0., 1., "cp").build(),
    ]);
    let cfg = NpbbConfig::new()
        .max_cycles(1)
        .max_new_sites(0)
        .local_steps(0);
    let solve = |u| {
        EstimationProblem::nonparametric(eq.clone(), data.clone(), unit_grid(&[u])?, assay(0.1)?)?
            .fit_with(cfg)
    };
    let a = solve(0.)?;
    let b = solve(1.)?;
    let domain = a.get_theta().parameters();
    let model = npbb::RegionalModel::new(src, &data, &assay(0.1)?, cfg.integration)?;
    let starts = [a.npbb().unwrap().snapshot()?, b.npbb().unwrap().snapshot()?];
    let pool = npbb::SavedOdeFit::pool(&model, domain, &starts)?;
    assert!(pool.reweighted && pool.distinct_sites == 2);
    let (theta, w) = pool.saved.population(domain)?;
    assert_eq!(theta.matrix(), unit_grid(&[0., 1.])?.matrix());
    assert!(w.iter().all(|z| (z - 0.5).abs() < 1e-8));
    let combined = a.pool(&[&b, &a])?;
    assert_eq!(combined.distinct_sites, 2);
    assert_eq!(combined.get_theta().matrix(), theta.matrix());
    assert_eq!(combined.weights().to_vec(), w.to_vec());
    assert_eq!(combined.likelihood_interval, pool.likelihood_interval);
    assert_eq!(combined.finite_upper, pool.finite_upper);
    assert_eq!(a.get_theta().nspp(), 1);
    assert_eq!(b.get_theta().nspp(), 1);
    assert!(!b.pool(&[&b])?.reweighted);
    assert!(a.pool(&[]).is_err());
    let mismatch =
        EstimationProblem::nonparametric(eq.clone(), data.clone(), unit_grid(&[1.])?, assay(0.2)?)?
            .fit_with(cfg)?;
    assert!(a.pool(&[&mismatch]).is_err());
    let native =
        EstimationProblem::nonparametric(eq, data.clone(), unit_grid(&[1.])?, assay(0.1)?)?
            .fit_with(cfg.numerical(true))?;
    assert!(a.pool(&[&native]).is_err());
    let proof = pool
        .saved
        .recheck(&model, domain, npbb::OdeOptions::replay_only())?;
    assert_eq!(proof.global_upper, None);
    let (l, h) = pool.likelihood_interval;
    assert!(l > a.npbb().unwrap().report_interval().1 && h <= pool.finite_upper + 1e-8);
    assert!((0.0..1e-7).contains(&(pool.finite_upper - l)));
    let same = npbb::SavedOdeFit::pool(&model, domain, &[starts[0].clone(), starts[0].clone()])?;
    assert!(!same.reweighted && same.distinct_sites == 1);
    let changed = npbb::RegionalModel::new(src, &data, &assay(0.2)?, cfg.integration)?;
    assert!(npbb::SavedOdeFit::pool(&changed, domain, &starts).is_err());
    assert!(npbb::SavedOdeFit::pool(&model, domain, &[]).is_err());
    Ok(())
}

#[test]
fn refined_pool_keeps_a_replayable_native_interval() -> Result<()> {
    let (eq, src) = npbb::ode_with_source! {
        name: "decay",
        params: [u],
        states: [amount],
        outputs: [cp],
        diffeq: |x, _t, dx| { dx[amount] = bolus[iv] - u*x[amount]*x[amount]; },
        out: |x, _t, y| { y[cp] = x[amount]; },
    };
    let subject = |id, y| {
        Subject::builder(id)
            .bolus(0., 2., "iv")
            .observation(1., y, "cp")
            .build()
    };
    let data = Data::new(vec![subject("A", 0.5), subject("B", 1.5)]);
    let cfg = NpbbConfig::new()
        .max_cycles(1)
        .max_new_sites(0)
        .integration(npbb::Integration {
            order: 6,
            remainder_target: 1e-4,
            ..Default::default()
        });
    let solve = |u| {
        let fit = EstimationProblem::nonparametric(
            eq.clone(),
            data.clone(),
            unit_grid(&[u])?,
            assay(0.1)?,
        )?
        .fit_with(cfg)?;
        fit.npbb().unwrap().snapshot()
    };
    let model = npbb::RegionalModel::new(src, &data, &assay(0.1)?, cfg.integration)?;
    let grid = unit_grid(&[0.25, 1.])?;
    let domain = grid.parameters();
    let pool = npbb::SavedOdeFit::pool(&model, domain, &[solve(0.25)?, solve(1.)?])?;
    let raw = pool
        .saved
        .recheck(&model, domain, cfg.verification)?
        .likelihood_interval;
    let (lo, hi) = pool.likelihood_interval;
    assert!(pool.reweighted && raw.0 < lo && hi < raw.1);
    // Exact concentrations 4/3 and 2/3 are symmetric about the observations' midpoint.
    let kernel = |z: f64| (-0.5 * (z / 0.1).powi(2)).exp();
    let optimum =
        2. * ((kernel(1. / 6.) + kernel(5. / 6.)) / (0.2 * std::f64::consts::TAU.sqrt())).ln();
    assert!(lo <= optimum && optimum <= pool.finite_upper);
    let same = npbb::SavedOdeFit::pool(&model, domain, &[pool.saved])?;
    assert!(
        !same.reweighted
            && same
                .saved
                .recheck(&model, domain, cfg.verification)?
                .likelihood_interval
                == raw
    );
    Ok(())
}
