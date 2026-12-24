//! Adaptive ODE exploration through the public fitting API.
use super::support;
use pmcore::prelude::*;
use pmcore::regions;
use pmcore_algorithms::{cnpo, CnpoResult, CNPO};

// Single occupied column exactly. A one-subject fit can still have multiple
// working sites before terminal compression.
fn narrow() -> Result<EstimationProblem<pharmsol::dsl::RuntimeOdeModel, NonParametric>> {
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
    let eq = support::ode(&source)?;

    EstimationProblem::nonparametric(
        eq.clone(),
        Data::new(vec![Subject::builder("p")
            .observation(0., 1., "cp")
            .build()]),
        Theta::sobol_with_seed(&domain, 1, 42)?,
        support::assay(1.)?,
    )
}
fn simple(n: usize) -> Result<EstimationProblem<pharmsol::dsl::RuntimeOdeModel, NonParametric>> {
    let eq=support::ode("name = cross\nkind = ode\nparams = a,b,c,z\nstates = x\noutputs = cp\ndx(x) = 0\nout(cp) = a + 0.001*(b+c+z)\n")?;
    let domain = ["a", "b", "c", "z"]
        .iter()
        .fold(ParameterSpace::bounded(), |s, &p| s.add(p, 0., 1.));
    let samples = (0..n)
        .map(|i| {
            Subject::builder(format!("row{i}"))
                .observation(0., if i % 2 == 0 { 0.1 } else { 0.9 }, "cp")
                .build()
        })
        .collect();
    EstimationProblem::nonparametric(
        eq,
        Data::new(samples),
        Theta::sobol_with_seed(&domain, 24, 3421)?,
        support::assay(0.04)?,
    )
}
#[test]
fn shared_and_singleton_guides_are_bounded_and_protected() -> Result<()> {
    for n in [2, 6] {
        let cfg = CNPO::new();
        assert!(!cfg.adaptive);
        let old = simple(n)?.fit_with(cfg)?;
        let base = old.cnpo().unwrap();
        assert_eq!(base.work().restart_calls, 0);
        let a = simple(n)?.fit_with(cfg.adaptive(true))?;
        let fit = a.cnpo().unwrap();
        assert_eq!(fit.search_stop(), cnpo::OdeSearchStop::NoMove);
        assert!(fit.work().polish_baseline.is_some());
        assert_eq!(fit.work().restart_batches, 1);
        assert!(fit.work().restart_calls > 0 && fit.work().restart_calls <= n * 64 * 4 * 4);
        assert!(fit.work().new_sites <= cfg.max_new_sites);
        assert!(fit.report_interval().1 + 1e-8 >= base.report_interval().0);
        assert_eq!(fit.theta().nspp(), 2);
        let b = simple(n)?.fit_with(cfg.adaptive(true).adaptive(false))?;
        assert_eq!(
            serde_json::to_vec(&base.snapshot()?)?,
            serde_json::to_vec(&b.cnpo().unwrap().snapshot()?)?
        );
    }
    Ok(())
}
#[test]
fn skip_trivial_or_impossible_search() -> Result<()> {
    let enabled = CNPO::new().adaptive(true);
    for (cfg, n) in [
        (enabled.max_new_sites(0), 4),
        (enabled.local_steps(0), 4),
        (enabled.max_cycles(1), 4),
    ] {
        let fit = simple(n)?.fit_with(cfg)?;
        let work = fit.cnpo().unwrap().work();
        assert_eq!((work.restart_calls, work.restart_batches), (0, 0));
        assert!(work.new_sites <= cfg.max_new_sites);
    }
    let one = narrow()?.fit_with(enabled)?;
    assert_eq!(one.cnpo().unwrap().work().restart_calls, 0);
    for cfg in [enabled.numerical(true), enabled.directed(true)] {
        let err = simple(4)?
            .fit_controller(cfg)
            .err()
            .expect("unsupported proposal path");
        assert!(err.to_string().contains("adaptive"), "{err}");
    }
    Ok(())
}
#[test]
fn explicit_polish_retains_its_own_restart_path() -> Result<()> {
    let cfg = CNPO::new().polish(u32::MAX);
    let ordinary = narrow()?.fit_with(cfg)?;
    let mixed = narrow()?.fit_with(cfg.adaptive(true))?;
    let a = ordinary.cnpo().unwrap();
    let b = mixed.cnpo().unwrap();
    assert!(a.work().restart_calls > 0);
    assert_eq!(a.work(), b.work());
    assert_eq!(
        serde_json::to_vec(&a.snapshot()?)?,
        serde_json::to_vec(&b.snapshot()?)?
    );
    let c = simple(2)?.fit_with(cfg.adaptive(true))?;
    assert!((1..=2).contains(&c.cnpo().unwrap().work().restart_batches));
    Ok(())
}
#[test]
fn interrupt_keeps_population_and_controller_objective() -> Result<()> {
    let cfg = CNPO::new().adaptive(true);
    let mut controller = narrow()?.fit_controller(cfg.polish(u32::MAX))?;
    assert!(controller.step()?.unwrap().status().is_continue());
    let ll = -0.5 * controller.last_cycle().unwrap().objf();
    controller.request_stop();
    let res = controller.finish()?;
    assert_eq!(
        res.cnpo().unwrap().search_stop(),
        cnpo::OdeSearchStop::Interrupted
    );
    assert_eq!(ll, -0.5 * res.objf());
    Ok(())
}
#[test]
fn same_full_law_as_ode_macro() -> Result<()> {
    let eq = ode! {
        name:"cross", params:[a,b,c,z],states:[x],outputs:[cp],
        diffeq:|_x,_t,dx|{dx[x]=0.0;},
        out:|_x,_t,y|{y[cp]=a+0.001*(b+c+z);},
    };
    let domain = ["a", "b", "c", "z"]
        .iter()
        .fold(ParameterSpace::bounded(), |s, &p| s.add(p, 0., 1.));
    let samples = (0..6)
        .map(|i| {
            Subject::builder(format!("row{i}"))
                .observation(0., if i % 2 == 0 { 0.1 } else { 0.9 }, "cp")
                .build()
        })
        .collect();
    let mac = EstimationProblem::nonparametric(
        eq,
        Data::new(samples),
        Theta::sobol_with_seed(&domain, 24, 3421)?,
        support::assay(0.04)?,
    )?;
    let cfg = CNPO::new().adaptive(true);
    let x = simple(6)?.fit_with(cfg)?;
    let y = mac.fit_with(cfg)?;
    assert!(y.cnpo().unwrap().work().restart_calls > 0);
    assert_eq!(x.objf(), y.objf());
    assert_eq!(x.theta().matrix(), y.theta().matrix());
    assert!(x.weights().iter().eq(y.weights().iter()));
    Ok(())
}

#[test]
fn second_plateau_keeps_the_first_digest_and_replays_the_better_fit() -> Result<()> {
    use faer::Mat;
    use sha2::{Digest, Sha256};
    // The first patient has a stationary but imperfect response at a = 1/4.
    // The second patient's site at 3/4 is close to a better peak for the first.
    let peak = |a: f64, u: f64| {
        let terms = [("a", a), ("b", u), ("c", u), ("z", u)]
            .map(|(x, v)| format!("({x}-{v})*({x}-{v})"))
            .join("+");
        format!("exp(-262144.0*({terms}))")
    };
    let delta = 1.0 / 1024.0;
    let src = format!(
        r#"
name = crossed
kind = ode
params = a,b,c,z
states = x
outputs = cp,cq
dx(x) = 0
out(cp) = 0.9*{}+{}
out(cq) = {}
"#,
        peak(0.25, 0.5),
        peak(0.75 + delta, 0.5 + delta),
        peak(0.75, 0.5)
    );
    let domain = ["a", "b", "c", "z"]
        .iter()
        .fold(ParameterSpace::bounded(), |s, &p| s.add(p, 0., 1.));
    let grid = Theta::from_parts(
        Mat::from_fn(2, 4, |i, j| if j == 0 { [0.25, 0.75][i] } else { 0.5 }),
        domain,
    )?;
    let data = Data::new(vec![
        Subject::builder("p").observation(0., 1., "cp").build(),
        Subject::builder("q").observation(0., 1., "cq").build(),
    ]);
    let errors = support::fixed(&["cp", "cq"], 0.04)?;
    let cfg = CNPO::new();
    let model = regions::RegionalModel::new(&src, &data, &errors, cfg.integration)?;
    let problem = || {
        EstimationProblem::nonparametric(
            support::ode(&src)?,
            data.clone(),
            grid.clone(),
            errors.clone(),
        )
    };
    let warm = |on| cfg.adaptive(on).with_weights(Weights::uniform(2));
    let ordinary = problem()?.fit_with(warm(false))?;
    let mut interrupted = problem()?.fit_controller(warm(true))?;
    assert!(interrupted.step()?.unwrap().status().is_continue());
    interrupted.request_stop();
    let first = interrupted.finish()?;
    let first = first.cnpo().unwrap();
    let improved = problem()?.fit_with(warm(true))?;
    let a = ordinary.cnpo().unwrap();
    let b = improved.cnpo().unwrap();
    let work = b.work();
    assert_eq!(
        (first.work().restart_batches, first.work().restart_moves),
        (1, 1)
    );
    assert!(first.work().restart_calls > 0 && work.restart_calls > first.work().restart_calls);
    assert_eq!(first.work().polish_baseline, work.polish_baseline);
    assert_eq!(first.theta().matrix(), b.theta().matrix());
    assert_eq!(first.weights().to_vec(), b.weights().to_vec());
    assert_eq!(b.search_stop(), cnpo::OdeSearchStop::NoMove);
    assert_eq!((work.restart_batches, work.restart_moves), (2, 1));
    assert!(work.restart_calls <= 2 * 64 * 4 * 4);
    assert!(b.report_interval().0 > a.report_interval().1 + 3.);
    let mut sha = Sha256::new();
    for (row, w) in a.theta().matrix().row_iter().zip(a.weights().iter()) {
        for x in row.iter() {
            sha.update(x.to_le_bytes());
        }
        sha.update(w.to_le_bytes());
    }
    assert_eq!(work.polish_baseline, Some(sha.finalize().into()));
    let verified =
        b.snapshot()?
            .recheck(&model, improved.prior().parameters(), cfg.verification)?;
    assert_eq!(verified.likelihood_interval, b.bound().likelihood_interval);
    Ok(())
}
