//! Public controls for analytical structures using the ordinary CNPO runner.
use super::support::{self, assay, ORAL};
use faer::Mat;
use pmcore::prelude::*;
use pmcore::regions;
#[cfg(feature = "dsl")]
use pmcore_algorithms::CnpoResult;
use pmcore_algorithms::{cnpo, CNPO};
use std::f64::consts::TAU;

const DECAY: &str = r#"
name = decay
kind = analytical
params = ke
states = central
outputs = cp
bolus(iv) -> central
structure = one_compartment
out(cp) = central
"#;
fn data(y: f64) -> Data {
    Data::new(vec![Subject::builder("p")
        .bolus(0., 2., "iv")
        .observation(1., y, "cp")
        .build()])
}
fn grid(k: f64) -> Result<Theta> {
    Theta::from_parts(
        Mat::from_fn(1, 1, |_, _| k),
        ParameterSpace::bounded().add("ke", 0.05, 1.5),
    )
}

#[test]
fn analytical_prices_cover_the_continuous_truth_and_replay() -> Result<()> {
    let y = 2. * (-0.4_f64).exp();
    let m = regions::RegionalModel::new(DECAY, &data(y), &assay(0.1)?, Default::default())?;
    let exact = -0.5 * TAU.ln() - 0.1_f64.ln();
    let w = Weights::uniform(1);
    let t = grid(0.4)?;
    let opts = cnpo::OdeOptions {
        max_patches: 128,
        max_boxes: 255,
        ..Default::default()
    };
    let law = cnpo::certify_ode(&m, &t, &w, opts)?;
    let (a, b) = law.likelihood_interval;
    assert!(a <= exact && exact <= b && b - a < 1e-8, "{law:?}");
    assert_eq!(law.work.cover, cnpo::OdeCover::Analytical);
    assert_eq!(law.stop, cnpo::OdeStop::Certified, "{law:?}");
    let upper = law.global_upper.unwrap();
    assert!(upper >= exact && upper - a <= opts.tolerance);
    let seed = grid(1.3)?;
    for (patches, boxes) in [(1, 1), (3, 4), (10, 32), (128, 512)] {
        let options = cnpo::OdeOptions {
            max_patches: patches,
            max_boxes: boxes,
            ..opts
        };
        let lower = cnpo::certify_ode(&m, &seed, &w, options)?;
        assert!(lower.work.boxes <= boxes && lower.work.patches <= patches);
        assert!(lower.global_upper.is_none_or(|u| u >= exact));
        assert_ne!(lower.stop, cnpo::OdeStop::Certified);
        assert!(lower.work.unbounded == 0 || lower.global_upper.is_none());
    }
    Ok(())
}

#[test]
fn repeated_absorption_rate_has_a_finite_regional_score() -> Result<()> {
    let m = regions::RegionalModel::new(
        ORAL,
        &support::oral_data(false),
        &assay(0.2)?,
        Default::default(),
    )?;
    let t = equal_rate_grid()?;
    let b = cnpo::certify_ode(
        &m,
        &t,
        &Weights::uniform(1),
        cnpo::OdeOptions::replay_only(),
    )?;
    let expected = -0.5 * TAU.ln() - 0.2_f64.ln();
    let (l, h) = b.likelihood_interval;
    assert!(l <= expected && expected <= h && h - l < 1e-7, "{b:?}");
    Ok(())
}

#[cfg(feature = "dsl")]
#[test]
fn analytical_source_fits_through_pmcore_and_replays_its_witness() -> Result<()> {
    let eq = support::analytical(DECAY)?;
    let mut cfg = CNPO::new()
        .max_cycles(12)
        .local_steps(20)
        .max_new_sites(500)
        .verification(support::budget(64, 255));
    cfg.verification.tolerance = 1e-8;
    let y = 2. * (-0.4_f64).exp();
    let result =
        EstimationProblem::nonparametric(eq, data(y), grid(1.3)?, assay(0.1)?)?.fit_with(cfg)?;
    let diag = result.cnpo().unwrap();
    let exact = -0.5 * TAU.ln() - 0.1_f64.ln();
    let found = result.theta().matrix()[(0, 0)];
    assert!((found - 0.4).abs() < 2e-5);
    assert!((exact + 0.5 * result.objf()).abs() <= cfg.verification.tolerance);
    assert!(diag
        .bound()
        .gap_upper
        .is_some_and(|g| g <= cfg.verification.tolerance));
    assert!(diag.improvement_interval().0 > 10.);
    let reused = result.certify()?;
    assert!(reused.is_certified());
    assert_eq!(reused.gap_upper, diag.bound().gap_upper);
    assert_eq!(reused.work, diag.bound().work);
    assert_eq!(
        serde_json::to_vec(reused.witness())?,
        serde_json::to_vec(diag.bound().witness())?
    );
    let fresh = result.certify_with(cnpo::OdeOptions::default())?;
    assert!(fresh.is_certified());
    assert_eq!(fresh.likelihood_interval, reused.likelihood_interval);
    assert_eq!(diag.work().analytical_checks, 1);
    assert!(diag.work().rate_columns > 0 && diag.work().rate_metrics > 0);
    assert_eq!(diag.work().approximate_calls, 0);
    assert_eq!(
        result.cycle_log().cycles().last().unwrap().objf(),
        result.objf()
    );
    result.posterior()?;
    let m =
        regions::RegionalModel::new(DECAY, result.data(), result.error_models(), cfg.integration)?;
    let bound = diag
        .snapshot()?
        .recheck(&m, result.prior().parameters(), cfg.verification)?;
    support::assert_same_cover(&bound, diag.bound());
    Ok(())
}

#[cfg(feature = "dsl")]
#[test]
fn every_supported_structure_uses_the_pmcore_runner() -> Result<()> {
    let structures = [
        ("one_compartment", "ke", vec![0.2], 1),
        ("one_compartment_cl", "v, cl", vec![10., 2.], 1),
        (
            "one_compartment_with_absorption",
            "ke, ka",
            vec![0.2, 1.3],
            2,
        ),
        (
            "one_compartment_cl_with_absorption",
            "ka, cl, v",
            vec![1.3, 2., 10.],
            2,
        ),
        ("two_compartments", "ke, kcp, kpc", vec![0.2, 0.1, 0.3], 2),
        (
            "two_compartments_cl",
            "cl, q, vc, vp",
            vec![2., 1., 10., 3.],
            2,
        ),
        (
            "two_compartments_with_absorption",
            "ka, ke, kcp, kpc",
            vec![1.3, 0.2, 0.1, 0.3],
            3,
        ),
        (
            "two_compartments_cl_with_absorption",
            "ka, cl, q, vc, vp",
            vec![1.3, 2., 1., 10., 3.],
            3,
        ),
        (
            "three_compartments",
            "k10, k12, k13, k21, k31",
            vec![0.2, 0.1, 0.05, 0.3, 0.4],
            3,
        ),
        (
            "three_compartments_cl",
            "cl, q2, q3, vc, v2, v3",
            vec![2., 1., 0.5, 10., 3., 1.],
            3,
        ),
        (
            "three_compartments_with_absorption",
            "ka, k10, k12, k13, k21, k31",
            vec![1.3, 0.2, 0.1, 0.05, 0.3, 0.4],
            4,
        ),
        (
            "three_compartments_cl_with_absorption",
            "ka, cl, q2, q3, vc, v2, v3",
            vec![1.3, 2., 1., 0.5, 10., 3., 1.],
            4,
        ),
    ];
    for (name, inputs, p, n) in structures {
        let c = usize::from(name.ends_with("_with_absorption"));
        let states = (0..n)
            .map(|j| format!("x{j}"))
            .collect::<Vec<_>>()
            .join(", ");
        let src=format!("name = check\nkind = analytical\nparams = {inputs}\nstates = {states}\noutputs = cp\nbolus(dose) -> x0\ninfusion(iv) -> x{c}\nstructure = {name}\nout(cp) = x{c}\n");
        let subject = Subject::builder("p")
            .bolus(0., 4., "dose")
            .infusion(0.1, 2., "iv", 1.)
            .observation(0.5, 2., "cp")
            .observation(2., 3., "cp")
            .build();
        let data = Data::new(vec![subject.clone()]);
        let assay = assay(0.5)?;

        let runtime = support::analytical(&src)?;
        let ll = pmcore::likelihood::log_likelihood_subject(
            &runtime,
            &subject,
            &p,
            &pmcore::observation::ObservationModels::try_from(&assay)?,
        )?;
        let m = regions::RegionalModel::new(&src, &data, &assay, CNPO::new().integration)?;
        let space = inputs
            .split(", ")
            .zip(&p)
            .fold(ParameterSpace::bounded(), |s, (param, v)| {
                s.add(param, v * 0.99, v * 1.01)
            });
        let t = Theta::from_parts(Mat::from_fn(1, p.len(), |_, j| p[j]), space)?;
        let cfg = CNPO::new()
            .max_cycles(1)
            .local_steps(0)
            .max_new_sites(0)
            .verification(support::budget(1, 1));
        let result = EstimationProblem::nonparametric(runtime, data, t, assay)?.fit_with(cfg)?;
        let diag = result.cnpo().unwrap();
        let bound = diag.bound();
        let (l, h) = bound.likelihood_interval;
        assert!(
            l - 1e-8 <= ll && ll <= h + 1e-8 && h - l < 1e-7,
            "{name} LL={ll}, {bound:?}"
        );
        assert!((ll + 0.5 * result.objf()).abs() < 1e-8, "{name} LL={ll}");
        assert_eq!(diag.work().analytical_checks, 1);
        assert!(
            bound.global_upper.is_some_and(|u| u >= l),
            "{name} {bound:?}"
        );
        result.posterior()?;
        let checked =
            diag.snapshot()?
                .recheck(&m, result.prior().parameters(), cfg.verification)?;
        support::assert_same_cover(&checked, bound);
    }
    Ok(())
}

fn equal_rate_grid() -> Result<Theta> {
    let space = ParameterSpace::bounded()
        .add("ke", 0.1, 1.)
        .add("ka", 0.1, 1.);
    Theta::from_parts(Mat::from_fn(1, 2, |_, _| support::KE), space)
}

#[cfg(feature = "dsl")]
fn check_equal_rates(missing: bool) -> Result<()> {
    let problem = EstimationProblem::nonparametric(
        support::analytical(ORAL)?,
        support::oral_data(missing),
        equal_rate_grid()?,
        assay(0.2)?,
    )?;
    let cfg = CNPO::new().max_cycles(1).max_new_sites(0);
    match problem.fit_with(cfg) {
        Ok(fit) => {
            // A future nominal kernel may implement the removable limit.
            let k = support::KE;
            let pred = fit
                .equation()
                .predict(fit.data().iter().next().unwrap(), &[k, k])?;
            let rows = pred.get_predictions();
            let (got, expected) = if missing {
                (rows[1].prediction(), 12. * k * (-2. * k).exp())
            } else {
                (
                    fit.observation_models().log_likelihood(&rows[..1])?,
                    -0.5 * TAU.ln() - 0.2_f64.ln(),
                )
            };
            assert!(got.is_finite() && (got - expected).abs() < 1e-10);
        }
        Err(e) => assert!(e.to_string().contains("analytical"), "{e:?}"),
    }
    Ok(())
}

#[cfg(feature = "dsl")]
#[test]
fn singular_nominal_trajectory_cannot_escape_validation() -> Result<()> {
    check_equal_rates(false)
}

#[test]
fn opposite_censoring_limits_need_the_same_parameter_and_replay_across_workers() -> Result<()> {
    use pharmsol::Censor;
    let y = 2. * (-0.4_f64).exp();
    let data = Data::new(
        [Censor::BLOQ, Censor::ALOQ]
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                Subject::builder(i.to_string())
                    .bolus(0., 2., "iv")
                    .censored_observation(1., y, "cp", c)
                    .build()
            })
            .collect(),
    );
    // Each subject individually can approach likelihood 1, but for any
    // law their product is a(1-a), bounded by 1/4. It is attained at ke=0.4.
    let m = regions::RegionalModel::new(DECAY, &data, &assay(0.45)?, Default::default())?;
    let exact = -4_f64.ln();
    let w = Weights::uniform(1);
    let t = grid(0.4)?;
    let opts = cnpo::OdeOptions {
        max_patches: 1024,
        max_boxes: 2047,
        ..Default::default()
    };
    let run = |n| -> Result<_> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()?
            .install(|| cnpo::certify_ode(&m, &t, &w, opts))
    };
    let a = run(1)?;
    let b = run(3)?;
    assert_eq!(a.likelihood_interval, b.likelihood_interval);
    assert_eq!(a.proposal, b.proposal);
    support::assert_same_cover(&a, &b);
    assert!(a.likelihood_interval.0 <= exact && exact <= a.likelihood_interval.1);
    assert!(
        a.global_upper
            .is_some_and(|h| h >= exact && h - exact <= opts.tolerance),
        "{a:?}"
    );
    assert!(a.work.reused > 0);
    Ok(())
}

#[test]
fn shared_price_bound_with_noncoincident_patient_maxima() -> Result<()> {
    let a = 0.85_f64;
    let sd = 0.4_f64;
    let mu = 2. * (-0.4_f64).exp();
    let data = Data::new(vec![
        data(mu - a * sd).iter().next().unwrap().clone(),
        Subject::builder("q")
            .bolus(0., 2., "iv")
            .observation(1., mu + a * sd, "cp")
            .build(),
    ]);
    // Price at displacement t (in SDs) is 2 exp(-t²/2) cosh(a t) <= 2,
    // because cosh(x) <= exp(x²/2). Thus the midpoint is globally optimal.
    let model = regions::RegionalModel::new(DECAY, &data, &assay(sd)?, Default::default())?;
    let exact = -TAU.ln() - 2. * sd.ln() - a * a;
    let t = grid(0.4)?;
    let w = Weights::uniform(1);
    let mut last = f64::INFINITY;
    for (p, b) in [(1, 1), (3, 7), (8, 15), (32, 64), (512, 1023)] {
        let o = cnpo::OdeOptions {
            max_patches: p,
            max_boxes: b,
            ..Default::default()
        };
        let r = cnpo::certify_ode(&model, &t, &w, o)?;
        if let Some(u) = r.global_upper {
            assert!(u >= exact, "{u} vs {exact}");
            last = u;
        }
    }
    assert!(last - exact < 0.001, "{last} vs {exact}");
    Ok(())
}

#[cfg(feature = "dsl")]
#[test]
fn singular_unscored_outputs_are_checked_too() -> Result<()> {
    check_equal_rates(true)
}

#[test]
fn undefined_volume_face_cannot_be_pruned_or_certified() -> Result<()> {
    let source = DECAY
        .replace("params = ke", "params = v, cl")
        .replace("one_compartment", "one_compartment_cl");
    let cfg = CNPO::new().verification(support::budget(16, 31));
    let assay = assay(0.3)?;
    let data = data(1.);
    let m = regions::RegionalModel::new(&source, &data, &assay, cfg.integration)?;
    let t = Theta::from_parts(
        Mat::from_fn(1, 2, |_, _| 1.),
        ParameterSpace::bounded()
            .add("v", 0., 2.)
            .add("cl", 0.5, 2.),
    )?;
    let b = cnpo::certify_ode(&m, &t, &Weights::uniform(1), cfg.verification)?;
    assert!(
        b.first_failure.is_some() && b.work.failed_patches > 0,
        "{b:?}"
    );
    assert!(b.work.unbounded > 0 && b.global_upper.is_none());
    assert_ne!(b.stop, cnpo::OdeStop::Certified);
    #[cfg(feature = "dsl")]
    {
        let runtime = support::analytical(&source)?;
        let r = EstimationProblem::nonparametric(runtime, data, t, assay)?
            .fit_with(cfg.max_cycles(1).local_steps(0).max_new_sites(0))?;
        let verified =
            r.cnpo()
                .unwrap()
                .snapshot()?
                .recheck(&m, r.prior().parameters(), cfg.verification)?;
        assert_eq!(verified.work, b.work);
        assert!(verified.global_upper.is_none() && !r.converged());
    }
    Ok(())
}

#[test]
fn scalar_rate_chart_validates_the_physical_clearance_and_volume_pair() -> Result<()> {
    let source = DECAY
        .replace("params = ke", "params = v, cl")
        .replace("one_compartment", "one_compartment_cl")
        .replace("out(cp) = central", "out(cp) = central / v");
    for log in [false, true] {
        let text = if log {
            source.replace("central / v", "ln(central / v)")
        } else {
            source.clone()
        };
        let scale = |v: f64| if log { v.ln() } else { v };
        let m1 = scale(2. * (-0.4_f64).exp() / 2.);
        let m2 = scale((2. * (-1.2_f64).exp() + (-0.4_f64).exp()) / 2.);
        let sd = 0.25_f64;
        let a = 0.8;
        let data = Data::new(
            [-a, a]
                .iter()
                .enumerate()
                .map(|(i, &r)| {
                    Subject::builder(i.to_string())
                        .bolus(0., 2., "iv")
                        .observation(1., m1 + r * sd, "cp")
                        .bolus(2., 1., "iv")
                        .observation(3., m2, "cp")
                        .build()
                })
                .collect(),
        );
        let model =
            regions::RegionalModel::new(&text, &data, &assay(sd)?, CNPO::new().integration)?;
        let exact = -2. * TAU.ln() - 4. * sd.ln() - a * a;
        let grid = |v, cl| {
            Theta::from_parts(
                Mat::from_fn(1, 2, |_, j| [v, cl][j]),
                ParameterSpace::bounded()
                    .add("v", 1.3, 3.)
                    .add("cl", 0.15, 1.3),
            )
        };
        let opt = grid(2., 0.8)?;
        let w = Weights::uniform(1);
        let control = cnpo::OdeOptions {
            max_patches: 8,
            max_boxes: 4095,
            ..Default::default()
        };
        let run = |n| -> Result<_> {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()?
                .install(|| cnpo::certify_ode(&model, &opt, &w, control))
        };
        let b = run(1)?;
        let repeated = run(3)?;
        support::assert_same_cover(&b, &repeated);
        assert_eq!(b.proposal, repeated.proposal);
        assert_eq!(b.work.cover, cnpo::OdeCover::AnalyticalRate);
        assert!(b.work.rate_nodes >= 1025 && b.work.screens > 0);
        assert!(
            b.likelihood_interval.0 <= exact + 1e-12 && b.likelihood_interval.1 >= exact - 1e-12
        );
        assert!(b.global_upper.is_some_and(|v| v >= exact - 1e-12), "{b:?}");
        assert_eq!(b.stop, cnpo::OdeStop::Certified, "{b:?}");
        for boxes in [1, 3, 41, 97] {
            let ctrl = cnpo::OdeOptions {
                max_boxes: boxes,
                coordinates: cnpo::OdeCoordinates::AnalyticalRate,
                ..control
            };
            let seed = grid(1.5, 1.1)?;
            let r = cnpo::certify_ode(&model, &seed, &w, ctrl)?;
            assert!(r.work.boxes <= boxes && r.work.patches <= ctrl.max_patches);
            assert!(r.global_upper.is_some_and(|v| v >= exact - 1e-12), "{r:?}");
            assert_ne!(r.stop, cnpo::OdeStop::Certified);
            assert!(r
                .proposal
                .as_ref()
                .is_none_or(|x| (1.3..=3.).contains(&x[0]) && (0.15..=1.3).contains(&x[1])));
        }
    }
    Ok(())
}

#[cfg(feature = "dsl")]
#[test]
fn witness_replays_the_chosen_rate_cover_independent_of_requested_tolerance() -> Result<()> {
    let eq = support::analytical(DECAY)?;
    let cfg = CNPO::new().verification(support::budget(32, 2047));
    let result =
        EstimationProblem::nonparametric(eq, data(2. * (-0.4_f64).exp()), grid(1.3)?, assay(0.1)?)?
            .fit_with(cfg)?;
    let f = result.cnpo().unwrap();
    let m =
        regions::RegionalModel::new(DECAY, result.data(), result.error_models(), cfg.integration)?;
    let saved: cnpo::SavedOdeFit = serde_json::from_slice(&serde_json::to_vec(&f.snapshot()?)?)?;
    let stricter = cnpo::OdeOptions {
        tolerance: 1e-14,
        ..cfg.verification
    };
    let b = saved.recheck(&m, result.prior().parameters(), stricter)?;
    support::assert_same_cover(f.bound(), &b);
    assert_eq!(b.work.cover, cnpo::OdeCover::AnalyticalRate);
    assert!(
        f.work().rate_columns > 0
            && f.work().rate_metrics > 0
            && f.work().rate_nodes >= b.work.rate_nodes
    );
    assert!(f.bound().gap_upper.is_some_and(|v| v < 1e-3));
    Ok(())
}

fn off_knot_data() -> Data {
    // At k*=1/1024 the response is exp(-1/4). Two opposite normalized
    // residuals of ±0.8 give the same cosh proof as the Gaussian control.
    // The nearest original grid knot is a fixed distance from k* even
    // when the proof box shrinks to zero.
    let mu = (-0.25_f64).exp();
    Data::new(
        [-0.08, 0.08]
            .into_iter()
            .enumerate()
            .map(|(i, a)| {
                Subject::builder(i.to_string())
                    .bolus(0., 1., "iv")
                    .observation(256., mu + a, "cp")
                    .build()
            })
            .collect(),
    )
}

#[cfg(feature = "dsl")]
#[test]
fn analytical_estimation_and_optional_verification_have_separate_budgets() -> Result<()> {
    let exact = -TAU.ln() - 2. * 0.1_f64.ln() - 0.64;
    for boxes in [2047, 32_767] {
        let equation = support::analytical(DECAY)?;
        let start = Theta::from_parts(
            Mat::from_fn(1, 1, |_, _| 1.),
            ParameterSpace::bounded().add("ke", 0., 1.),
        )?;
        let problem =
            EstimationProblem::nonparametric(equation, off_knot_data(), start, assay(0.1)?)?;
        let result = problem.fit_with(CNPO::new().verification(support::budget(128, boxes)))?;
        let during = result.cnpo().unwrap().bound();
        let post = result.certify_with(Default::default())?;
        assert_eq!(during.work.cover, cnpo::OdeCover::AnalyticalRate);
        assert_eq!(during.witness().recorded_options().max_boxes, boxes);
        assert_eq!(post.witness().recorded_options().max_boxes, 32_767);
        assert_eq!(post.likelihood_interval, during.likelihood_interval);
        assert!((exact + 0.5 * result.objf()).abs() < 0.001);
        assert!(post.is_certified());
    }
    Ok(())
}

#[test]
fn refinement_resolves_a_peak_between_two_rate_knots() -> Result<()> {
    let data = off_knot_data();
    let m = regions::RegionalModel::new(DECAY, &data, &assay(0.1)?, Default::default())?;
    let t = Theta::from_parts(
        Mat::from_fn(1, 1, |_, _| 1. / 1024.),
        ParameterSpace::bounded().add("ke", 0., 1.),
    )?;
    let o = cnpo::OdeOptions {
        max_patches: 8,
        max_boxes: 2047,
        tolerance: 1e-6,
        ..Default::default()
    };
    let exact = -TAU.ln() - 2. * 0.1_f64.ln() - 0.64;
    let r = cnpo::certify_ode(&m, &t, &Weights::uniform(1), o)?;
    assert_eq!(r.work.cover, cnpo::OdeCover::AnalyticalRate);
    assert!(r.work.rate_nodes > 1025);
    eprintln!(
        "off-knot test used {} boxes with gap {:?}",
        r.work.boxes, r.gap_upper
    );
    assert!(
        r.global_upper
            .is_some_and(|v| v >= exact - 1e-12 && v - exact <= o.tolerance),
        "{r:?}"
    );
    assert_eq!(r.stop, cnpo::OdeStop::Certified);
    Ok(())
}
