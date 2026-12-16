//! Independent, known optima for two-response ODE pricing.
use faer::Mat;
use pharmsol::Censor;
use pmcore::prelude::*;
use rayon::ThreadPoolBuilder;
use std::f64::consts::TAU;

const FIELD: &str = r#"
name = induced
kind = ode
params = cl, v, b
states = x, z
outputs = cp, induced
init(x) = 1.0
ke = cl/v
dx(x) = -ke*x/(1.0+x)
dx(z) = b*x/(1.0+x)
out(cp) = x/v
out(induced) = z
"#;
const OBS: f64 = 0.5671432904097838;
const SD: f64 = 0.5;
fn model(censored: bool, source: &str) -> Result<npbb::RegionalModel> {
    let mut err = AssayErrorModels::new();
    for label in ["cp", "induced"] {
        err = err.add(
            label,
            AssayErrorModel::additive_fixed(ErrorPoly::new(SD, 0., 0., 0.), 0.),
        )?;
    }
    let data = Data::new(
        [0.75, 1.25]
            .into_iter()
            .enumerate()
            .map(|(i, y)| {
                let mut b = Subject::builder(i.to_string())
                    .observation(0., y, "cp")
                    .observation(1., OBS, "cp")
                    .observation(1., 1. - OBS, "induced");
                if censored {
                    for c in [Censor::BLOQ, Censor::ALOQ] {
                        b = b
                            .censored_observation(1., OBS, "cp", c)
                            .censored_observation(1., 1. - OBS, "induced", c);
                    }
                }
                b.build()
            })
            .collect(),
    );
    Ok(npbb::RegionalModel::new(
        source,
        &data,
        &err,
        Default::default(),
    )?)
}
fn theta(point: [f64; 3]) -> Result<Theta> {
    let domain = ParameterSpace::bounded()
        .add("cl", 0.5, 1.5)
        .add("v", 0.75, 1.5)
        .add("b", 0.5, 1.5);
    Theta::from_parts(Mat::from_fn(1, 3, |_, j| point[j]), domain)
}
fn config() -> npbb::OdeOptions {
    npbb::OdeOptions {
        coordinates: npbb::OdeCoordinates::Responses,
        max_boxes: 75000,
        max_patches: 512,
        tolerance: 1e-3,
    }
}
fn optimum(censored: bool) -> f64 {
    -3. * (TAU * SD * SD).ln() - 0.25 - if censored { 8. * 2f64.ln() } else { 0. }
}
#[test]
fn nonlinear_hidden_state_and_both_censoring_tails() -> Result<()> {
    // At (1,1,1), x+ln(x)=1-t and z=1-x. The binary64 truncation
    // of x(1) has negligible squared error. The common dual price has
    // exp(-u²/2) cosh(u/2) <= 1 on the first observation. All other
    // readings attain their peak or Phi(z)Phi(-z) <= 1/4 there.
    for censored in [false, true] {
        let m = model(censored, FIELD)?;
        let t = theta([1.; 3])?;
        let w = Weights::uniform(1);
        let given = config();
        let start = std::time::Instant::now();
        let p = ThreadPoolBuilder::new()
            .num_threads(1)
            .build()?
            .install(|| npbb::certify_ode(&m, &t, &w, given))?;
        eprintln!(
            "tails {censored} {:?}, {:?}, {:?}, {:?}, {:?}",
            p.gap_upper,
            p.work,
            p.stop,
            p.first_failure,
            start.elapsed()
        );
        let target = optimum(censored);
        assert!(p.likelihood_interval.0 <= target && target <= p.likelihood_interval.1);
        assert_eq!(p.work.cover, npbb::OdeCover::ResponsePair);
        assert!(p.global_upper.is_some_and(|u| u >= target));
        assert_eq!(p.stop, npbb::OdeStop::Certified);
        assert!(p.work.boxes <= given.max_boxes && p.work.patches <= given.max_patches);
        let q = ThreadPoolBuilder::new()
            .num_threads(2)
            .build()?
            .install(|| p.witness().recheck(&m, &t, &w, given))?;
        assert_eq!(p.work, q.work);
        assert_eq!(p.proposal, q.proposal);
        assert_eq!(p.global_upper, q.global_upper);
    }
    Ok(())
}
#[test]
fn wrong_population_cannot_close_a_false_gap() -> Result<()> {
    let m = model(false, FIELD)?;
    let t = theta([1.5, 0.75, 0.5])?;
    let w = Weights::uniform(1);
    for boxes in [1, 2, 9, 130, 3000, 75000] {
        let cfg = npbb::OdeOptions {
            max_boxes: boxes,
            ..config()
        };
        let p = npbb::certify_ode(&m, &t, &w, cfg)?;
        assert_eq!(p.work.cover, npbb::OdeCover::ResponsePair);
        assert_ne!(p.stop, npbb::OdeStop::Certified);
        assert!(p.work.boxes <= boxes && p.work.patches <= cfg.max_patches);
        assert!(p.global_upper.is_none_or(|u| u >= optimum(false)));
        assert_eq!(p.work.unbounded == 0, p.global_upper.is_some());
        if boxes == 75000 {
            let trial = p.proposal.as_ref().expect("new physical site");
            let score: f64 = m.ode_values(trial)?.0.iter().map(|z| z.lower()).sum();
            eprintln!(
                "bad law: {trial:?}, {score}, {:?}, {:?}",
                p.global_upper, p.work
            );
            assert!(score > p.likelihood_interval.1);
        }
    }
    Ok(())
}
#[test]
fn broken_homogeneity_falls_back_to_full_physical_domain() -> Result<()> {
    let m = model(
        false,
        &FIELD.replace("out(induced) = z", "out(induced) = z + x"),
    )?;
    let cfg = npbb::OdeOptions {
        max_boxes: 1,
        max_patches: 1,
        ..config()
    };
    let p = npbb::certify_ode(&m, &theta([1.; 3])?, &Weights::uniform(1), cfg)?;
    assert_eq!(p.work.cover, npbb::OdeCover::Physical);
    Ok(())
}

#[cfg(feature = "dsl")]
#[test]
fn pricing_the_two_output_units_finds_a_joint_peak_without_a_local_ode_search() -> Result<()> {
    let source = r#"
name = independent_readouts
kind = ode
params = v, b
states = x
outputs = cp, induced
init(x) = 1.0
dx(x) = 0.0
out(cp) = x/v
out(induced) = x*b
"#;
    let mut err = AssayErrorModels::new();
    for label in ["cp", "induced"] {
        err = err.add(
            label,
            AssayErrorModel::additive_fixed(ErrorPoly::new(SD, 0., 0., 0.), 0.),
        )?;
    }
    let data = Data::new(vec![Subject::builder("p")
        .observation(1., 0.89, "cp")
        .observation(1., 1.07, "induced")
        .build()]);
    let model = npbb::RegionalModel::new(source, &data, &err, Default::default())?;
    let domain = ParameterSpace::bounded()
        .add("v", 0.25, 4.)
        .add("b", 0.25, 4.);
    let start = Theta::from_parts(Mat::from_fn(1, 2, |_, _| 0.5), domain)?;
    use pharmsol::dsl::{compile_module_source_to_runtime, CompiledRuntimeModel};
    let run = |coordinates| -> Result<_> {
        let CompiledRuntimeModel::Ode(eq) =
            compile_module_source_to_runtime(source, None, |_, _| {})?
        else {
            panic!("expected ODE")
        };
        let cfg = NpbbConfig::new()
            .integration(model.integration())
            .max_cycles(11)
            .local_steps(0)
            .max_new_sites(96)
            .verification(npbb::OdeOptions {
                coordinates,
                ..npbb::OdeOptions::replay_only()
            });
        EstimationProblem::nonparametric(eq, data.clone(), start.clone(), err.clone())?
            .fit_with(cfg)
    };
    let physical = run(npbb::OdeCoordinates::Physical)?;
    let responses = run(npbb::OdeCoordinates::Responses)?;
    let baseline = physical.npbb().unwrap();
    let pair = responses.npbb().unwrap();
    assert_eq!(baseline.work().response_rounds, 0);
    assert!(pair.work().response_prices > pair.work().response_shapes);
    assert!(pair.work().response_batches > 0);
    assert!(pair.work().new_sites <= 96);
    assert!(pair.bound().likelihood_interval.0 > baseline.bound().likelihood_interval.1);
    let expected = -(TAU * SD * SD).ln();
    assert!(
        pair.bound().likelihood_interval.0 <= expected
            && expected <= pair.bound().likelihood_interval.1
    );
    assert_eq!(pair.work().relocations, 0);
    assert!(pair.bound().global_upper.is_none());
    Ok(())
}

#[test]
fn independent_responses_need_no_representable_ratio() -> Result<()> {
    for power in [0, 520, 1000] {
        let a = 2f64.powi(-power);
        let b = 2f64.powi(power);
        let source = format!(
            r#"
name = independent
kind = ode
params = alpha, beta
states = x
outputs = cp, aux
init(x) = 1.0
dx(x) = 0.0
out(cp) = alpha*x*{b:.17e}
out(aux) = beta*x*{a:.17e}
"#
        );
        let mut err = AssayErrorModels::new();
        for label in ["cp", "aux"] {
            err = err.add(
                label,
                AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
            )?;
        }
        let data = Data::new(vec![Subject::builder("0")
            .observation(0., 1., "cp")
            .observation(0., 1., "aux")
            .build()]);
        let model = npbb::RegionalModel::new(&source, &data, &err, Default::default())?;
        let domain = ParameterSpace::bounded()
            .add("alpha", 0.75 * a, 1.25 * a)
            .add("beta", 0.75 * b, 1.25 * b);
        let theta = Theta::from_parts(Mat::from_fn(1, 2, |_, j| [a, b][j]), domain)?;
        let cfg = npbb::OdeOptions {
            coordinates: npbb::OdeCoordinates::Responses,
            max_boxes: 2,
            max_patches: 1,
            tolerance: 1e-6,
        };
        let report = npbb::certify_ode(&model, &theta, &Weights::uniform(1), cfg)?;
        // Both standardized residuals vanish. The physical predictions
        // are always in [3/4,5/4] even when beta/alpha overflows.
        assert_eq!(report.work.cover, npbb::OdeCover::ResponsePair);
        assert!(report.likelihood_interval.0 <= -TAU.ln());
        assert!(report.global_upper.is_some_and(|u| u >= -TAU.ln()));
        assert_eq!(report.stop, npbb::OdeStop::Certified);
        assert_eq!(report.work.unbounded, 0);
    }
    Ok(())
}
