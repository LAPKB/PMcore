//! Static ODE responses through the ordinary estimator.
use super::support;
use pmcore::prelude::*;
use pmcore::regions;
use pmcore_algorithms::{cnpo, CnpoResult, CNPO};
use std::f64::consts::TAU;

const RATIONAL: &str = r#"
name = independent_mixture
kind = ode
params = ra, rb, fraction
states = dummy
outputs = cp
dx(dummy) = 0
out(cp) = fraction*(1.0/(1.0+ra*time))+(1.0-fraction)*(1.0/(1.0+rb*time))
"#;

#[test]
fn shared_static_proposals_have_independent_regional_checks() -> Result<()> {
    use faer::Mat;
    use pharmsol::Censor;
    for (ln, censored) in [(false, false), (true, false), (false, true)] {
        let source = if ln {
            let (fields, formula) = RATIONAL.split_once("out(cp) = ").unwrap();
            format!("{fields}out(cp) = ln({})\n", formula.trim())
        } else {
            RATIONAL.into()
        };
        let eq = support::ode(&source)?;
        let m = |time: f64| {
            let v = 0.35 / (1. + 0.2 * time) + 0.65 / (1. + 1.7 * time);
            if ln {
                v.ln()
            } else {
                v
            }
        };
        let mut subject = Subject::builder("p");
        for t in [0.25, 1., 2., 4., 8.] {
            subject = subject.observation(t, m(t), "cp");
        }
        if censored {
            subject = subject.censored_observation(7., 0.4, "cp", Censor::BLOQ);
        }
        let data = Data::new(vec![subject.build()]);
        let sd = 0.08_f64;
        let err = support::assay(sd)?;
        let t = Theta::from_parts(
            Mat::from_fn(1, 3, |_, j| [0.15, 1.3, 0.5][j]),
            ParameterSpace::bounded()
                .add("ra", 0.05, 0.5)
                .add("rb", 0.75, 2.)
                .add("fraction", 0.1, 0.9),
        )?;
        let cfg = CNPO::new()
            .verification(cnpo::OdeOptions {
                coordinates: cnpo::OdeCoordinates::Automatic,
                max_patches: 8,
                max_boxes: 31,
                ..Default::default()
            })
            .max_new_sites(100)
            .max_cycles(3)
            .local_steps(12);
        let model = regions::RegionalModel::new(&source, &data, &err, cfg.integration)?;
        let result = EstimationProblem::nonparametric(eq, data, t, err)?.fit_with(cfg)?;
        let fit = result.cnpo().unwrap();
        assert_eq!(fit.work().static_trials > 0, !censored);
        assert_eq!(fit.work().static_metrics > 0, !censored);
        assert!(fit.work().replay_sites > 0);
        let b = fit
            .snapshot()?
            .recheck(&model, result.prior().parameters(), cfg.verification)?;
        assert_eq!(b.global_upper, fit.bound().global_upper);
        assert_eq!(b.likelihood_interval, fit.bound().likelihood_interval);
        if !censored {
            let exact = -5. * (0.5 * TAU.ln() + sd.ln());
            assert!(b.global_upper.is_none_or(|u| u >= exact - 1e-10));
            assert!(
                (exact + 0.5 * result.objf()).abs() < 1e-5,
                "{}",
                result.objf()
            );
        }
    }
    Ok(())
}

#[test]
fn live_rectangles_offer_physical_sites_only_during_fitting() -> Result<()> {
    let source = RATIONAL;
    let data = Data::new(vec![Subject::builder("p")
        .observation(0.25, 0.8, "cp")
        .observation(4., 0.22, "cp")
        .build()]);
    let grid = Theta::from_parts(
        faer::Mat::from_fn(1, 3, |_, j| [0.1, 1., 0.8][j]),
        ParameterSpace::bounded()
            .add("ra", 0.05, 0.5)
            .add("rb", 0.75, 2.)
            .add("fraction", 0.1, 0.9),
    )?;
    let cfg = CNPO::new()
        .verification(cnpo::OdeOptions {
            coordinates: cnpo::OdeCoordinates::ResponseChart,
            max_boxes: 64,
            ..Default::default()
        })
        .local_steps(0)
        .max_cycles(3)
        .max_new_sites(40);
    let p =
        EstimationProblem::nonparametric(support::ode(source)?, data, grid, support::assay(0.08)?)?;
    let out = p.fit_with(cfg)?;
    let fit = out.cnpo().unwrap();
    assert!(fit.work().rate_metrics > 0 && fit.work().new_sites <= 40);
    let proof = out.certify_with(cfg.verification)?;
    assert_eq!(proof.work.cover, cnpo::OdeCover::ResponseChart);
    assert!(proof.global_upper.unwrap() >= fit.report_interval().0);
    Ok(())
}
