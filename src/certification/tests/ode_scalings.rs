//! A mixed signed symmetry on nonconsecutive coordinates with a known optimum.
use super::support;
use crate::certification;
use crate::prelude::*;
use faer::Mat;
use pharmsol::Censor;
use std::f64::consts::TAU;

const MODEL: &str = r#"
name = mixed
kind = ode
params = alpha, gamma, omega, beta, rho
states = x
outputs = cp
init(x) = alpha/omega + beta*omega + rho*omega
dx(x) = gamma
out(cp) = x/omega
"#;

const DOMAIN: [(&str, f64, f64); 5] = [
    ("alpha", 0.5, 2.),
    ("gamma", 0.25, 0.5),
    ("omega", 1., 2.),
    ("beta", 0.25, 0.5),
    ("rho", 0.5, 1.),
];

fn trial(source: &str, y: f64, low: f64) -> Result<(crate::regions::RegionalModel, Theta)> {
    let subject = Subject::builder("p")
        .missing_observation(0., "cp")
        .observation(1., y, "cp")
        .build();
    setup(source, subject, low)
}

fn setup(
    source: &str,
    subject: Subject,
    low: f64,
) -> Result<(crate::regions::RegionalModel, Theta)> {
    let data = Data::new(vec![subject]);
    let errors = support::assay(1.)?;
    let model = crate::regions::RegionalModel::new(source, &data, &errors, Default::default())?;
    let mut bounds = ParameterSpace::bounded();
    for (p, l, h) in DOMAIN {
        bounds = bounds.add(p, if p == "beta" { low } else { l }, h);
    }
    let anchors = [[1., 0.25, 1., 0.5, 1.], [2., 0.25, 2., 0.25, 0.5]];
    let t = Theta::from_parts(Mat::from_fn(2, 5, |i, j| anchors[i][j]), bounds)?;
    Ok((model, t))
}

#[test]
fn right_censored_mixed_trajectory_cannot_lose_the_extreme_corner() -> Result<()> {
    let subject = Subject::builder("p")
        .missing_observation(0., "cp")
        .observation(0.5, 4., "cp")
        .censored_observation(1., 4.25, "cp", Censor::ALOQ)
        .build();
    let (model, theta) = setup(MODEL, subject, 0.25)?;
    // Both observed and censored contributions increase up to this corner.
    let corner = [2., 0.5, 1., 0.5, 1.];
    let exact = model.ode_values(&corner)?.0[0];
    let w = Weights::uniform(2);
    let current =
        certification::certify_ode(&model, &theta, &w, certification::OdeOptions::replay_only())?;
    let options = certification::OdeOptions {
        max_boxes: 512,
        max_patches: 16,
        coordinates: certification::OdeCoordinates::Rescale,
        tolerance: exact.lower() - current.likelihood_interval.1 - 0.01,
    };
    let result = certification::certify_ode(&model, &theta, &w, options)?;
    assert!(
        result.work.scale_checks > 0 && result.work.reused > 0,
        "{result:?}"
    );
    assert!(result.global_upper.unwrap() >= exact.lower());
    assert_ne!(result.stop, certification::OdeStop::Certified);
    Ok(())
}

#[test]
fn closed_scale_windows_retain_both_physical_extrema() -> Result<()> {
    // At time one, cp = alpha / omega² + beta + rho + gamma / omega.
    // Its physical range is [1,4]. One subject makes the optimal mixture
    // likelihood the largest conditional likelihood, attained at a corner.
    // The two anchors have the same shape but different scale and cp.
    let domain = DOMAIN.map(|(_, l, h)| (l, h));
    for y in [0.75, 4.25] {
        let (model, theta) = trial(MODEL, y, 0.25)?;
        assert!(model.ode_scales(&domain)?.is_empty());
        let maps = model.ode_scalings(&domain)?;
        assert_eq!(maps.len(), 2);
        assert_eq!(maps[1].pivot, 2);
        assert_eq!(maps[1].partners, [(0, true), (3, false), (4, false)]);
        let truth = -0.5 * (TAU.ln() + 0.25f64.powi(2));
        let corner = if y < 1. {
            [0.5, 0.25, 2., 0.25, 0.5]
        } else {
            [2., 0.5, 1., 0.5, 1.]
        };
        assert!(model.ode_values(&corner)?.0[0].contains(truth));
        // Put the goal just below the maximum to exercise the patch path.
        let f = |x: f64| (-0.5 * (y - x).powi(2)).exp();
        let ll = -0.5 * TAU.ln() + (0.5 * (f(2.75) + f(1.375))).ln();
        let w = Weights::uniform(2);
        for boxes in [1, 2, 7, 37, 512] {
            let options = certification::OdeOptions {
                max_boxes: boxes,
                max_patches: 16,
                coordinates: certification::OdeCoordinates::Rescale,
                tolerance: truth - ll - 0.1,
            };
            let r = certification::certify_ode(&model, &theta, &w, options)?;
            assert!(r.work.shapes > 0 && r.work.boxes <= boxes);
            assert!(r.likelihood_interval.0 <= ll && ll <= r.likelihood_interval.1);
            if let Some(upper) = r.global_upper {
                assert!(upper >= truth, "{y}: {upper} < {truth}");
                assert!(r.gap_upper.unwrap() >= truth - r.likelihood_interval.1);
            } else {
                assert!(r.work.unbounded > 0 && r.gap_upper.is_none());
            }
            if let Some(x) = &r.proposal {
                assert!(x.iter().zip(domain).all(|(&x, (l, h))| l <= x && x <= h));
            }
            if boxes == 512 {
                assert!(
                    r.global_upper.is_some() && r.work.scale_checks > 0 && r.work.reused > 0,
                    "{r:?}"
                );
                let witness: certification::OdeWitness =
                    serde_json::from_value(serde_json::to_value(r.witness())?)?;
                let rerun = witness.recheck(
                    &model,
                    &theta,
                    &w,
                    certification::OdeOptions {
                        coordinates: certification::OdeCoordinates::Physical,
                        ..options
                    },
                )?;
                support::assert_same_cover(&r, &rerun);
            }
        }
    }
    Ok(())
}

#[test]
fn a_witness_rebuilds_the_symmetry_and_refuses_a_zero_partner() -> Result<()> {
    let options = certification::OdeOptions {
        coordinates: certification::OdeCoordinates::Rescale,
        max_boxes: 64,
        max_patches: 4,
        ..Default::default()
    };
    let w = Weights::uniform(2);
    let (model, t) = trial(MODEL, 4.25, 0.25)?;
    let r = certification::certify_ode(&model, &t, &w, options)?;
    assert!(r.work.shapes > 0);
    // Same names and domain, changed equations. The saved witness cannot
    // confer an invalid symmetry on this model. The exact maximum is now 4.25.
    let changed = MODEL.replace("out(cp) = x/omega", "out(cp) = x/omega + 0.25");
    let (other, _) = trial(&changed, 4.25, 0.25)?;
    let rebuilt = r.witness().recheck(&other, &t, &w, options)?;
    assert_eq!(rebuilt.work.shapes, 0);
    let corner = [2., 0.5, 1., 0.5, 1.];
    assert!(other.ode_values(&corner)?.0[0].contains(-0.5 * TAU.ln()));
    assert!(rebuilt.global_upper.unwrap() >= -0.5 * TAU.ln());
    // Zero in the domain of a required multiplicative partner.
    let (model, t) = trial(MODEL, 4.25, 0.)?;
    let raw = certification::certify_ode(&model, &t, &w, options)?;
    assert_eq!(raw.work.shapes, 0);
    assert_eq!(raw.work.scale_checks, 0);
    Ok(())
}
