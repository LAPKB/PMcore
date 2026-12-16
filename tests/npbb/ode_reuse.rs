//! The saved support is deliberately suboptimal. An independent law at
//! an unsearched location gives a rigorous lower bound on the optimum.
use faer::Mat;
use pharmsol::{regions::Interval as I, Censor};
use pmcore::prelude::*;

const SOURCE: &str = r#"
name = local_order
kind = ode
params = a, b, c
states = amount, side
outputs = cp
dx(amount) = bolus(iv) - (a+b+c) * (1.0+time) * amount
dx(side) = amount
out(cp) = amount
"#;

const SITES: [f64; 4] = [0.125, 0.25, 0.375, 0.5];
const SD: f64 = 0.0625;

// For a=b=c=s, integrate the scalar log derivative exactly.
fn amount(s: f64, load: f64, t: f64) -> I {
    let t = I::point(t);
    I::point(load) * (I::point(-3.) * I::point(s) * (t + I::point(0.5) * t.square())).exp()
}

#[test]
fn subset_reuse_covers_a_better_law_away_from_the_saved_sites() -> Result<()> {
    let theta = Theta::from_parts(
        Mat::from_fn(4, 3, |i, _| SITES[i]),
        ParameterSpace::bounded()
            .add("a", 0.125, 0.5)
            .add("b", 0.125, 0.5)
            .add("c", 0.125, 0.5),
    )?;
    let weights = Weights::from_vec(vec![0.25; 4]);
    let assays = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(SD, 0., 0., 0.), 0.),
    )?;
    let norm = (I::point(2.) * I::pi()).ln() * I::point(0.5) + I::point(SD).ln();
    let mut witness = I::ZERO;
    let mut subjects = vec![];
    for (i, &site) in SITES.iter().enumerate() {
        let load = 1. + i as f64 / 4.;
        let mut s = Subject::builder(format!("p{i}"))
            .censored_observation(0., 0., "cp", Censor::BLOQ)
            .bolus(0., load, "iv");
        let points = [0.25, 0.75].map(|t| (t, amount(site, load, t).midpoint()));
        for (t, y) in points {
            s = s.observation(t, y, "cp");
        }
        subjects.push(s.build());
        // Move only the fourth atom. Its new coordinates are absent
        // from the initial chart guides. Each atom contributes mass 1/4,
        // and the pre-dose censor at zero contributes probability 1/2.
        let mut marginal = I::ZERO;
        for v in [0.125, 0.25, 0.375, 0.499] {
            let ll = points.iter().fold(I::ZERO, |z, &(t, y)| {
                let r = (I::point(y) - amount(v, load, t)) / I::point(SD);
                z - norm - I::point(0.5) * r.square()
            });
            marginal = marginal + I::point(0.125) * ll.exp();
        }
        witness = witness + marginal.ln();
    }
    assert!(witness.is_valid());
    let m = npbb::RegionalModel::new(
        SOURCE,
        &Data::new(subjects),
        &assays,
        npbb::Integration {
            order: 10,
            remainder_target: 1e-10,
            ..Default::default()
        },
    )?;
    let options = npbb::OdeOptions {
        coordinates: npbb::OdeCoordinates::Reuse,
        tolerance: 1e-5,
        max_boxes: 2048,
        max_patches: 40,
    };
    let r = npbb::certify_ode(&m, &theta, &weights, options)?;
    assert!(r.work.patient_reuses > 0, "{:?}", r.work);
    assert!(witness.lower() > r.likelihood_interval.1 + options.tolerance);
    assert!(r.global_upper.unwrap() >= witness.lower());
    assert_ne!(r.stop, npbb::OdeStop::Certified);
    // A replay can change acceptance tolerance but should reproduce
    // the witness's search coordinates and omitted-patient charges.
    let again = r.witness().recheck(
        &m,
        &theta,
        &weights,
        npbb::OdeOptions {
            tolerance: 1e-4,
            coordinates: npbb::OdeCoordinates::Physical,
            ..options
        },
    )?;
    assert_eq!(again.global_upper, r.global_upper);
    assert_eq!(again.work.patient_reuses, r.work.patient_reuses);
    assert_ne!(again.stop, npbb::OdeStop::Certified);
    Ok(())
}

#[test]
fn shared_scale_accounts_for_missed_locations_and_all_surviving_windows() -> Result<()> {
    let source = r#"
name = separated
kind = ode
params = k, v
states = amount
outputs = cp
dx(amount) = bolus(iv) - k * amount
out(cp) = amount / v
"#;
    let sites = [(0.125, 0.75), (0.5, 1.5), (1., 1.), (1.25, 1.75)];
    let true_point = |x: (f64, f64), t: f64| (-I::point(x.0) * I::point(t)).exp() / I::point(x.1);
    let pars = ParameterSpace::bounded()
        .add("k", 0.125, 1.25)
        .add("v", 0.5, 2.);
    let theta = Theta::from_parts(
        Mat::from_fn(sites.len(), 2, |i, j| {
            if j == 0 {
                sites[i].0
            } else if i == 0 {
                0.751
            } else {
                sites[i].1
            }
        }),
        pars,
    )?;
    let w = Weights::from_vec(vec![0.25; 4]);
    let sd = 0.03125;
    let assay = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(sd, 0., 0., 0.), 0.),
    )?;
    let norm = (I::point(2.) * I::pi()).ln() * I::point(0.5) + I::point(sd).ln();
    let mut lower = I::ZERO;
    let mut subjects = vec![];
    for (i, &site) in sites.iter().enumerate() {
        let mut subject = Subject::builder(format!("z{i}")).bolus(0., 1., "iv");
        let mut log_component = I::point(0.25).ln();
        for t in [0.125, 0.5, 1.5] {
            let signal = true_point(site, t);
            let y = signal.midpoint();
            subject = subject.observation(t, y, "cp");
            // Keep each patient's own component only for a rigorous
            // feasible lower. Every omitted mixture term is positive.
            log_component = log_component
                - norm
                - I::point(0.5) * ((I::point(y) - signal) / I::point(sd)).square();
        }
        subjects.push(subject.build());
        lower = lower + log_component;
    }
    let m = npbb::RegionalModel::new(source, &Data::new(subjects), &assay, Default::default())?;
    let cfg = npbb::OdeOptions {
        tolerance: 1e-4,
        max_boxes: 200_000,
        max_patches: 5000,
        ..Default::default()
    };
    let c = npbb::certify_ode(&m, &theta, &w, cfg)?;
    assert!(lower.is_valid() && lower.lower() > c.likelihood_interval.1 + cfg.tolerance);
    assert!(c.work.patient_reuses > 0 && c.work.shapes > 0);
    assert!(c.global_upper.is_some_and(|v| v >= lower.lower()));
    assert_ne!(c.stop, npbb::OdeStop::Certified);
    let d = c.witness().recheck(&m, &theta, &w, cfg)?;
    assert_eq!(c.global_upper, d.global_upper);
    assert_eq!(c.work, d.work);
    Ok(())
}
