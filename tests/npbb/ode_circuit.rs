//! Independent tests of the full dual cover, including the F=1
//! degeneracy, censoring fallback and schedule-independent batching.
use faer::Mat;
use pmcore::prelude::*;
use rayon::ThreadPoolBuilder;
use std::f64::consts::TAU;

fn errors(sd: f64) -> Result<AssayErrorModels> {
    let mut e = AssayErrorModels::new();
    for label in ["first", "second"] {
        e = e.add(
            label,
            AssayErrorModel::additive_fixed(ErrorPoly::new(sd, 0., 0., 0.), 0.),
        )?;
    }
    Ok(e)
}
fn options(boxes: usize) -> npbb::OdeOptions {
    npbb::OdeOptions {
        coordinates: npbb::OdeCoordinates::Circuit,
        max_boxes: boxes,
        max_patches: 64,
        tolerance: 1e-8,
    }
}

#[test]
fn shared_interior_peak_is_certified_despite_useless_shape() -> Result<()> {
    let source = r#"
name = nuisance
kind = ode
params = extra, r, v
states = x
outputs = first, second
init(x) = 1.0
dx(x) = 0.0 * extra
out(first) = x/v
out(second) = x/(v*r)
"#;
    let data = Data::new(
        [0., 1.]
            .into_iter()
            .enumerate()
            .map(|(i, y)| {
                Subject::builder(i.to_string())
                    .observation(1., y, "first")
                    .observation(1., 0.5, "second")
                    .build()
            })
            .collect(),
    );
    let m = npbb::RegionalModel::new(source, &data, &errors(1.)?, Default::default())?;
    let space = ParameterSpace::bounded()
        .add("extra", 1., 10.)
        .add("r", 0.5, 2.)
        .add("v", 1., 4.);
    let theta = Theta::from_parts(Mat::from_fn(1, 3, |_, j| [2., 1., 2.][j]), space)?;
    let w = Weights::uniform(1);
    // P/n = exp[-((s-1/2)^2+(t-1/2)^2)/2] cosh((s-1/2)/2) <= 1.
    let result = npbb::certify_ode(&m, &theta, &w, options(97))?;
    let automatic = npbb::certify_ode(
        &m,
        &theta,
        &w,
        npbb::OdeOptions {
            coordinates: npbb::OdeCoordinates::Automatic,
            ..options(97)
        },
    )?;
    assert_eq!(automatic.work.cover, npbb::OdeCover::TwoScales);
    assert_eq!(automatic.work, result.work);
    assert_eq!(automatic.global_upper, result.global_upper);
    let optimum = -2. * TAU.ln() - 0.25;
    assert!(result.likelihood_interval.0 <= optimum && optimum <= result.likelihood_interval.1);
    assert_eq!(result.stop, npbb::OdeStop::Certified, "{result:?}");
    assert!(result.global_upper.unwrap() >= optimum);
    assert_eq!(result.work.scale_checks, 1);
    Ok(())
}

#[test]
fn mixed_rate_hull_contains_every_hidden_column_in_serial_and_parallel() -> Result<()> {
    for ratio in [true, false] {
        let source = r#"
name = hidden
kind = ode
params = h, f, k, r, v
states = x, z
outputs = first, second
dx(x) = bolus(iv) - (h/v)*(1.0-f)*x - f*x
dx(z) = f*x - k*z
out(first) = x/v
out(second) = z/(v*r)
"#
        .replace("h/v", if ratio { "h/v" } else { "h*v" });
        let y = [(0.18, 0.28), (0.4, 0.13), (0.48, -0.01)];
        let data = Data::new(
            y.into_iter()
                .enumerate()
                .map(|(i, (a, b))| {
                    Subject::builder(i.to_string())
                        .bolus(0., 1., "iv")
                        .observation(1., a, "first")
                        .observation(1., b, "second")
                        .build()
                })
                .collect(),
        );
        let sd = 0.25;
        let m = npbb::RegionalModel::new(&source, &data, &errors(sd)?, Default::default())?;
        let c = m.ode_circuit()?.unwrap();
        assert!(c.separate_transfer(1).unwrap().1.mixed_rate(0, 1).is_some());
        let space = ParameterSpace::bounded()
            .add("h", 0.125, 4.)
            .add("f", 0., 1.)
            .add("k", 0.125, 2.)
            .add("r", 0.25, 2.)
            .add("v", 1., 4.);
        let theta = Theta::from_parts(
            Mat::from_fn(1, 5, |_, j| [0.75, 0.5, 1.25, 1., 2.][j]),
            space,
        )?;
        let w = Weights::uniform(1);
        let config = options(5000);
        let pool = |n| ThreadPoolBuilder::new().num_threads(n).build().unwrap();
        let initial = pool(1).install(|| npbb::certify_ode(&m, &theta, &w, config))?;
        let clone = pool(2).install(|| initial.witness().recheck(&m, &theta, &w, config))?;
        assert_eq!(initial.global_upper, clone.global_upper);
        assert_eq!(initial.proposal, clone.proposal);
        let hint = initial.proposal.as_ref().expect("off-grid proposal");
        assert_ne!(hint, &[0.75, 0.5, 1.25, 1., 2.]);
        assert!(hint
            .iter()
            .zip(theta.parameters().finite_ranges())
            .all(|(&x, (l, h))| l <= x && x <= h));
        assert_eq!(m.ode_values(hint)?.0.len(), 3);
        assert_eq!(initial.work, clone.work);
        assert!(
            initial.work.shapes > 16
                && initial.work.scale_checks > 0
                && initial.work.boxes <= config.max_boxes
        );
        let upper = initial.price_upper.unwrap();
        assert!(upper >= initial.global_upper.unwrap());
        let doc = serde_json::to_value(initial.witness())?;
        let q: Vec<_> = doc["dual"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| f64::from_bits(x.as_u64().unwrap()))
            .collect();
        let mut hidden = f64::NEG_INFINITY;
        for h in [0.125, 0.5, 1., 2., 4.] {
            for f in [0., 0.125, 0.5, 0.75, 1.] {
                for k in [0.125_f64, 0.5, 1., 1.25, 2.] {
                    for r in [0.25, 0.5, 1., 2.] {
                        for v in [1., 1.5, 2., 4.] {
                            let loss: f64 = (if ratio { h / v } else { h * v }) * (1. - f) + f;
                            let x = (-loss).exp() / v;
                            let z = f / (v * r)
                                * if loss == k {
                                    (-k).exp()
                                } else {
                                    (-k).exp() * (k - loss).exp_m1() / (k - loss)
                                };
                            let price = y
                                .iter()
                                .zip(&q)
                                .map(|(&(a, b), &t)| {
                                    let log =
                                        -0.5 * ((a - x).powi(2) + (b - z).powi(2)) / (sd * sd);
                                    (log - t).exp() / (TAU * sd * sd)
                                })
                                .sum::<f64>();
                            hidden = hidden.max(q.iter().sum::<f64>() + 3. * (price / 3.).ln());
                        }
                    }
                }
            }
        }
        assert!(upper >= hidden - 1e-11, "{upper} vs {hidden}");
    }
    Ok(())
}

/// A deliberately inferior input law has a price maximum strictly above
/// the requested threshold. Verify that search brackets that maximum,
/// suggests a better point and does not change the supplied population.
#[test]
fn poor_reference_does_not_force_subdivision_of_a_flat_axis() -> Result<()> {
    let source = r#"
name = too_low
kind = ode
params = extra, r, v
states = x
outputs = first, second
init(x) = 1.0
dx(x) = 0.0 * extra
out(first) = x/v
out(second) = x/(v*r)
"#;
    let data = Data::new(vec![Subject::builder("p")
        .observation(1., 0.5, "first")
        .observation(1., 0.5, "second")
        .build()]);
    let m = npbb::RegionalModel::new(source, &data, &errors(1.)?, Default::default())?;
    let space = ParameterSpace::bounded()
        .add("extra", 1., 10.)
        .add("r", 0.5, 2.)
        .add("v", 1., 4.);
    let theta = Theta::from_parts(Mat::from_fn(1, 3, |_, j| [2., 1., 1.][j]), space)?;
    let w = Weights::uniform(1);
    let config = npbb::OdeOptions {
        tolerance: 1e-5,
        ..options(40960)
    };
    let one = ThreadPoolBuilder::new().num_threads(1).build()?;
    let two = ThreadPoolBuilder::new().num_threads(2).build()?;
    let result = one.install(|| npbb::certify_ode(&m, &theta, &w, config))?;
    let replay = two.install(|| result.witness().recheck(&m, &theta, &w, config))?;
    assert_eq!(result.global_upper, replay.global_upper);
    assert_eq!(result.work, replay.work);
    assert_eq!(result.proposal, replay.proposal);
    let best = -TAU.ln();
    assert!(
        result.likelihood_interval.0 <= best - 0.25 && result.likelihood_interval.1 >= best - 0.25
    );
    assert_eq!(result.stop, npbb::OdeStop::ReferenceLimit, "{result:?}");
    assert!(result.work.price_probes > 0 && result.work.boxes < config.max_boxes);
    let upper = result.global_upper.unwrap();
    assert!((best..=best + config.tolerance).contains(&upper));
    let improvement =
        m.ode_values(&result.proposal.unwrap())?.0[0].lower() - result.likelihood_interval.1;
    assert!(improvement > 0.25 - config.tolerance);
    Ok(())
}

/// With two opposite censor tails at one cutoff, Phi(z)Phi(-z)
/// is at most 1/4, attained exactly at the cutoff. The scale of
/// a normalized density must never be charged to a CDF observation.
#[test]
fn two_scale_search_certifies_opposite_tails_and_preserves_a_bad_law() -> Result<()> {
    use pharmsol::Censor;
    let source = r#"
name = censored_axes
kind = ode
params = extra, r, v
states = x
outputs = first, second
init(x) = 1.0
dx(x) = 0.0 * extra
out(first) = x/v
out(second) = x/(v*r)
"#;
    let sd = 0.25;
    let s = Subject::builder("p")
        .observation(0.5, 0.5, "first")
        .censored_observation(1., 0.5, "first", Censor::BLOQ)
        .censored_observation(1., 0.25, "second", Censor::ALOQ)
        .censored_observation(2., 0.5, "first", Censor::ALOQ)
        .censored_observation(2., 0.25, "second", Censor::BLOQ)
        .build();
    let m = npbb::RegionalModel::new(
        source,
        &Data::new(vec![s]),
        &errors(sd)?,
        Default::default(),
    )?;
    let make = |point: [f64; 3]| {
        Theta::from_parts(
            Mat::from_fn(1, 3, |_, j| point[j]),
            ParameterSpace::bounded()
                .add("extra", 1., 10.)
                .add("r", 0.5, 3.)
                .add("v", 1., 4.),
        )
    };
    let optimum = make([3., 2., 2.])?;
    let inferior = make([8., 1., 1.])?;
    let mass = Weights::uniform(1);
    let config = npbb::OdeOptions {
        coordinates: npbb::OdeCoordinates::Automatic,
        tolerance: 1e-4,
        max_boxes: 60000,
        max_patches: 16000,
    };
    let one = ThreadPoolBuilder::new().num_threads(1).build()?;
    let two = ThreadPoolBuilder::new().num_threads(2).build()?;
    let r = one.install(|| npbb::certify_ode(&m, &optimum, &mass, config))?;
    let exact = -0.5 * TAU.ln() - sd.ln() - 4. * 2_f64.ln();
    assert_eq!(r.work.cover, npbb::OdeCover::TwoScales);
    assert!(r.likelihood_interval.0 <= exact && exact <= r.likelihood_interval.1);
    assert!(r.global_upper.unwrap() >= exact, "{r:?}");
    assert_eq!(r.stop, npbb::OdeStop::Certified, "{r:?}");
    let other = two.install(|| r.witness().recheck(&m, &inferior, &mass, config))?;
    assert_eq!(other.work, r.work);
    assert_eq!(other.global_upper, r.global_upper);
    assert!(other.gap_upper.unwrap() > 3.);
    assert_ne!(other.stop, npbb::OdeStop::Certified);
    Ok(())
}
