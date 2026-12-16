//! The domain contains a population strictly better than the submitted
//! one. Use an independent triangular ODE solution to check the global
//! upper, including at a repeated loss rate and both extremes of F.

use faer::Mat;
use pharmsol::regions::Interval as I;
use pmcore::prelude::*;
use serde_json::json;

const SD: f64 = 0.125;
const TIMES: [f64; 2] = [0.5, 1.5];
type Site = [f64; 7];
type Readings = [[I; 2]; 2];

fn solve(site: Site, ratio: bool, baseline: bool) -> Readings {
    let [h, f, k, r, a, b, v] = site.map(I::point);
    let unit_rate = if ratio { h / v } else { h * v };
    let loss = f + (I::ONE - f) * unit_rate * (a - b).exp();
    TIMES.map(|time| {
        let t = I::point(time);
        let x = (-t * loss).exp();
        let wash = (-t * k).exp();
        let cross = if (k - loss).contains(0.) {
            // Integrate exp(-loss*u-k*(t-u)) over 0 <= u <= t.
            t * x.hull(wash)
        } else {
            (x - wash) / (k - loss)
        };
        let z = f * cross + if baseline { wash } else { I::ZERO };
        [
            x * (I::ONE + a * I::point(0.125)) / v,
            z * (I::point(0.5) - b) / (v * r),
        ]
    })
}

fn compile(
    hidden: Site,
    ratio: bool,
    baseline: bool,
) -> Result<(npbb::RegionalModel, Theta, [I; 4])> {
    let source = r#"
name = twin
kind = ode
params = h, f, k, r, a, b, v
states = x, z
outputs = first, second
dx(x) = bolus(iv) - (h/v)*exp(a-b)*(1.0-f)*x - f*x
dx(z) = f*x - k*z
out(first) = x*(1.0+0.125*a)/v
out(second) = z*(0.5-b)/(v*r)
"#
    .replace("h/v", if ratio { "h/v" } else { "h*v" })
    .replace(
        "dx(z)",
        if baseline {
            "init(z) = 1.0\ndx(z)"
        } else {
            "dx(z)"
        },
    );
    let mut errors = AssayErrorModels::new();
    for label in ["first", "second"] {
        errors = errors.add(
            label,
            AssayErrorModel::additive_fixed(ErrorPoly::new(SD, 0., 0., 0.), 0.),
        )?;
    }
    let truth = solve(hidden, ratio, baseline);
    let mut ll = [I::ZERO; 4];
    let normalizer = -I::point(0.5) * (I::point(2.) * I::pi()).ln() - I::point(SD).ln();
    let data = Data::new(
        ll.iter_mut()
            .enumerate()
            .map(|(i, log)| {
                let mut s = Subject::builder(i.to_string()).bolus(0., 1., "iv");
                for (u, t) in TIMES.into_iter().enumerate() {
                    for (g, label) in ["first", "second"].into_iter().enumerate() {
                        // One patient has only the first output. One has
                        // only the second. Normalizers still belong to
                        // each patient's joint conditional likelihood.
                        if i + g == 3 && i >= 2 {
                            continue;
                        }
                        let pred = truth[u][g];
                        let shift = if u + g == 1 {
                            [-0.5, 0.5, 0., 0.][i]
                        } else {
                            0.
                        };
                        let y = pred.midpoint() + shift * SD;
                        s = s.observation(t, y, label);
                        let res = (I::point(y) - pred) / I::point(SD);
                        *log = *log + normalizer - I::point(0.5) * res.square();
                    }
                }
                s.build()
            })
            .collect(),
    );
    let model = npbb::RegionalModel::new(&source, &data, &errors, Default::default())?;
    let c = model.ode_circuit()?.unwrap();
    let mask = c.reciprocal_group(3).unwrap();
    assert!(mask[2].iter().all(|&b| !b));
    assert!(mask[3].iter().all(|&b| b));
    if baseline {
        // An independent initial z rules out pulling F out of z.
        assert!(c.separate_transfer(1).is_none());
    } else {
        let (transfer, normalized) = c.separate_transfer(1).unwrap();
        assert_eq!(transfer, mask);
        let mixed = normalized.mixed_rate(0, 1).unwrap();
        assert_eq!(mixed.contrast_pair(&[2, 4, 5]), Some((4, 5)));
        assert!(mixed.contrast(4, 5).is_some());
    }
    let space = ParameterSpace::bounded()
        .add("h", 0.5, 2.)
        .add("f", 0., 1.)
        .add("k", 0.5, 1.5)
        .add("r", 0.25, 2.)
        .add("a", 0.5, 1.25)
        .add("b", 0.125, 0.875)
        .add("v", 1., 2.);
    let initial: Site = [0.75, 0.375, 0.875, 1.5, 0.625, 0.625, 1.5];
    let theta = Theta::from_parts(Mat::from_fn(1, 7, |_, j| initial[j]), space)?;
    Ok((model, theta, ll))
}

#[test]
fn original_faces_survive_mixed_contrast_and_signed_groups() -> Result<()> {
    let cfg = npbb::OdeOptions {
        coordinates: npbb::OdeCoordinates::Circuit,
        max_patches: 128,
        max_boxes: 3_000,
        tolerance: 1e-8,
    };
    let mass = Weights::uniform(1);
    let mut patches = 0;
    for ratio in [true, false] {
        for (site, baseline) in [
            ([2., 0., 0.5, 2., 0.5, 0.875, 1.], false),
            ([0.5, 1., 1., 0.25, 1.25, 0.125, 2.], false),
            ([1., 0.5, 1., 0.25, 0.75, 0.75, 1.], false),
            ([2., 0.75, 1.5, 2., 1.25, 0.875, 2.], true),
        ] {
            let (m, t, ll) = compile(site, ratio, baseline)?;
            let (actual, _) = m.ode_values(&site)?;
            for (a, b) in actual.iter().zip(ll) {
                assert!(b.lower() <= a.upper() && a.lower() <= b.upper());
            }
            let truth = ll.into_iter().fold(I::ZERO, |s, x| s + x);
            let initial = npbb::certify_ode(&m, &t, &mass, cfg)?;
            assert!(initial.likelihood_interval.1 + 1e-4 < truth.lower());
            assert!(initial.global_upper.unwrap() >= truth.lower());
            let mut recipe = serde_json::to_value(initial.witness())?;
            // A dual generated independently at the off-grid physical
            // point. Its value has no bearing on the returned law.
            recipe["dual"] = json!(ll.map(|l| l.midpoint().to_bits()));
            recipe["goal"] = json!(4f64.ln().to_bits());
            let witness: npbb::OdeWitness = serde_json::from_value(recipe)?;
            let result = witness.recheck(&m, &t, &mass, cfg)?;
            assert_ne!(result.stop, npbb::OdeStop::Certified);
            assert_eq!(result.likelihood_interval, initial.likelihood_interval);
            assert!(result.work.scale_checks > 0 && result.work.boxes <= cfg.max_boxes);
            assert!(result.global_upper.unwrap() >= truth.lower());
            patches += result.work.patches;
        }
    }
    assert!(patches > 0);
    Ok(())
}
