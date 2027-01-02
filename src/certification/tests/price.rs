//! An upper for the continuous price must cover *every* feasible point,
//! even when the imported finite dual and branch guides are deliberately
//! poor. These controls have closed-form solutions independent of AD.
use super::support;
use crate::certification;
use crate::prelude::*;
use crate::regions::Interval as I;
use faer::Mat;
use pharmsol::Censor;
use serde_json::json;

const SD: f64 = 0.125;
const TIMES: [f64; 3] = [0.25, 0.5, 1.];
type Site = [f64; 5];

fn subjects(y: [f64; 3], censor: bool) -> Data {
    Data::new(
        [1., -1.]
            .into_iter()
            .map(|sign| {
                let mut s = Subject::builder(format!("p{sign}"));
                if censor {
                    let flag = if sign < 0. {
                        Censor::BLOQ
                    } else {
                        Censor::ALOQ
                    };
                    s = s
                        .censored_observation(0., 0., "cp", flag)
                        .bolus(0., 1., "iv");
                } else {
                    s = s.missing_observation(0., "cp");
                }
                for (i, t) in TIMES.into_iter().enumerate() {
                    let obs = y[i] + if i == 0 { sign * SD / 2. } else { 0. };
                    s = s.observation(t, obs, "cp");
                }
                s.build()
            })
            .collect(),
    )
}

fn model(source: &str, data: Data) -> Result<crate::regions::RegionalModel> {
    let err = support::assay(SD)?;
    Ok(crate::regions::RegionalModel::new(
        source,
        &data,
        &err,
        Default::default(),
    )?)
}

// For an arbitrary shifted reference and an arbitrary point with these
// two log likelihoods, U >= sum q + n log(sum exp(ll_i-q_i)/n).
// Evaluate after removing a common offset to avoid overflow at +/-1000.
fn feasible(q: [f64; 2], ll: [I; 2]) -> I {
    let q = q.map(I::point);
    let z = [ll[0] - q[0], ll[1] - q[1]];
    let c = I::point(z[0].lower().max(z[1].lower()));
    let r = ((z[0] - c).exp() + (z[1] - c).exp()) * I::point(0.5);
    q[0] + q[1] + I::point(2.) * (c + r.ln())
}

fn trial(
    m: &crate::regions::RegionalModel,
    t: &Theta,
    coordinates: certification::OdeCoordinates,
    off_grid: Site,
    ll: [I; 2],
) -> Result<()> {
    let (observed, _) = m.ode_values(&off_grid)?;
    assert_eq!(observed.len(), ll.len());
    for (a, b) in observed.iter().zip(ll) {
        assert!(
            a.lower() <= b.upper() && b.lower() <= a.upper(),
            "{a:?} vs {b:?}"
        );
    }
    let cfg = certification::OdeOptions {
        coordinates,
        tolerance: 1e-6,
        max_boxes: 700,
        max_patches: 24,
    };
    let w = Weights::uniform(1);
    let initial = certification::certify_ode(m, t, &w, cfg)?;
    let truth = ll[0] + ll[1];
    assert!(truth.is_valid() && initial.likelihood_interval.1 + cfg.tolerance < truth.lower());
    assert_ne!(initial.stop, certification::OdeStop::Certified);
    let stored = serde_json::to_value(initial.witness())?;
    let mut counters = certification::OdeWork::default();
    for (q, goal, eps) in [
        ([0., 0.], -2000., 1e-6),
        ([1., -3.], 2., 1e-6),
        ([1000., 997.], -1200., 1e-6),
        ([-998., -1000.], 700., 1e-6),
        ([1.5, 3.5], 800., 1e-6),
        ([3.25, 4.], -0.19, 1e-6),
        // Force a large charge in Reuse. Without the second patient,
        // the first patient's best possible price falls below the actual
        // sum at the hidden point. The final acceptance remains at 1e-6.
        ([3.25, 4.], 0.5, 20.),
    ] {
        let mut recipe = stored.clone();
        recipe["search_tolerance"] = json!(f64::to_bits(eps));
        recipe["dual"] = json!(q.map(f64::to_bits));
        recipe["goal"] = json!(f64::to_bits(goal));
        let witness: certification::OdeWitness = serde_json::from_value(recipe)?;
        let bound = witness.recheck(m, t, &w, cfg)?;
        assert_eq!(bound.likelihood_interval, initial.likelihood_interval);
        assert_ne!(bound.stop, certification::OdeStop::Certified);
        let lower = feasible(q, ll);
        assert!(lower.is_valid());
        let h = bound.price_upper.expect("full cover");
        let u = bound.global_upper.unwrap();
        assert!(h >= u && u >= (ll[0] + ll[1]).lower());
        assert!(
            h >= lower.lower(),
            "{coordinates:?} q={q:?} {h} below {lower:?}"
        );
        assert_eq!(bound.work.unbounded, 0);
        counters.patient_reuses += bound.work.patient_reuses;
        counters.contracted += bound.work.contracted;
        counters.patches += bound.work.patches;
    }
    assert!(counters.patches > 0);
    if coordinates == certification::OdeCoordinates::Reuse {
        assert!(counters.patient_reuses > 0);
    }
    if coordinates == certification::OdeCoordinates::Contracted {
        assert!(counters.contracted > 0);
    }
    Ok(())
}

fn normalization() -> I {
    -I::point(0.5) * (I::point(2.) * I::pi()).ln() - I::point(SD).ln()
}

#[test]
fn finite_branch_guides_cannot_suppress_a_five_dimensional_off_grid_optimum() -> Result<()> {
    let src = r#"
name = polynomial
kind = ode
params = a,b,c,d,e
states = left,right
outputs = cp
init(left) = a
dx(left) = b
dx(right) = c*left*left + d
out(cp) = right + e*left
"#;
    let domain = ParameterSpace::bounded()
        .add("a", -0.25, 0.25)
        .add("b", 0.125, 0.375)
        .add("c", 0.25, 0.75)
        .add("d", 0.125, 0.375)
        .add("e", -0.25, 0.25);
    let initial: Site = [0., 0.25, 0.5, 0.25, 0.];
    let t = Theta::from_parts(Mat::from_fn(1, 5, |_, j| initial[j]), domain)?;
    let [a, b, c, d, e]: Site = [-0.125, 0.375, 0.375, 0.1875, -0.25];
    let y = TIMES
        .map(|u| e * (a + b * u) + u * (d + c * a * a + u * (c * a * b + u * (c / 3.) * b * b)));
    let m = model(src, subjects(y, false))?;
    // At this hidden point all arithmetic in y is dyadic. The two
    // residuals are +/- 1/2 SD in one component. For an arbitrary
    // standardized displacement z the mean kernel ratio is
    // exp(-||z||²/2) cosh(z_1/2) <= 1, so this is a global optimum.
    let truth = I::point(3.) * normalization() - I::point(0.125);
    for coord in [
        certification::OdeCoordinates::Physical,
        certification::OdeCoordinates::Reuse,
        certification::OdeCoordinates::Contracted,
    ] {
        trial(&m, &t, coord, [a, b, c, d, e], [truth; 2])?;
    }
    Ok(())
}

#[test]
fn shifted_prices_with_mixed_scale_constraints_and_both_censor_tails() -> Result<()> {
    let src = r#"
name = mixed
kind = ode
params = k,v,h,w,z
states = x
outputs = cp
dx(x) = bolus(iv) - (k/v)*x
out(cp) = x*(1.0+h*v*time+w*h*h*v*v*time*time+z)/v
"#;
    let domain = ParameterSpace::bounded()
        .add("k", 0.0625, 0.25)
        .add("v", 0.75, 1.25)
        .add("h", 0.125, 0.5)
        .add("w", -0.5, 0.5)
        .add("z", -0.125, 0.125);
    let initial: Site = [0.125, 1., 0.25, 0., 0.];
    let t = Theta::from_parts(Mat::from_fn(1, 5, |_, j| initial[j]), domain)?;
    let hidden = [0.25, 1.25, 0.125, -0.5, -0.125];
    let [k, v, h, w, z] = hidden.map(I::point);
    let x = TIMES.map(|t| {
        let t = I::point(t);
        let f = h * v * t;
        (-k * t / v).exp() * (I::ONE + f + w * f.square() + z) / v
    });
    let y = x.map(I::midpoint);
    let m = model(src, subjects(y, true))?;
    assert!(m
        .ode_scalings(&t.parameters().finite_ranges())?
        .iter()
        .any(|s| s.partners.len() >= 2));
    let ll = [1., -1.].map(|sign| {
        let mut total = -I::point(2.).ln();
        for (i, p) in x.into_iter().enumerate() {
            let obs = y[i] + if i == 0 { sign * SD / 2. } else { 0. };
            let r = (I::point(obs) - p) / I::point(SD);
            total = total + normalization() - I::point(0.5) * r.square();
        }
        total
    });
    trial(&m, &t, certification::OdeCoordinates::Rescale, hidden, ll)
}

#[test]
fn ordered_waves_preserve_open_poles_and_account_for_every_budget() -> Result<()> {
    // At a=b the model is undefined. Success in any number of siblings
    // must not allow the wave to lose the remaining singular cells.
    let m = model(
        r#"
name = crossing
kind = ode
params = a,b,c,d,e
states = left
outputs = cp
dx(left) = 1.0 / (a - b)
out(cp) = left + c + d * e
"#,
        subjects([0.0; 3], false),
    )?;
    let domain = ["a", "b", "c", "d", "e"]
        .into_iter()
        .fold(ParameterSpace::bounded(), |s, j| s.add(j, -1., 1.));
    let point = [1., -1., 0., 0., 0.];
    let theta = Theta::from_parts(Mat::from_fn(1, 5, |_, j| point[j]), domain)?;
    let w = Weights::uniform(1);
    let pool = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    };
    let (one, many) = (pool(1), pool(4));
    for n in [1, 3, 17, 31, 32, 33, 65, 161, 319, 4097] {
        let options = certification::OdeOptions {
            coordinates: certification::OdeCoordinates::Reuse,
            tolerance: 1e-8,
            max_boxes: n,
            max_patches: 257,
        };
        let a = one.install(|| certification::certify_ode(&m, &theta, &w, options))?;
        let witness: certification::OdeWitness =
            serde_json::from_slice(&serde_json::to_vec(a.witness())?)?;
        let b = many.install(|| witness.recheck(&m, &theta, &w, options))?;
        assert!(a.work.boxes <= n && a.work.patches <= 257);
        assert!(a.work.failed_patches > 0 && a.work.unbounded > 0);
        assert!(a.global_upper.is_none() && a.gap_upper.is_none());
        assert_ne!(a.stop, certification::OdeStop::Certified);
        support::assert_same_cover(&a, &b);
        assert_eq!(a.first_failure, b.first_failure);
        assert_eq!(a.stop, b.stop);
        assert_eq!(a.price_upper, b.price_upper);
        assert_eq!(a.proposal, b.proposal);
        if n == 4097 {
            assert_eq!(a.work.patches, 257);
        }
    }
    Ok(())
}

#[cfg(feature = "experimental")]
#[test]
fn pricing_checks_the_replayed_problem_and_whole_domain() -> anyhow::Result<()> {
    use crate::certification::OdeOptions;
    use crate::experimental::support::{price_sites, replay};
    let src =
        "name = site\nkind = ode\nparams = u\nstates = x\noutputs = cp\ndx(x) = 0\nout(cp) = u\n";
    let assays = support::assay(0.25)?;
    let build = |y| {
        let p = Subject::builder("p").observation(0., y, "cp").build();
        crate::regions::RegionalModel::new(src, &Data::new(vec![p]), &assays, Default::default())
    };
    let m = build(1.)?;
    let mut t = Theta::from_parts(
        faer::Mat::from_fn(1, 1, |_, _| 0.5),
        ParameterSpace::bounded().add("u", 0., 1.),
    )?;
    let w = Weights::uniform(1);
    let mut b = replay(&m, &t, &w)?;
    let options = OdeOptions::default();
    let full = [(0., 1.)];
    // Truncating at the support hides a gain of exactly two.
    assert!(!price_sites(&m, &t, options, &full, &b)?.is_certified());
    assert!(price_sites(&m, &t, options, &[(0., 0.5)], &b).is_err());
    assert!(price_sites(&build(0.5)?, &t, options, &full, &b).is_err());
    b.atoms[0].ll.push(0.);
    assert!(price_sites(&m, &t, options, &full, &b).is_err());
    b.atoms[0].ll.pop();
    t.matrix_mut()[(0, 0)] = 1.;
    assert!(price_sites(&m, &t, options, &full, &b).is_err());
    Ok(())
}

#[cfg(feature = "experimental")]
#[test]
fn raw_cover_stop_cannot_supply_a_certificate() {
    use crate::{certification::OdeStop, experimental::support::panel::decision};
    assert!(decision(None, 0., 0.001, &OdeStop::Certified).is_err());
    assert!(decision(Some(1.), 0., f64::INFINITY, &OdeStop::BoxLimit).is_err());
    assert_eq!(
        decision(None, 0., 0.001, &OdeStop::BoxLimit).unwrap(),
        (None, OdeStop::BoxLimit)
    );
}
