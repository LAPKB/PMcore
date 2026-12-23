//! Six-parameter infusion control. The reference uses neither regional algorithm.
//! All scores use the log-response scale with no concentration-scale Jacobian.
use anyhow::{ensure, Context, Result};
use cnpo_certification_study::law;
use pharmsol::regions::{rounding_supported, Interval as I};
use pmcore::prelude::*;
use serde_json::json;
fn p(x: f64) -> I {
    I::point(x)
}
const H: f64 = 0.375;
const SD: f64 = 0.2;
fn root() -> Result<I> {
    let h = p(H);
    let r = |u: I| h - u - (h + u) * (-p(2.) * h * u / p(SD).square()).exp();
    let (mut lo, mut hi) = (0.35, H);
    ensure!(r(p(lo)).lower() > 0. && r(p(hi)).upper() < 0.);
    for _ in 0..64 {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            break;
        }
        let v = r(p(mid));
        if v.lower() > 0. {
            lo = mid
        } else if v.upper() < 0. {
            hi = mid
        } else {
            break;
        }
    }
    ensure!(hi - lo < 1e-14);
    Ok(I::new(lo, hi))
}
fn density(x: I) -> I {
    (-x.square() / (p(2.) * p(SD).square())).exp() / (p(SD) * (p(2.) * I::pi()).sqrt())
}
// Invert raw responses at t=2 and t=16 for shared rates and m=1/2.
// A and B here are the positive coefficients (1-f)/V and f/V.
fn invert(y1: I, y2: I) -> Result<(I, I)> {
    let k0 = p(0.02);
    let k1 = k0 + p(0.14);
    let k2 = k1 + p(1.14);
    let col = |k: I| {
        [
            (p(1.) - (-p(2.) * k).exp()) / k,
            (p(1.) - (-p(10.) * k).exp()) * (-p(6.) * k).exp() / k,
        ]
    };
    let a = col(k0);
    let b = col(k1);
    let [x, y] = col(k2);
    let [s, t] = [p(0.5) * (a[0] + b[0]), p(0.5) * (a[1] + b[1])];
    let det = s * y - t * x;
    ensure!(det.is_valid() && !det.contains(0.));
    let (r, q) = (y1.exp(), y2.exp());
    let a = (r * y - q * x) / det;
    let b = (s * q - t * r) / det;
    ensure!(a.lower() > 0. && b.lower() > 0.);
    let v = p(1.) / (a + b);
    let f = b / (a + b);
    ensure!(
        v.is_valid()
            && f.is_valid()
            && v.lower() > 1.
            && v.upper() < 30.
            && f.lower() > 0.05
            && f.upper() < 0.95
    );
    Ok((v, f))
}
fn main() -> Result<()> {
    ensure!(rounding_supported());
    let u = root()?;
    let opt = p(8.) * ((density(p(H) - u) + density(p(H) + u)) / p(2.)).ln();
    ensure!(opt.is_valid() && opt.upper() - opt.lower() < 1e-12);
    let mut rows = Vec::new();
    let mut subjects = Vec::new();
    for s in [-1., 1.] {
        for t in [-1., 1.] {
            let (x, y) = (-2. + s * H, -2. + t * H);
            invert(p(x), p(y))?;
            let (v, f) = invert(p(-2.) + p(s) * u, p(-2.) + p(t) * u)?;
            rows.push(([v.midpoint(), 0.02, 0.14, 1.14, f.midpoint(), 0.5], 0.25));
            subjects.push(
                Subject::builder(format!("p{}", subjects.len()))
                    .covariate("infusionduration", 0., 10.)
                    .observation(2., x, "logratio")
                    .observation(16., y, "logratio")
                    .build(),
            );
        }
    }
    let data = Data::new(subjects);
    let assay = AssayErrorModels::new().add(
        "logratio",
        AssayErrorModel::additive_fixed(ErrorPoly::new(SD, 0., 0., 0.), 0.),
    )?;
    let domain = ParameterSpace::bounded()
        .add("vol", 1., 30.)
        .add("slow", 0.001, 0.06)
        .add("midstep", 0.015, 0.35)
        .add("faststep", 0.2, 4.0)
        .add("fastshare", 0.05, 0.95)
        .add("midshare", 0.03, 0.98);
    let model = npbb::RegionalModel::new(
        include_str!("../../model.dsl"),
        &data,
        &assay,
        NpbbConfig::new().integration,
    )?;
    let (th, w) = law(&json!(rows), &domain)?;
    let ll = npbb::score_ode_patients(&model, &th, &w)?.likelihood_interval;
    ensure!(ll.0 <= opt.lower() && ll.1 >= opt.upper());
    let control = |upper: f64| -> Result<f64> {
        ensure!(
            upper.is_finite() && upper >= opt.upper(),
            "reference exceeds reported upper endpoint"
        );
        Ok((p(upper) - p(ll.0)).upper())
    };
    println!(
        "{}",
        json!({"u":[u.lower(),u.upper()],"reference":[opt.lower(),opt.upper()],"score":ll,"measure":rows})
    );
    let b = npbb::certify_ode_many(
        &model,
        &[(&th, &w)],
        npbb::OdeOptions {
            coordinates: npbb::OdeCoordinates::ResponseChart,
            max_boxes: 2_000_001,
            tolerance: 1e-8,
            ..Default::default()
        },
    )?
    .bound;
    let upper = b.global_upper.context("no joint bound")?;
    println!(
        "{}",
        json!({"method":format!("{:?}",b.work.cover),"upper":upper,"width":control(upper)?,"boxes":b.work.boxes,"open":b.work.open,"stop":format!("{:?}",b.stop)})
    );
    ensure!(
        matches!(b.work.cover, npbb::OdeCover::ResponseChart)
            && b.work.unbounded == 0
            && b.work.open == 0
            && b.work.boxes > 0
            && b.likelihood_interval == ll
            && control(upper)? < 1e-8
    );
    for (segments, dual_steps, splits, pair_splits) in [(96, 128, 8, 8), (192, 4096, 96, 64)] {
        let b = npbb::bound_response_mixture(
            &model,
            &domain,
            npbb::ResponseOptions {
                segments,
                max_pairs: 4096,
                dual_steps,
                splits,
                pair_splits,
            },
        )?
        .context("no pairwise bound")?;
        ensure!(
            b.patients == 4
                && b.pairs == 6
                && b.components == 3
                && b.records == 8
                && b.unresolved == 0
                && (0.22725..0.22726).contains(&control(b.global_upper)?)
        );
        println!(
            "{}",
            json!({"method":"pairwise","bands":segments,"upper":b.global_upper,"width":control(b.global_upper)?,"pairs":b.pairs,"pair_splits":b.pair_splits,"unresolved":b.unresolved})
        );
    }
    Ok(())
}
