//! Shared checks of the published support measures and of Eq. (4).
use anyhow::{ensure, Context, Result};
use faer::Mat;
use pharmsol::regions::Interval as I;
use pmcore::prelude::*;
use serde_json::{json, Value};

pub fn law(value: &Value, domain: &ParameterSpace<BoundedParameter>) -> Result<(Theta, Weights)> {
    let v: Vec<(Vec<f64>, f64)> = serde_json::from_value(value.clone())?;
    let bounds = domain.finite_ranges();
    ensure!(
        !v.is_empty()
            && v.iter().all(|(x, w)| w.is_finite()
                && *w > 0.
                && x.len() == bounds.len()
                && x.iter().zip(&bounds).all(|(p, (l, h))| l <= p && p <= h)),
        "invalid support or mass"
    );
    ensure!(
        (v.iter().map(|r| r.1).sum::<f64>() - 1.).abs() < 1e-7,
        "unexpected total mass"
    );
    let t = Theta::from_parts(
        Mat::from_fn(v.len(), bounds.len(), |i, j| v[i].0[j]),
        domain.clone(),
    )?;
    Ok((t, Weights::from_vec(v.iter().map(|r| r.1).collect())))
}

pub fn scores(
    model: &npbb::RegionalModel,
    domain: &ParameterSpace<BoundedParameter>,
    laws: &Value,
) -> Result<Value> {
    let mut out = json!({});
    for name in ["lower", "npag42", "npag123", "npag456"] {
        let (t, w) = law(&laws[name], domain)?;
        let ll = npbb::score_ode_patients(model, &t, &w)?;
        out[name] = json!(ll.likelihood_interval);
    }
    Ok(out)
}

/// Recompute the shortfalls from freshly evaluated laws. If the bound was
/// rerun too, use its unrounded U in place of the archived endpoint.
pub fn shortfalls(design: &str, scores: &Value, upper: Option<f64>) -> Result<Value> {
    let designs: Value = serde_json::from_str(include_str!("../evidence/designs.json"))?;
    let d = &designs[design];
    let shift = I::point(d["offset"].as_f64().context("missing offset")?);
    let endpoint =
        |k: &str| -> Result<f64> { Ok(d[k].as_str().context("missing endpoint")?.parse()?) };
    let score = |k: &str| -> Result<I> {
        let (a, b): (f64, f64) = serde_json::from_value(scores[k].clone())?;
        ensure!(a.is_finite() && a <= b && b.is_finite());
        Ok(I::new(a, b) + shift)
    };
    let b = score("lower")?.lower();
    let u = upper.unwrap_or(endpoint("U")?);
    ensure!(
        b <= u && (endpoint("B")? - b).abs() < 1e-10 && (endpoint("U")? - u).abs() < 1e-10,
        "global endpoint mismatch in {design}"
    );
    let global = I::new(b.next_down(), u.next_up());
    let mut gaps = json!({});
    let mut archived = csv::Reader::from_reader(&include_bytes!("../evidence/shortfalls.csv")[..]);
    for record in archived.records() {
        let r = record?;
        if &r[0] != design {
            continue;
        }
        let seed = &r[1];
        let fit = score(&format!("npag{seed}"))?;
        let delta = global - fit;
        let (lo, hi) = (delta.lower().max(0.), delta.upper());
        ensure!(
            lo <= hi && r[4].parse::<f64>()? <= lo && hi <= r[5].parse::<f64>()?,
            "shortfall outside Table 3 for {design}, seed {seed}: {lo} to {hi}"
        );
        gaps[seed] = json!({"LL":[fit.lower(),fit.upper()],"shortfall":[lo,hi]});
    }
    ensure!(gaps.as_object().unwrap().len() == 3);
    Ok(json!({"design":design,"B":b,"U":u,"upper_recomputed":upper.is_some(),"NPAG":gaps}))
}
