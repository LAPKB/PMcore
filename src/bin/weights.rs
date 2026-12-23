//! Reweight the sparse seed-42 NPAG fit at its saved locations only.
//! All intervals below use log concentration/rate. The common Jacobian cancels in a gain.
use anyhow::{ensure, Context, Result};
use faer::Mat;
use pmcore::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .context("expected sparse data file")?;
    let hash = format!("{:x}", Sha256::digest(std::fs::read(&path)?));
    ensure!(
        hash == "f4313de30e01e8622ade9f715137b0bc7a3f2030d893cca77b80ae9ea000b12e",
        "unexpected input file"
    );
    let records = data::read_pmetrics(&path)?;
    ensure!(records.len() == 65);
    let assay = AssayErrorModels::new().add(
        "logratio",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.2, 0., 0., 0.), 0.),
    )?;
    let space = ParameterSpace::bounded()
        .add("vol", 1., 30.)
        .add("slow", 0.001, 0.06)
        .add("midstep", 0.015, 0.35)
        .add("faststep", 0.2, 4.0)
        .add("fastshare", 0.05, 0.95)
        .add("midshare", 0.03, 0.98);
    let model = npbb::RegionalModel::new(
        include_str!("../../model.dsl"),
        &records,
        &assay,
        NpbbConfig::new().integration,
    )?;
    let populations: Value = serde_json::from_str(include_str!("../../populations.json"))?;
    let v: Vec<([f64; 6], f64)> = serde_json::from_value(populations["sparse"]["npag42"].clone())?;
    ensure!(v.len() == 22 && v.iter().all(|r| r.1 > 0. && r.1.is_finite()));
    let t = Theta::from_parts(Mat::from_fn(v.len(), 6, |i, j| v[i].0[j]), space)?;
    let w = Weights::from_vec(v.iter().map(|r| r.1).collect());
    let audit = npbb::audit_ode_weights(&model, &[(&t, &w)])?;
    ensure!(audit.distinct_sites == 22 && audit.laws.len() == 1);
    let saved = &audit.laws[0];
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schedule":"sparse","seed":42,"original_sites":audit.distinct_sites,
            "original_ll":saved.likelihood_interval,"candidate_ll":audit.candidate_interval,
            "candidate_positive":audit.weights.iter().filter(|&x|x>0.).count(),
            "finite_optimum_ll":audit.finite_optimum_interval,"finite_gain":saved.finite_gain_interval
        }))?
    );
    Ok(())
}
