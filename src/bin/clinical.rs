//! Optional replay from the exact analysis CSV files for the two additional drugs.
use anyhow::{ensure, Context, Result};
use cnpo_certification_study::{law, scores};
use pharmsol::regions::Interval as I;
use pmcore::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let name = args.next().context("expected phenytoin or warfarin")?;
    let path = args.next().context("expected path to the study CSV")?;
    ensure!(args.next().is_none() && matches!(name.as_str(), "phenytoin" | "warfarin"));
    let designs: Value = serde_json::from_str(include_str!("../../evidence/designs.json"))?;
    let laws: Value = serde_json::from_str(include_str!("../../evidence/clinical-measures.json"))?;
    let d = &designs[&name];
    let p = &laws[&name];
    ensure!(
        format!("{:x}", Sha256::digest(std::fs::read(&path)?)) == d["record_hash"],
        "input bytes differ from the study CSV"
    );
    let records = data::read_pmetrics(&path)?;
    ensure!(d["n"] == records.len());
    let mut domain = ParameterSpace::bounded();
    let mut assay = AssayErrorModels::new();
    let parameters: &[&str] = if name == "phenytoin" {
        &["vm", "km"]
    } else {
        &["ka", "cl70", "v70", "ke0", "ic50", "hill", "kout", "base"]
    };
    for &k in parameters {
        let [lo, hi]: [f64; 2] = serde_json::from_value(d["parameters"][k].clone())?;
        domain = domain.add(k, lo, hi);
    }
    for e in d["error_models"].as_array().context("error models")? {
        let [a, b, c, h]: [f64; 4] = serde_json::from_value(e["poly"].clone())?;
        ensure!(e["factor"].as_f64() == Some(0.));
        assay = assay.add(
            e["output"].as_str().context("output")?,
            AssayErrorModel::additive_fixed(ErrorPoly::new(a, b, c, h), 0.),
        )?;
    }
    let model = npbb::RegionalModel::new(
        d["model"].as_str().context("model")?,
        &records,
        &assay,
        NpbbConfig::new().integration,
    )?;
    let sc = scores(&model, &domain, p)?;
    println!("{}", json!({"model":name,"computed":sc}));
    let mut upper = p["upper"].as_f64().context("reference endpoint")?;
    let (b, h): (f64, f64) = serde_json::from_value(sc["lower"].clone())?;
    let (a, t): (f64, f64) = serde_json::from_value(p["interval"].clone())?;
    ensure!(a <= h && b <= t && b <= upper);
    if name == "phenytoin" {
        let (th, w) = law(&p["lower"], &domain)?;
        let result = npbb::certify_ode(
            &model,
            &th,
            &w,
            npbb::OdeOptions {
                max_patches: 70000,
                max_boxes: 4800000,
                tolerance: 0.0001,
                ..Default::default()
            },
        )?;
        let u = result.global_upper.context("no upper endpoint")?;
        println!(
            "{}",
            json!({"computed_upper":u,"boxes":result.work.boxes,"work":result.work.patches,"stop":format!("{:?}",result.stop)})
        );
        ensure!((u - upper).abs() < 1e-8 && result.work.unbounded == 0);
        upper = u;
    } else {
        let rec: Value = serde_json::from_str(include_str!("../../evidence/warfarin-bound.json"))?;
        ensure!(rec["upper"] == p["upper"] && d["objective"] == rec["objective_sha256"]);
        // Only the locations guide the projection. No saved upper bound is used by the search.
        let hint: Value =
            serde_json::from_str(include_str!("../../evidence/warfarin-projection.json"))?;
        let keep: Vec<usize> = serde_json::from_value(hint["outputs"].clone())?;
        let projection = model.ode_projection(&keep)?;
        ensure!(projection.outputs == keep && hint["parameters"] == json!(projection.parameters));
        let ranges = domain.finite_ranges();
        let mut sub = ParameterSpace::bounded();
        for j in projection.parameters {
            sub = sub.add(parameters[j], ranges[j].0, ranges[j].1);
        }
        let (points, _) = law(&hint["projected_population"], &sub)?;
        let proof = npbb::RegionalModel::new(
            d["model"].as_str().context("missing model")?,
            &records,
            &assay,
            npbb::Integration {
                order: 10,
                remainder_target: 1e-12,
                ..Default::default()
            },
        )?;
        let result = npbb::ProjectOptions {
            bins: 2,
            refinements: 3,
            pairs: true,
            search: true,
            slices: 16,
            pricing: npbb::OdeOptions {
                tolerance: 0.1,
                max_boxes: 600_000,
                max_patches: 3_500,
                ..Default::default()
            },
        }
        .bound_linked_projection(&proof, &ranges, &keep, &points, (24_575, 0), 4_095)?;
        println!(
            "{}",
            json!({"computed_upper":result.upper, "boxes":result.boxes,
            "cells":result.cells, "incomplete":result.incomplete,"linked_pairs":result.linked_pairs})
        );
        ensure!(
            result.incomplete == 0
                && result.upper.is_finite()
                && result.upper <= result.assay_upper
                && (result.upper - upper).abs() < 1e-8,
            "warfarin projection did not reproduce the study endpoint"
        );
        upper = result.upper;
    }
    let mut n = 0;
    for row in
        csv::Reader::from_reader(&include_bytes!("../../evidence/shortfalls.csv")[..]).records()
    {
        let r = row?;
        if r[0] != name {
            continue;
        }
        let (lo, hi): (f64, f64) = serde_json::from_value(sc[format!("npag{}", &r[1])].clone())?;
        let gap = I::new(b.next_down(), upper.next_up()) - I::new(lo, hi);
        println!(
            "{}",
            json!({"model":name,"seed":&r[1],"shortfall":[gap.lower(),gap.upper()],"upper_recomputed":true})
        );
        ensure!(
            gap.is_valid()
                && r[4].parse::<f64>()? <= gap.lower()
                && r[5].parse::<f64>()? >= gap.upper(),
            "outside table rounding"
        );
        n += 1;
    }
    ensure!(n == 3);
    Ok(())
}
