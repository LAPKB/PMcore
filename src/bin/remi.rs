//! Fixed-population checks for the remifentanil example. No estimation.
use anyhow::{ensure, Context, Result};
use cnpo_certification_study::{law as population, scores};
use pmcore::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::time::Instant;

fn timing(start: Instant) {
    let elapsed = start.elapsed().as_secs_f64();
    if std::env::var_os("REPORT_TIMING").is_some() {
        eprintln!(
            "{}",
            json!({"elapsed_s":elapsed, "workers":rayon::current_num_threads()})
        );
    }
}

/// Recover the elapsed infusion time and washout time for display only.
/// Check the basis at three rates against every design in the input.
fn axes(model: &npbb::RegionalModel, csv: &str, work: &npbb::OdeWork) -> Result<Value> {
    let (indices, eta, det) = work
        .response_axes
        .context("missing PMcore chart diagnostics")?;
    let responses = model.responses().context("missing response basis")?;
    let input = std::fs::read_to_string(csv)?;
    let mut times = Vec::new();
    for row in input.lines().skip(1) {
        let cols = row.split(',').collect::<Vec<_>>();
        ensure!(cols.len() == 11);
        let t = cols[2].parse::<f64>()?;
        let duration = cols[10].parse::<f64>()?;
        let pair = (t.min(duration), (t - duration).max(0.));
        if !times.contains(&pair) {
            times.push(pair);
        }
    }
    let mut designs = Vec::new();
    for j in indices {
        let mut matched = Vec::new();
        for &(during, after) in &times {
            let mut ok = true;
            for k in [0.01_f64, 0.03, 0.1] {
                let v = responses
                    .trial_response(j, &[(1., k)])
                    .context("unknown design")?;
                let h = (-(-k * during).exp_m1()) * (-k * after).exp() / k;
                ok &= (v - h).abs() <= 1e-10 * h;
            }
            if ok {
                matched.push([during, after]);
            }
        }
        ensure!(matched.len() == 1, "ambiguous sampling design for axis {j}");
        designs.push(matched[0]);
    }
    Ok(
        json!({"n_designs": responses.designs(),"infusion_washout_min":designs,
              "eta":f64::from_bits(eta),"determinant_lower":f64::from_bits(det)}),
    )
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 3, "usage: verifier SCHEDULE MODE CSV");
    let (schedule, mode) = (&args[0], args[1].as_str());
    ensure!(matches!(schedule.as_str(), "sparse" | "full"));
    let data = data::read_pmetrics(&args[2])?;
    ensure!(data.len() == 65);
    let assay = AssayErrorModels::new().add(
        "logratio",
        AssayErrorModel::additive_fixed(ErrorPoly::new(0.2, 0., 0., 0.), 0.),
    )?;
    let domain = ParameterSpace::bounded()
        .add("vol", 1., 30.)
        .add("slow", 0.001, 0.06)
        .add("midstep", 0.015, 0.35)
        .add("faststep", 0.2, 4.0)
        .add("fastshare", 0.05, 0.95)
        .add("midshare", 0.03, 0.98);
    let mut integration = NpbbConfig::new().integration;
    if matches!(mode, "cone" | "cross") {
        integration.order = 10;
        integration.remainder_target = 1e-10;
    }
    let model =
        npbb::RegionalModel::new(include_str!("../../model.dsl"), &data, &assay, integration)?;
    let populations: Value = serde_json::from_str(include_str!("../../populations.json"))?;
    let law = |value: &Value| population(value, &domain);
    let mut out = json!({"schedule":schedule,"mode":mode});
    match mode {
        "scores" => {
            let scored = scores(&model, &domain, &populations[schedule])?;
            out.as_object_mut()
                .unwrap()
                .extend(scored.as_object().unwrap().clone());
        }
        "chart" | "joint" => {
            let laws = if mode == "chart" {
                ensure!(schedule == "sparse");
                let inputs = populations["chart_inputs"]
                    .as_array()
                    .context("missing references")?;
                ensure!(inputs.len() == 18);
                inputs.iter().map(law).collect::<Result<Vec<_>>>()?
            } else {
                vec![law(&populations[schedule]["lower"])?]
            };
            let views = laws.iter().map(|(t, w)| (t, w)).collect::<Vec<_>>();
            let max_boxes =
                std::env::var("JOINT_BOX_LIMIT").map_or(Ok(2_000_001usize), |s| s.parse())?;
            let start = Instant::now();
            let panel = npbb::certify_ode_many(
                &model,
                &views,
                npbb::OdeOptions {
                    max_boxes,
                    coordinates: npbb::OdeCoordinates::ResponseChart,
                    tolerance: 1e-8,
                    ..Default::default()
                },
            )?;
            timing(start);
            let b = panel.bound;
            out["coordinates"] = axes(&model, &args[2], &b.work)?;
            if mode == "joint" {
                out["open"] = json!(b.work.open);
                out["max_boxes"] = json!(max_boxes);
                out["price_upper"] = json!(b.price_upper);
                out["cover"] = json!(format!("{:?}", b.work.cover));
            }
            ensure!(matches!(b.work.cover, npbb::OdeCover::ResponseChart));
            ensure!(b.work.unbounded == 0);
            let recipe = serde_json::to_vec(b.witness())?;
            let recipe_value: Value = serde_json::from_slice(&recipe)?;
            if let Some(path) = std::env::var_os("LOCAL_REFERENCE") {
                // Optional private file. The default output has no subject-specific values.
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(path)?;
                writeln!(f, "subject_position,log_reference")?;
                for (i, u) in recipe_value["dual"]
                    .as_array()
                    .context("missing log reference")?
                    .iter()
                    .enumerate()
                {
                    writeln!(
                        f,
                        "{},{}",
                        i + 1,
                        f64::from_bits(u.as_u64().context("invalid reference")?)
                    )?;
                }
            }
            out["reference"] = json!(format!("{:?}", panel.dual));
            out["witness_sha256"] = json!(format!("{:x}", Sha256::digest(&recipe)));
            out["sites"] = json!(panel.distinct_sites);
            out["boxes"] = json!(b.work.boxes);
            out["upper"] = json!(b.global_upper.context("no global bound")?);
            out["reference_lower"] = json!(b.likelihood_interval.0);
            out["stop"] = json!(format!("{:?}", b.stop));
        }
        "cone" | "cross" => {
            let (segments, dual_steps, splits, pair_splits) = if mode == "cross" {
                (96, 128, 8, 8)
            } else {
                (192, 4096, 96, 64)
            };
            let opt = npbb::ResponseOptions {
                segments,
                max_pairs: 4096,
                dual_steps,
                splits,
                pair_splits,
            };
            let start = Instant::now();
            let b = npbb::bound_response_mixture(&model, &domain, opt)?
                .context("no admissible response representation")?;
            timing(start);
            ensure!(b.patients == 65 && b.pairs == 2080 && b.components == 3);
            out["upper"] = json!(b.global_upper);
            out["individual_upper"] = json!(b.individual_upper);
            out["assay_upper"] = json!(b.assay_upper);
            out["pairs"] = json!(b.pairs);
            out["single_splits"] = json!(b.splits);
            out["pair_splits"] = json!(b.pair_splits);
            out["unresolved"] = json!(b.unresolved);
            out["records"] = json!(b.records);
        }
        _ => anyhow::bail!("mode must be scores, chart, cone or cross"),
    }
    println!("{out}");
    Ok(())
}
