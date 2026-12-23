//! Reconstruct both historical encodings from the same public nlme records.
//! The fitting and analytical formulations use the same IV bolus model.
#[path = "phenobarbital/refit.rs"]
mod refit;
use anyhow::{ensure, Context, Result};
use cnpo_certification_study::{law, scores, shortfalls};
use pharmsol::regions::rounding_supported;
use pmcore::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

fn prepare(reader: impl Read) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut rdr = csv::Reader::from_reader(reader);
    ensure!(
        rdr.headers()?
            .iter()
            .eq(["Subject", "Wt", "time", "dose", "conc"]),
        "Expected Subject,Wt,time,dose,conc"
    );
    let header = "ID,EVID,TIME,DUR,DOSE,ADDL,II,INPUT,OUT,OUTEQ";
    let mut fit = format!("{header}\n").into_bytes();
    let mut proof = format!("{header}\r\n").into_bytes();
    let (mut current, mut previous, mut weight, mut doses, mut obs) = (0usize, 0., 0., 0, 0);
    for row in rdr.records() {
        let r = row?;
        let id = r[0].parse::<usize>()?;
        let wt = r[1].parse::<f64>()?;
        let t = r[2].parse::<f64>()?;
        ensure!(wt.is_finite() && wt > 0. && t.is_finite());
        if id != current {
            ensure!(
                id == current + 1 && t == 0. && &r[3] != "NA",
                "unexpected subject order or first dose"
            );
            current = id;
            weight = wt;
        } else {
            ensure!(
                current != 0 && t > previous && wt == weight,
                "invalid dosing history"
            );
        }
        previous = t;
        let event = match (&r[3], &r[4]) {
            ("NA", c) if c != "NA" => {
                let y = c.parse::<f64>()?;
                ensure!(y.is_finite());
                obs += 1;
                format!("0,{t},.,.,.,.,.,{y},cp")
            }
            (a, "NA") if a != "NA" => {
                let d = a.parse::<f64>()? / wt;
                ensure!(d.is_finite() && d > 0.);
                doses += 1;
                format!("1,{t},.,{},.,.,iv,.,.", ryu::Buffer::new().format_finite(d))
            }
            _ => anyhow::bail!("expected a dose or a concentration"),
        };
        writeln!(fit, "P{id:04},{event}")?;
        write!(proof, "{id},{event}\r\n")?;
    }
    ensure!(
        (current, doses, obs) == (59, 589, 155),
        "incomplete phenobarbital data"
    );
    for (file, expected) in [
        (
            &fit,
            "7818b196682d88fc67c2b072cb036859a4b8985f124285442316625c3944263c",
        ),
        (
            &proof,
            "c18571d8e538bd325caaac3ce3cae2368714bcd29162754720f5a489aae32a87",
        ),
    ] {
        let hash = format!("{:x}", Sha256::digest(file));
        ensure!(
            hash == expected,
            "phenobarbital event history differs: {hash}"
        );
    }
    Ok((fit, proof))
}

fn main() -> Result<()> {
    ensure!(rounding_supported());
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    ensure!(
        matches!(
            mode.as_str(),
            "scores" | "all" | "data" | "budgets" | "refit"
        ),
        "expected data, refit, budgets, scores or all"
    );
    if mode == "refit" {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global()?;
    }
    let (fit, proof) = prepare(std::io::stdin().lock())?;
    eprintln!("Verified 59 infants, 589 weight-normalized doses, 155 concentrations and both original input hashes.");
    if mode == "data" {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let read = |name: &str, file: Vec<u8>| -> Result<Data> {
        let path = tmp.path().join(name);
        std::fs::write(&path, file)?;
        Ok(data::read_pmetrics(path.to_str().context("input path")?)?)
    };
    let data = read("fit.csv", fit)?;
    let assay = AssayErrorModels::new().add(
        "cp",
        AssayErrorModel::additive_fixed(ErrorPoly::new(2., 0., 0., 0.), 0.),
    )?;
    let domain = ParameterSpace::bounded()
        .add("ke", 0.0005, 0.025)
        .add("v", 0.4, 2.5);
    let designs: Value = serde_json::from_str(include_str!("../../evidence/designs.json"))?;
    let source = designs["pheno"]["model"]
        .as_str()
        .context("missing model")?;
    let model = npbb::RegionalModel::new(source, &data, &assay, NpbbConfig::new().integration)?;
    if mode == "refit" {
        return refit::run(model, data, assay, &domain);
    }
    let pops: Value = serde_json::from_str(include_str!("../../phenobarbital.json"))?;

    if mode == "budgets" || mode == "all" {
        let (t, w) = law(&pops["budget"], &domain)?;
        let mut n = 0;
        for line in include_str!("../../evidence/budget-pairs.jsonl").lines() {
            let row: Value = serde_json::from_str(line)?;
            if row["model"] != "pheno" {
                continue;
            }
            let b = npbb::certify_ode(
                &model,
                &t,
                &w,
                npbb::OdeOptions {
                    max_patches: serde_json::from_value(row["max_patches"].clone())?,
                    max_boxes: serde_json::from_value(row["max_boxes"].clone())?,
                    tolerance: 0.0001,
                    ..Default::default()
                },
            )?;
            let result = json!({"LL":b.likelihood_interval,"upper":b.global_upper,"gap":b.gap_upper,"boxes":b.work.boxes,"patches":b.work.patches,"stop":format!("{:?}",b.stop),"unbounded":b.work.unbounded});
            println!("{}", result);
            for (key, value) in result.as_object().unwrap() {
                ensure!(
                    row[key] == *value,
                    "budget replay disagrees for {key}: {:?} vs {value}",
                    row[key]
                );
            }
            n += 1;
        }
        ensure!(n == 2);
        if mode == "budgets" {
            return Ok(());
        }
    }
    let sc = scores(&model, &domain, &pops)?;
    println!("{}", json!({"computed":sc}));
    let upper = if mode == "all" {
        let original = read("analytic.csv", proof)?;
        let analytical = npbb::RegionalModel::new(
            include_str!("../../phenobarbital.dsl"),
            &original,
            &assay,
            NpbbConfig::new().integration,
        )?;
        let references = pops["references"]
            .as_array()
            .context("missing reference populations")?
            .iter()
            .map(|p| law(p, &domain))
            .collect::<Result<Vec<_>>>()?;
        ensure!(references.len() == 18);
        let inputs = references.iter().map(|(t, w)| (t, w)).collect::<Vec<_>>();
        let panel = npbb::certify_ode_many(
            &analytical,
            &inputs,
            npbb::OdeOptions {
                max_boxes: 2_000_001,
                tolerance: 1e-8,
                ..Default::default()
            },
        )?;
        let b = &panel.bound;
        let u = b.global_upper.context("no global bound")?;
        println!(
            "{}",
            json!({"method":format!("{:?}",b.work.cover),"reference":format!("{:?}",panel.dual),"inputs":inputs.len(),"sites":panel.distinct_sites,"boxes":b.work.boxes,"upper":u,"unbounded":b.work.unbounded})
        );
        ensure!(
            matches!(b.work.cover, npbb::OdeCover::AnalyticalRate)
                && b.work.unbounded == 0
                && b.work.boxes == 7413
        );
        Some(u)
    } else {
        None
    };
    println!("{}", shortfalls("pheno", &sc, upper)?);
    Ok(())
}
