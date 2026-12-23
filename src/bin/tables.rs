//! Apply Eq. (4) to archived fits. No optimization or new regional search.
use anyhow::{ensure, Context, Result};
use pharmsol::regions::{rounding_supported, Interval as I};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

fn num(x: &Value) -> Result<f64> {
    x.as_f64()
        .filter(|v| v.is_finite())
        .context("missing finite value")
}
fn text(x: &Value) -> Result<&str> {
    x.as_str().context("missing text")
}
fn domain(d: &Value) -> Result<I> {
    let x = I::new(
        text(&d["B"])?.parse::<f64>()?.next_down(),
        text(&d["U"])?.parse::<f64>()?.next_up(),
    );
    ensure!(x.is_valid());
    Ok(x)
}
fn band(x: I) -> Result<I> {
    let width = I::point(x.upper()) - I::point(x.lower());
    ensure!(width.is_valid());
    Ok(width)
}
fn main() -> Result<()> {
    ensure!(rounding_supported());
    let designs: Value = serde_json::from_str(include_str!("../../evidence/designs.json"))?;
    let mut objectives = BTreeSet::new();
    ensure!(designs.as_object().context("missing designs")?.len() == 5);
    let mut read =
        csv::Reader::from_reader(&include_bytes!("../../evidence/global-intervals.csv")[..]);
    for row in read.records() {
        let r = row?;
        let d = &designs[&r[0]];
        ensure!(d["objective"] == r.get(14).unwrap() && objectives.insert(r[14].to_owned()));
        let x = domain(d)?;
        ensure!(r[10].parse::<f64>()? <= x.lower() && r[11].parse::<f64>()? >= x.upper());
        ensure!(text(&d["sd"])? == "constant");
        let width = band(x)?.upper();
        ensure!((width <= 0.001) == (&r[9] == "True"));
    }
    ensure!(objectives.len() == 5);
    let mut seen = BTreeMap::new();
    for line in include_str!("../../evidence/budget-pairs.jsonl").lines() {
        let rec: Value = serde_json::from_str(line)?;
        ensure!(rec["replay_match"] == true && rec["unbounded"] == 0);
        let name = text(&rec["model"])?;
        ensure!(designs[name]["objective"] == rec["objective"]);
        let upper = num(&rec["upper"])?;
        let lower = num(&rec["LL"][0])?;
        ensure!(num(&rec["gap"])? >= upper - lower);
        let key = (
            name.to_owned(),
            text(&rec["law_snapshot"])?.to_owned(),
            rec["LL"].to_string(),
            rec["seed"].to_string(),
        );
        let a = seen.entry(key).or_insert(BTreeSet::new());
        ensure!(a.insert(rec["max_boxes"].as_u64().context("box budget")?));
        if rec["max_boxes"] == 4800000 {
            if name == "phenytoin" {
                ensure!(upper == text(&designs[name]["U"])?.parse::<f64>()?);
            }
            ensure!(num(&rec["gap"])? <= 0.0001)
        }
    }
    ensure!(
        seen.len() == 2
            && seen.keys().map(|k| k.0.as_str()).collect::<BTreeSet<_>>()
                == BTreeSet::from(["pheno", "phenytoin"])
            && seen
                .values()
                .all(|v| *v == BTreeSet::from([32767, 4800000]))
    );
    let mut fits = BTreeMap::new();
    for line in include_str!("../../evidence/grids.jsonl").lines() {
        let row: Value = serde_json::from_str(line)?;
        ensure!(
            row["points"] == 2028
                && row["max_cycles"] == 200000
                && row["iterations"]
                    .as_u64()
                    .is_some_and(|x| (1..200000).contains(&x))
                && row["method"] == "NPAG"
                && row["status"] == "Stop(Converged)"
        );
        let key = (
            text(&row["model"])?.to_owned(),
            row["seed"].as_u64().context("seed")?,
        );
        ensure!(fits.insert(key, row).is_none());
    }
    let mut logs = BTreeMap::new();
    for entry in csv::Reader::from_reader(&include_bytes!("../../populations.csv")[..]).records() {
        let rec = entry?;
        if &rec[1] != "NPAG" {
            continue;
        }
        let k = (rec[0].to_owned(), rec[2].parse::<u64>()?);
        let x = fits.get(&k).context("unmatched controller log")?;
        for (i, key) in [
            (3, "points"),
            (4, "iterations"),
            (5, "max_cycles"),
            (6, "K"),
        ] {
            ensure!(x[key] == rec[i].parse::<u64>()?);
        }
        ensure!(
            x["status"] == &rec[7]
                && x["grid_sha256"] == &rec[11]
                && x["objective_sha256"] == &rec[12]
        );
        ensure!(
            num(&x["score"][0])? == rec[9].parse::<f64>()?
                && num(&x["score"][1])? == rec[10].parse::<f64>()?
        );
        ensure!(logs.insert(k, rec[13].to_owned()).is_none());
    }
    ensure!(logs.len() == 15);
    let mut grids = BTreeSet::new();
    let mut binary = BTreeSet::new();
    let mut table = BTreeMap::new();
    let mut reader = csv::Reader::from_reader(&include_bytes!("../../evidence/npag-fits.csv")[..]);
    for entry in reader.records() {
        let r = entry?;
        let name = &r[0];
        let seed = r[2].parse::<u64>()?;
        ensure!(logs.remove(&(name.to_owned(), seed)).as_deref() == r.get(7));
        let row = fits
            .remove(&(name.to_owned(), seed))
            .context("missing or duplicate fit")?;
        let d = &designs[name];
        ensure!(
            &r[1] == "NPAG" && row["objective_sha256"] == d["objective"] && d["objective"] == &r[5]
        );
        ensure!(row["grid_sha256"] == &r[6] && grids.insert((name.to_owned(), r[6].to_owned())));
        binary.insert(text(&row["binary_sha256"])?.to_owned());
        let fit =
            I::new(num(&row["score"][0])?, num(&row["score"][1])?) + I::point(num(&d["offset"])?);
        ensure!(
            fit.is_valid() && fit.contains(r[3].parse()?) && fit.contains(r[4].parse()?),
            "{name} {seed} offset"
        );
        let global = domain(d)?;
        let g = global - fit;
        ensure!(g.is_valid() && g.upper() >= 0.);
        let g = I::new(g.lower().max(0.), g.upper());
        ensure!(table.insert((name.to_owned(), seed), g).is_none());
    }
    ensure!(fits.is_empty() && grids.len() == 15 && binary.len() == 1);
    println!("design,seed,lower,upper,lower_display,upper_display");
    for m in ["pheno", "phenytoin", "remisparse", "remi", "warfarin"] {
        let digits = match m {
            "remi" | "warfarin" => 4,
            "phenytoin" => 6,
            _ => 8,
        };
        let scale = 10f64.powi(digits as i32);
        for seed in [42, 123, 456] {
            let g = table
                .get(&(m.to_owned(), seed))
                .context("incomplete seed set")?;
            let times = *g * I::point(scale);
            let l = times.lower().floor() / scale;
            let h = times.upper().ceil() / scale;
            ensure!(l <= g.lower() && h >= g.upper());
            println!(
                "{m},{seed},{},{},{l:.digits$},{h:.digits$}",
                g.lower(),
                g.upper()
            );
        }
    }
    Ok(())
}
