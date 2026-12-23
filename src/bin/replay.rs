//! Reconstruct the two remifentanil schedules. The only external input is the
//! untransformed five-column CSV from nlme. All analysis is done here and in PMcore.
use anyhow::{bail, ensure, Context, Result};
use pharmsol::regions::{rounding_supported, Interval};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, io::Write, path::Path, process::Command, time::Instant};

const HASHES: [&str; 3] = [
    "54fc0e671ac08f7183281b819ac5edb02ebd22659c16effba3f700e84f311b88",
    "f4313de30e01e8622ade9f715137b0bc7a3f2030d893cca77b80ae9ea000b12e",
    "54eb68ce5c207910d3300c4a50b4f7f64afdaaa119fe329a377da5d6fe0b9c42",
];
const OFFSETS: [f64; 2] = [-421.08985145153275, -4438.839499392612];
#[derive(Clone, Copy)]
struct Reading {
    t: f64,
    rate: f64,
    amount: f64,
    conc: Option<f64>,
}
type Data = BTreeMap<usize, Vec<Reading>>;
fn read() -> Result<Data> {
    let mut input = csv::Reader::from_reader(std::io::stdin().lock());
    ensure!(
        input
            .headers()?
            .iter()
            .eq(["ID", "Time", "Rate", "Amt", "conc"]),
        "Expected ID,Time,Rate,Amt,conc"
    );
    let mut records = Data::new();
    for row in input.records() {
        let r = row?;
        let y = if &r[4] == "NA" {
            None
        } else {
            Some(r[4].parse()?)
        };
        records.entry(r[0].parse()?).or_default().push(Reading {
            t: r[1].parse()?,
            rate: r[2].parse()?,
            amount: r[3].parse()?,
            conc: y,
        });
    }
    ensure!(records.len() == 65 && records.values().map(Vec::len).sum::<usize>() == 2107);
    for rows in records.values_mut() {
        rows.sort_by(|a, b| a.t.total_cmp(&b.t));
        ensure!(rows[0].t == 0. && rows[0].rate > 0. && rows.last().unwrap().amount == 0.);
        ensure!(rows.windows(2).all(|p| p[1].t > p[0].t
            && p[1].rate <= p[0].rate
            && ((p[1].t - p[0].t) * p[0].rate - p[0].amount).abs() < 1e-8));
        ensure!(rows.iter().all(|r| (r.rate == 0. || r.rate == rows[0].rate)
            && r.conc.is_none_or(|y| y > 0. && r.t > 0.)));
    }
    Ok(records)
}
fn prepare(data: &Data, mode: usize, path: &Path) -> Result<()> {
    let mut buf = b"ID,EVID,TIME,DUR,DOSE,ADDL,II,INPUT,OUT,OUTEQ,INFUSIONDURATION\r\n".to_vec();
    let mut offset = Interval::point(0.);
    let mut n = 0;
    for (ix, (id, rows)) in data.iter().enumerate() {
        let duration = rows.iter().find(|r| r.rate == 0.).context("no stop")?.t;
        let rate = rows[0].rate;
        let name = if mode == 0 {
            id.to_string()
        } else {
            format!("P{:04}", ix + 1)
        };
        let mut obs: Vec<_> = rows.iter().filter(|r| r.conc.is_some()).collect();
        if mode < 2 {
            let nearest = |during: bool, target: f64| -> Result<&Reading> {
                obs.iter()
                    .copied()
                    .filter(|r| (r.t <= duration) == during)
                    .min_by(|a, b| {
                        (a.t - target)
                            .abs()
                            .total_cmp(&(b.t - target).abs())
                            .then(a.t.total_cmp(&b.t))
                    })
                    .context("no matching observation")
            };
            obs = vec![nearest(true, 2.)?, nearest(false, duration + 6.)?];
        }
        for r in obs {
            let y = r.conc.unwrap();
            let x = y / rate;
            let log = x.ln();
            ensure!(
                Interval::point(x).ln().contains(log),
                "logarithm outside interval"
            );
            offset = offset - Interval::point(y).ln();
            write!(
                &mut buf,
                "{name},0,{},.,.,.,.,.,{},logratio,{duration}\r\n",
                r.t,
                ryu::Buffer::new().format_finite(log)
            )?;
            n += 1;
        }
    }
    ensure!(n == if mode < 2 { 130 } else { 1992 });
    ensure!(offset.contains(OFFSETS[usize::from(mode == 2)]), "Jacobian");
    let hash = format!("{:x}", Sha256::digest(&buf));
    ensure!(
        hash == HASHES[mode],
        "input fingerprint differs for schedule {mode}: {hash}"
    );
    std::fs::write(path, buf)?;
    Ok(())
}
fn call(name: &str, args: &[&str], path: &Path) -> Result<Value> {
    let bin =
        std::env::current_exe()?.with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    let t = Instant::now();
    let result = Command::new(bin)
        .env("RAYON_NUM_THREADS", "4")
        .env_remove("JOINT_BOX_LIMIT")
        .env_remove("LOCAL_REFERENCE")
        .args(args)
        .arg(path)
        .output()?;
    ensure!(
        result.status.success(),
        "{} failed: {}",
        name,
        String::from_utf8_lossy(&result.stderr)
    );
    eprintln!(
        "{} {} elapsed {:.3} s",
        name,
        args.join(" "),
        t.elapsed().as_secs_f64()
    );
    Ok(serde_json::from_slice(&result.stdout)?)
}
fn main() -> Result<()> {
    ensure!(rounding_supported());
    let mode = std::env::args().nth(1).unwrap_or_else(|| "scores".into());
    if ![
        "data",
        "scores",
        "weights",
        "shortfalls",
        "joint",
        "chart",
        "cone",
        "cross",
        "all",
    ]
    .contains(&mode.as_str())
    {
        bail!("Expected data, scores, weights, shortfalls, joint, chart, cone, cross or all")
    }
    let data = read()?;
    let tmp = tempfile::tempdir()?;
    let files = ["original", "sparse", "full"].map(|s| tmp.path().join(format!("{s}.csv")));
    for (i, p) in files.iter().enumerate() {
        prepare(&data, i, p)?;
    }
    eprintln!("Verified all three PMcore input files and the two Jacobian offsets.");
    if mode == "data" {
        return Ok(());
    }
    let archive: Vec<Value> = serde_json::from_str(include_str!("../../expected.json"))?;
    if mode == "weights" || mode == "all" || mode == "scores" {
        let v = call("weights", &[], &files[1])?;
        ensure!(
            v == serde_json::from_str::<Value>(include_str!("../../weights.json"))?,
            "weight check differs"
        );
        println!("{v}");
    }
    let shortfalls =
        |e: &Value| e["mode"] == "chart" || (e["mode"] == "cone" && e["schedule"] == "full");
    let mut fitted = BTreeMap::new();
    let mut upper = BTreeMap::new();
    for e in archive.iter().filter(|e| {
        mode == "all"
            || e["mode"] == mode
            || (mode == "shortfalls" && (e["mode"] == "scores" || shortfalls(e)))
    }) {
        let s = e["schedule"].as_str().unwrap();
        let m = e["mode"].as_str().unwrap();
        let idx = if m == "chart" {
            0
        } else if s == "sparse" {
            1
        } else {
            2
        };
        let v = call("remi", &[s, m], &files[idx])?;
        for (k, x) in v.as_object().unwrap() {
            ensure!(x == &e[k], "disagreement at {s} {m} {k}");
        }
        ensure!(v["mode"] == m && v["schedule"] == s);
        if m == "scores" {
            fitted.insert(s, v);
            continue;
        }
        let scores = archive
            .iter()
            .find(|r| r["schedule"] == s && r["mode"] == "scores")
            .context("missing lower endpoint")?;
        let lower = Interval::point(scores["lower"][0].as_f64().context("missing score")?);
        let shift = Interval::point(OFFSETS[usize::from(s == "full")]);
        let ceiling = v["upper"]
            .as_f64()
            .map(|u| (Interval::point(u) + shift).upper());
        if shortfalls(e) {
            upper.insert(s, ceiling.context("missing upper bound")?);
        }
        println!(
            "{}",
            json!({"computed":v,"LL_lower":(lower+shift).lower(),"LL_upper":ceiling})
        );
    }
    if matches!(mode.as_str(), "scores" | "shortfalls" | "all") {
        for (s, key) in [("sparse", "remisparse"), ("full", "remi")] {
            let u = if mode == "scores" {
                None
            } else {
                Some(*upper.get(s).context("missing upper endpoint")?)
            };
            println!(
                "{}",
                cnpo_certification_study::shortfalls(
                    key,
                    fitted.get(s).context("missing scores")?,
                    u
                )?
            );
        }
    }
    Ok(())
}
