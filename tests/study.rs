//! End-to-end tests, requiring no participant data.
use std::process::Command;

fn run(bin: &str, args: &[&str]) -> Vec<u8> {
    let out = Command::new(bin)
        .env("RAYON_NUM_THREADS", "1")
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}
#[test]
fn archived_controls_and_all_grids() {
    run(env!("CARGO_BIN_EXE_check"), &[]);
    assert_eq!(
        run(env!("CARGO_BIN_EXE_tables"), &[]),
        include_bytes!("../evidence/shortfalls.csv")
    );
}
#[test]
fn refit_both_models() {
    let tmp = tempfile::tempdir().unwrap();
    let names = ["one", "two"].map(|s| tmp.path().join(s));
    for (p, bin) in names
        .iter()
        .zip([env!("CARGO_BIN_EXE_one"), env!("CARGO_BIN_EXE_two")])
    {
        std::fs::write(p, run(bin, &[])).unwrap();
    }
    run(
        env!("CARGO_BIN_EXE_check"),
        &names.each_ref().map(|p| p.to_str().unwrap()),
    );
}
#[test]
fn reject_incomplete_input() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg("data")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    assert!(!child.wait().unwrap().success());
}
#[test]
fn validate_saved_populations() {
    use cnpo_certification_study::law;
    use pmcore::prelude::*;
    use serde_json::{json, Value};
    let ph: Value = serde_json::from_str(include_str!("../phenobarbital.json")).unwrap();
    let rem: Value = serde_json::from_str(include_str!("../populations.json")).unwrap();
    let d = ParameterSpace::bounded()
        .add("ke", 0.0005, 0.025)
        .add("v", 0.4, 2.5);
    let r = ParameterSpace::bounded()
        .add("vol", 1., 30.)
        .add("slow", 0.001, 0.06)
        .add("midstep", 0.015, 0.35)
        .add("faststep", 0.2, 4.0)
        .add("fastshare", 0.05, 0.95)
        .add("midshare", 0.03, 0.98);
    for (p, domain, counts) in [
        (&ph, &d, [15, 19, 19, 19]),
        (&rem["sparse"], &r, [4, 22, 10, 13]),
        (&rem["full"], &r, [65, 62, 63, 65]),
    ] {
        for (name, k) in ["lower", "npag42", "npag123", "npag456"].iter().zip(counts) {
            assert_eq!(law(&p[*name], domain).unwrap().0.nspp(), k);
        }
    }
    for (panel, domain) in [(&ph["references"], &d), (&rem["chart_inputs"], &r)] {
        let v = panel.as_array().unwrap();
        assert_eq!(v.len(), 18);
        for pop in v {
            law(pop, domain).unwrap();
        }
    }
    law(&ph["budget"], &d).unwrap();
    assert!(law(&json!([[[0.03, 1.0], 1.0]]), &d).is_err());
    assert!(law(&json!([[[0.01, 1.0], 0.2]]), &d).is_err());
    assert!(law(&json!([[[0.01, 1.0], -1.0], [[0.01, 1.0], 2.0]]), &d).is_err());
}

#[test]
fn reject_incomplete_neonatal_input() {
    let out = Command::new(env!("CARGO_BIN_EXE_phenobarbital"))
        .arg("data")
        .output()
        .unwrap();
    assert!(!out.status.success());
}

#[test]
fn reject_swapped_neonatal_fits() {
    use cnpo_certification_study::shortfalls;
    use serde_json::{json, Value};
    let mut scores = json!({"lower":[-426.3729915869864,-426.37299158697687]});
    for line in include_str!("../evidence/grids.jsonl").lines() {
        let r: Value = serde_json::from_str(line).unwrap();
        if r["model"] == "pheno" {
            scores[format!("npag{}", r["seed"])] = r["score"].clone();
        }
    }
    shortfalls("pheno", &scores, None).unwrap();
    scores["npag42"] = scores["npag456"].clone();
    assert!(shortfalls("pheno", &scores, None).is_err());
}
#[test]
fn infusion_known_maximum() {
    let output = run(env!("CARGO_BIN_EXE_infusion"), &[]);
    let parse = |s: &str| {
        s.lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .collect::<Vec<_>>()
    };
    let current = parse(std::str::from_utf8(&output).unwrap());
    let archived = parse(include_str!("../evidence/infusion.jsonl"));
    assert_eq!(current.len(), 4);
    assert_eq!(archived.len(), 4);
    for (new, old) in current.iter().zip(&archived) {
        for k in ["method", "bands", "pairs", "open", "unresolved", "stop"] {
            assert_eq!(new[k], old[k]);
        }
        if new["upper"].is_number() {
            assert!(
                (new["upper"].as_f64().unwrap() - old["upper"].as_f64().unwrap()).abs() < 1e-10
            );
        } else {
            assert_eq!(new["reference"], old["reference"]);
        }
    }
}

#[test]
fn clinical_replays_match_reported_shortfalls() {
    use serde_json::Value;
    let laws: Value =
        serde_json::from_str(include_str!("../evidence/clinical-measures.json")).unwrap();
    let designs: Value = serde_json::from_str(include_str!("../evidence/designs.json")).unwrap();
    for (name, file) in [
        (
            "phenytoin",
            include_str!("../evidence/phenytoin-check.jsonl"),
        ),
        ("warfarin", include_str!("../evidence/warfarin-check.jsonl")),
    ] {
        let lines: Vec<Value> = file
            .lines()
            .map(|r| serde_json::from_str(r).unwrap())
            .collect();
        let data = &lines[0]["computed"];
        let interval = &laws[name]["interval"];
        assert!(
            data["lower"][0].as_f64() <= interval[1].as_f64()
                && data["lower"][1].as_f64() >= interval[0].as_f64()
        );
        let u = laws[name]["upper"].as_f64().unwrap();
        if name == "phenytoin" {
            assert!((u - lines[1]["computed_upper"].as_f64().unwrap()).abs() < 1e-8);
        } else {
            let b: Value =
                serde_json::from_str(include_str!("../evidence/warfarin-bound.json")).unwrap();
            assert_eq!(b["objective_sha256"], designs[name]["objective"]);
            assert_eq!(b["upper"].as_f64().unwrap(), u);
        }
        let mut count = 0;
        for entry in
            csv::Reader::from_reader(&include_bytes!("../evidence/shortfalls.csv")[..]).records()
        {
            let row = entry.unwrap();
            if &row[0] != name {
                continue;
            }
            let seed = &row[1];
            let checked = lines.iter().find(|r| r["seed"] == seed).unwrap();
            assert_eq!(checked["upper_recomputed"], name == "phenytoin");
            assert!(row[4].parse::<f64>().unwrap() <= checked["shortfall"][0].as_f64().unwrap());
            assert!(row[5].parse::<f64>().unwrap() >= checked["shortfall"][1].as_f64().unwrap());
            let g: Value = include_str!("../evidence/grids.jsonl")
                .lines()
                .map(|x| serde_json::from_str::<Value>(x).unwrap())
                .find(|x| x["model"] == name && x["seed"] == seed.parse::<u64>().unwrap())
                .unwrap();
            let key = format!("npag{seed}");
            assert_eq!(data[&key], g["score"]);
            assert_eq!(
                laws[name][&key].as_array().unwrap().len(),
                g["K"].as_u64().unwrap() as usize
            );
            count += 1;
        }
        assert_eq!(count, 3);
    }
}
