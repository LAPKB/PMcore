//! Closed-form reference checks use pharmsol intervals, without a regional search.
use anyhow::{ensure, Context, Result};
use pharmsol::regions::{rounding_supported, Interval as I};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn p(x: f64) -> I {
    I::point(x)
}
fn f(x: &Value) -> Result<f64> {
    x.as_f64()
        .filter(|v| v.is_finite())
        .context("missing finite number")
}
fn records(s: &str) -> Result<Vec<Value>> {
    Ok(s.lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<_>>()?)
}
fn interval(v: &Value) -> Result<I> {
    let x = I::new(f(&v[0])?, f(&v[1])?);
    ensure!(x.is_valid());
    Ok(x)
}
fn overlaps(a: I, b: I) -> bool {
    a.is_valid() && b.is_valid() && a.lower() <= b.upper() && b.lower() <= a.upper()
}
fn kernel(d: I) -> I {
    (p(-32.) * d.square()).exp()
}
fn density(d: I) -> I {
    p(8.) * kernel(d) / (p(2.) * I::pi()).sqrt()
}

// S2 proves there is a unique positive root. Retain the last strict sign bracket
// if rounding makes the midpoint's sign indeterminate.
fn root() -> Result<I> {
    let h = p(0.25);
    let residual = |x: I| (h - x) - (h + x) * (p(-32.) * x).exp();
    let (mut lo, mut hi) = (0.24, 0.25);
    ensure!(residual(p(lo)).lower() > 0. && residual(p(hi)).upper() < 0.);
    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if mid == lo || mid == hi {
            break;
        }
        let r = residual(p(mid));
        ensure!(r.is_valid());
        if r.lower() > 0. {
            lo = mid
        } else if r.upper() < 0. {
            hi = mid
        } else {
            break;
        }
    }
    ensure!(hi - lo < 1e-14);
    Ok(I::new(lo, hi))
}
fn cells(n: usize) -> Result<f64> {
    ensure!(n.is_power_of_two() && n <= 128);
    let dx = 2. / n as f64;
    let q = (p(1.) + p(-8.).exp()) / p(2.);
    let mut bound: f64 = 0.;
    for j in 0..n {
        let a = j as f64 * dx;
        let closest = |y: f64| kernel(p(y) - p(y.clamp(a, a + dx)));
        let u = (closest(1.) + closest(1.5)) / p(2.);
        ensure!(u.is_valid());
        bound = bound.max(u.upper());
    }
    Ok((p(2.) * (p(bound) / q - p(1.))).upper())
}
fn one(rows: &[Value], best: I) -> Result<()> {
    let mut keys = BTreeSet::new();
    let mut largest: f64 = 0.;
    for r in rows {
        let s = r["scenario"].as_u64().context("missing schedule")?;
        let cens = r["mixed"].as_bool().context("censoring")?;
        let seed = r["seed"].as_u64().context("seed")?;
        let kind = r["backend"].as_str().context("backend")?;
        ensure!(s <= 2 && [42, 123, 456].contains(&seed) && ["analytical", "ode"].contains(&kind));
        ensure!(keys.insert((s, cens, seed, kind)));
        let peak = if cens { best - p(4.).ln() } else { best };
        let resp = |k: I| {
            let mut y = p(2.) * (p(-2.) * k).exp();
            if s > 0 {
                y = y + p(0.5) * (-k).exp() + ((p(-0.5) * k).exp() - (p(-1.5) * k).exp()) / k;
            }
            y
        };
        ensure!(resp(p(0.05)).lower() > 1.5 && resp(p(1.5)).upper() < 1.);
        let mut mass = p(0.);
        let mut q = [p(0.); 4];
        for a in r["rows"].as_array().context("locations")? {
            let k = f(&a[0])?;
            let w = f(&a[1])?;
            ensure!((0.05..=1.5).contains(&k) && w >= 0.);
            let x = resp(p(k));
            mass = mass + p(w);
            let z = (x - p(1.25)) * p(8.);
            for (i, c) in [
                density(x - p(1.)),
                density(x - p(1.5)),
                (-z).log_phi().exp(),
                z.log_phi().exp(),
            ]
            .iter()
            .enumerate()
            {
                q[i] = q[i] + p(w) * (*c);
            }
        }
        let ll = q[..if cens { 4 } else { 2 }]
            .iter()
            .fold(p(0.), |a, &x| a + (x / mass).ln());
        let fit = interval(&r["ll"])?;
        ensure!(
            overlaps(ll, fit),
            "one-dimensional fitted likelihood disagrees"
        );
        ensure!(fit.lower() <= peak.lower() && peak.upper() <= f(&r["upper"])?);
        let loss = (peak - fit).upper();
        ensure!(loss <= f(&r["gap"])? && f(&r["gap"])? <= 0.001);
        largest = largest.max(loss);
    }
    ensure!(keys.len() == 36 && largest < 0.000022);
    println!("36 one-parameter intervals contain their known maxima. Loss at most {largest:.12}.");
    Ok(())
}
fn two(rows: &[Value], peak: I) -> Result<()> {
    let mut index = BTreeMap::new();
    for r in rows {
        let key = (
            r["backend"].as_str().context("backend")?,
            r["seed"].as_u64().context("seed")?,
            r["box_limit"].as_u64().context("boxes")?,
        );
        ensure!(index.insert(key, r).is_none());
    }
    ensure!(index.len() == 12);
    let mut largest: f64 = 0.;
    for kind in ["explicit", "ode"] {
        for seed in [42, 123, 456] {
            let a = index.get(&(kind, seed, 31)).context("short run")?;
            let b = index.get(&(kind, seed, 65535)).context("long run")?;
            ensure!(a["support"] == b["support"] && a["fitted"] == b["fitted"]);
            ensure!(
                a["boxes"] == 31
                    && a["open"] == 28
                    && a["stop"] == "BoxLimit"
                    && b["boxes"] == 379
                    && b["stop"] == "Certified"
            );
            let support = a["support"].as_array().context("support")?;
            ensure!(support.len() == 4);
            let mut ll = p(0.);
            for x in [2., 2.5] {
                for y in [1., 1.5] {
                    let (mut total, mut mass) = (p(0.), p(0.));
                    for t in support {
                        let (v, k, w) = (f(&t[0])?, f(&t[1])?, f(&t[2])?);
                        ensure!((0.5..=1.6).contains(&v) && (0.2..=1.).contains(&k) && w > 0.);
                        let cp = |j: f64| p(4.) * (p(-j) * p(k)).exp() / p(v);
                        total = total + p(w) * density(p(x) - cp(1.)) * density(p(y) - cp(2.));
                        mass = mass + p(w);
                    }
                    ll = ll + (total / mass).ln();
                }
            }
            let fitted = interval(&a["fitted"])?;
            ensure!(
                overlaps(ll, fitted),
                "two-dimensional fitted likelihood disagrees"
            );
            largest = largest.max((peak - fitted).upper());
            for r in [a, b] {
                ensure!(fitted.lower() <= peak.lower() && peak.upper() <= f(&r["upper"])?);
                ensure!(
                    r["unbounded"] == 0 && r["cover"] == "Physical" && r["patch_limit"] == 65535
                );
                ensure!(f(&r["gap"])? >= f(&r["upper"])? - fitted.lower());
            }
            ensure!(f(&b["gap"])? < 0.000081);
        }
    }
    ensure!(largest < 3e-12);
    println!("12 two-parameter intervals contain the known maximum. Loss at most {largest:e}.");
    Ok(())
}
fn main() -> Result<()> {
    ensure!(rounding_supported());
    let u = root()?;
    let log_b = ((density(p(0.25) - u) + density(p(0.25) + u)) / p(2.)).ln();
    let peak = p(2.) * log_b;
    println!(
        "Reference intervals: {:?}, {:?}, {:?}",
        peak,
        peak - p(4.).ln(),
        p(8.) * log_b
    );
    for (n, limit) in [(64, 0.001097), (128, 0.000427)] {
        let h = cells(n)?;
        ensure!(h <= limit && h > limit - 1e-6);
        println!("{n} cells: <= {h:.10}");
    }
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.is_empty() || args.len() == 2,
        "pass both JSONL filenames or neither"
    );
    let runs = |i: usize, path: &str| -> Result<Vec<Value>> {
        let file = if args.is_empty() {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("evidence")
                .join(path)
        } else {
            Path::new(&args[i]).to_owned()
        };
        records(&std::fs::read_to_string(file)?)
    };
    one(&runs(0, "known-optimum.jsonl")?, peak)?;
    two(&runs(1, "results.jsonl")?, p(8.) * log_b)?;
    Ok(())
}
