//! Choosing a dual reference for a shared-parameter relaxation.
//!
//! All computations in this module (including guessed attenuation profiles)
//! are heuristic. The reference is free in the AM-GM inequality. The only
//! certified step is to bound the continuous price on every original bin
//! with a common reference, using the *proved* loss envelopes.
use super::{ensure, log_sum, weights, Conflict, Mat, Result, Trial};
mod faces;
pub(super) use faces::{coupled, proposals};

pub(super) struct Reference {
    pub s: Vec<f64>,
    pub anchors: Vec<Vec<Vec<f64>>>,
}

struct Column {
    // One projected site in one bin, with an optional loss profile.
    bin: usize,
    site: usize,
    logits: Vec<f64>,
}

fn correct(sites: &[Trial], m: usize, cols: &[Column]) -> Result<Reference> {
    let n = cols[0].logits.len();
    let scale = (0..n)
        .map(|i| {
            cols.iter()
                .map(|z| z.logits[i])
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect::<Vec<_>>();
    ensure!(
        scale.iter().all(|v| v.is_finite()),
        "invalid projected trial"
    );
    let a = Mat::from_fn(n, cols.len(), |i, j| (cols[j].logits[i] - scale[i]).exp());
    let solution = weights::solve(&a, &vec![0.; cols.len()], 1e-8)?;
    let active = solution
        .mass
        .iter()
        .enumerate()
        .filter(|(_, w)| **w > 0.)
        .map(|(j, &w)| (&cols[j], w.ln()))
        .collect::<Vec<_>>();
    let s = (0..n)
        .map(|i| log_sum(active.iter().map(|&(z, w)| z.logits[i] + w)))
        .collect::<Vec<_>>();
    ensure!(
        s.iter().all(|v| v.is_finite()),
        "invalid projected reference"
    );
    let mut anchors = vec![vec![]; m];
    for (col, _) in active {
        let v = &sites[col.site].x;
        if !anchors[col.bin].contains(v) {
            anchors[col.bin].push(v.clone());
        }
    }
    Ok(Reference { s, anchors })
}

fn sample_price(col: &Column, s: &[f64], cap: Option<&Conflict>) -> f64 {
    let mx = col
        .logits
        .iter()
        .zip(s)
        .map(|(a, b)| a - b)
        .fold(f64::NEG_INFINITY, f64::max);
    if !mx.is_finite() {
        return f64::INFINITY;
    }
    let v = col
        .logits
        .iter()
        .zip(s)
        .map(|(a, b)| (a - b - mx).exp())
        .collect::<Vec<_>>();
    mx + cap
        .and_then(|c| c.cap(&v))
        .unwrap_or_else(|| v.iter().sum::<f64>())
        .ln()
}

fn objective(cols: &[Column], s: &[f64], caps: &[Option<Conflict>]) -> f64 {
    let n = s.len() as f64;
    let mx = cols
        .iter()
        .map(|z| sample_price(z, s, caps[z.bin].as_ref()))
        .fold(f64::NEG_INFINITY, f64::max);
    s.iter().sum::<f64>() + n * (mx - n.ln())
}

// Give one row priority then assign the smallest remaining loss compatible
// with all earlier rows. These vectors may be unrealizable by the ODE.
// Solving the finite problem only chooses a promising s.
fn profiles(cols: &[Column], s: &[f64], caps: &[Option<Conflict>], out: &mut Vec<Column>) {
    let n = s.len();
    for col in cols {
        let Some(c) = caps[col.bin].as_ref() else {
            if !out.iter().any(|z| z.site == col.site && z.bin == col.bin) {
                out.push(Column {
                    bin: col.bin,
                    site: col.site,
                    logits: col.logits.clone(),
                });
            }
            continue;
        };
        let scores = col
            .logits
            .iter()
            .zip(s)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        let mut order = (0..n).collect::<Vec<_>>();
        order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
        let first = out.len();
        for p in 0..n.min(6) {
            if p > 0 && scores[order[p]] < scores[order[0]] - 16. {
                break;
            }
            order[..=p].rotate_right(1);
            for d in c.trial_losses(&order, &scores) {
                let a = d
                    .into_iter()
                    .zip(&col.logits)
                    .map(|(t, &v)| v - t)
                    .collect::<Vec<_>>();
                if !out[first..].iter().any(|z| z.logits == a) {
                    out.push(Column {
                        bin: col.bin,
                        site: col.site,
                        logits: a,
                    });
                }
            }
            order[..=p].rotate_left(1);
        }
    }
}

// A trial contact is an optimistic population column for the finite
// *dual* problem. Retain the per-patient shape of an active constraint,
// even when no feasible support realizes it simultaneously. This is
// the same separation principle used for the physical support search,
// applied only to the selection of a common reference.
fn contacts(cols: &[Column], s: &[f64], caps: &[Option<Conflict>], out: &mut Vec<Column>) -> usize {
    let base = (s.len() as f64).ln();
    let before = out.len();
    let mut candidates = vec![];
    for col in cols {
        let Some(c) = caps[col.bin].as_ref() else {
            continue;
        };
        let peak = col
            .logits
            .iter()
            .zip(s)
            .map(|(x, q)| x - q)
            .fold(f64::NEG_INFINITY, f64::max);
        if !peak.is_finite() || peak < -0.5 {
            continue;
        }
        let v = col
            .logits
            .iter()
            .zip(s)
            .map(|(x, q)| (x - q - peak).exp())
            .collect::<Vec<_>>();
        let Some(profile) = c.trial_profile(&v) else {
            continue;
        };
        let price = peak + v.iter().zip(&profile).map(|(t, r)| t * r).sum::<f64>().ln();
        if price < base - 0.2 || !price.is_finite() {
            continue;
        }
        let logits = col
            .logits
            .iter()
            .zip(profile)
            .map(|(x, r)| x + r.max(1e-300).ln())
            .collect::<Vec<_>>();
        if out.iter().any(|a| {
            a.bin == col.bin
                && a.site == col.site
                && a.logits
                    .iter()
                    .zip(&logits)
                    .all(|(x, y)| (x - y).abs() < 1e-8)
        }) {
            continue;
        }
        candidates.push((
            price,
            Column {
                bin: col.bin,
                site: col.site,
                logits,
            },
        ));
    }
    candidates.sort_by(|x, y| y.0.total_cmp(&x.0));
    out.extend(candidates.into_iter().take(6 * s.len()).map(|(_, x)| x));
    out.len() - before
}

pub(super) fn dual(
    sites: &[Trial],
    offsets: &[Vec<f64>],
    caps: &[Option<Conflict>],
) -> Result<Reference> {
    let mut cols = Vec::new();
    for (bin, off) in offsets.iter().enumerate() {
        for (site, x) in sites.iter().enumerate() {
            if !x.in_cell[bin] {
                continue;
            }
            let logits = x.ll.iter().zip(off).map(|(l, g)| l - g).collect::<Vec<_>>();
            cols.push(Column { bin, site, logits });
        }
    }
    let mut best = correct(sites, offsets.len(), &cols)?;
    if !caps.iter().any(Option::is_some)
        || cols
            .len()
            .saturating_mul(best.s.len().saturating_mul(best.s.len()))
            > 4_000_000
    {
        return Ok(best);
    }
    let mut obj = objective(&cols, &best.s, caps);
    let mut trial = Vec::new();
    for _ in 0..3 {
        profiles(&cols, &best.s, caps, &mut trial);
        let Ok(next) = correct(sites, offsets.len(), &trial) else {
            break;
        };
        let old = best.s.clone();
        let before = obj;
        for i in 1..=8 {
            let t = i as f64 / 8.;
            let s = old
                .iter()
                .zip(&next.s)
                .map(|(&a, &b)| a + (b - a) * t)
                .collect::<Vec<_>>();
            let value = objective(&cols, &s, caps);
            if value < obj && value.is_finite() {
                obj = value;
                best.s = s;
                best.anchors.clone_from(&next.anchors);
            }
        }
        if before - obj < 1e-7 {
            break;
        }
    }
    // A compatible greedy profile can miss the worst simultaneous
    // price allowed by a relaxation. Optimize again against those
    // contacts. Keep only changes improving the full sampled objective.
    for _ in 0..6 {
        if contacts(&cols, &best.s, caps, &mut trial) == 0 {
            break;
        }
        let Ok(next) = correct(sites, offsets.len(), &trial) else {
            break;
        };
        let before = obj;
        let old = best.s.clone();
        for t in [1., 0.75, 0.5, 0.25, 0.125, 0.0625] {
            let s = old
                .iter()
                .zip(&next.s)
                .map(|(&a, &b)| a + (b - a) * t)
                .collect::<Vec<_>>();
            let value = objective(&cols, &s, caps);
            if value.is_finite() && value < obj {
                obj = value;
                best.s = s;
                best.anchors.clone_from(&next.anchors);
            }
        }
        if before - obj < 1e-8 {
            break;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incompatible_group_changes_the_best_reference() {
        // Two patients compete for the same site, a third is separate.
        // On the independent problem all log-marginals have the ratio 2:2:1.
        let sites = [
            Trial {
                in_cell: vec![true],
                x: vec![0.],
                ll: vec![0., 0., -50.],
            },
            Trial {
                in_cell: vec![true],
                x: vec![1.],
                ll: vec![-50., -50., 0.],
            },
        ];
        let offsets = [vec![0.; 3]];
        let c = Conflict::new(
            &[vec![0., 4., 0.], vec![4., 0., 0.], vec![0.; 3]],
            &offsets[0],
        );
        let a = dual(&sites, &offsets, &[None]).unwrap();
        let b = dual(&sites, &offsets, &[c]).unwrap();
        assert!((a.s[0] - a.s[2] - 2_f64.ln()).abs() < 1e-5);
        assert!((b.s[0] - b.s[2] - (-4_f64).exp().ln_1p()).abs() < 1e-5);
        assert!((b.s[0] - b.s[1]).abs() < 1e-6);
    }
}

/// Untrusted Newton starts. A dual accurate only at the supplied sites can
/// yield a poor upper even on moderately sized omitted-response problems.
/// Optimize important projected prices before paying for continuous covers.
pub(super) fn starts(
    sites: &[Trial],
    offsets: &[Vec<f64>],
    caps: &[Option<Conflict>],
    s: &[f64],
    patients: bool,
) -> Vec<(Vec<f64>, Vec<f64>)> {
    let mut starts = Vec::new();
    if patients {
        for i in 0..s.len() {
            let Some(x) = sites.iter().max_by(|a, b| a.ll[i].total_cmp(&b.ll[i])) else {
                continue;
            };
            let mut q = vec![1e6; s.len()];
            q[i] = x.ll[i];
            starts.push((x.x.clone(), q));
        }
    }
    let mut all = vec![];
    for (bin, off) in offsets.iter().enumerate() {
        for (site, x) in sites.iter().enumerate() {
            if !x.in_cell[bin] {
                continue;
            }
            let logits = x.ll.iter().zip(off).map(|(l, g)| l - g).collect::<Vec<_>>();
            all.push(Column { bin, site, logits });
        }
    }
    let mut candidates = vec![];
    profiles(&all, s, caps, &mut candidates);
    contacts(&all, s, caps, &mut candidates);
    let mut ranked = candidates
        .iter()
        .map(|z| (log_sum(z.logits.iter().zip(s).map(|(&l, &v)| l - v)), z))
        .collect::<Vec<_>>();
    ranked.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut usage = vec![0; sites.len()];
    let mut taken = 0;
    for (price, z) in ranked {
        if taken >= 48 || price < (s.len() as f64).ln() - 0.45 {
            break;
        }
        if usage[z.site] >= 3 {
            continue;
        }
        let x = &sites[z.site];
        let q = (0..s.len())
            .map(|i| s[i] + x.ll[i] - z.logits[i])
            .collect::<Vec<_>>();
        let mut duplicate = false;
        for (y, r) in &starts {
            if y != &x.x {
                continue;
            }
            let delta = (0..s.len())
                .map(|i| ((x.ll[i] - q[i] - price).exp() - (x.ll[i] - r[i] - price).exp()).abs())
                .sum::<f64>();
            if delta < 1e-3 {
                duplicate = true;
                break;
            }
        }
        if duplicate {
            continue;
        }
        starts.push((x.x.clone(), q));
        usage[z.site] += 1;
        taken += 1;
    }
    starts
}

pub(super) fn normalize(
    sites: &[Trial],
    offsets: &[Vec<f64>],
    caps: &[Option<Conflict>],
    s: &mut [f64],
) {
    let mut mx = f64::NEG_INFINITY;
    for (bin, off) in offsets.iter().enumerate() {
        for (site, x) in sites.iter().enumerate() {
            if !x.in_cell[bin] {
                continue;
            }
            let logits = x.ll.iter().zip(off).map(|(l, g)| l - g).collect::<Vec<_>>();
            let col = Column { bin, site, logits };
            mx = mx.max(sample_price(&col, s, caps[bin].as_ref()));
        }
    }
    let shift = mx - (s.len() as f64).ln();
    if shift.is_finite() && s.iter().all(|&q| (q + shift).is_finite()) {
        for q in s {
            *q += shift;
        }
    }
}
