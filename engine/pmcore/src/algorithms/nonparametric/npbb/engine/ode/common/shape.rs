//! Project raw assay centers onto a union of shape cones. Numerical
//! coordinate updates propose multipliers. Only their directed quadratic
//! completion is used, including the displacement of every target.
use super::{Censor, Site, Target, I};
use pharmsol::regions::OdePulseShape;

pub(super) mod cross;

#[derive(Clone, PartialEq)]
struct Row(Vec<(usize, I)>);

fn ordered(direction: f64, a: usize, b: usize) -> Row {
    Row(vec![(a, I::point(direction)), (b, I::point(-direction))])
}

// A censoring limit is an allowed half-line. For every u in that
// half-line, t*u <= t*limit exactly in the directions below. Thus
// completing (P-u)^2/(2v), then minimizing over u, leaves the same
// one-sided residual translated by v*t. All rows mean a . P >= 0.
fn compatible(c: Censor, t: I) -> bool {
    t.is_valid()
        && match c {
            Censor::None => true,
            Censor::BLOQ => t.lower() >= 0.,
            Censor::ALOQ => t.upper() <= 0.,
        }
}
fn shift(raw: &Site, rows: &[Row]) -> Option<Site> {
    let active = rows
        .iter()
        .filter(|r| {
            r.0.iter()
                .all(|&(i, t)| compatible(raw.target[i].censor, t))
        })
        .map(|r| {
            let norm =
                r.0.iter()
                    .map(|&(i, c)| raw.target[i].variance.midpoint() * c.midpoint().powi(2))
                    .sum::<f64>();
            (r, norm)
        })
        .filter(|(_, r)| *r > 0. && r.is_finite())
        .collect::<Vec<_>>();
    let mut x = raw
        .target
        .iter()
        .map(|r| r.y.midpoint())
        .collect::<Vec<_>>();
    let mut lambda = vec![0.; active.len()];
    for _ in 0..192 {
        let mut largest = 0_f64;
        for ((r, c), l) in active.iter().zip(&mut lambda) {
            let h = r.0.iter().map(|&(i, b)| x[i] * b.midpoint()).sum::<f64>();
            let next = (*l - h / c).max(0.);
            let d = next - *l;
            if d == 0. || !d.is_finite() {
                continue;
            }
            for &(i, b) in &r.0 {
                x[i] += d * b.midpoint() * raw.target[i].variance.midpoint();
            }
            largest = largest.max(d.abs() * c.sqrt());
            *l = next;
        }
        if largest <= 1e-10 {
            break;
        }
    }
    let mut transfer = vec![I::ZERO; x.len()];
    for ((r, _), l) in active.iter().zip(lambda) {
        if l < 0. || !l.is_finite() {
            return None;
        }
        for &(i, z) in &r.0 {
            transfer[i] = transfer[i] + I::point(l) * z;
        }
    }
    let mut baseline = I::ZERO;
    let mut target = Vec::with_capacity(x.len());
    for (&r, t) in raw.target.iter().zip(transfer) {
        // Recheck the combined directed transfer, independently of
        // all floating-point updates and proposed active constraints.
        if !compatible(r.censor, t) {
            return None;
        }
        let y = r.y + r.variance * t;
        if !y.is_valid() {
            return None;
        }
        baseline = baseline - r.y * t - I::point(0.5) * r.variance * t.square();
        target.push(Target { y, ..r });
    }
    if !baseline.is_valid() {
        return None;
    }
    if baseline.lower() <= 0. {
        return Some(raw.clone());
    }
    Some(Site {
        baseline: baseline.lower(),
        target,
    })
}

fn constraints(shape: &OdePulseShape) -> Option<Vec<Row>> {
    let mut fixed = Vec::new();
    for &(k, _) in shape.decay.iter().chain(&shape.redose) {
        fixed.push(Row(vec![(k, I::ONE)]));
    }
    for t in shape.decay.windows(2) {
        fixed.push(ordered(1., t[0].0, t[1].0));
    }
    for t in shape.decay.windows(3) {
        let [(i, a), (j, b), (k, c)] = *t else {
            unreachable!()
        };
        if a < b && b < c {
            let u = I::point(b) - I::point(a);
            let v = I::point(c) - I::point(b);
            let w = u + v;
            if !w.is_valid() {
                return None;
            }
            fixed.push(Row(vec![(i, v), (j, -w), (k, u)]));
        }
    }
    Some(fixed)
}

pub(super) fn cases(raw: &[Site], shape: &OdePulseShape) -> Option<Vec<Vec<Site>>> {
    let mut rules = constraints(shape)?;
    let fixed = rules.len();
    let mut stages = Vec::new();
    let n = shape.redose.len();
    // Above this allocation budget retain the unconditional pre-dose
    // and positivity constraints. No shape is silently dropped.
    let turns = if (2..=20).contains(&n) && n * n * raw.len() * raw.first()?.target.len() <= 500_000
    {
        n
    } else {
        1
    };
    for valley in 0..turns {
        for peak in valley..turns {
            if peak == valley && valley > 0 {
                continue;
            }
            rules.truncate(fixed);
            if turns > 1 {
                for (i, pair) in shape.redose.windows(2).enumerate() {
                    let sign = if (valley..peak).contains(&i) { -1. } else { 1. };
                    rules.push(ordered(sign, pair[0].0, pair[1].0));
                }
            }
            stages.push(
                raw.iter()
                    .map(|r| shift(r, &rules))
                    .collect::<Option<Vec<_>>>()?,
            );
        }
    }
    Some(stages)
}
