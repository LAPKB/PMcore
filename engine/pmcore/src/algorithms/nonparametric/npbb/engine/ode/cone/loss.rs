//! Minorants of the Gaussian residual loss on the concentration scale.
use super::{p, propose, table::Table, valid, verify, Row};

fn trial_limit(rows: &[&Row], t: &[f64], d: f64, floor: f64) -> f64 {
    // Maximize min(L,lower(L)) approximately. No assumption of convergence
    // enters the certificate below. Every proposed cutoff is checked anew.
    let estimate = |limit: f64| {
        let radius = (2. * limit).sqrt();
        let mut sum = floor;
        for (row, &r) in rows.iter().zip(t) {
            let v = r + d;
            let peak = 0.5 * v * v - v;
            let prec = row.inv_sd.midpoint();
            let top = radius / prec;
            let b = if v > 0. && top > 1. {
                peak.min(0.5 * top * top - v * (top - v).exp())
            } else {
                peak
            };
            sum += prec * prec * b;
        }
        sum
    };
    let mut hi = estimate(0.).max(0.);
    if !(hi > 0. && hi.is_finite()) {
        return 0.;
    }
    if estimate(hi) >= hi {
        return hi;
    }
    let mut lo = 0_f64;
    for _ in 0..28 {
        let mid = lo.midpoint(hi);
        if estimate(mid) > mid {
            lo = mid
        } else {
            hi = mid
        }
    }
    lo
}

fn log_intercept(v: super::I, top: super::I) -> Option<f64> {
    let half = p(0.5) * v.square();
    if v.upper() > 1. {
        return None;
    }
    // At u=log(z)-y the residual loss less the proposed linear
    // term, divided by precision squared, is u²/2 - v exp(u-v).
    // On u<=1 it has a minimum at v<=1. For 1<=u<=U the only
    // additional minimum can occur at U, including v=1.
    let mut b = valid(half - v)?.lower();
    if v.upper() > 0. && top.upper() > 1. {
        let end = p(0.5) * top.square() - v * (top - v).exp();
        b = b.min(valid(end)?.lower());
    }
    Some(b)
}

fn minorant(rows: &[&Row], t: &[f64], log: bool, shift: f64, floor: f64) -> Option<f64> {
    let target = if log {
        trial_limit(rows, t, shift, floor)
    } else {
        0.
    };
    let radius = valid((p(2.) * p(target)).sqrt())?;
    let mut intercepts = Vec::with_capacity(rows.len() + 1);
    intercepts.push(p(floor));
    for (row, &x) in rows.iter().zip(t) {
        // Keep the *exact real* sum t + shift. Rounding this to a single
        // float would invalidate the cancellation used for a shifted slope.
        let v = valid(p(x) + p(shift))?;
        let intercept = if log {
            p(log_intercept(v, valid(radius / row.inv_sd)?)?)
        } else {
            // Complete the square for the identity observation map.
            -p(0.5) * v.square() - p(row.observed) * v
        };
        intercepts.push(valid(row.inv_sd.square() * intercept)?);
    }
    let bound = valid(verify::sum(intercepts))?.lower();
    Some(if log { bound.min(target) } else { bound }.max(0.))
}

pub(super) fn loss(
    table: &Table,
    rows: &[&Row],
    log: bool,
    lim: usize,
    goal: f64,
) -> Option<(f64, usize)> {
    if rows.is_empty() {
        return Some((0., 0));
    }
    // Repeated rows need not increase the number of unique designs, but
    // the sampled projection would still allocate four columns per band.
    if rows.len().checked_mul(table.segments())? > 2_000_000 {
        return None;
    }
    let inputs = rows
        .iter()
        .map(|r| (r.observed, r.inv_sd.midpoint()))
        .collect::<Vec<_>>();
    let basis = table.trials(rows);

    let prior = on_region(table, rows, log, &inputs, &basis, None);
    super::region::Search {
        table,
        rows,
        log,
        inputs: &inputs,
        grid: &basis,
    }
    .refine(prior, lim, goal)
}

pub(super) fn on_region(
    table: &Table,
    rows: &[&Row],
    log: bool,
    inputs: &[(f64, f64)],
    basis: &[Vec<f64>],
    region: Option<&super::region::Region>,
) -> Option<f64> {
    let mut t = propose::project(basis, inputs, log)?;
    if t.len() != rows.len() || t.iter().any(|r| !r.is_finite()) {
        return None;
    }
    if log {
        for v in &mut t {
            *v = v.min(1.);
        }
    }
    let a = rows
        .iter()
        .zip(&t)
        .map(|(row, &v)| {
            let mut w = row.inv_sd.square();
            if log {
                w = w * (-p(row.observed) - p(v)).exp();
            }
            Some((valid(w * p(v))?, valid(w)?))
        })
        .collect::<Option<Vec<_>>>()?;
    let line = table.contrast(rows, &a, region)?;
    let raw = minorant(rows, &t, log, 0., line.floor);
    // For the identity map the adjusted gradient is a + d*w.
    // For the log map it is exp(-d)*(a + d*w). Thus the verified
    // nonnegative contrast pays no residual linear penalty.
    let adjusted = line.shift.and_then(|d| minorant(rows, &t, log, d, 0.));
    match (raw, adjusted) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn far_log_endpoint_can_beat_the_local_tangency() {
        let b = log_intercept(p(1.), p(4.)).unwrap();
        let endpoint = 8. - 3_f64.exp();
        assert!(b < -12. && b <= endpoint && b > endpoint - 1e-12);
        assert!(log_intercept(p(1.01), p(4.)).is_none());
        for v in [-4., -0.1, 0., 0.4, 1.] {
            for top in [0., 0.5, 1., 1.01, 2., 4., 8.] {
                let b = log_intercept(p(v), p(top)).unwrap();
                for i in 0..=200 {
                    let u = top - (top + 8.) * (i as f64 / 200.);
                    assert!(b <= 0.5 * u * u - v * (u - v).exp() + 1e-12);
                }
            }
        }
    }
}
