//! Lagrange upper on physical faces that are oblique in a local chart.
//! The multiplier search can be inexact or fail entirely. Only the
//! interval replay below, or the pre-existing unconstrained upper, counts.
use super::{pairs, quadratic, upper, Majorant, Slab, I};
#[cfg(test)]
mod tests;

fn dot(row: &[f64], x: &[f64]) -> f64 {
    row.iter().zip(x).map(|(a, b)| a * b).sum()
}

// For fixed other multipliers, minimize the support of the remaining
// linear term over v=m+diag(r)z, |z|<=1, plus the charge of this slab.
// The subgradient jumps by 2*r_j*|a_j| at g_j/a_j and hi-lo at zero.
fn coordinate(s: &Slab<'_>, g: &[f64], m: &[f64], r: &[f64]) -> Option<f64> {
    let mut slope = s.limits.lower() - dot(s.row, m);
    let mut changes = Vec::with_capacity(g.len() + 1);
    changes.push((0., s.limits.upper() - s.limits.lower()));
    for ((&a, &b), &width) in s.row.iter().zip(g).zip(r) {
        if a != 0. && width > 0. {
            let w = width * a.abs();
            slope -= w;
            changes.push((b / a, 2. * w));
        }
    }
    if slope >= 0. {
        return None;
    }
    changes.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    for (at, step) in changes {
        slope += step;
        if slope >= 0. {
            return at.is_finite().then_some(at);
        }
    }
    None
}

fn guess(form: &Majorant, v: &[I], slabs: &[Slab<'_>]) -> Option<Vec<f64>> {
    let mut g = form.linear.iter().map(|a| a.midpoint()).collect::<Vec<_>>();
    let m = v.iter().map(|x| x.midpoint()).collect::<Vec<_>>();
    let r = v
        .iter()
        .zip(&m)
        .map(|(x, b)| x.upper() - b)
        .collect::<Vec<_>>();
    // At a supported point keep its exact expansion center. On a
    // separated child estimate the slope at the child midpoint.
    if v.iter().any(|x| !x.contains(0.)) {
        for ((i, j), c) in pairs(v.len()).zip(&form.quadratic) {
            let a = 2. * c.midpoint();
            g[i] += a * m[j];
            if i != j {
                g[j] += a * m[i];
            }
        }
    }
    let corner = v
        .iter()
        .zip(&g)
        .map(|(x, &a)| if a > 0. { x.upper() } else { x.lower() })
        .collect::<Vec<_>>();
    if slabs.iter().all(|s| s.limits.contains(dot(s.row, &corner))) {
        return None;
    }
    let mut lambda = vec![0.; slabs.len()];
    let shift = |g: &mut [f64], s: &Slab<'_>, l: f64| {
        for (x, a) in g.iter_mut().zip(s.row) {
            *x -= l * a;
        }
    };
    // The chart rows are triangular in pivot order. Solve for a joint
    // cancellation before doing coordinate sweeps: two active faces
    // can be useful together even when neither helps by itself.
    if slabs.len() > 1 {
        for (s, l) in slabs.iter().zip(&mut lambda) {
            *l = g[s.pivot] / s.row[s.pivot];
            shift(&mut g, s, *l);
        }
    }
    for _ in 0..if slabs.len() == 1 { 1 } else { 3 } {
        let mut changed = false;
        for (s, l) in slabs.iter().zip(&mut lambda).rev() {
            shift(&mut g, s, -*l);
            let next = coordinate(s, &g, &m, &r).unwrap_or(*l);
            changed |= next != *l;
            *l = next;
            shift(&mut g, s, *l);
        }
        if !changed {
            break;
        }
    }
    lambda.iter().any(|&l| l != 0.).then_some(lambda)
}

// lo <= a.v <= hi implies l*(edge-a.v) >= 0 for any real l, taking
// edge=hi when l>=0, edge=lo otherwise. Add all such slacks *before*
// maximizing, so one displacement has to respect their joint effect.
fn replay(form: &Majorant, v: &[I], slabs: &[Slab<'_>], lambda: &[f64], goal: f64) -> Option<f64> {
    let mut base = form.base;
    let mut linear = form.linear.clone();
    for (s, &l) in slabs.iter().zip(lambda) {
        if l == 0. {
            continue;
        }
        if !l.is_finite() || !s.limits.is_valid() || s.row.len() != v.len() {
            return None;
        }
        let edge = if l > 0. {
            s.limits.upper()
        } else {
            s.limits.lower()
        };
        let weight = I::point(l);
        base = base + weight * I::point(edge);
        for (g, &a) in linear.iter_mut().zip(s.row) {
            if a != 0. {
                *g = *g - weight * I::point(a);
            }
        }
    }
    if !base.is_valid() || linear.iter().any(|x| !x.is_valid()) {
        return None;
    }
    // Avoid repeating the signed orthant search in low dimensions, or
    // any cubic relaxation if a separable upper already clears the goal.
    let quick = quadratic::maximum(&linear, &form.quadratic, v, false)
        .and_then(|h| upper(base + I::point(h)));
    if v.len() <= 4 || quick.is_some_and(|h| h <= goal) {
        return quick;
    }
    let h = quadratic::joint(&linear, &form.quadratic, v)?;
    upper(base + I::point(h))
}

pub(super) fn cap(form: &Majorant, v: &[I], slabs: &[Slab<'_>], goal: f64) -> Option<f64> {
    let lambda = guess(form, v, slabs)?;
    replay(form, v, slabs, &lambda, goal)
}

// A point in the *unrestricted* displacement box is enough to prove
// that maximizing the unshifted majorant cannot improve a known upper.
// Such a point need not satisfy the physical constraints. Its value
// is never used as a lower on the true price, or as a proposal.
fn dominated(form: &Majorant, v: &[I], incumbent: f64) -> bool {
    if !incumbent.is_finite() || v.iter().any(|x| !x.contains(0.)) {
        return false;
    }
    if form.base.lower() >= incumbent {
        return true;
    }
    let mut k = 0;
    for (i, &x) in v.iter().enumerate() {
        let g = form.linear[i];
        let c = form.quadratic[k];
        k += v.len() - i;
        let t = if c.midpoint() < 0. {
            (-0.5 * g.midpoint() / c.midpoint()).clamp(x.lower(), x.upper())
        } else if g.midpoint() >= 0. {
            x.upper()
        } else {
            x.lower()
        };
        let u = I::point(t);
        let value = form.base + u * (g + c * u);
        if x.contains(t) && value.is_valid() && value.lower() >= incumbent {
            return true;
        }
    }
    false
}

pub(super) fn combine(
    forms: [&Majorant; 2],
    v: &[I],
    slabs: &[Slab<'_>],
    goal: f64,
    independent: Option<f64>,
) -> Option<f64> {
    let mut best = independent.unwrap_or(f64::INFINITY);
    for form in forms {
        if best > goal {
            if let Some(h) = cap(form, v, slabs, goal) {
                if h > 0. {
                    best = best.min(h);
                }
            }
        }
        if !dominated(form, v, best) {
            if let Some(h) = form.cap(v, None) {
                best = best.min(h);
            }
        }
    }
    (best.is_finite() && best > 0.).then_some(best)
}
