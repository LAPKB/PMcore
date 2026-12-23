//! Curvature of the common two-scale price. At scale t >= 0 a measured
//! row contributes at most minus half the squared distance between Y and
//! t P. That square is (Y.lo - t P.hi)_+² + (t P.lo - Y.hi)_+².
//! The hinges cannot both be active. Their sum is C¹, with piecewise
//! second derivative 0, 2 P.lo² or 2 P.hi². Integrating the second
//! derivative gives the Taylor remainder also across a switch.
use super::super::gaussian;
use super::{GaussianBand, Group, I};

struct Term {
    value: I,
    slope: I,
    half: I,
}

fn term(y: I, p: I, scale: I, center: I) -> Option<Term> {
    let half = I::point(-0.5);
    let residual = y - p * scale;
    if !residual.is_valid() {
        return None;
    }
    let gaussian = |obs: I, slope: I| {
        let at = obs - slope * center;
        Term {
            value: half * at.square(),
            slope: slope * at,
            half: half * slope.square(),
        }
    };
    // Outside the overlap interval the nearest two endpoints are fixed.
    let (lo, hi) = (I::point(p.lower()), I::point(p.upper()));
    if residual.lower() >= 0. {
        let obs = I::point(y.lower());
        return Some(gaussian(obs, hi));
    }
    if residual.upper() <= 0. {
        let obs = I::point(y.upper());
        return Some(gaussian(obs, lo));
    }
    // At a nearly point-valued reading, a tiny interval around its zero
    // residual could erase the entire curvature of the distance envelope.
    // Use the family of actual Gaussian quadratics instead. For each
    // fixed realization of (y,p) its three coefficients are enclosed.
    let width = |r: I| r.upper() - r.lower();
    if width(y - p * center) <= 1e-6 * width(residual) {
        return Some(gaussian(y, p));
    }
    let positive = |a: I| I::new(a.lower().max(0.), a.upper().max(0.));
    // Because the center and scale are nonnegative, the two endpoints
    // of Y - tP use exactly the two slopes P.hi and P.lo. Recompute
    // them as directed points before deciding which branch holds.
    let left = I::point(y.lower()) - hi * scale;
    let right = lo * scale - I::point(y.upper());
    let a = I::point(y.lower()) - hi * center;
    let b = lo * center - I::point(y.upper());
    if [left, right, a, b].iter().any(|r| !r.is_valid()) {
        return None;
    }
    let (a, b) = (positive(a), positive(b));
    let curvature = if left.upper() <= 0. && right.upper() <= 0. {
        I::ZERO
    } else {
        I::new(0., p.square().upper())
    };
    Some(Term {
        value: half * (a.square() + b.square()),
        slope: hi * a - lo * b,
        half: half * curvature,
    })
}

// Newton steps only propose the expansion center. A nonconcave or
// degenerate trial uses diagonal weighted least squares. Every accepted
// center is checked against the rectangle before enclosure.
fn anchor(group: &Group, rows: &[GaussianBand], q: &[I], x: I, y: I, ratio: I) -> [f64; 2] {
    let project = |s: f64, v: f64| {
        v.max(s * ratio.lower())
            .min(s * ratio.upper())
            .clamp(y.lower(), y.upper())
    };
    let mut at = [x.midpoint(), project(x.midpoint(), y.midpoint())];
    for _ in 0..4 {
        let mut g = [0.; 2];
        let mut precision = [0.; 2];
        let mut h = [0.; 3];
        for ((r, reference), mask) in rows.iter().zip(q).zip(&group.mask) {
            let mut l = r.normalization.upper() - reference.lower();
            let mut slope = [0.; 2];
            let mut k = [0.; 2];
            for (&(obs, p), &second) in r.readings.iter().zip(mask) {
                let i = usize::from(second);
                let below = obs.lower() - at[i] * p.upper();
                let above = obs.upper() - at[i] * p.lower();
                let (d, a) = if below > 0. {
                    (below, p.upper())
                } else if above < 0. {
                    (above, p.lower())
                } else {
                    continue;
                };
                l -= 0.5 * d * d;
                slope[i] += d * a;
                k[i] += a * a;
            }
            let w = l.exp();
            for i in 0..2 {
                g[i] += w * slope[i];
                precision[i] += w * k[i];
                h[2 * i] += w * (k[i] - slope[i] * slope[i]);
            }
            h[1] -= w * slope[0] * slope[1];
        }
        let [mut a, mut b, mut c] = h;
        if !(a > 0. && c > 0. && a * c > b * b) {
            [a, c] = precision;
            b = 0.;
        }
        let det = a * c - b * b;
        let step = |i: usize, n: f64| {
            if det > 0. {
                n / det
            } else if precision[i] > 0. {
                g[i] / precision[i]
            } else {
                0.
            }
        };
        let mut s = at[0] + step(0, c * g[0] - b * g[1]);
        let v = at[1] + step(1, a * g[1] - b * g[0]);
        if !(s.is_finite() && v.is_finite()) {
            break;
        }
        s = s.clamp(x.lower(), x.upper());
        let edge = (v / s).clamp(ratio.lower(), ratio.upper());
        if v < ratio.lower() * s || v > ratio.upper() * s {
            // Optimize the same trial along v = edge * s.
            let k = a + edge * (2. * b + edge * c);
            if k > 0. {
                let d = g[0] + edge * g[1] - (b + edge * c) * (edge * at[0] - at[1]);
                let trial = at[0] + d / k;
                if trial.is_finite() {
                    s = trial.clamp(x.lower(), x.upper());
                }
            }
        }
        let next = [s, project(s, v)];
        if next == at {
            break;
        }
        at = next;
    }
    at
}

// Maximize g z + c z² on one interval. For c<0 a tangent at any
// finite trial is a global upper. Otherwise an endpoint maximizes it.
fn line(g: I, c: I, z: I) -> Option<I> {
    if !g.is_valid() || !c.is_valid() || !z.is_valid() {
        return None;
    }
    let h = I::point(c.upper());
    let bound = if c.upper() < 0. {
        let t = I::point((-0.5 * g.midpoint() / c.upper()).clamp(z.lower(), z.upper()));
        (g + I::point(2.) * h * t) * z - h * t.square()
    } else {
        let at = |x: I| x * (g + h * x);
        at(I::point(z.lower())).hull(at(I::point(z.upper())))
    };
    bound.is_valid().then_some(bound)
}

// For any positive k, 2 B u v <= |B| (k u² + v²/k). For a strictly
// negative quadratic choose k near sqrt(A/C) to retain both signs.
// Trial multipliers add a nonnegative wedge slack before maximizing.
fn maximize(base: I, g: [I; 2], c: [I; 3], d: [I; 2], center: [I; 2], ratio: I) -> Option<f64> {
    if !base.is_valid() || g.iter().chain(&c).chain(&d).any(|x| !x.is_valid()) {
        return None;
    }
    let [a, b, z] = c;
    let [x, y] = d;
    let candidate = if a.upper() < 0. && z.upper() < 0. {
        (a.upper() / z.upper()).sqrt()
    } else {
        y.magnitude() / x.magnitude()
    };
    let k = I::point(if candidate > 0. && candidate.is_finite() {
        candidate
    } else {
        1.
    });
    let m = I::point(b.magnitude());
    let (a, z) = if x == I::ZERO || y == I::ZERO {
        (a, z)
    } else {
        (a + m * k, z + m / k)
    };
    let trial = |lambda: f64| -> Option<f64> {
        let edge = I::point(if lambda >= 0. {
            ratio.upper()
        } else {
            ratio.lower()
        });
        let l = I::point(lambda);
        let h = base
            + l * (edge * center[0] - center[1])
            + line(g[0] + l * edge, a, x)?
            + line(g[1] - l, z, y)?;
        h.is_valid().then_some(h.upper())
    };
    let mut best = trial(0.)?;
    if let Some(h) = trial(g[1].midpoint()) {
        best = best.min(h);
    }
    Some(best)
}

pub(super) fn upper(
    group: &Group,
    rows: &[GaussianBand],
    q: &[I],
    x: I,
    y: I,
    ratio: I,
    prices: &[f64],
) -> Option<f64> {
    let [s, v] = anchor(group, rows, q, x, y, ratio);
    if !x.contains(s)
        || !y.contains(v)
        || prices.len() != rows.len()
        || prices.iter().any(|&v| !v.is_finite() || v < 0.)
    {
        return None;
    }
    let scale = [x, y];
    let center = [I::point(s), I::point(v)];
    let delta = [x - center[0], y - center[1]];
    let mut base = I::ZERO;
    let mut g = [I::ZERO; 2];
    let mut c = [I::ZERO; 3];
    let floor = prices.iter().copied().fold(0., f64::max) * 1e-14;
    for (((r, mask), reference), &charge) in rows.iter().zip(&group.mask).zip(q).zip(prices) {
        // The cutoff selects between two proved bounds. A distant
        // patient contributes its whole independent upper as a constant.
        if charge <= floor {
            base = base + I::point(charge);
            continue;
        }
        let mut a = r.normalization - I::point(reference.lower());
        let mut b = [I::ZERO; 2];
        let mut h = [I::ZERO; 2];
        for (&(obs, p), &second) in r.readings.iter().zip(mask) {
            let i = usize::from(second);
            let t = term(obs, p, scale[i], center[i])?;
            a = a + t.value;
            b[i] = b[i] + t.slope;
            h[i] = h[i] + t.half;
        }
        let w = a.fast_exp();
        // L-L0=D·delta. The integral exponential remainder is bounded
        // by the chord of exp between L0 and L, integrated against 1-t.
        // The raw patient charge bounds exp(L) across the rectangle,
        // including the relaxed endpoint choices in the distance envelope.
        // Pick ONE upper coefficient before expanding the signed square.
        let chord = w / I::point(3.) + I::point(charge) / I::point(6.);
        if !chord.is_valid() {
            return None;
        }
        let gamma = I::point(chord.upper());
        let d = [b[0] + h[0] * delta[0], b[1] + h[1] * delta[1]];
        base = base + w;
        for i in 0..2 {
            g[i] = g[i] + w * b[i];
            c[2 * i] = c[2 * i] + w * h[i] + gamma * d[i].square();
        }
        c[1] = c[1] + gamma * d[0] * d[1];
    }
    gaussian::log_upper(maximize(base, g, c, delta, center, ratio)?)
}
