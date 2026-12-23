//! Directed scalar kernel for repeated windows on uncensored data.
//! Store observations and predictions in units of their own SD.
//! The general band implementation remains available as a fallback.
use super::I;
use pharmsol::regions::{rounding_supported, GaussianBand};

/// Any positive x and any trial y satisfy log(x) <= y + x/exp(y) - 1.
/// A native logarithm supplies y only. Verify the inequality outwards.
pub(super) fn log_upper(x: f64) -> Option<f64> {
    if !x.is_finite() || x <= 0. {
        return None;
    }
    if x == 1. {
        return Some(0.);
    }
    let y = I::point(x.ln());
    let bound = y + (I::point(x) / y.fast_exp() - I::ONE);
    bound.is_valid().then_some(bound.upper())
}
pub(super) fn exp(x: f64) -> Option<f64> {
    let y = I::point(x).fast_exp();
    y.is_valid().then_some(y.upper())
}
// Lower-bound the loss using the nearest prediction over a nonnegative
// scale interval. Square before halving to handle subnormal residuals.
#[inline]
pub(super) fn charge(hi: f64, y: I, p: I, s: I) -> f64 {
    let (a, b) = (s.lower(), s.upper());
    let (l, h) = (p.lower(), p.upper());
    let left = (l * if l >= 0. { a } else { b }).next_down();
    let right = (h * if h >= 0. { b } else { a }).next_up();
    let d = (left - y.upper()).max(y.lower() - right).next_down();
    if d > 0. {
        let loss = ((d * d).next_down().max(0.) * 0.5).next_down().max(0.);
        (hi - loss).next_up()
    } else {
        hi
    }
}
fn independent(rows: &[GaussianBand], q: &[I], s: I) -> Option<f64> {
    let mut total = 0.;
    for (p, &u) in rows.iter().zip(q) {
        let mut hi = (p.normalization.upper() - u.lower()).next_up();
        for &(y, pred) in &p.readings {
            hi = charge(hi, y, pred, s);
        }
        total = (total + exp(hi)?).next_up();
    }
    log_upper(total)
}
/// -z²/2 <= d²/2 − d z for any finite d. Choose a residual near the
/// midpoint. Because s>=0 the sign of d determines which interval ends
/// to use across the entire window. Overlap gives the zero tangent.
#[inline]
pub(super) fn tangent(y: I, p: I, m: f64) -> Option<(f64, f64, f64)> {
    let below = y.lower() - m * p.upper();
    let above = y.upper() - m * p.lower();
    if below > 0. {
        Some((below, y.lower(), p.upper()))
    } else if above < 0. {
        Some((above, y.upper(), p.lower()))
    } else {
        None
    }
}
fn affine(rows: &[GaussianBand], q: &[I], s: I) -> Option<f64> {
    let (mut l, mut r) = (0., 0.);
    let m = s.midpoint();
    for (p, &u) in rows.iter().zip(q) {
        let mut a = (p.normalization.upper() - u.lower()).next_up();
        let mut b = 0.;
        for &(y, pred) in &p.readings {
            let Some((d, obs, x)) = tangent(y, pred, m) else {
                continue;
            };
            if !d.is_finite() {
                return None;
            }
            let delta = ((d * d).next_up() * 0.5).next_up();
            a = ((a + delta).next_up() - (d * obs).next_down()).next_up();
            b = (b + (d * x).next_up()).next_up();
        }
        let ll = exp((a + (b * s.lower()).next_up()).next_up())?;
        let rr = exp((a + (b * s.upper()).next_up()).next_up())?;
        l = (l + ll).next_up();
        r = (r + rr).next_up();
    }
    if !l.is_finite() || !r.is_finite() {
        return None;
    }
    log_upper(l.max(r))
}
pub(super) fn cap(rows: &[GaussianBand], q: &[I], s: I, goal: f64) -> Option<f64> {
    if !rounding_supported() || q.len() != rows.len() || !s.is_valid() || s.lower() <= 0. {
        return None;
    }
    let v = independent(rows, q, s)?;
    if v <= goal || v > goal + 2. || s.lower() == s.upper() {
        return Some(v);
    }
    Some(affine(rows, q, s).map_or(v, |a| a.min(v)))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_levels_overlapping_extremes_and_nonunit_errors() {
        let mut u = 193_u64;
        let mut sample = || {
            u = u.wrapping_mul(6364136223846793005).wrapping_add(1);
            (u >> 11) as f64 / ((1u64 << 53) as f64)
        };
        for _ in 0..300 {
            let mut rows = Vec::new();
            for _ in 0..5 {
                rows.push(GaussianBand {
                    normalization: I::new(-1., 0.),
                    readings: (0..3)
                        .map(|_| {
                            let y = sample() * 4. - 2.;
                            let p = sample() * 8. - 4.;
                            (I::new(y, y + sample() * 0.1), I::new(p, p + sample()))
                        })
                        .collect(),
                });
            }
            let low = sample() + 0.01;
            let s = I::new(low, low + sample());
            let q = [I::new(-2., -1.); 5];
            let h = independent(&rows, &q, s)
                .unwrap()
                .min(affine(&rows, &q, s).unwrap());
            for a in 0..=8 {
                let t = s.lower() + (s.upper() - s.lower()) * (a as f64 / 8.);
                let mut total = I::ZERO;
                for p in &rows {
                    let mut l = I::point(2.);
                    for &(y, x) in &p.readings {
                        let z = y - x * I::point(t);
                        let d = if z.contains(0.) {
                            I::ZERO
                        } else if z.lower() > 0. {
                            I::point(y.lower()) - I::point(x.upper()) * I::point(t)
                        } else {
                            I::point(y.upper()) - I::point(x.lower()) * I::point(t)
                        };
                        l = l - I::point(0.5) * d.square();
                    }
                    total = total + l.exp();
                }
                assert!(h >= total.ln().lower());
            }
        }
    }
}
