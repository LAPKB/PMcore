//! Under the recognized removal law, X² has nonpositive third
//! derivative before redose. During the terminal decline when k>=B,
//! this derivative can change sign only from positive to negative.
//!
//! With V=−X', F=X'', P=a+B+g', H=Bg+adX, c=−g'', r=V/X,
//! K=(k−B)U and A=3rF−F', the pre-dose comparison follows from
//!   A'+(P+F/V)A = P F²/V + (2cV+3r²)F
//!                  + V²(3H'/X−Bc) + V³(3c/X−g''') >= 0.
//! Saturating terms give X c <= 2g' and X g''' <= 3c. The
//! nonnegative initial A follows from F >= (a+g')V at cessation.
//! With K>=0 add kK(k+3r−F/V), nonnegative whenever A<=0 and F>=0.
//! While F<=0 one has F'>=0. Thus a positive A cannot turn negative.
use super::super::{compatible, Censor, OdePulseShape, Row, Site, Target, I};

pub(super) fn third(t: &[(usize, f64)], sign: f64) -> Option<Row> {
    if t.len() != 4 {
        return None;
    }
    let mut row = vec![];
    for &(k, x) in t {
        let mut v = I::point(sign);
        for &(j, y) in t {
            if k != j {
                v = v / (I::point(x) - I::point(y));
            }
        }
        if !v.is_valid() {
            return None;
        }
        row.push((k, v));
    }
    Some(Row(row))
}

pub(super) fn required(shape: &OdePulseShape) -> Vec<Row> {
    shape
        .decay
        .windows(4)
        .filter_map(|z| third(z, -1.))
        .collect()
}

// For inequalities R x >= 0 and S x² >= 0 (componentwise powers),
// subtract t.x + q.x² from the loss, using t=R^T lambda, q=S^T mu
// with nonnegative multipliers. With D=1−2v q>0 the new variance
// is v/D, center (y+vt)/D and correction −(yt+q y²+v t²/2)/D.
// Only measurements participate in the quadratic rows. A censored
// coordinate retains exactly the original half-line shift rule.
pub(super) fn balance(raw: &Site, linear: &[Row], square: &[Row]) -> Option<Site> {
    if square.is_empty() {
        return super::super::shift(raw, linear);
    }
    let mut x = raw
        .target
        .iter()
        .map(|t| t.y.midpoint())
        .collect::<Vec<_>>();
    let v = raw
        .target
        .iter()
        .map(|t| t.variance.midpoint())
        .collect::<Vec<_>>();
    let mut d = vec![1.; x.len()];
    let mut active = linear
        .iter()
        .map(|r| (r, false, 0.))
        .chain(square.iter().map(|r| (r, true, 0.)))
        .filter(|(row, sq, _)| {
            row.0.iter().all(|&(i, c)| {
                if *sq {
                    raw.target[i].censor == Censor::None
                } else {
                    compatible(raw.target[i].censor, c)
                }
            })
        })
        .collect::<Vec<_>>();
    // Coordinate Newton proposals only. Limit each update to use at
    // most 35% of the remaining denominator room above 1e-5.
    for _ in 0..192 {
        let mut largest = 0_f64;
        for (row, sq, l) in &mut active {
            let mut h = 0.;
            let mut norm = 0.;
            for &(i, c) in &row.0 {
                let b = c.midpoint();
                if *sq {
                    let u = b * x[i];
                    h += u * x[i];
                    norm += 4. * u * u * v[i] / d[i];
                } else {
                    h += b * x[i];
                    norm += b * b * v[i] / d[i];
                }
            }
            if !h.is_finite() || !(norm > 0. && norm.is_finite()) {
                continue;
            }
            let mut delta = (-h / norm).max(-*l);
            if delta == 0. || !delta.is_finite() {
                continue;
            }
            if *sq {
                let mut ratio = 0_f64;
                for &(i, c) in &row.0 {
                    ratio = ratio.max(2. * delta * v[i] * c.midpoint() / (d[i] - 1e-5).max(0.));
                }
                if ratio > 0.35 {
                    delta *= 0.35 / ratio;
                }
            }
            if !(*l + delta).is_finite() {
                continue;
            }
            *l += delta;
            for &(i, c) in &row.0 {
                let t = delta * c.midpoint() * v[i];
                if *sq {
                    let next = d[i] - 2. * t;
                    x[i] *= d[i] / next;
                    d[i] = next;
                } else {
                    x[i] += t / d[i];
                }
            }
            largest = largest.max(delta.abs() * norm.sqrt());
        }
        if largest < 1e-10 {
            break;
        }
    }
    // Rebuild every coefficient with outward arithmetic and recheck
    // the true domain D>0 independently of the numerical safeguard.
    let mut shift = vec![I::ZERO; x.len()];
    let mut curve = vec![I::ZERO; x.len()];
    for (row, sq, l) in active {
        if l < 0. || !l.is_finite() {
            return None;
        }
        let dst = if sq { &mut curve } else { &mut shift };
        for &(i, c) in &row.0 {
            dst[i] = dst[i] + I::point(l) * c;
        }
    }
    let mut baseline = I::ZERO;
    let mut target = vec![];
    for ((&r, t), q) in raw.target.iter().zip(shift).zip(curve) {
        if !compatible(r.censor, t) || (r.censor != Censor::None && q != I::ZERO) {
            return None;
        }
        let den = I::ONE - I::point(2.) * r.variance * q;
        if !den.is_valid() || den.lower() <= 0. {
            return None;
        }
        let y = (r.y + r.variance * t) / den;
        let variance = r.variance / den;
        if !y.is_valid() || !variance.is_valid() || variance.lower() <= 0. {
            return None;
        }
        baseline =
            baseline - (r.y * t + I::point(0.5) * r.variance * t.square() + q * r.y.square()) / den;
        target.push(Target { y, variance, ..r });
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
// Start after the first nonpositive secant. The true peak could
// have occurred inside that first sampled interval.
pub(super) fn post(shape: &OdePulseShape, peak: usize) -> Vec<Row> {
    shape.redose[peak + 1..]
        .windows(4)
        .filter_map(|z| third(z, 1.))
        .collect()
}
fn cost(row: &Row, site: &Site) -> (f64, f64) {
    let mut h = 0.;
    let mut v = 0.;
    for &(k, c) in &row.0 {
        let y = site.target[k].y.midpoint();
        let d = c.midpoint() * y;
        h += d * y;
        v += 4. * d * d * site.target[k].variance.midpoint();
    }
    (h, v.sqrt())
}
// Irregular, overlapping windows are allowed. Inserting a knot u
// inside [a,b] turns an old divided difference into the convex
// combination of the two consecutive new ones with weights
// (u-a)/(b-a), (b-u)/(b-a). Opposite strict signs lift to strictly
// ordered refined indices with the same margins. As the mesh tends
// to zero, continuity and the mean value theorem transfer those signs
// to ordered derivative values. Omitting an invalid row is safe.
pub(super) fn increasing(post: &[Row], site: &Site, mut score: f64) -> Option<Vec<Row>> {
    let mut found = None;
    for (j, b) in post.iter().enumerate() {
        let (h, v) = cost(b, site);
        if h <= score * v {
            continue;
        }
        for a in &post[..j] {
            let (g, w) = cost(a, site);
            let d = (-g / w).min(h / v);
            if d <= score {
                continue;
            }
            score = d;
            found = Some(vec![
                a.clone(),
                Row(b.0.iter().map(|&(i, c)| (i, -c)).collect()),
            ]);
        }
    }
    found
}
