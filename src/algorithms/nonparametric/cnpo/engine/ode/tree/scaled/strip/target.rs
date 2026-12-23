//! A numerical guess for where to place the residual tangent.
//! Its precision and feasibility are irrelevant. At fixed scales,
//! a Gaussian admits the supporting inequality (120) at any value.
use super::{AffineReadout, GaussianBand, I};

pub(super) fn shift(
    rows: &[GaussianBand],
    forms: &[Vec<AffineReadout>],
    q: &[I],
    mask: &[Vec<bool>],
    v: &[I],
    s: [f64; 2],
    factor: f64,
) -> Option<Vec<f64>> {
    if factor == 0. || !s.iter().all(|v| v.is_finite() && *v >= 0.) {
        return None;
    }
    let d = v.len();
    let n = d + 2;
    let mut m = f64::NEG_INFINITY;
    let l = rows
        .iter()
        .zip(forms)
        .zip(q)
        .zip(mask)
        .map(|(((r, form), refq), flags)| {
            let mut a = r.normalization.midpoint() - refq.midpoint();
            for (((y, _), f), &g) in r.readings.iter().zip(form).zip(flags) {
                let err = y.midpoint() - s[g as usize] * f.offset.midpoint();
                a -= 0.5 * err * err;
            }
            m = m.max(a);
            a
        })
        .collect::<Vec<_>>();
    if !m.is_finite() {
        return None;
    }
    let mut h = vec![0.; n * n];
    let mut g = vec![0.; n];
    let mut b = vec![0.; n];
    for (((r, form), &a), flags) in rows.iter().zip(forms).zip(&l).zip(mask) {
        let w = (a - m).exp();
        if w < 1e-10 {
            continue;
        }
        for (((y, _), f), &flag) in r.readings.iter().zip(form).zip(flags) {
            let j = flag as usize;
            let x = f.offset.midpoint();
            let e = y.midpoint() - s[j] * x;
            let v = &mut b[..d];
            for (p, &q) in v.iter_mut().zip(&f.direction) {
                *p = s[j] * q.midpoint();
            }
            b[d + j] = x;
            b[d + 1 - j] = 0.;
            for (i, &p) in b.iter().enumerate() {
                if p == 0. {
                    continue;
                }
                let ws = w * p;
                g[i] += ws * e;
                for (u, &q) in h[n * i..n * (i + 1)].iter_mut().zip(&b) {
                    *u += ws * q;
                }
            }
        }
    }
    let mut x = vec![0.; n];
    for _ in 0..4 {
        for j in (0..n).rev() {
            let row = &h[j * n..(j + 1) * n];
            if !row[j].is_finite() || row[j] <= 0. {
                continue;
            }
            let delta = g[j] - row.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>();
            let y = x[j] + delta / row[j];
            if !y.is_finite() {
                return None;
            }
            x[j] = if j < d {
                y.clamp(v[j].lower(), v[j].upper())
            } else {
                y.clamp(-s[j - d], s[j - d])
            };
        }
    }
    x.truncate(d);
    for xi in &mut x {
        *xi *= factor;
    }
    Some(x)
}
