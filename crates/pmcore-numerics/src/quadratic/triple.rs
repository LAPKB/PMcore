//! Tight upper for three-dimensional aggregate quadratics. Each signed
//! orthant has a point-coefficient upper polynomial. The six faces use
//! the two-dimensional solver. An interior maximum away from the faces
//! must be stationary with a strictly negative definite quadratic part.
//! A flat stationary direction reaches a face at exactly the same value.
use super::{orthants, rectangle, signed, upper, I};

pub(super) fn orthant(g: [I; 3], a: [[I; 3]; 3], x: [I; 3]) -> Option<f64> {
    let two = I::point(2.);
    let half = I::point(0.5);
    let mut best = f64::NEG_INFINITY;
    for [i, j, k] in [[0, 1, 2], [1, 0, 2], [2, 0, 1]] {
        for y in [x[i].lower(), x[i].upper()].map(I::point) {
            let base = y * (g[i] + y * a[i][i]);
            let slope = |t: usize| upper(g[t] + two * y * a[i][t]);
            let z = rectangle(
                [slope(j)?, slope(k)?],
                [a[j][j].upper(), a[j][k].upper(), a[k][k].upper()],
                x[j],
                x[k],
            )?;
            best = best.max(upper(base + I::point(z))?);
        }
    }
    let dot = |b: [I; 3], c: [I; 3]| b[0] * c[0] + b[1] * c[1] + b[2] * c[2];
    let mut cofactors = [[I::ZERO; 3]; 3];
    for [i, j, k] in [[0, 1, 2], [1, 0, 2], [2, 0, 1]] {
        if a[i][i].lower() >= 0. {
            return Some(best);
        }
        let grad = g[i] + two * dot(a[i], x);
        if grad.is_valid() && !grad.contains(0.) {
            return Some(best);
        }
        let diag = a[j][j] * a[k][k] - a[j][k].square();
        if upper(diag)? <= 0. {
            return Some(best);
        }
        cofactors[i][i] = diag;
        let edge = a[i][j] * a[i][k] - a[j][k] * a[i][i];
        cofactors[j][k] = edge;
        cofactors[k][j] = edge;
    }
    let det = -two * dot(a[0], cofactors[0]);
    if upper(det)? <= 0. {
        return Some(best);
    }
    let mut z = x;
    for i in 0..3 {
        let n = dot(cofactors[i], g);
        let b = det * x[i];
        if !n.is_valid() || !b.is_valid() {
            return None;
        }
        if n.upper() < b.lower() || n.lower() > b.upper() {
            return Some(best);
        }
        if det.lower() > 0. {
            let u = n / det;
            if u.is_valid() {
                let lo = u.lower().max(x[i].lower());
                let hi = u.upper().min(x[i].upper());
                if lo > hi {
                    return Some(best);
                }
                z[i] = I::new(lo, hi);
            }
        }
    }
    // At stationarity Q(z) = g'z/2. If the determinant nearly
    // vanishes, no division is needed for this last enclosure.
    Some(best.max(upper(half * dot(g, z))?))
}
pub(super) fn maximum(g: &[I], c: &[I], v: &[I]) -> Option<f64> {
    let mut best = f64::NEG_INFINITY;
    for (a, x) in orthants(v[0]) {
        for (b, y) in orthants(v[1]) {
            for (d, z) in orthants(v[2]) {
                let signs = [a, b, d];
                let idx = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];
                let linear = std::array::from_fn(|i| I::point(signed(g[i], signs[i]).upper()));
                let matrix = std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        I::point(signed(c[idx[i][j]], signs[i] ^ signs[j]).upper())
                    })
                });
                best = best.max(orthant(linear, matrix, [x, y, z])?);
            }
        }
    }
    best.is_finite().then_some(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interior_peak_or_exposed_face_including_flat_ridges() {
        let g = [2., 4., 6.].map(I::point);
        let a = [-1., 0., 0., -2., 0., -3.].map(I::point);
        let v = [I::new(-1., 2.); 3];
        let h = maximum(&g, &a, &v).unwrap();
        assert!((6.0..6.000000001).contains(&h));
        let z = maximum(&g, &a, &[I::new(0., 0.5); 3]).unwrap();
        assert!((4.5..4.500000001).contains(&z));
        let flat = [-1., 1., 0., -1., 0., -1.].map(I::point);
        assert!(maximum(&[I::ZERO; 3], &flat, &v).unwrap() < 1e-10);
    }
    #[test]
    fn signed_mixed_coefficient_upper_is_valid_on_nonsymmetric_orthants() {
        let mut r = 491_u64;
        let mut draw = || {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
            let t = 4. * ((r >> 11) as f64 / ((1u64 << 53) as f64)) - 2.;
            I::new(t, t + 0.125)
        };
        for _ in 0..200 {
            let g = [draw(), draw(), draw()];
            let c = [draw(), draw(), draw(), draw(), draw(), draw()];
            let v = [I::new(-0.4, 0.65), I::new(-0.8, 0.4), I::new(0.2, 0.75)];
            let h = maximum(&g, &c, &v).unwrap();
            for index in 0..125 {
                let [x, y, z] = std::array::from_fn(|j| {
                    let u = ((index / 5usize.pow(j as u32)) % 5) as f64 * 0.25;
                    v[j].lower() + (v[j].upper() - v[j].lower()) * u
                });
                let score = |a: I, b: f64| if b > 0. { a.upper() * b } else { a.lower() * b };
                let value = score(g[0], x)
                    + score(g[1], y)
                    + score(g[2], z)
                    + score(c[0], x * x)
                    + score(c[1], 2. * x * y)
                    + score(c[2], 2. * x * z)
                    + score(c[3], y * y)
                    + score(c[4], 2. * y * z)
                    + score(c[5], z * z);
                assert!(h + 1e-12 >= value);
            }
        }
    }
}
