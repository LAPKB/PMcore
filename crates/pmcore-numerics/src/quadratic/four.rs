//! Stationary points and facets of a four-dimensional signed quadratic.
//! A saddle, an indefinite direction or an interior flat maximum cannot
//! beat all the faces. For a strict maximum -C must be positive definite.
//! A nearly singular interval pivot causes a fallback, never a rejection.
use super::{orthants, signed, triple, upper, I};
type Matrix = [[I; 4]; 4];
type Vector = [I; 4];

fn stationary(g: Vector, a: Matrix, x: Vector) -> Option<f64> {
    let mut m = a.map(|row| row.map(|q| -q));
    let half = I::point(0.5);
    let mut b = g.map(|q| q * half);
    for i in 0..4 {
        let diag = m[i][i];
        if upper(diag)? <= 0. {
            return Some(f64::NEG_INFINITY);
        }
        if diag.lower() <= 0. {
            return None;
        }
        for j in i + 1..4 {
            let t = m[j][i] / diag;
            let pivot = m[i];
            for (entry, &p) in m[j][i + 1..].iter_mut().zip(&pivot[i + 1..]) {
                *entry = *entry - t * p;
            }
            b[j] = b[j] - t * b[i];
        }
    }
    let mut value = I::ZERO;
    for i in (0..4).rev() {
        for j in i + 1..4 {
            b[i] = b[i] - m[i][j] * b[j];
        }
        let y = b[i] / m[i][i];
        let hi = upper(y)?.min(x[i].upper());
        let lo = y.lower().max(x[i].lower());
        if lo > hi {
            return Some(f64::NEG_INFINITY);
        }
        b[i] = I::new(lo, hi);
        value = value + g[i] * b[i];
    }
    upper(half * value)
}
fn orthant(g: Vector, a: Matrix, x: Vector) -> Option<f64> {
    let two = I::point(2.);
    let face = |i: usize, y: f64| {
        let p = I::point(y);
        let b = p * (g[i] + p * a[i][i]);
        let k = |j| if j < i { j } else { j + 1 };
        let lin = std::array::from_fn::<_, 3, _>(|j| g[k(j)] + two * p * a[i][k(j)]);
        if lin.iter().any(|q| !q.is_valid()) {
            return None;
        }
        let h = triple::orthant(
            lin.map(|q| I::point(q.upper())),
            std::array::from_fn(|j| std::array::from_fn(|r| a[k(j)][k(r)])),
            std::array::from_fn(|j| x[k(j)]),
        )?;
        upper(b + I::point(h))
    };
    let ends = |i: usize| Some(face(i, x[i].lower())?.max(face(i, x[i].upper())?));
    for i in 0..4 {
        let d = a[i].iter().zip(x).fold(g[i], |s, (&c, w)| s + two * c * w);
        if d.is_valid() {
            if d.lower() >= 0. {
                return face(i, x[i].upper());
            }
            if d.upper() <= 0. {
                return face(i, x[i].lower());
            }
        }
        if x[i].lower() == x[i].upper() {
            return face(i, x[i].lower());
        }
    }
    for (i, row) in a.iter().enumerate() {
        if row[i].lower() >= 0. {
            return ends(i);
        }
    }
    let mut val = stationary(g, a, x)?;
    for i in 0..4 {
        val = val.max(ends(i)?);
    }
    Some(val)
}
pub(super) fn maximum(g: &[I], c: &[I], v: &[I]) -> Option<f64> {
    let id = [[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]];
    let mut best = f64::NEG_INFINITY;
    for (a, x) in orthants(v[0]) {
        for (b, y) in orthants(v[1]) {
            for (d, z) in orthants(v[2]) {
                for (e, u) in orthants(v[3]) {
                    let flags = [a, b, d, e];
                    let linear = std::array::from_fn(|i| I::point(signed(g[i], flags[i]).upper()));
                    let matrix = std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            I::point(signed(c[id[i][j]], flags[i] ^ flags[j]).upper())
                        })
                    });
                    best = best.max(orthant(linear, matrix, [x, y, z, u])?);
                }
            }
        }
    }
    best.is_finite().then_some(best)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn four_dimensional_peak_and_boundary_with_nonzero_lower_limits() {
        let g = [2., 4., 6., 8.].map(I::point);
        let a = [-1., 0., 0., 0., -2., 0., 0., -3., 0., -4.].map(I::point);
        let u = I::new(-1., 2.);
        let h = maximum(&g, &a, &[u; 4]).unwrap();
        assert!((10.0..10.00000001).contains(&h));
        let h = maximum(&g, &a, &[u, u, I::new(1.5, 2.), I::new(0.25, 0.5)]).unwrap();
        assert!((8.25..8.25000001).contains(&h));
    }
    #[test]
    fn sixteen_orthants_and_adversarial_coefficients() {
        let mut r = 241_u64;
        let mut draw = || {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1);
            let x = (r >> 59) as f64 / 8. - 2.;
            I::new(x, x + 0.125)
        };
        let v = [
            I::new(-1.25, 0.25),
            I::new(-0.75, 0.5),
            I::new(-0.125, 0.875),
            I::new(-0.5, 1.25),
        ];
        for _ in 0..100 {
            let g = [draw(), draw(), draw(), draw()];
            let c = std::array::from_fn::<_, 10, _>(|_| draw());
            let h = maximum(&g, &c, &v).unwrap();
            for index in 0..625 {
                let x = std::array::from_fn::<_, 4, _>(|j| {
                    v[j].lower()
                        + (v[j].upper() - v[j].lower())
                            * ((index / 5usize.pow(j as u32)) % 5) as f64
                            / 4.
                });
                let score = |a: I, b: f64| if b > 0. { a.upper() * b } else { a.lower() * b };
                let mut s = 0.;
                let mut k = 0;
                for i in 0..4 {
                    s += score(g[i], x[i]);
                    for j in i..4 {
                        s += score(c[k], x[i] * x[j] * if i == j { 1. } else { 2. });
                        k += 1;
                    }
                }
                assert!(s <= h);
            }
        }
    }
}
