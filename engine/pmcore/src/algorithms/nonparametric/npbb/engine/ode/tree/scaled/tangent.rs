//! Shared vertices of the full shape-and-scale box. Reuse an ODE
//! expansion across scale windows without rebuilding log-likelihood jets.
//! Standardize first. For predictions u=u0+Gv+e and d=y−m u0,
//!   −||y−s u||²/2 ≤ ||d||²/2 − d·(y−s u)
//!                = −||y||²/2 + m²||u0||²/2 + s d·(u0+Gv+e).
//! Enclose e on the entire shape region. Once per-patient errors are
//! maximized, each exponential is convex separately in s and each v_j.
//! Hence the maximum of their sum is attained at a common vertex.
//! No claim that the original likelihood has a vertex maximizer.
use super::{gaussian, I};
use pharmsol::regions::{GaussianPatch, OdePatch};

struct Patient {
    constant: I,
    energy: I,
    errors: Vec<(I, I, I)>,
    // Inner products y' u and u0' u at each shape vertex (e omitted).
    corners: Vec<(I, I)>,
}
pub(super) struct Tangent {
    rows: Vec<Patient>,
    vertices: usize,
}
impl Tangent {
    pub(super) fn new(
        patch: &OdePatch,
        pivot: usize,
        q: &[I],
        cell: &[(f64, f64)],
    ) -> Option<Self> {
        let mut v = patch.displacement(cell).ok()?;
        let rows = patch.scaled_gaussians(pivot)?;
        v[pivot] = I::ZERO;
        Self::build(v, pivot, rows, q)
    }
    fn build(v: Vec<I>, pivot: usize, rows: Vec<GaussianPatch<'_>>, q: &[I]) -> Option<Self> {
        let n = v.len();
        if n > 5 || pivot >= n || rows.len() != q.len() || rows.is_empty() {
            return None;
        }
        let vertices = 1usize << (n - 1);
        let mut corners = Vec::with_capacity(vertices);
        for k in 0..vertices {
            let mut u = Vec::with_capacity(n);
            for (j, &z) in v.iter().enumerate() {
                if j == pivot {
                    u.push(I::ZERO);
                    continue;
                }
                let bit = 1usize << (j - usize::from(j > pivot));
                u.push(I::point(if k & bit == 0 { z.lower() } else { z.upper() }));
            }
            corners.push(u);
        }
        let mut patients = Vec::with_capacity(rows.len());
        let half = I::point(0.5);
        let products = (0..n)
            .flat_map(|i| (i..n).map(move |j| (i, j)))
            .map(|(i, j)| {
                if i == j {
                    v[i].square()
                } else {
                    I::point(2.) * v[i] * v[j]
                }
            })
            .collect::<Vec<_>>();
        for (row, &r) in rows.into_iter().zip(q) {
            let mut c = row.normalization - r;
            let mut a = I::ZERO;
            let mut errors = Vec::with_capacity(row.readings.len());
            let mut sums = vec![(I::ZERO, I::ZERO); vertices];
            for (y, z) in row.readings {
                if z.gradient.len() != n || z.curvature.len() != products.len() {
                    return None;
                }
                let u = y - z.value;
                c = c - half * y.square();
                a = a + half * u.square();
                let mut e = I::ZERO;
                for (&w, &p) in z.curvature.iter().zip(&products) {
                    e = e - w * p;
                }
                if !e.is_valid() {
                    return None;
                }
                errors.push((y, u, e));
                for (corner, (b, h)) in corners.iter().zip(&mut sums) {
                    let mut t = u;
                    for (&s, &x) in z.gradient.iter().zip(corner) {
                        t = t - s * x;
                    }
                    *b = *b + y * t;
                    *h = *h + u * t;
                }
            }
            if !(c.is_valid()
                && a.is_valid()
                && sums.iter().all(|(b, h)| b.is_valid() && h.is_valid()))
            {
                return None;
            }
            patients.push(Patient {
                constant: c,
                energy: a,
                errors,
                corners: sums,
            });
        }
        Some(Self {
            rows: patients,
            vertices,
        })
    }
    pub(super) fn coupled_cap(&self, s: I, conflict: Option<&super::Conflict>) -> Option<f64> {
        if !s.is_valid() || s.lower() <= 0. {
            return None;
        }
        let m = I::point(s.midpoint());
        let square = m.square();
        let mut total = [[0_f64; 2]; 16];
        let mut terms = if conflict.is_some() {
            vec![Vec::<f64>::with_capacity(self.rows.len()); 2 * self.vertices]
        } else {
            vec![]
        };
        for row in &self.rows {
            let a = row.constant + square * row.energy;
            let mut error = I::ZERO;
            for &(y, u, e) in &row.errors {
                error = error + (y - m * u) * e;
            }
            if !error.is_valid() || !a.is_valid() {
                return None;
            }
            for (j, (t, &(b, h))) in total.iter_mut().zip(&row.corners).enumerate() {
                let d = b - m * h + error;
                if !d.is_valid() {
                    return None;
                }
                for (k, (v, r)) in t.iter_mut().zip([s.lower(), s.upper()]).enumerate() {
                    let y = (a.upper() + (d.upper() * r).next_up()).next_up();
                    if !y.is_finite() {
                        return None;
                    }
                    let coeff = gaussian::exp(y)?;
                    *v = (*v + coeff).next_up();
                    if conflict.is_some() {
                        terms[2 * j + k].push(coeff);
                    }
                }
            }
        }
        if let Some(c) = conflict {
            for (s, w) in total.iter_mut().flatten().zip(&terms) {
                if let Some(h) = c.cap(w) {
                    *s = s.min(h);
                }
            }
        }
        gaussian::log_upper(
            total[..self.vertices]
                .iter()
                .flatten()
                .copied()
                .fold(0., f64::max),
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use pharmsol::regions::OdeExpansion;
    #[test]
    fn signed_mixed_remainders_with_nonsymmetric_box() {
        for n in 2..=5 {
            for p in 0..n {
                let mut v = vec![I::new(-0.2, 0.3); n];
                v[p] = I::ZERO;
                let jets = (0..7)
                    .map(|k| OdeExpansion {
                        value: I::point(k as f64 * 0.25 - 1.),
                        gradient: (0..n)
                            .map(|j| I::point(((k + j) % 5) as f64 * 0.4 - 0.8))
                            .collect(),
                        curvature: (0..n * (n + 1) / 2)
                            .map(|j| I::point(((2 * k + j) % 7) as f64 * 0.3 - 0.7))
                            .collect(),
                    })
                    .collect::<Vec<_>>();
                let rows = jets
                    .iter()
                    .enumerate()
                    .map(|(k, z)| GaussianPatch {
                        normalization: I::point(-1.),
                        readings: vec![(I::point((k % 3) as f64 - 0.4), z)],
                    })
                    .collect::<Vec<_>>();
                let q = vec![I::point(-2.); rows.len()];
                let t = Tangent::build(v.clone(), p, rows, &q).unwrap();
                let cap = t.coupled_cap(I::new(0.6, 1.3), None).unwrap();
                for k in 0..41 {
                    let s = 0.6 + 0.7 * (k as f64) / 40.;
                    let x = (0..n)
                        .map(|j| {
                            if j == p {
                                0.
                            } else {
                                ((31 * k + 7 * j) % 17) as f64 / 32. - 0.2
                            }
                        })
                        .collect::<Vec<_>>();
                    let mut price = 0.;
                    for (i, z) in jets.iter().enumerate() {
                        let y = (i % 3) as f64 - 0.4;
                        let mut u = y - z.value.midpoint();
                        let mut r = 0;
                        for j in 0..n {
                            u -= z.gradient[j].midpoint() * x[j];
                            for h in j..n {
                                u -= z.curvature[r].midpoint()
                                    * x[j]
                                    * x[h]
                                    * if j == h { 1. } else { 2. };
                                r += 1;
                            }
                        }
                        price += (1. - 0.5 * (y - s * u).powi(2)).exp();
                    }
                    assert!(price.ln() <= cap);
                }
            }
        }
    }
}
