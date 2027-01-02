//! Box-aware Schur upper bound for aggregate prices. The guess chooses
//! multipliers only. No optimality, definiteness or residual test on a
//! floating-point solution enters the proof.
use super::{pairs, upper, I};
mod trial;

// For any fixed x, the worst coefficient is an endpoint if the sign of
// its monomial is known throughout the box. Keep both otherwise.
fn endpoint(a: I, x: I) -> I {
    if x.lower() >= 0. {
        I::point(a.upper())
    } else if x.upper() <= 0. {
        I::point(a.lower())
    } else {
        a
    }
}

// Full symmetric storage permits arbitrary elimination order without
// reindexing packed coefficients after each pivot.
struct Form<'a> {
    x: &'a [I],
    g: Vec<I>,
    c: Vec<I>,
    free: Vec<usize>,
    base: I,
}

impl<'a> Form<'a> {
    fn new(g: &[I], c: &[I], x: &'a [I]) -> Self {
        let n = x.len();
        let mut a = vec![I::ZERO; n * n];
        for ((i, j), &q) in pairs(n).zip(c) {
            let v = if i == j {
                I::point(q.upper())
            } else if x[i].lower() >= 0. {
                endpoint(q, x[j])
            } else if x[i].upper() <= 0. {
                endpoint(q, -x[j])
            } else {
                q
            };
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
        Self {
            x,
            g: g.iter().zip(x).map(|(&b, &v)| endpoint(b, v)).collect(),
            c: a,
            free: (0..n).collect(),
            base: I::ZERO,
        }
    }

    // At a convex coordinate compare endpoints using the divided
    // difference. Otherwise a constant derivative sign suffices.
    fn faces(&mut self, y: &mut [f64]) -> Option<()> {
        let n = self.x.len();
        for k in (0..self.free.len()).rev() {
            let i = self.free[k];
            let x = self.x[i];
            let (l, h) = (I::point(x.lower()), I::point(x.upper()));
            let a = self.c[i * n + i];
            let mut delta = self.g[i]
                + a * if a.lower() >= 0. {
                    l + h
                } else {
                    I::point(2.) * x
                };
            for &j in &self.free {
                if j != i {
                    delta = delta + I::point(2.) * self.c[i * n + j] * self.x[j];
                }
            }
            let u = if l == h || upper(delta)? <= 0. {
                l
            } else if delta.lower() >= 0. {
                h
            } else {
                continue;
            };
            y[i] = u.lower();
            self.base = self.base + u * (self.g[i] + a * u);
            self.free.swap_remove(k);
            for &j in &self.free {
                self.g[j] = self.g[j] + I::point(2.) * u * self.c[i * n + j];
            }
        }
        Some(())
    }

    // Majorize |x_i| by a nonnegative affine function on the box.
    // Any trial slope works if the intercept covers both endpoints.
    // For Cij=m±r, replace Cij x_i x_j by m x_i x_j + r u_i u_j
    // with u_i >= |x_i|. This avoids an exponential orthant split.
    fn chord(&mut self) {
        let abs = self
            .x
            .iter()
            .map(|&x| {
                if x.lower() >= 0. {
                    return (I::ZERO, I::ONE);
                }
                if x.upper() <= 0. {
                    return (I::ZERO, -I::ONE);
                }
                let b = I::point((x.lower() + x.upper()) / (x.upper() - x.lower()));
                let end = |v: f64| I::point(v.abs()) - b * I::point(v);
                (I::point(end(x.lower()).hull(end(x.upper())).upper()), b)
            })
            .collect::<Vec<_>>();
        let split = |q: I| {
            let m = I::point(q.midpoint());
            (m, I::point((q - m).magnitude()))
        };
        let n = self.x.len();
        for (i, &(l, s)) in abs.iter().enumerate() {
            let q = self.g[i];
            if q.lower() != q.upper() {
                let (m, r) = split(q);
                self.base = self.base + r * l;
                self.g[i] = m + r * s;
            }
        }
        for (i, &(l, s)) in abs.iter().enumerate() {
            for (j, &(u, t)) in abs.iter().enumerate().skip(i + 1) {
                let q = self.c[i * n + j];
                if q.lower() == q.upper() {
                    continue;
                }
                let (m, r) = split(q);
                self.base = self.base + I::point(2.) * r * l * u;
                self.g[i] = self.g[i] + I::point(2.) * r * s * u;
                self.g[j] = self.g[j] + I::point(2.) * r * t * l;
                self.c[i * n + j] = m + r * s * t;
                self.c[j * n + i] = self.c[i * n + j];
            }
        }
    }

    fn reduce(&mut self, k: usize, t: f64) -> Option<()> {
        let n = self.x.len();
        let i = self.free.swap_remove(k);
        let a = upper(self.c[i * n + i])?;
        if t < -a || t <= 0. || !t.is_finite() {
            return None;
        }
        let (l, h) = (I::point(self.x[i].lower()), I::point(self.x[i].upper()));
        let inv = I::point(t).reciprocal();
        let s = I::point(a) + I::point(t);
        let b = I::point(0.5) * (self.g[i] + s * (l + h));
        self.base = self.base - s * l * h + b.square() * inv;
        for (j, &r) in self.free.iter().enumerate() {
            let u = self.c[i * n + r] * inv;
            self.g[r] = self.g[r] + I::point(2.) * b * u;
            for &v in &self.free[j..] {
                let a = self.c[r * n + v] + u * self.c[i * n + v];
                self.c[r * n + v] = a;
                self.c[v * n + r] = a;
            }
        }
        Some(())
    }

    fn cap(mut self, y: &mut [f64]) -> Option<f64> {
        if self.x.iter().any(|x| x.lower() < 0. && x.upper() > 0.) {
            self.chord();
        }
        self.faces(y)?;
        if self.free.len() > 2 {
            self.guess(y);
            for _ in 0..16 {
                if self.free.len() <= 2 {
                    break;
                }
                let Some((k, t)) = self.pivot(y) else {
                    break;
                };
                self.reduce(k, t)?;
            }
        }
        if self.free.is_empty() {
            return upper(self.base);
        }
        let gs = self.free.iter().map(|&i| self.g[i]).collect::<Vec<_>>();
        let xs = self.free.iter().map(|&i| self.x[i]).collect::<Vec<_>>();
        let cs = pairs(self.free.len())
            .map(|(i, j)| self.c[self.free[i] * self.x.len() + self.free[j]])
            .collect::<Vec<_>>();
        upper(self.base + I::point(super::maximum(&gs, &cs, &xs, false)?))
    }
}

// A candidate value of the independent coefficient envelope. It can
// skip a redundant second upper. It has no role as a likelihood lower.
fn attained(g: &[I], c: &[I], y: &[f64]) -> I {
    let pick = |r: I, neg: bool| I::point(if neg { r.lower() } else { r.upper() });
    let mut value = I::ZERO;
    let mut k = 0;
    for (i, &v) in y.iter().enumerate() {
        let u = I::point(v);
        let mut row = I::ZERO;
        let a = I::point(c[k].upper());
        for &w in &y[i + 1..] {
            k += 1;
            row = row + I::point(w) * pick(c[k], (v < 0.) ^ (w < 0.));
        }
        k += 1;
        value = value + u * (pick(g[i], v < 0.) + a * u + I::point(2.) * row);
    }
    value
}

pub(super) fn bound(g: &[I], c: &[I], x: &[I]) -> Option<(f64, bool)> {
    if x.iter().chain(g).chain(c).any(|s| !s.is_valid())
        || x.len() != g.len()
        || c.len() != x.len() * (x.len() + 1) / 2
    {
        return None;
    }
    let mut y = x.iter().map(|a| a.midpoint()).collect::<Vec<_>>();
    let u = Form::new(g, c, x).cap(&mut y)?;
    let z = attained(g, c, &y);
    let feasible = z.is_valid() && x.iter().zip(&y).all(|(&x, &t)| x.contains(t));
    if feasible && z.lower() > u {
        return None;
    }
    let tight = feasible && (I::point(u) - z).upper() <= 1e-13 * (1. + u.abs());
    Some((u, tight))
}

#[cfg(test)]
mod tests;
