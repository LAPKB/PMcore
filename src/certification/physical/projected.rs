//! Joint Gaussian quadratic upper form on a verified affine image.
//! All six variables are shared across observations and patients.
use super::{p, valid, I};

#[derive(Clone, Copy)]
pub(super) struct Affine {
    pub basis: [I; 6],
    pub error: I,
}
impl Affine {
    pub const ZERO: Self = Self {
        basis: [I::ZERO; 6],
        error: I::ZERO,
    };
    pub fn add(&mut self, w: I, b: &Self) {
        for j in 0..6 {
            self.basis[j] = self.basis[j] + w * b.basis[j];
        }
        self.error = self.error + w * b.error;
    }
}

#[derive(Clone, Copy)]
pub(super) struct Upper {
    q: [[I; 6]; 6],
    linear: [I; 6],
    c: I,
    pub disabled: bool,
}
impl Upper {
    pub const ZERO: Self = Self {
        q: [[I::ZERO; 6]; 6],
        linear: [I::ZERO; 6],
        c: I::ZERO,
        disabled: false,
    };
    pub fn update(&mut self, coeff: I, x: &Affine) {
        // Replace basis intervals by midpoints and absorb their widths
        // in the residual, since every common coordinate has |u|<=1.
        let mut err = x.error;
        let v = x.basis.map(|u| {
            let mid = u.midpoint();
            let radius = (u.upper() - mid).max(mid - u.lower()).next_up();
            err = err + I::symmetric(radius);
            mid
        });
        let c = p(coeff.upper());
        let t = c * err;
        for i in 0..6 {
            // The product and each fused add are correctly rounded
            // once. Enlarge by one float on either side at each step.
            let m = coeff.upper() * v[i];
            let (lo, hi) = (m.next_down(), m.next_up());
            if !lo.is_finite() || !hi.is_finite() {
                self.disabled = true;
                return;
            }
            for (slot, &a) in self.q[i].iter_mut().zip(&v[..=i]) {
                let (l, h) = if a < 0. { (hi, lo) } else { (lo, hi) };
                *slot = I::new(
                    l.mul_add(a, slot.lower()).next_down(),
                    h.mul_add(a, slot.upper()).next_up(),
                );
            }
            self.linear[i] = self.linear[i] + t * p(v[i]);
        }
        self.c = self.c + c * err.square();
        self.disabled |= !coeff.is_valid();
    }
    pub fn add_linear(&mut self, constant: I, slope: [I; 6], half_second: [I; 3]) {
        self.c = self.c + p(2.) * constant;
        for (v, s) in self.linear.iter_mut().zip(slope) {
            *v = *v + s;
        }
        for (j, q) in half_second.into_iter().enumerate() {
            self.q[3 + j][3 + j] = self.q[3 + j][3 + j] + p(2.) * q;
        }
    }
    // Substitute u = c + R v into (C + 2 k'u + u'Q u)/2 and
    // every inequality a'u+b >= 0. Only the lower triangle is stored.
    pub fn recentered(self, region: [I; 6], cuts: &mut [Affine]) -> Option<Self> {
        let center = region.map(|x| p(x.midpoint()));
        let mut radius = [I::ZERO; 6];
        for (i, r) in radius.iter_mut().enumerate() {
            *r = p(valid(region[i] - center[i])?.magnitude());
        }
        let mut out = self;
        for i in 0..6 {
            let mut projection = I::ZERO;
            for (j, &c) in center.iter().enumerate() {
                projection = projection + self.q[i.max(j)][i.min(j)] * c;
                if j <= i {
                    out.q[i][j] = self.q[i][j] * radius[i] * radius[j];
                }
            }
            out.c = valid(out.c + center[i] * (p(2.) * self.linear[i] + projection))?;
            out.linear[i] = valid(radius[i] * (self.linear[i] + projection))?;
        }
        for cut in cuts {
            for i in 0..6 {
                cut.error = valid(cut.error + cut.basis[i] * center[i])?;
                cut.basis[i] = valid(cut.basis[i] * radius[i])?;
            }
        }
        Some(out)
    }
    pub fn limit(self) -> Option<I> {
        if self.disabled {
            return None;
        }
        let (mut h, mut k, mut b) = (self.q, self.linear, self.c);
        for (i, row) in self.q.iter().enumerate() {
            for (j, &v) in row[..i].iter().enumerate() {
                h[j][i] = v;
            }
        }
        // Bound each coordinate in turn. Charge any leftover positive
        // diagonal to the unit box, complete the negative square exactly.
        for i in 0..6 {
            let d = valid(h[i][i])?.upper();
            let a = k[i].magnitude() + h[i][i + 1..].iter().map(|v| v.magnitude()).sum::<f64>();
            if a == 0.
                && valid(k[i])?.magnitude() == 0.
                && h[i][i + 1..]
                    .iter()
                    .all(|v| v.is_valid() && v.magnitude() == 0.)
            {
                b = b + p(d.max(0.));
                continue;
            }
            let t = valid(p((-d).max(a).max(1e-80)))?;
            b = b + p(d) + t + k[i].square() / t;
            let r = h[i];
            for j in (i + 1)..6 {
                let s = r[j] / t;
                k[j] = k[j] + s * k[i];
                for (u, &v) in h[j][j..].iter_mut().zip(&r[j..]) {
                    *u = *u + s * v;
                }
            }
        }
        valid(p(0.5) * b)
    }
}

// For any collection of nonnegative slacks, adding a nonnegative
// combination to the price preserves an upper bound. Only this last
// operation is used for the proof, not the numerical search for weights.
impl Upper {
    pub fn constrained(mut self, cuts: &[Affine]) -> Option<I> {
        if self.disabled {
            return None;
        }
        let mut dual = [0.; 16];
        let mut l = self.linear.map(|x| x.midpoint());
        let mut used = false;
        for _ in 0..3 {
            for (cut, m) in cuts.iter().zip(&mut dual) {
                let a = cut.basis.map(|x| x.midpoint());
                let b = cut.error.upper();
                if b >= a.iter().map(|x| x.abs()).sum::<f64>() {
                    continue;
                }
                let mut events = [(0., 0.); 6];
                let mut k = 0;
                let mut slope = b;
                for (i, &w) in a.iter().enumerate() {
                    if w == 0. {
                        continue;
                    }
                    let t = *m - l[i] / w;
                    if t > 0. {
                        slope -= w.abs();
                        events[k] = (t, 2. * w.abs());
                        k += 1;
                    } else {
                        slope += w.abs();
                    }
                }
                if slope >= 0. && *m == 0. {
                    continue;
                }
                let mut best = 0.;
                if slope < 0. {
                    events[..k].sort_unstable_by(|u, v| u.0.total_cmp(&v.0));
                    for &(t, inc) in &events[..k] {
                        slope += inc;
                        if slope >= 0. {
                            best = t;
                            break;
                        }
                    }
                }
                if best.is_finite() && best >= 0. {
                    for i in 0..6 {
                        l[i] += (best - *m) * a[i];
                    }
                    *m = best;
                }
            }
        }
        for (&m, cut) in dual.iter().zip(cuts) {
            if m > 0. {
                used = true;
                self.add_linear(p(m) * cut.error, cut.basis.map(|x| p(m) * x), [I::ZERO; 3]);
            }
        }
        if !used {
            return None;
        }
        self.limit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn evaluate(q: &Upper, u: [f64; 6]) -> I {
        let mut v = q.c;
        for (i, &x) in u.iter().enumerate() {
            let mut l = p(2.) * q.linear[i];
            for (j, &y) in u.iter().enumerate() {
                l = l + q.q[i.max(j)][i.min(j)] * p(y);
            }
            v = v + p(x) * l;
        }
        p(0.5) * v
    }

    #[test]
    fn translation_preserves_the_mixed_quadratic_and_its_slacks() {
        // All test values are small binary fractions. Both independent
        // scalar polynomials below evaluate exactly at every grid point.
        let a = [1., -0.5, 2., 0.25, 1.5, -1.];
        let b = [-0.25, 0.5, -1., 0.25, 1., 2.];
        let mut q = Upper::ZERO;
        q.update(
            p(1.5),
            &Affine {
                basis: a.map(p),
                error: p(0.25),
            },
        );
        q.update(
            p(-3.),
            &Affine {
                basis: b.map(p),
                error: p(-1.),
            },
        );
        q.add_linear(p(0.75), b.map(p), [p(-1.), p(-0.25), p(-0.5)]);
        let mut cuts = [Affine {
            basis: a.map(|x| p(-x)),
            error: p(-0.125),
        }];
        let center = [0.375, -0.5, 0., 0.5, 0.25, 0.];
        let radius = [0.5, 0.25, 1., 0.5, 0., 0.125];
        let region = std::array::from_fn(|j| I::new(center[j] - radius[j], center[j] + radius[j]));
        let translated = q.recentered(region, &mut cuts).unwrap();
        let unconstrained = translated.limit().unwrap().upper();
        let constrained = translated.constrained(&cuts).unwrap().upper();
        let mut feasible = 0;
        for index in 0..3_usize.pow(6) {
            let mut code = index;
            let v = std::array::from_fn(|_| {
                let x = (code % 3) as f64 - 1.;
                code /= 3;
                x
            });
            let x: [f64; 6] = std::array::from_fn(|i| center[i] + radius[i] * v[i]);
            let dot = |y: [f64; 6]| x.iter().zip(y).map(|(&a, b)| a * b).sum::<f64>();
            let exact = 0.75 + dot(b) - x[3] * x[3] - 0.25 * x[4] * x[4] - 0.5 * x[5] * x[5]
                + 0.75 * (dot(a) + 0.25).powi(2)
                - 1.5 * (dot(b) - 1.).powi(2);
            assert!(evaluate(&q, x).contains(exact));
            assert!(evaluate(&translated, v).contains(exact));
            assert!(exact <= unconstrained);
            let slack = -0.125 - dot(a);
            let after = cuts[0]
                .basis
                .iter()
                .zip(v)
                .fold(cuts[0].error, |s, (&c, w)| s + c * p(w));
            assert!(after.contains(slack));
            if slack >= 0. {
                assert!(exact <= constrained);
                feasible += 1;
            }
        }
        assert!(feasible > 0 && feasible < 729);
    }
}
