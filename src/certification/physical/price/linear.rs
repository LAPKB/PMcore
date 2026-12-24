//! Maximize the signed first-order term after summing patients.
use super::*;

impl Linear {
    pub(super) fn build(d: &Domain, table: &Tables, rows: &[Readout]) -> Option<Self> {
        let mut w = Self {
            first: [I::ZERO; 2],
            field: [Band::ZERO; 3],
        };
        for (i, r) in rows.iter().enumerate() {
            let j = usize::from(table.late[i]);
            w.first[j] = w.first[j] + r.grad;
            for k in 0..3 {
                w.field[k].add_scaled(r.grad, d.at[k].residual[i]);
            }
        }
        for g in w.field {
            g.checked()?;
        }
        Some(w)
    }

    // Price as a single signed upper quadratic on the same six
    // normalized coordinates as the Gaussian majorant.
    pub(super) fn joined(&self, d: &Domain, mut upper: Upper) -> Option<Upper> {
        let Cancel {
            lambda,
            mu,
            gamma,
            residual,
            ..
        } = d.cancel(self.field)?;
        let ac = p(d.a.midpoint());
        let bc = p(d.b.midpoint());
        let tc = p(d.state[2].midpoint());
        let ax = self.first[0] + lambda;
        let bx = self.first[1] + mu + gamma * tc;
        let mut constant = ac * ax + bc * bx;
        let mut slope = [I::ZERO; 6];
        let mut second = [I::ZERO; 3];
        slope[0] = ax * p((d.a - ac).magnitude());
        slope[1] = bx * p((d.b - bc).magnitude());
        slope[2] = gamma * p((d.state[2] - tc).magnitude()) * p(d.b.upper());
        for (j, mass) in [d.w * d.share, d.w * (I::ONE - d.share), d.z]
            .into_iter()
            .enumerate()
        {
            let k = d.state[3 + j];
            let h = p(valid(k - p(k.midpoint()))?.magnitude());
            let r = residual[j];
            let m = p(valid(mass)?.upper().max(0.));
            slope[3 + j] = r.first * (m * h);
            constant = constant + mass * r.mid;
            let curvature = valid(p(0.5) * r.second * m * h.square())?;
            if curvature.upper() <= 0. {
                // m_actual <= m, so m_actual dx^2 >= m h^2 u^2
                // where m_actual dx = m h u.
                second[j] = curvature;
            } else {
                constant = constant + p(curvature.upper());
            }
        }
        upper.add_linear(constant, slope, second);
        Some(upper)
    }
    pub(super) fn response_support(&self, d: &Domain) -> Option<(I, [I; 2], [f64; 6])> {
        let Cancel {
            lambda: x,
            mu: y,
            parts: u,
            leading,
            ..
        } = d.cancel(self.field)?;
        let [a, b] = [self.first[0] + x, self.first[1] + y];
        let value = d.a * a + d.b * (b + leading) + d.w * mix(d.share, u[0], u[1]) + d.z * u[2];
        let influence = [
            width(d.a * a),
            width(d.b * b),
            d.b.upper() * width(leading),
            d.w.upper() * d.share.upper() * width(u[0]),
            d.w.upper() * (1. - d.share.lower()) * width(u[1]),
            d.z.upper() * width(u[2]),
        ];
        Some((valid(value)?, [a, b + p(leading.midpoint())], influence))
    }
}

// Maximize an affine function of the three rates with the adjacent
// increments still coupled. For fixed middle rate the optimal other
// two rates are clipped affine functions. Include all their breakpoints.
fn linked_max(k: [I; 3], step: [I; 2], g: [f64; 3]) -> Option<f64> {
    let [s, m, f] = k;
    let ks = if g[0] > 0. {
        p(s.upper()) + p(step[0].lower())
    } else {
        p(s.lower()) + p(step[0].upper())
    };
    let kf = if g[2] > 0. {
        p(f.upper()) - p(step[1].upper())
    } else {
        p(f.lower()) - p(step[1].lower())
    };
    let mut best = f64::NEG_INFINITY;
    for mut j in [p(m.lower()), p(m.upper()), ks, kf] {
        if !clip(&mut j, m)? {
            continue;
        }
        let s0 = if g[0] > 0. {
            s.upper().min(valid(j - p(step[0].lower()))?.upper())
        } else {
            s.lower().max(valid(j - p(step[0].upper()))?.lower())
        };
        let f0 = if g[2] > 0. {
            f.upper().min(valid(j + p(step[1].upper()))?.upper())
        } else {
            f.lower().max(valid(j + p(step[1].lower()))?.lower())
        };
        let sum = (p(s0) - p(s.midpoint())) * p(g[0])
            + (j - p(m.midpoint())) * p(g[1])
            + (p(f0) - p(f.midpoint())) * p(g[2]);
        best = best.max(valid(sum)?.upper());
    }
    Some(best)
}

impl Linear {
    pub(super) fn physical(&self, d: &Domain, step: [I; 2], ab: [I; 2]) -> Option<I> {
        let k = [d.state[3], d.state[4], d.state[5]];
        let mut base = [I::ZERO; 3];
        let mut slope = [I::ZERO; 3];
        let dx = k.map(|x| x - p(x.midpoint()));
        for i in 0..3 {
            let u = &d.at[i];
            let j = usize::from(i == 2);
            let fnc =
                self.field[i].residual(ab[j] - self.first[j], u.h, ab[1 - j] - self.first[1 - j]);
            let raw = if i == 2 { u.e } else { u.l };
            // Recombine the normalized function with its raw basis.
            let dd = raw.second * fnc.val + p(2.) * raw.slope * fnc.slope + raw.val * fnc.second;
            slope[i] = valid(raw.first * fnc.mid + raw.mid * fnc.first)?;
            base[i] = valid(raw.mid * fnc.mid + p(0.5) * dd * dx[i].square())?;
        }
        let mut best = f64::NEG_INFINITY;
        for a in ends(d.alpha) {
            for b in ends(d.beta) {
                let c = [
                    (I::ONE - p(b)) * p(a),
                    (I::ONE - p(b)) * (I::ONE - p(a)),
                    p(b),
                ];
                let mut constant = I::ZERO;
                let mut g = [0_f64; 3];
                for i in 0..3 {
                    let v = c[i] * slope[i];
                    g[i] = v.midpoint();
                    constant = constant + c[i] * base[i] + (v - p(g[i])) * dx[i];
                }
                best = best.max(valid(constant + p(linked_max(k, step, g)?))?.upper());
            }
        }
        valid(d.scale * p(best) + ab[0] * d.a + ab[1] * d.b)
    }
}
