//! Use two amplitude anchors and a shape contrast to enclose all designs.
use super::*;

impl Domain {
    pub(super) fn cancel(&self, fields: [Band; 3]) -> Option<Cancel> {
        let [a, b, f] = &self.at;
        let h0 = a.h.mid.midpoint();
        let h1 = b.h.mid.midpoint();
        let y = fields.map(|w| w.mid.midpoint());
        let f0 = f.h.mid.midpoint();
        let [c0, c1, c2] = self
            .at
            .each_ref()
            .map(|u| u.residual[self.third].mid.midpoint());
        let det = 1. - f0 * h1;
        let (l0, lc) = if det.abs() > 1e-8 {
            ((y[2] - f0 * y[1]) / det, (c2 - f0 * c1) / det)
        } else {
            (0., 0.)
        };
        let geom = c0 - c1 - (h0 - h1) * lc;
        let g = if geom.abs() > 1e-9 {
            (y[0] - y[1] - (h0 - h1) * l0) / geom
        } else {
            0.
        };
        let l = l0 - g * lc;
        let gamma = valid(p(g))?;
        let lambda = valid(p(l))?;
        let mu = valid(p(y[1] - h1 * l - g * c1))?;
        let mut parts = [I::ZERO; 3];
        let mut residual = [Band::ZERO; 3];
        for i in 0..3 {
            let k = self.state[i + 3];
            let (c, e) = if i == 2 { (mu, lambda) } else { (lambda, mu) };
            let mut field = fields[i].residual(c, self.at[i].h, e);
            field.add_scaled(-gamma, self.at[i].residual[self.third]);
            residual[i] = field;
            parts[i] = field.range(k - p(k.midpoint()))?;
        }
        let leading = valid(gamma * self.state[2])?;
        Some(Cancel {
            lambda,
            mu,
            gamma,
            parts,
            leading,
            residual,
        })
    }

    fn affine(
        &self,
        lambda: I,
        mu: I,
        gamma: I,
        residual: [Band; 3],
        extra: [I; 2],
        center: I,
    ) -> Option<Affine> {
        let ac = p(self.a.midpoint());
        let bc = p(self.b.midpoint());
        let tc = p(self.state[2].midpoint());
        let ax = lambda + extra[0];
        let bx = mu + extra[1] + gamma * tc;
        let mut planar = Affine::ZERO;
        planar.basis[0] = ax * p((self.a - ac).magnitude());
        planar.basis[1] = bx * p((self.b - bc).magnitude());
        planar.basis[2] = gamma * p((self.state[2] - tc).magnitude()) * p(self.b.upper());
        planar.error = ax * ac + bx * bc - center;
        for (j, mass) in [self.w * self.share, self.w * (I::ONE - self.share), self.z]
            .into_iter()
            .enumerate()
        {
            let k = self.state[3 + j];
            let dk = k - p(k.midpoint());
            let band = residual[j];
            let c = p(band.first.midpoint());
            planar.basis[j + 3] = p(mass.upper()) * p(dk.magnitude()) * c;
            let err = both(
                (band.slope - c) * dk,
                (band.first - c) * dk + p(0.5) * band.second * dk.square(),
            )?;
            planar.error = planar.error + mass * (band.mid + err);
        }

        Some(planar)
    }

    pub(super) fn constraints(&self, state: &chart::State) -> Option<Vec<Affine>> {
        let mut cuts = Vec::with_capacity(12);
        let mut rate = [Affine::ZERO; 3];
        let mut raw = rate;
        for (i, u) in [self.w * self.share, self.w * (I::ONE - self.share), self.z]
            .into_iter()
            .enumerate()
        {
            let mut fields = [Band::ZERO; 3];
            fields[i] = (if i == 2 { self.at[i].e } else { self.at[i].l }).inverse()?;
            let Cancel {
                lambda,
                mu,
                gamma,
                residual,
                ..
            } = self.cancel(fields)?;
            raw[i] = self.affine(lambda, mu, gamma, residual, [I::ZERO; 2], I::ZERO)?;
            let k = self.state[i + 3];
            let h = p(valid(k - p(k.midpoint()))?.magnitude());
            let mid = p(u.midpoint());
            rate[i].error = k;
            if mid.lower() > 0. {
                rate[i].basis[i + 3] = p(u.upper()) * h / mid;
                rate[i].error = p(k.midpoint()) + (I::ONE - u / mid) * (k - p(k.midpoint()));
            }
        }
        let mut add = |c: [I; 3], v: I| {
            let mut line = Affine::ZERO;
            line.error = v;
            for i in 0..3 {
                line.add(c[i], &raw[i]);
            }
            cuts.push(line);
        };
        let o = I::ONE;
        for side in [0, 1] {
            let sign = if side == 0 { o } else { -o };
            let a = p(ends(state[7])[side]);
            let b = p(ends(state[8])[side]);
            add([sign * (o - a), -sign * a, I::ZERO], I::ZERO);
            add([-sign * b, -sign * b, sign * (o - b)], I::ZERO);
            add([sign; 3], -sign * p(ends(state[9])[side]));
        }
        for (i, j, k) in [(0, 1, 10), (1, 2, 11), (0, 2, 12)] {
            for side in [0, 1] {
                let sign = if side == 0 { o } else { -o };
                let mut v = Affine::ZERO;
                v.error = -sign * p(ends(state[k])[side]);
                v.add(sign, &rate[j]);
                v.add(-sign, &rate[i]);
                cuts.push(v);
            }
        }
        Some(cuts)
    }

    pub(super) fn readouts(&self, table: &Tables, log: bool) -> Option<Vec<Readout>> {
        let [s, m, f] = &self.at;
        let share = self.share;
        let mut out = Vec::with_capacity(table.late.len());
        for (i, &late) in table.late.iter().enumerate() {
            let v = [s.residual[i], m.residual[i], f.residual[i]];
            let reference = if late { self.b } else { self.a };
            let avg = mix(share, v[0].val, v[1].val);
            let earlier = mix(
                if late { share } else { self.p_early },
                s.relative[i],
                m.relative[i],
            );
            let factor = if late {
                mix(self.t, earlier, f.relative[i])
            } else {
                mix(self.q, f.relative[i], earlier)
            };
            // All forms enclose the same value for any admissible point.
            // A disjoint pair of valid ranges proves an empty preimage.
            let mut range = valid(reference * factor)?;
            if !clip(&mut range, reference + self.w * avg + self.z * v[2].val)? {
                return Some(vec![]);
            }
            let h = (avg - self.h * v[2].val) / self.det;
            let g = v[2].val - self.f * h;
            if !clip(&mut range, reference + self.a * g + self.b * h)? {
                return Some(vec![]);
            }
            let Cancel {
                lambda,
                mu,
                gamma,
                parts: [r0, r1, r2],
                residual,
                leading,
            } = self.cancel(v)?;
            let remainder = self.w * mix(share, r0, r1) + self.z * r2;
            let a = if late { I::ZERO } else { I::ONE };
            let b = I::ONE - a;
            if !clip(
                &mut range,
                self.a * (lambda + a) + self.b * (mu + b + leading) + remainder,
            )? {
                return Some(vec![]);
            }
            if i == self.third && !clip(&mut range, self.b * (I::ONE + self.state[2]))? {
                return Some(vec![]);
            }
            if log && range.lower() <= 0. && !clip(&mut range, table.raw_range[i])? {
                return Some(vec![]);
            }
            let center = p(range.midpoint());
            let (prediction, prediction0) = if log {
                (valid(range.ln())?, valid(center.ln())?)
            } else {
                (range, center)
            };
            // This sensitivity score controls the order of splitting only.
            let mut change = [
                self.a * (lambda + a),
                self.b * (mu + b + leading),
                self.b * gamma,
                self.w
                    * share
                    * (v[0].slope - lambda * s.h.slope - gamma * s.residual[self.third].slope),
                self.w
                    * (I::ONE - share)
                    * (v[1].slope - lambda * m.h.slope - gamma * m.residual[self.third].slope),
                self.z * (v[2].slope - mu * f.h.slope - gamma * f.residual[self.third].slope),
            ]
            .map(|x| x.magnitude());
            if i == self.third && i != table.anchors[1] {
                change = [0., range.upper(), self.b.upper(), 0., 0., 0.];
            }
            let bc = p(self.b.midpoint());
            let tc = p(self.state[2].midpoint());
            let mut planar = self.affine(lambda, mu, gamma, residual, [a, b], center)?;
            if i == self.third && i != table.anchors[1] {
                planar.basis = [
                    I::ZERO,
                    (I::ONE + tc) * p((self.b - bc).magnitude()),
                    p((self.state[2] - tc).magnitude()) * p(self.b.upper()),
                    I::ZERO,
                    I::ZERO,
                    I::ZERO,
                ];
                planar.error = bc * (I::ONE + tc) - center;
            }
            // Sensitivity at fixed A,B and rates before using T.
            let share_change =
                (self.w * (v[0].val - v[1].val - (s.h.val - m.h.val) * g)).magnitude();
            out.push(Readout {
                share_change,
                planar,
                second: I::ZERO,
                range,
                center,
                prediction,
                prediction0,
                grad: I::ZERO,
                gradient_box: I::ZERO,
                common: [a + lambda, b + mu, gamma],
                residual,
                energy: 0.,
                change,
            });
        }
        Some(out)
    }
}
