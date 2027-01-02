//! Add one complete patient trajectory to the common price.
use super::*;

// For a homogeneous two-dimensional upper quadratic on [0,1]^2,
// a nonzero maximum occurs on u=1 or v=1. The mixed coefficient is
// bounded in magnitude, and the diagonal coefficients keep their sign.
fn edge(diag: [I; 2], cross: I) -> Option<I> {
    let cross = p(valid(cross)?.magnitude());
    let diag = [p(valid(diag[0])?.upper()), p(valid(diag[1])?.upper())];
    let mut best = valid(diag[0] + diag[1] + p(2.) * cross)?.upper().max(0.);
    for i in 0..2 {
        if diag[i].upper() < -cross.upper() {
            best = best.max(valid(diag[1 - i] + cross.square() / (-diag[i]))?.upper());
        }
    }
    Some(p(best))
}

// If log P is concave in the raw response along this chord then
// log(P/P0) <= v-y/2, y>=0, y<=D and v^2<=a y. Bound the exponential
// jointly in v and y rather than discarding this dependence.
fn joint_curvature(t: I, ratio: I, size: I, observations: usize) -> Option<(I, I)> {
    let a = p(valid(ratio)?.upper());
    let d = p(valid(size)?.upper());
    if t.upper() >= 2. || d.upper() >= 1.5 || a.lower() <= 0. || d.lower() <= 0. {
        return None;
    }
    // Lower bound on the secant loss 2(1-exp(-D/2))/D.
    let delta = p(valid(I::ONE - p(0.25) * d + d.square() * (p(8.) - d) / p(192.))?.lower());
    // Positive v. Enclose phi(v)-1-c(exp(v)-1) term by term,
    // majorizing the positive tail of phi from v^3 by a geometric sum.
    let c = valid(delta / a)?;
    let needed = if (p(3.) * c).lower() >= 1. {
        0.
    } else {
        let positive = |x: I| Some(p(valid(x)?.upper().max(0.)));
        let q1 = positive(I::ONE / p(3.) - c)?;
        let q2 = positive(I::ONE / p(12.) - c * p(0.5))?;
        let q3 = positive((I::ONE / (p(10.) * (p(6.) - t))) - c / p(6.))?;
        valid(t * (q1 + t * (q2 + t * q3)))?.upper()
    };

    // Negative v. Any nonnegative premium gives a valid trade-off
    // between rank-one and diagonal terms. Choose a scale based on
    // the average standardized gradient energy per observation.
    let alpha = I::ONE - p(0.25) * t;
    let r = a.upper() / observations as f64;
    let u = delta.lower() * d.upper();
    let proposal = 0.5 * (delta.lower() - alpha.lower() * r) * (d.upper() / r).sqrt();
    let extra = p(needed.max(proposal.min(4.)));
    // A tangent anywhere in [0,t] bounds the convex function
    // H(s)=delta exp(-s)+(extra s^2+alpha s^3/3)/D from below.
    // Aim at its minimum using sqrt and simple (unverified) Newton
    // steps for a proposal only. The interval evaluation is decisive.
    let h = extra.upper();
    let b = alpha.upper();
    let mut z = (u / (h + (h * h + b * u).sqrt())).clamp(0., t.upper());
    for _ in 0..2 {
        let w = u * (-z).exp();
        z = (z - (z * (2. * h + b * z) - w) / (2. * (h + b * z) + w)).clamp(0., t.upper());
    }
    let z = valid(p(z))?;
    let e = delta * (-z).exp();
    let at = e + (extra + alpha * z / p(3.)) * z.square() / d;
    let slope = (p(2.) * extra + alpha * z) * z / d - e;
    let lower = valid(at + slope * (I::new(0., t.upper()) - z))?
        .lower()
        .min(delta.lower());
    if lower <= 0. {
        return None;
    }
    Some((valid(I::ONE + extra)?, p(lower)))
}

// Tighten the *averaged* second derivative in the log-density
// remainder, never the pointwise Hessian in a derivative test.
fn average_log_derivative(q: I, residual: I, d0: I, relative: I) -> I {
    if q.upper() >= 0. {
        return q;
    }
    // Under density 2(1-t) on [0,1] the mean is 1/3. Apply Jensen
    // to (1 + residual - ln(1+x))/(1+x)^2 and integrate t/(1+t) >= t/(1+x)
    // over [0,x] for a quadratic upper bound on ln(1+x), x >= 0.
    let x = p((relative / p(3.)).upper());
    let bound = -(I::ONE + residual - x + p(0.5) * x.square() / (I::ONE + x))
        * (d0 / (I::ONE + x)).square();
    if bound.is_valid() && bound.upper() >= q.lower() {
        I::new(q.lower(), q.upper().min(bound.upper()))
    } else {
        q
    }
}

impl Patient {
    pub(super) fn add(&self, rows: &mut [Readout], term: &mut Term) -> Option<()> {
        let mut dist = I::ZERO;
        let mut center = I::ZERO;
        for r in &self.rows {
            let u = &rows[r.design];
            dist = dist + ((r.observed - u.prediction) * r.precision).square();
            center = center + ((r.observed - u.prediction0) * r.precision).square();
        }
        valid(dist)?;
        let fx = valid((self.log_factor - p(0.5) * dist).exp())?;
        let f0 = valid((self.log_factor - p(0.5) * center).exp())?;
        term.raw = term.raw + fx;
        term.value = term.value + f0;
        let mut diag = [I::ZERO; 2];
        let mut cross = I::ONE;
        let mut width2 = I::ZERO;
        let mut sig = 0_f64;
        let mut plane = Affine::ZERO;
        // Keep short paths on the stack. Preserve the averaged
        // curvature of every record in longer trajectories too.
        let mut curvature = [I::ZERO; 2];
        let mut rest = Vec::new();
        let short = self.rows.len() <= 2;
        let mut amplitude = I::ZERO;
        let mut ratio = I::ZERO;
        let mut size = I::ZERO;
        let mut first = [I::ZERO; 2];
        let mut second = [I::ZERO; 2];
        for (i, r) in self.rows.iter().enumerate() {
            let u = &mut rows[r.design];
            let z = (r.observed - u.prediction) * r.precision;
            let z0 = (r.observed - u.prediction0) * r.precision;
            let mut der = r.precision;
            let mut der0 = der;
            let mut extra = I::ZERO;
            if self.log_scale {
                der = der / u.range;
                der0 = der0 / u.center;
                extra = r.observed - u.prediction;
                if !short {
                    sig = sig.max(valid(r.precision.reciprocal())?.upper());
                }
            }
            let g = f0 * z0 * der0;
            term.dual = term.dual - g * u.center;
            u.grad = u.grad + g;
            u.gradient_box = u.gradient_box + fx * z * der;
            u.energy += fx.upper() * der0.midpoint().powi(2);
            let center_radius = p(valid(u.range - u.center)?.magnitude());
            let radius = center_radius * der;
            if !short {
                width2 = width2 + radius.square();
            }
            plane.add(z0 * der0, &u.planar);
            let scaled = valid(z0 * (center_radius * der0))?;
            amplitude = amplitude + p(scaled.magnitude());
            let q = -(I::ONE + extra) * der.square();
            let q = if self.log_scale {
                average_log_derivative(
                    q,
                    r.observed - u.prediction0,
                    der0,
                    center_radius / u.center,
                )
            } else {
                q
            };
            if ratio.is_valid() && valid(q)?.upper() < 0. {
                let rho = p(-q.upper());
                ratio = ratio + (z0 * der0).square() / rho;
                size = size + rho * center_radius.square();
            } else {
                ratio = I::new(1., 0.);
            }
            if i < 2 {
                curvature[i] = q;
                first[i] = scaled;
                second[i] = q * center_radius.square();
                diag[i] = (z.square() - I::ONE - extra) * fx * radius.square();
                cross = cross * (z * radius);
            } else {
                rest.push(q);
            }
        }
        // In standardized coordinates H_i=P_i(zz'-I-Diag(sigma*z))
        // for log outputs, with the last term zero for raw outputs.
        let mut bound = if short {
            if self.rows.len() < 2 {
                cross = I::ZERO;
            }
            edge(diag, cross * fx)?.upper()
        } else {
            let bounded = |t: f64| p(t.clamp(dist.lower().max(0.), dist.upper().max(0.)));
            let v = bounded(3.);
            let d = bounded(1.);
            let root = if sig > 0. {
                // sqrt via x/r+r >= 2 sqrt(x), no assumption on sqrt rounding.
                let r = p(d.upper().sqrt().max(1e-100));
                p(0.5) * (d / r + r)
            } else {
                I::ZERO
            };
            let rho = valid(
                (v - I::ONE) * (self.log_factor - p(0.5) * v).exp()
                    + p(sig) * root * (self.log_factor - p(0.5) * d).exp(),
            )?;
            valid(p(rho.upper().max(0.)) * width2)?.upper()
        };
        // Upper Taylor model in the *log* density. On each chord
        // P/P0=exp(v+q/2), v linear, q<=sum d_j x_j^2.
        // exp(v)-1-v <= phi(max |v|) v^2/2. For exp(v+q/2)-exp(v),
        // use P/P0 and exp(v) as the endpoints of the MVT slope.
        let v = valid(amplitude)?;
        if v.upper() < 6. {
            let t = p(v.upper().max(1e-4));
            let (weight, k) = if let Some((a, b)) = joint_curvature(t, ratio, size, self.rows.len())
            {
                (valid(f0 * a)?, valid(f0 * b)?)
            } else {
                let e = t.exp();
                let phi = valid(p(2.) * (e - I::ONE - t) / t.square())?;
                (
                    valid(f0 * phi)?,
                    valid(fx.hull(f0 * I::new(e.reciprocal().lower(), e.upper())))?,
                )
            };
            term.quadratic.update(weight, &plane);
            for (r, h) in self.rows.iter().zip(curvature.into_iter().chain(rest)) {
                let u = &mut rows[r.design];
                u.second = u.second + k * h;
            }
            if self.rows.len() <= 2 {
                let dd = [0, 1].map(|i| weight * first[i].square() + k * second[i]);
                bound = bound.min(edge(dd, weight * first[0] * first[1])?.upper());
            }
        } else {
            term.quadratic.disabled = true;
        }
        term.radial = term.radial + p(0.5) * p(bound);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn curvature_contact_and_fallback_thresholds() {
        for d in [0.015625, 0.125, 0.5, 1.] {
            let switch = 3_f64 * (1. - d / 4. + d * d * (8. - d) / 192.);
            for a in [switch.next_down(), switch, switch.next_up()] {
                for t in [0.125, 0.75, 1.875] {
                    let (h, k) = joint_curvature(p(t), p(a), p(d), 4).unwrap();
                    for j in -8..=8 {
                        let v = p((j as f64 / 8.) * t);
                        let y = v.square() / p(a);
                        if y.upper() > d {
                            continue;
                        }
                        for loss in [y, p(d)] {
                            let actual = (v - p(0.5) * loss).exp();
                            let bound = I::ONE + v + p(0.5) * (h * v.square() - k * loss);
                            assert!(actual.lower() <= bound.upper());
                        }
                    }
                }
            }
        }
        for (t, a, d) in [(0.01, 0., 0.2), (2., 1., 0.5), (1., 1., 1.5), (1., 1., 0.)] {
            assert!(joint_curvature(p(t), p(a), p(d), 1).is_none());
        }
    }

    #[test]
    fn coupled_majorant_covers_negative_and_positive_projections() {
        let mut trials = 0;
        for t in [1.0e-4, 0.01, 0.15, 0.5, 0.95, 1.2, 1.99].map(p) {
            for a in [1.0e-6, 0.125, 0.5, 1., 2., 3., 6., 16., 256.].map(p) {
                for size in [1.0e-7, 0.0625, 0.25, 0.8, 1., 1.49].map(p) {
                    for rows in [1, 2, 5] {
                        let Some((alpha, k)) = joint_curvature(t, a, size, rows) else {
                            continue;
                        };
                        for i in [1., 2., 4., 7., 8.] {
                            let y = p((i / 8.) * size.lower());
                            let max = t.lower().min((a.lower() * y.lower()).sqrt());
                            for j in -8..=8 {
                                let v = p((j as f64 / 8.) * max);
                                if v.square().upper() > (a * y).lower() {
                                    continue;
                                }
                                let lhs = (v - p(0.5) * y).exp();
                                let rhs = I::ONE + v + p(0.5) * (alpha * v.square() - k * y);
                                assert!(
                                    lhs.lower() <= rhs.upper(),
                                    "t={t:?} a={a:?} D={size:?} v={v:?} y={y:?}"
                                );
                                trials += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(trials > 40000);
    }

    #[test]
    fn log_curvature_is_an_average_along_the_chord() {
        let mut improved = false;
        for residual in [-1.25, -0.75, -0.25, 0., 0.25, 2.].map(p) {
            for radius in [1. / 1024., 1. / 32., 0.125, 0.5, 0.875] {
                let x = I::ONE + I::symmetric(radius);
                let full = -(I::ONE + residual - x.ln()) / x.square();
                let q = average_log_derivative(full, residual, I::ONE, p(radius));
                improved |= q.upper() < full.upper();
                for j in -16..=16 {
                    let delta = p(radius * (j as f64 / 16.));
                    let h = (I::ONE + delta).ln();
                    let actual = p(2.) * residual * (h - delta) - h.square();
                    let predicted = q * delta.square();
                    assert!(
                        actual.lower() <= predicted.upper() && predicted.lower() <= actual.upper()
                    );
                }
            }
        }
        assert!(improved);
    }

    // Evaluate the pointwise upper polynomial at independent raw
    // displacements, so a loose maximization over a box cannot mask
    // an incorrect coefficient or a missing cross term.
    #[test]
    fn short_trajectory_chords_with_unequal_assays() {
        for (n, repeated) in [
            (1, false),
            (2, false),
            (2, true),
            (3, false),
            (3, true),
            (4, false),
            (4, true),
        ] {
            for log in [false, true] {
                let output = |x: I| if log { x.ln() } else { x };
                for a in [-4., -1.25, -0.5, 0., 0.875, 3.] {
                    for b in [-2., 0.375, 1.75] {
                        let precision = [2., 4., 1.5, 2.];
                        let z = [a, b, -a / 2., -2.25];
                        let origin = [0.5, 1.5, 0.75, 1.];
                        let r = [0.03125, 0.0625, 0.046875, 0.0625];
                        let person = Patient {
                            log_scale: log,
                            log_factor: p(0.5),
                            rows: (0..n)
                                .map(|j| Record {
                                    design: if repeated { 0 } else { j },
                                    observed: p(output(p(origin[if repeated { 0 } else { j }]))
                                        .midpoint()
                                        + z[j] / precision[j]),
                                    precision: p(precision[j]),
                                })
                                .collect(),
                        };
                        for index in 0..5_usize.pow(if repeated { 1 } else { n as u32 }) {
                            let mut code = index;
                            let mut actual = I::ZERO;
                            let mut raw = [I::ZERO; 4];
                            let mut rows = Vec::new();
                            for (j, rec) in person.rows.iter().enumerate() {
                                if j > 0 && repeated {
                                    actual = actual
                                        + ((rec.observed - output(raw[0])) * rec.precision)
                                            .square();
                                    continue;
                                }
                                let delta = r[j] * (code % 5) as f64 / 2. - r[j];
                                code /= 5;
                                raw[j] = p(origin[j] + delta);
                                let range = I::new(origin[j] - r[j], origin[j] + r[j]);
                                let mut planar = Affine::ZERO;
                                planar.error = p(delta);
                                let center = p(origin[j]);
                                rows.push(Readout {
                                    range,
                                    center,
                                    prediction: output(range),
                                    prediction0: output(center),
                                    grad: I::ZERO,
                                    gradient_box: I::ZERO,
                                    energy: 0.,
                                    change: [0.; 6],
                                    share_change: 0.,
                                    common: [I::ZERO; 3],
                                    residual: [Band::ZERO; 3],
                                    planar,
                                    second: I::ZERO,
                                });
                                actual = actual
                                    + ((rec.observed - output(raw[j])) * rec.precision).square();
                            }
                            let density = (person.log_factor - p(0.5) * actual).exp();
                            let mut term = Term::ZERO;
                            person.add(&mut rows, &mut term).unwrap();
                            let mut linear = term.value + term.dual;
                            for (row, m) in rows.iter().zip(raw) {
                                linear = linear + row.grad * m;
                                term.quadratic.update(row.second, &row.planar);
                            }
                            let check = term.quadratic.limit().unwrap();
                            assert!(
                                density.lower() <= (linear + check).upper(),
                                "bad directional upper on {z:?}, log={log}, x={raw:?}"
                            );
                            assert!(density.lower() <= (linear + term.radial).upper());
                        }
                    }
                }
            }
        }
    }
}
