//! Keep a common displacement in all normalized readouts. Apply one
//! supporting plane per residual, then a certified chord to the price.
//! Keep the quadratic in each scale by letting the tangent residual
//! depend on the scale. The result is affine in the common displacement
//! at fixed scales, so shape vertices and two parabolas suffice.
mod parabolas;
mod target;
use super::{gaussian, price, Cell, OdeScaling, I};
use pharmsol::regions::{rounding_supported, AffineReadout, GaussianBand, OdePatch};

struct Line {
    c: I,
    energy: I,
    probe: f64,
    alpha: Vec<I>,
    beta: Vec<I>,
    errors: Vec<(I, I, I)>,
}
impl Line {
    fn new(d: usize, c: I) -> Self {
        Self {
            c,
            energy: I::ZERO,
            probe: 0.,
            alpha: vec![I::ZERO; d + 1],
            beta: vec![I::ZERO; d + 1],
            errors: vec![],
        }
    }
    // Linearize -|y-s μ|²/2 using d=y-m u for trial u,m.
    // The resulting affine function of s has a slope affine in
    // the same shape displacement for every patient.
    fn plane(&self, m: I, coeff: &mut [I]) -> Option<I> {
        for ((x, &a), &b) in coeff.iter_mut().zip(&self.alpha).zip(&self.beta) {
            *x = a - m * b;
        }
        let mut r = I::ZERO;
        for &(y, u, e) in &self.errors {
            r = r + (y - m * u) * e;
        }
        if !r.is_valid() {
            return None;
        }
        coeff[0] = coeff[0] + I::point(r.upper());
        let c = self.c + m.square() * self.energy;
        c.is_valid().then_some(c)
    }
}
enum Restriction {
    // H in [K] s, [K]=H s, or s F in [R] t.
    Direct(usize, I),
    Product(usize, I),
    Gain(usize, I),
}
// Additional physical inequalities after changing shape coordinates.
// The first two forms have the same endpoints as the physical K.
#[derive(Clone, Copy)]
enum Link {
    Mixed(usize, usize, I, bool),
    Sum(usize, usize, I),
}
pub(super) struct Strip {
    links: Vec<Link>,
    patients: Vec<[Line; 2]>,
    constraints: Vec<Restriction>,
    center: Vec<f64>,
    v: Vec<I>,
}

fn linear(a: &[I], v: &[I]) -> I {
    a[1..].iter().zip(v).fold(a[0], |s, (&b, &x)| s + b * x)
}
impl Strip {
    #[allow(clippy::too_many_arguments)]
    pub fn affine(
        rows: &[GaussianBand],
        forms: &[Vec<AffineReadout>],
        unit: &Cell,
        q: &[I],
        mask: &[Vec<bool>],
        scale: &OdeScaling,
        physical: &[(f64, f64)],
        gain: Option<(usize, I)>,
        hint: Option<[f64; 2]>,
    ) -> Option<Self> {
        if q.len() != rows.len() || rows.len() != mask.len() || rows.len() != forms.len() {
            return None;
        }
        let d = unit.len();
        let center = unit.iter().map(|&(l, h)| l.midpoint(h)).collect::<Vec<_>>();
        let v = unit
            .iter()
            .zip(&center)
            .map(|(&(l, h), &m)| I::new(l, h) - I::point(m))
            .collect::<Vec<_>>();
        let shift = hint.and_then(|s| target::shift(rows, forms, q, mask, &v, s, 0.65));
        let mut patients = vec![];
        for (((r, &w), flags), a) in rows.iter().zip(q).zip(mask).zip(forms) {
            if r.readings.len() != flags.len() || flags.len() != a.len() {
                return None;
            }
            let mut line = [Line::new(d, r.normalization - w), Line::new(d, I::ZERO)];
            for ((&(y, _), &group), f) in r.readings.iter().zip(flags).zip(a) {
                if f.direction.len() != d {
                    return None;
                }
                let h = &mut line[usize::from(group)];
                let x = I::point(f.offset.midpoint());
                let rem = f.offset - x;
                let u = shift
                    .as_ref()
                    .and_then(|z| {
                        let v = x.midpoint()
                            + f.direction
                                .iter()
                                .zip(z)
                                .map(|(b, d)| b.midpoint() * d)
                                .sum::<f64>();
                        v.is_finite().then(|| I::point(v))
                    })
                    .unwrap_or(x);
                if !rem.is_valid() {
                    return None;
                }
                h.c = h.c - I::point(0.5) * y.square();
                h.energy = h.energy + I::point(0.5) * u.square();
                h.errors.push((y, u, rem));
                h.probe += 0.5 * x.midpoint().powi(2);
                h.alpha[0] = h.alpha[0] + y * x;
                h.beta[0] = h.beta[0] + u * x;
                for (j, &g) in f.direction.iter().enumerate() {
                    if v[j] == I::ZERO {
                        continue;
                    }
                    h.alpha[j + 1] = h.alpha[j + 1] + y * g;
                    h.beta[j + 1] = h.beta[j + 1] + u * g;
                }
            }
            patients.push(line);
        }
        let constraints = Self::restrictions(scale, physical, gain)?;
        Some(Self {
            links: vec![],
            patients,
            constraints,
            center,
            v,
        })
    }
    // Guide the decision to split a scale or the shape. This is
    // neither a feasible lower bound nor a term in the upper bound.
    pub fn guess(&self) -> Vec<[f64; 5]> {
        self.patients
            .iter()
            .map(|[a, b]| {
                [
                    a.c.midpoint() + b.c.midpoint(),
                    a.alpha[0].midpoint(),
                    a.probe,
                    b.alpha[0].midpoint(),
                    b.probe,
                ]
            })
            .collect()
    }
    pub fn from(
        patch: &OdePatch,
        unit: &Cell,
        q: &[I],
        mask: &[Vec<bool>],
        scale: &OdeScaling,
        physical: &[(f64, f64)],
        gain: Option<(usize, I)>,
    ) -> Option<Self> {
        let v = patch.displacement(unit).ok()?;
        let rows = patch.measured()?;
        if q.len() != rows.len() || rows.len() != mask.len() {
            return None;
        }
        let d = v.len();
        let mut quad = Vec::new();
        for (i, &u) in v.iter().enumerate() {
            for (j, &z) in v.iter().enumerate().skip(i) {
                quad.push(if i == j {
                    u.square()
                } else {
                    I::point(2.) * u * z
                });
            }
        }
        let mut patients = vec![];
        for ((r, &w), flags) in rows.iter().zip(q).zip(mask) {
            if r.readings.len() != flags.len() {
                return None;
            }
            let mut line = [Line::new(d, r.normalization - w), Line::new(d, I::ZERO)];
            for (&(y, z), &group) in r.readings.iter().zip(flags) {
                if z.curvature.len() != quad.len() || z.gradient.len() != d {
                    return None;
                }
                let h = &mut line[usize::from(group)];
                let rem = quad
                    .iter()
                    .zip(&z.curvature)
                    .fold(I::ZERO, |s, (&p, &a)| s - p * a);
                let x = y - z.value;
                if !rem.is_valid() || !x.is_valid() {
                    return None;
                }
                let u = I::point(x.midpoint());
                h.c = h.c - I::point(0.5) * y.square();
                h.energy = h.energy + I::point(0.5) * u.square();
                h.errors.push((y, u, rem));
                h.probe += 0.5 * x.midpoint().powi(2);
                h.alpha[0] = h.alpha[0] + y * x;
                h.beta[0] = h.beta[0] + u * x;
                for (j, &g) in z.gradient.iter().enumerate() {
                    if v[j] == I::ZERO {
                        continue;
                    }
                    h.alpha[j + 1] = h.alpha[j + 1] - y * g;
                    h.beta[j + 1] = h.beta[j + 1] - u * g;
                }
            }
            patients.push(line);
        }
        let constraints = Self::restrictions(scale, physical, gain)?;
        Some(Self {
            links: vec![],
            patients,
            constraints,
            center: patch.anchor().to_vec(),
            v,
        })
    }
    /// Untrusted split priority. Measure how much the independent
    /// absolute slopes of the two channels over all patients exceed
    /// their joint absolute slope. The output cannot exclude a box.
    pub fn cancellation(&self, uv: [f64; 2]) -> Vec<f64> {
        let d = self.v.len();
        let log = self
            .guess()
            .into_iter()
            .map(|[a, b, c, h, f]| {
                let [s, t] = uv;
                a + s * (b - s * c) + t * (h - t * f)
            })
            .collect::<Vec<_>>();
        let peak = log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = vec![0.; d];
        let mut abs = sum.clone();
        for (pair, z) in self.patients.iter().zip(log) {
            let w = ((z - peak) * 0.5).exp();
            if w <= 1e-12 || !w.is_finite() {
                continue;
            }
            for k in 0..d {
                if self.v[k] == I::ZERO {
                    continue;
                }
                let mut a = 0.;
                let mut b = 0.;
                for (u, p) in uv.into_iter().zip(pair) {
                    let g = (p.alpha[k + 1].midpoint() - u * p.beta[k + 1].midpoint())
                        * u
                        * self.v[k].magnitude();
                    a += g;
                    b += g.abs();
                }
                sum[k] += w * a;
                abs[k] += w * b;
            }
        }
        abs.into_iter()
            .zip(sum)
            .map(|(a, b)| (a - b.abs()).max(0.))
            .collect()
    }
    pub fn links(
        &mut self,
        rate: Option<(usize, usize, I, bool)>,
        difference: Option<(usize, usize, I)>,
    ) {
        if let Some((j, f, k, ratio)) = rate {
            self.links.push(Link::Mixed(j, f, k, ratio));
        }
        if let Some((a, b, k)) = difference {
            self.links.push(Link::Sum(a, b, k));
        }
    }
    fn restrictions(
        scale: &OdeScaling,
        physical: &[(f64, f64)],
        gain: Option<(usize, I)>,
    ) -> Option<Vec<Restriction>> {
        let mut constraints = Vec::new();
        for &(j, ratio) in &scale.partners {
            let &(l, h) = physical.get(j)?;
            let limits = I::new(l, h);
            constraints.push(if ratio {
                Restriction::Direct(j, limits)
            } else {
                Restriction::Product(j, limits)
            });
        }
        if let Some((j, limits)) = gain {
            constraints.push(Restriction::Gain(j, limits));
        }
        Some(constraints)
    }
    // At each extreme pair (s,t) maximize the affine expression
    // in the shape. A single set of signed multipliers must work
    // simultaneously at all four corners.
    fn maximum(&self, constant: I, a: &[I], b: &[I], s: I, t: I, slacks: bool) -> Option<f64> {
        let slope = |j: usize, s: I, t: I| a[j + 1] * s + b[j + 1] * t;
        let mut shifts = vec![];
        if slacks {
            for c in &self.constraints {
                let (j, limits) = match *c {
                    Restriction::Direct(j, r)
                    | Restriction::Product(j, r)
                    | Restriction::Gain(j, r) => (j, r),
                };
                let k = slope(j, I::point(s.midpoint()), I::point(t.midpoint())).midpoint();
                let lambda = match c {
                    Restriction::Direct(..) => k,
                    _ => k / s.midpoint(),
                };
                if !lambda.is_finite() || lambda == 0. {
                    continue;
                }
                let end = if lambda > 0. {
                    limits.upper()
                } else {
                    limits.lower()
                };
                let p = I::point(end);
                let offset = match c {
                    Restriction::Direct(..) => s * p,
                    Restriction::Product(..) => p,
                    Restriction::Gain(..) => t * p,
                };
                let mult = match c {
                    Restriction::Direct(..) => I::ONE,
                    _ => s,
                };
                let trial = I::point(lambda) * (offset - mult * I::point(self.center[j]));
                // Only a heuristic choice to skip unhelpful multipliers.
                if trial.midpoint() > k.abs() * self.v[j].magnitude() {
                    continue;
                }
                shifts.push((j, c, I::point(lambda), p));
            }
        }
        let mut high = f64::NEG_INFINITY;
        for u in [s.lower(), s.upper()].map(I::point) {
            for w in [t.lower(), t.upper()].map(I::point) {
                let mut value = constant + a[0] * u + b[0] * w;
                for (j, &v) in self.v.iter().enumerate() {
                    if v == I::ZERO {
                        continue;
                    }
                    let mut rate = slope(j, u, w);
                    for &(axis, c, l, k) in &shifts {
                        if j != axis {
                            continue;
                        }
                        let (cost, mult) = match c {
                            Restriction::Direct(..) => (u * k, I::ONE),
                            Restriction::Product(..) => (k, u),
                            Restriction::Gain(..) => (w * k, u),
                        };
                        value = value + l * (cost - mult * I::point(self.center[j]));
                        rate = rate - l * mult;
                    }
                    value = value + rate * v;
                }
                if !value.is_valid() {
                    return None;
                }
                high = high.max(value.upper());
            }
        }
        gaussian::log_upper(high)
    }
    fn planes(&self, s: I, t: I, cap: &[f64]) -> Option<f64> {
        if self.patients.len() != cap.len()
            || !rounding_supported()
            || s.lower() <= 0.
            || t.lower() < 0.
        {
            return None;
        }
        let mut constant = I::ZERO;
        let d = self.v.len() + 1;
        let mut a = vec![I::ZERO; d];
        let mut b = a.clone();
        let mut fa = a.clone();
        let mut fb = a.clone();
        let m = I::point(s.midpoint());
        let n = I::point(t.midpoint());
        for ([x, y], &c) in self.patients.iter().zip(cap) {
            if !c.is_finite() || c < 0. {
                return None;
            }
            if c < 1e-14 {
                constant = constant + I::point(c);
                continue;
            }
            let h = x.plane(m, &mut fa)? + y.plane(n, &mut fb)?;
            let lo = h + s * linear(&fa, &self.v) + t * linear(&fb, &self.v);
            let ceiling = I::point(gaussian::log_upper(c)?);
            let top = ceiling.fast_exp();
            if !lo.is_valid() || !top.is_valid() {
                return None;
            }
            // exp(log k) <= min(exp(T),C). Chord up to log C,
            // then its nonnegative continuation past the endpoint.
            let beta = if lo.lower() < ceiling.lower() {
                price::slope(I::point(lo.lower()), ceiling, top)
            } else {
                I::ZERO
            };
            if beta == I::ZERO || (h + m * fa[0] + n * fb[0]).lower() > ceiling.upper() {
                constant = constant + I::point(c);
                continue;
            }
            constant = constant + top + beta * (h - ceiling);
            for j in 0..d {
                a[j] = a[j] + beta * fa[j];
                b[j] = b[j] + beta * fb[j];
            }
        }
        let direct = self.maximum(constant, &a, &b, s, t, false);
        if self.constraints.is_empty() {
            return direct;
        }
        direct
            .into_iter()
            .chain(self.maximum(constant, &a, &b, s, t, true))
            .reduce(f64::min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;
    use std::f64::consts::TAU;
    #[test]
    fn constrained_joint_planes_cover_both_kinetic_scalings() -> Result<()> {
        for ratio in [true, false] {
            let source = r#"
name = mixed
kind = ode
params = h, f, r, v
states = a,b
outputs = primary, secondary
loss = (1.0-f)*(h/v)+f
dx(a) = bolus(iv)-loss*a
dx(b) = f*a - b
out(primary) = a/v
out(secondary) = b/(r*v)
"#
            .replace("h/v", if ratio { "h/v" } else { "h*v" });
            let y = [(0.7, -0.1), (0.1, 0.6), (0.5, 0.5)];
            let data = Data::new(
                y.into_iter()
                    .enumerate()
                    .map(|(i, (a, b))| {
                        Subject::builder(&i.to_string())
                            .bolus(0., 1., "iv")
                            .observation(1., a, "primary")
                            .observation(1., b, "secondary")
                            .build()
                    })
                    .collect(),
            );
            let mut err = AssayErrorModels::new();
            for label in ["primary", "secondary"] {
                err = err.add(
                    label,
                    AssayErrorModel::additive_fixed(ErrorPoly::new(0.2, 0., 0., 0.), 0.),
                )?;
            }
            let model = npbb::RegionalModel::new(&source, &data, &err, Default::default())?;
            let c = model.ode_circuit()?.unwrap();
            let mask = c.reciprocal_group(2).unwrap();
            let (g, unit) = c.separate_transfer(1).unwrap();
            assert_eq!(g, mask);
            let scale = OdeScaling {
                pivot: 3,
                partners: vec![(0, ratio)],
            };
            let physical = [(0.25, 1.2), (0., 1.), (0.2, 1.2), (1., 4.)];
            let charge = [I::point(-1.5), I::point(-1.75), I::point(-0.2)];
            let mut tighter = 0usize;
            let mut checked = 0;
            for k in 0..=8 {
                let center = 0.3 + k as f64 / 12.;
                let cell = vec![
                    (center - 0.09, center + 0.07),
                    (0.35, 0.45),
                    (1., 1.),
                    (1., 1.),
                ];
                let patch = unit.patch(&cell, &[center, 0.4, 1., 1.])?;
                let env = Strip::from(
                    &patch,
                    &cell,
                    &charge,
                    &mask,
                    &scale,
                    &physical,
                    Some((1, I::new(0.2, 1.2))),
                )
                .unwrap();
                for a in 2..10 {
                    let scale_box = I::new(0.08 * a as f64, 0.08 * (a + 1) as f64);
                    for b in 2..17 {
                        let gain_box = I::new(0.1 * b as f64, 0.1 * (b + 1) as f64);
                        let rows = unit.bands(&cell)?.gaussians().unwrap();
                        let cap = rows
                            .iter()
                            .zip(&mask)
                            .zip(&charge)
                            .map(|((row, m), &dual)| {
                                let mut v = row.normalization - dual;
                                for (&(obs, x), &group) in row.readings.iter().zip(m) {
                                    let r = if group { gain_box } else { scale_box };
                                    v = v - I::point(0.5) * (obs - x * r).square();
                                }
                                v.fast_exp().upper()
                            })
                            .collect::<Vec<_>>();
                        let Some(limit) = env.upper(scale_box, gain_box, &cap) else {
                            continue;
                        };
                        if limit < cap.iter().sum::<f64>().ln() - 1e-4 {
                            tighter += 1;
                        }
                        for s in [scale_box.lower(), scale_box.midpoint(), scale_box.upper()] {
                            for t in [gain_box.lower(), gain_box.midpoint(), gain_box.upper()] {
                                for h in [cell[0].0, center, cell[0].1] {
                                    for f in [0.35, 0.4, 0.45] {
                                        let k = if ratio { h / s } else { h * s };
                                        let r = s * f / t;
                                        if !(0.25..=1.2).contains(&k) || !(0.2..=1.2).contains(&r) {
                                            continue;
                                        }
                                        let loss = f + (1. - f) * h;
                                        let x = (-loss).exp();
                                        let z = if loss == 1. {
                                            x
                                        } else {
                                            (-1f64).exp() * (1. - loss).exp_m1() / (1. - loss)
                                        };
                                        let price = y
                                            .iter()
                                            .zip(charge)
                                            .map(|(&(a, b), d)| {
                                                let l = -0.5
                                                    * (((a - s * x) / 0.2).powi(2)
                                                        + ((b - t * z) / 0.2).powi(2));
                                                (l - d.midpoint()).exp() / (TAU * 0.04)
                                            })
                                            .sum::<f64>()
                                            .ln();
                                        assert!(price <= limit + 1e-12, "{price} > {limit}");
                                        checked += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert!(tighter > 10 && checked > 500);
        }
        Ok(())
    }
}
