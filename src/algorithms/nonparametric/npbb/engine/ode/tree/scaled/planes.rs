//! Linear-cost scale windows. For a common displacement v, write the
//! standardized prediction as s(u + Gv + e), with e enclosed once on
//! the shape box. At d = y − m u the Gaussian log tangent is
//!   L = c − ||y||²/2 + m²||u||²/2 + s d' (u + Gv + e).
//! Given l ≤ r ≤ h and r ≤ L for the actual log price r, the exponential
//! chord gives exp(r) ≤ exp(h) + β (L − h). This holds even if L > h.
//! Add the patient coefficients *before* maximizing over the common box.
use super::{gaussian, price, I};
use pharmsol::regions::{rounding_supported, GaussianBand, GaussianPatch, OdePatch, OdeScaling};

struct Row {
    offset: I,
    constant: I,
    energy: I,
    linear: I,
    // Per-axis contractions y'G and u'G.
    slopes: Vec<(I, I)>,
    errors: Vec<(I, I, I)>,
}

struct Pair {
    axis: usize,
    center: I,
    shape: I,
    limits: I,
}

impl Pair {
    // Maximize s B + g (K − s H0) on the polygon in (s,K).
    // Its vertices lie on a scale endpoint or a crossing K=s H
    // of two faces. A failed operation leaves the rectangle bound.
    fn maximum(&self, s: I, b: I, g: I) -> Option<f64> {
        let mut best = f64::NEG_INFINITY;
        let mut visit = |t: I, k: I| {
            let cost = t * b + g * (k - t * self.center);
            if !cost.is_valid() {
                return None;
            }
            best = best.max(cost.upper());
            Some(())
        };
        let endpoints = |x: I| [x.lower(), x.upper()].map(I::point);
        for t in endpoints(s) {
            let range = t * self.shape;
            if !range.is_valid() {
                return None;
            }
            let lo = range.lower().max(self.limits.lower());
            let hi = range.upper().min(self.limits.upper());
            if lo <= hi {
                visit(t, I::new(lo, hi))?;
            }
        }
        for h in endpoints(self.shape) {
            for k in endpoints(self.limits) {
                let t = k / h;
                if !t.is_valid() {
                    return None;
                }
                let lo = t.lower().max(s.lower());
                let hi = t.upper().min(s.upper());
                if lo <= hi {
                    visit(I::new(lo, hi), k)?;
                }
            }
        }
        best.is_finite().then_some(best)
    }
}

// A common multiplier s>0 couples every normalized coordinate H to its
// physical bounds. This is separate from the single-product polygon.
pub(super) struct Common(Vec<Option<(Pair, bool)>>);

// On s>0 we may replace each coefficient by its upper endpoint. For a
// concave parabola any tangent suffices, even at a rounded stationary
// point. The tangent is evaluated outward over the closed interval.
fn polynomial(c: [I; 3], s: I) -> Option<f64> {
    if c.iter().any(|a| !a.is_valid()) || !s.is_valid() || s.lower() <= 0. {
        return None;
    }
    let [a, b, d] = c.map(|x| I::point(x.upper()));
    let value = |x: I| a + x * (b + x * d);
    if d.upper() >= 0. {
        let l = value(I::point(s.lower()));
        let r = value(I::point(s.upper()));
        return (l.is_valid() && r.is_valid()).then_some(l.upper().max(r.upper()));
    }
    let t = I::point((-0.5 * b.upper() / d.upper()).clamp(s.lower(), s.upper()));
    let h = value(t) + (b + I::point(2.) * d * t) * (s - t);
    h.is_valid().then_some(h.upper())
}

impl Common {
    pub(super) fn new(
        scale: &OdeScaling,
        physical: &[(f64, f64)],
        cell: &[(f64, f64)],
        anchor: &[f64],
    ) -> Option<Self> {
        if scale.partners.len() < 2 {
            return None;
        }
        let mut faces = (0..cell.len()).map(|_| None).collect::<Vec<_>>();
        for &(axis, ratio) in &scale.partners {
            let &(l, h) = physical.get(axis)?;
            let &(a, b) = cell.get(axis)?;
            let limits = I::new(l, h);
            let shape = I::new(a, b);
            let center = I::point(*anchor.get(axis)?);
            if axis == scale.pivot
                || faces[axis].is_some()
                || a <= 0.
                || l <= 0.
                || !shape.is_valid()
                || !limits.is_valid()
                || !center.is_valid()
            {
                return None;
            }
            faces[axis] = Some((
                Pair {
                    axis,
                    center,
                    shape,
                    limits,
                },
                ratio,
            ));
        }
        Some(Self(faces))
    }

    // Upper envelope of c0 + c1*s + c2*s² + s g'v. For a chosen slope
    // g, the optimal H at fixed s is one endpoint. Let e be that end
    // of the shape interval and f the same end of the physical one.
    // Product: g*s*H <= min(g*e*s, g*f).
    // Ratio:   g*s*H <= min(g*e*s, g*f*s²).
    // Either term is an upper everywhere, so floating-point switches
    // affect sharpness only. Sweep their union in O(d log d) time.
    pub(super) fn maximum(&self, s: I, mut c: [I; 3], g: &[I], v: &[I]) -> Option<f64> {
        if !s.is_valid() || s.lower() <= 0. || self.0.len() != g.len() || g.len() != v.len() {
            return None;
        }
        let mut cuts = Vec::new();
        for ((face, &slope), &x) in self.0.iter().zip(g).zip(v) {
            if !slope.is_valid() || !x.is_valid() {
                return None;
            }
            let Some((p, ratio)) = face else {
                c[1] = c[1] + slope * x;
                continue;
            };
            let b = slope.midpoint();
            let w = I::point(b);
            c[1] = c[1] + (slope - w) * x - w * p.center;
            if b == 0. {
                continue;
            }
            let edge = |z: I| if b > 0. { z.upper() } else { z.lower() };
            let (e, f) = (edge(p.shape), edge(p.limits));
            let t = if *ratio { e / f } else { f / e };
            let mut first = [I::ZERO; 3];
            first[if *ratio { 2 } else { 0 }] = w * I::point(f);
            let mut last = [I::ZERO, w * I::point(e), I::ZERO];
            if *ratio != (b > 0.) {
                std::mem::swap(&mut first, &mut last);
            }
            let initial = if t <= s.lower() { last } else { first };
            for i in 0..3 {
                c[i] = c[i] + initial[i];
            }
            if s.lower() < t && t < s.upper() {
                cuts.push((
                    t,
                    [last[0] - first[0], last[1] - first[1], last[2] - first[2]],
                ));
            }
        }
        cuts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut best = f64::NEG_INFINITY;
        let mut l = s.lower();
        for (t, delta) in cuts {
            if t > l {
                best = best.max(polynomial(c, I::new(l, t))?);
            }
            for i in 0..3 {
                c[i] = c[i] + delta[i];
            }
            l = t;
        }
        Some(best.max(polynomial(c, I::new(l, s.upper()))?))
    }
}

pub(super) struct Planes {
    rows: Vec<Row>,
    v: Vec<I>,
    pair: Option<Pair>,
    common: Option<Common>,
}

impl Planes {
    pub(super) fn new(
        patch: &OdePatch,
        scale: &OdeScaling,
        q: &[I],
        cell: &[(f64, f64)],
        physical: &[(f64, f64)],
    ) -> Option<Self> {
        let pivot = scale.pivot;
        let paired = scale
            .partners
            .iter()
            .find(|&&(_, ratio)| !ratio)
            .map(|&(k, _)| (k, physical[k]));
        let mut v = patch.displacement(cell).ok()?;
        *v.get_mut(pivot)? = I::ZERO;
        let pair = if let Some((axis, (l, h))) = paired {
            let &(a, b) = cell.get(axis)?;
            let limits = I::new(l, h);
            if pivot == axis || a <= 0. || !limits.is_valid() || l <= 0. {
                return None;
            }
            Some(Pair {
                axis,
                center: I::point(patch.anchor()[axis]),
                shape: I::new(a, b),
                limits,
            })
        } else {
            None
        };
        let mut planes = Self::build(v, patch.scaled_gaussians(pivot)?, q, pair)?;
        planes.common = Common::new(scale, physical, cell, patch.anchor());
        Some(planes)
    }

    fn build(v: Vec<I>, data: Vec<GaussianPatch<'_>>, q: &[I], pair: Option<Pair>) -> Option<Self> {
        if data.is_empty() || data.len() != q.len() || !rounding_supported() {
            return None;
        }
        let mut products = Vec::new();
        for (i, &x) in v.iter().enumerate() {
            products.push(x.square());
            for &y in &v[i + 1..] {
                products.push(I::point(2.) * x * y);
            }
        }
        let mut rows = Vec::with_capacity(data.len());
        for (patient, &reference) in data.into_iter().zip(q) {
            let offset = patient.normalization - reference;
            let mut constant = offset;
            let (mut energy, mut linear) = (I::ZERO, I::ZERO);
            let mut errors = Vec::with_capacity(patient.readings.len());
            let mut slopes = vec![(I::ZERO, I::ZERO); v.len()];
            for (y, z) in patient.readings {
                if z.gradient.len() != v.len() || z.curvature.len() != products.len() {
                    return None;
                }
                let u = y - z.value;
                constant = constant - I::point(0.5) * y.square();
                energy = energy + u.square();
                linear = linear + y * u;
                let mut e = I::ZERO;
                for (&c, &x) in z.curvature.iter().zip(&products) {
                    e = e - c * x;
                }
                if !e.is_valid() {
                    return None;
                }
                errors.push((y, u, e));
                for ((a, b), &g) in slopes.iter_mut().zip(&z.gradient) {
                    *a = *a - y * g;
                    *b = *b - u * g;
                }
            }
            if !(constant.is_valid()
                && energy.is_valid()
                && linear.is_valid()
                && slopes.iter().all(|(a, b)| a.is_valid() && b.is_valid()))
            {
                return None;
            }
            rows.push(Row {
                offset,
                constant,
                energy,
                linear,
                slopes,
                errors,
            });
        }
        Some(Self {
            rows,
            v,
            pair,
            common: None,
        })
    }

    // The bands are from the same normalized model and shape cell, in
    // patient order. Two schedules can order a patient's readings
    // differently. Only their complete trajectory log bounds are used.
    pub(super) fn cap(&self, s: I, bands: &[GaussianBand]) -> Option<f64> {
        if !s.is_valid()
            || s.lower() <= 0.
            || self.rows.len() != bands.len()
            || !rounding_supported()
        {
            return None;
        }
        let m = I::point(s.midpoint());
        let half = I::point(0.5);
        let energy_factor = half * m.square();
        let mut direct = I::ZERO;
        let (mut bias, mut linear) = (I::ZERO, I::ZERO);
        let mut gradient = vec![I::ZERO; self.v.len()];
        for (row, band) in self.rows.iter().zip(bands) {
            if row.errors.len() != band.readings.len() {
                return None;
            }
            let mut bounds = row.offset;
            for &(y, x) in &band.readings {
                bounds = bounds - half * (y - s * x).square();
            }
            if !bounds.is_valid() {
                return None;
            }
            let h = I::point(bounds.upper());
            let top = h.fast_exp();
            direct = direct + top;
            let beta = price::slope(I::point(bounds.lower()), h, top);
            if beta == I::ZERO {
                continue;
            }
            let mut b = row.linear - m * row.energy;
            for &(y, u, e) in &row.errors {
                b = b + (y - m * u) * e;
            }
            bias = bias + beta * (row.constant + energy_factor * row.energy - h);
            linear = linear + beta * b;
            for (g, &(a, b)) in gradient.iter_mut().zip(&row.slopes) {
                *g = *g + beta * (a - m * b);
            }
        }
        if !direct.is_valid() {
            return None;
        }
        let common = self
            .common
            .as_ref()
            .and_then(|p| p.maximum(s, [I::ZERO, linear, I::ZERO], &gradient, &self.v));
        for (i, (&g, &x)) in gradient.iter().zip(&self.v).enumerate() {
            if self.pair.as_ref().is_none_or(|p| p.axis != i) {
                linear = linear + g * x;
            }
        }
        let term = if let Some(p) = &self.pair {
            let g = gradient[p.axis];
            let rect = s * (linear + g * self.v[p.axis]);
            p.maximum(s, linear, g).map_or(rect, |u| {
                I::point(if rect.is_valid() {
                    u.min(rect.upper())
                } else {
                    u
                })
            })
        } else {
            s * linear
        };
        let term = match common {
            Some(h) if !term.is_valid() || h < term.upper() => I::point(h),
            _ => term,
        };
        let result = direct + bias + term;
        let upper = if result.is_valid() && result.upper() > 0. {
            result.upper().min(direct.upper())
        } else {
            direct.upper()
        };
        gaussian::log_upper(upper)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pharmsol::regions::OdeExpansion;

    fn linear(y: f64, u: f64, n: usize, axis: usize) -> OdeExpansion {
        let mut gradient = vec![I::ZERO; n];
        gradient[axis] = -I::ONE;
        OdeExpansion {
            value: I::point(y - u),
            gradient,
            curvature: vec![I::ZERO; n * (n + 1) / 2],
        }
    }

    #[test]
    fn common_scale_tightens_both_signed_faces_at_an_interior_scale() {
        let map = OdeScaling {
            pivot: 1,
            partners: vec![(0, true), (2, false)],
        };
        let limits = [(1., 2.), (0.5, 1.), (2., 3.)];
        let cell = [(1., 4.), (1., 2.), (1., 3.)];
        let group = Common::new(&map, &limits, &cell, &[1., 1., 1.]).unwrap();
        let g = [-I::ONE, I::ZERO, I::point(2.)];
        let d = [I::new(0., 3.), I::ZERO, I::new(0., 2.)];
        let s = I::new(1., 2.);
        let c = [I::ZERO, I::point(4.), I::ZERO];
        let h = group.maximum(s, c, &g, &d).unwrap();
        // 4s − s(H0−1) + 2s(H2−1) ≤ 6 + 3s − s², with equality
        // at K0 = 1, K2 = 3. The unrestricted box would permit 16.
        assert!((8.25..8.25 + 1e-12).contains(&h));
        assert!(group.maximum(s, c, &g[..2], &d).is_none());
        assert!(group.maximum(I::new(0., 2.), c, &g, &d).is_none());
        assert!(group.maximum(s, [I::point(f64::MAX); 3], &g, &d).is_none());
    }

    #[test]
    fn simultaneous_switches_and_rounded_crossings_cover_the_fiber() {
        // Scale lies between the shape axes. Several switch guesses
        // coincide and others are rounded thirds. Centers need not be
        // in this subcell, and uncertain slopes can change sign.
        let map = OdeScaling {
            pivot: 2,
            partners: vec![(0, true), (1, false), (3, false), (4, true)],
        };
        let limits = [(1., 3.), (2., 3.), (0.5, 1.), (2., 3.), (1., 3.)];
        let cell = [(1.5, 4.), (1.5, 2.), (1., 2.), (1.5, 2.), (1.5, 4.)];
        let center = [0.5, 3., 1.25, 1.25, 3.5];
        let d =
            std::array::from_fn::<_, 5, _>(|i| I::new(cell[i].0, cell[i].1) - I::point(center[i]));
        let group = Common::new(&map, &limits, &cell, &center).unwrap();
        for mask in 0..32 {
            let g = std::array::from_fn::<_, 5, _>(|i| {
                let b = if mask & (1 << i) == 0 { -1.25 } else { 1.25 };
                if i == 2 {
                    I::ZERO
                } else if i == 3 {
                    I::new(b - 2., b + 2.)
                } else {
                    I::new(b - 0.125, b + 0.125)
                }
            });
            let c = if mask & 4 == 0 { -3. } else { 3. };
            let h = group
                .maximum(I::new(1., 2.), [I::ONE, I::point(2.), I::point(c)], &g, &d)
                .unwrap();
            for j in 0..=128 {
                let s = 1. + j as f64 / 128.;
                let mut value = 1. + 2. * s + c * s * s;
                for &(i, ratio) in &map.partners {
                    let k = if ratio { s } else { s.recip() };
                    let lo = cell[i].0.max(k * limits[i].0) - center[i];
                    let hi = cell[i].1.min(k * limits[i].1) - center[i];
                    let z = g[i] * I::new(lo, hi);
                    assert!(z.is_valid());
                    value += s * z.upper();
                }
                assert!(h + 1e-12 >= value, "{mask}: {s} {h} < {value}");
            }
        }
    }

    #[test]
    fn opposing_shape_slopes_cancel_in_any_dimension() {
        for n in [2, 8, 35] {
            let obs = [-1., 1.];
            let jets = obs.map(|y| linear(y, 0., n, n - 1));
            let v = I::new(-0.5, 0.5);
            let mut dx = vec![v; n];
            dx[0] = I::ZERO;
            let rows = jets
                .iter()
                .zip(obs)
                .map(|(z, y)| GaussianPatch {
                    normalization: I::ZERO,
                    readings: vec![(I::point(y), z)],
                })
                .collect();
            let p = Planes::build(dx, rows, &[I::ZERO; 2], None).unwrap();
            let bands = obs.map(|y| GaussianBand {
                normalization: I::ZERO,
                readings: vec![(I::point(y), v)],
            });
            let h = p.cap(I::ONE, &bands).unwrap();
            // r = −(y−x)^2/2 ranges over [−1.125,−0.125].
            let top = (-0.125_f64).exp();
            let beta = top - (-1.125_f64).exp();
            let exact = (2. * (top - 0.375 * beta)).ln();
            assert!((h - exact).abs() < 2e-13);
            assert!(h >= 2_f64.ln() - 0.5 && h < (2. * top).ln() - 0.2);
            assert!(p.cap(I::new(0., 1.), &bands).is_none());
            assert!(p.cap(I::ONE, &bands[..1]).is_none());
            let bad = GaussianBand {
                normalization: I::ZERO,
                readings: vec![(I::point(f64::MAX), v)],
            };
            assert!(p
                .cap(I::ONE, &[bad, bands.into_iter().next().unwrap()])
                .is_none());
        }
    }

    #[test]
    fn both_sloping_faces_and_both_scale_ends_matter() {
        let p = Pair {
            axis: 0,
            center: I::point(3.),
            shape: I::new(2., 4.),
            limits: I::new(3., 5.),
        };
        let vertices = [
            (1., 3.),
            (1., 4.),
            (2., 4.),
            (2., 5.),
            (1.5, 3.),
            (1.25, 5.),
        ];
        for b in [-4., -1., 0., 1., 3.] {
            for g in [-2., -1., 1., 2.] {
                let expected = vertices
                    .iter()
                    .map(|&(s, k)| s * b + g * (k - 3. * s))
                    .fold(f64::NEG_INFINITY, f64::max);
                let h = p.maximum(I::new(1., 2.), I::point(b), I::point(g)).unwrap();
                assert!(h >= expected && h - expected < 2e-13);
            }
        }
    }

    #[test]
    fn constrained_slope_uses_the_physical_product() {
        // Unit-scale prediction H, measured y=5. The constrained
        // residual magnitude is at least two (K=sH ≤ 3).
        let z = linear(5., 3., 2, 0);
        let row = GaussianPatch {
            normalization: I::ZERO,
            readings: vec![(I::point(5.), &z)],
        };
        let bands = [GaussianBand {
            normalization: I::ZERO,
            readings: vec![(I::point(5.), I::new(2., 4.))],
        }];
        let mut p =
            Planes::build(vec![I::symmetric(1.), I::ZERO], vec![row], &[I::ZERO], None).unwrap();
        let s = I::new(0.9, 1.1);
        let rect = p.cap(s, &bands).unwrap();
        p.pair = Some(Pair {
            axis: 0,
            center: I::point(3.),
            shape: I::new(2., 4.),
            limits: I::new(2., 3.),
        });
        let h = p.cap(s, &bands).unwrap();
        assert!(h >= -2. && h + 0.2 < rect);
    }

    #[test]
    fn signed_mixed_remainders_cover_subcells_away_from_anchor() {
        // u=1/2+x−x²+2 x y. The subcell excludes the expansion point,
        // and the scale is between the shape axes in packed order.
        let mut z = linear(-0.5, 0.5, 3, 0);
        z.curvature[0] = I::ONE;
        z.curvature[2] = -I::ONE;
        let row = GaussianPatch {
            normalization: -I::ONE,
            readings: vec![(I::point(-0.5), &z)],
        };
        let bands = [GaussianBand {
            normalization: -I::ONE,
            readings: vec![(I::point(-0.5), I::new(0.5, 1.))],
        }];
        let p = Planes::build(
            vec![I::new(0.125, 0.5), I::ZERO, I::symmetric(0.25)],
            vec![row],
            &[I::point(-1.5)],
            None,
        )
        .unwrap();
        let h = p.cap(I::new(0.5, 1.25), &bands).unwrap();
        for j in 1..=4 {
            for k in -2..=2 {
                for l in 4..=10 {
                    let (x, y, s) = (j as f64 / 8., k as f64 / 8., l as f64 / 8.);
                    let u = 0.5 + x - x * x + 2. * x * y;
                    let r = 0.5 - 0.5 * (-0.5 - s * u).powi(2);
                    assert!(r <= h);
                }
            }
        }
    }
}
