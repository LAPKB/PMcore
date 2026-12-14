//! Bound Σᵢ exp(ℓᵢ(c+v)−log qᵢ). Each subject uses the SAME v, even
//! when the extrema of their individual likelihoods occur far apart.
mod oblique;
mod quadratic;
mod tangent;
use pharmsol::regions::{rounding_supported, Interval as I, OdeExpansion, OdeScore};
pub(super) use tangent::tangent_cap;

fn pairs(d: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..d).flat_map(move |i| (i..d).map(move |j| (i, j)))
}

fn upper(x: I) -> Option<f64> {
    x.is_valid().then_some(x.upper())
}

fn intersect(x: I, y: I) -> Option<I> {
    let high = upper(x)?.min(upper(y)?);
    let z = I::new(x.lower().max(y.lower()), high);
    z.is_valid().then_some(z)
}

// Write t = gᵀv + vᵀCv = dᵀv. The vector d is also needed by the
// exponential remainder.
fn dot_change(z: &OdeExpansion, v: &[I], d: &mut [I]) -> I {
    d.copy_from_slice(&z.gradient);
    for ((i, j), &a) in pairs(v.len()).zip(&z.curvature) {
        d[i] = d[i] + a * v[j];
        if i != j {
            d[j] = d[j] + a * v[i];
        }
    }
    d.iter().zip(v).fold(I::ZERO, |s, (&b, &x)| s + b * x)
}

fn change(z: &OdeExpansion, v: &[I], d: &mut [I]) -> Option<I> {
    let dot = dot_change(z, v, d);
    let max = |flip| quadratic::maximum(&z.gradient, &z.curvature, v, flip);
    let hi = max(false).unwrap_or(dot.upper());
    let lo = -max(true).unwrap_or(-dot.lower());
    intersect(dot, I::new(lo, hi))
}

// For r=A+t, exp(r) = exp(A)(1+t) + R(A,r)t². The weighted remainder
// R(A,r)=∫₀¹(1−s)exp((1−s)A+sr) ds increases in BOTH endpoints. Use
// their upper limits even if r<A. The integral of the exponential's
// chord is safe at coincident endpoints and near cancellation.
fn remainder(anchor: I, w: I, hi: I, top: I) -> Option<I> {
    let delta = hi - I::point(anchor.upper());
    let chord = w / I::point(3.) + top / I::point(6.);
    let mut limit = upper(chord)?;
    if let Some(h) = upper((top - w * (I::ONE + delta)) / delta.square()) {
        limit = limit.min(h);
    }
    (limit > 0.).then(|| I::point(limit))
}

// A smaller nonnegative secant slope still majorizes exp to the left
// of the upper endpoint. The lower endpoint derivative is safe even
// when the quotient cannot resolve the width.
pub(super) fn slope(lo: I, hi: I, top: I) -> I {
    if lo == hi {
        return I::ZERO;
    }
    let bottom = lo.fast_exp();
    if !bottom.is_valid() {
        return I::ZERO;
    }
    let ratio = (top - bottom) / (hi - lo);
    let b = if ratio.is_valid() {
        ratio.lower().max(bottom.lower())
    } else {
        bottom.lower()
    };
    I::point(b.max(0.))
}

/// For H*s or H/s in [lo,hi], add a multiple of the corresponding active
/// constraint before maximizing. Both coordinate centers must match
/// the expansion passed to this pricing call.
#[derive(Clone, Copy)]
pub(super) struct Product {
    pub h: usize,
    pub s: usize,
    pub center_h: f64,
    pub center_s: f64,
    pub limits: (f64, f64),
    pub ratio: bool,
}

/// One verified physical restriction on the current price displacement.
/// The pivot index is used only to propose trial multipliers.
pub(super) struct Slab<'a> {
    pub row: &'a [f64],
    pub limits: I,
    pub pivot: usize,
}

struct Majorant {
    base: I,
    linear: Vec<I>,
    quadratic: Vec<I>,
}

impl Majorant {
    fn new(d: usize, packed: usize) -> Self {
        Self {
            base: I::ZERO,
            linear: vec![I::ZERO; d],
            quadratic: vec![I::ZERO; packed],
        }
    }

    fn add(&mut self, log: &OdeExpansion, base: I, coefficient: I, square: Option<(I, &[I])>) {
        self.base = self.base + base;
        for (s, &g) in self.linear.iter_mut().zip(&log.gradient) {
            *s = *s + coefficient * g;
        }
        for (((i, j), a), &c) in pairs(self.linear.len())
            .zip(&mut self.quadratic)
            .zip(&log.curvature)
        {
            *a = *a + coefficient * c;
            if let Some((gamma, d)) = square {
                let product = if i == j { d[i].square() } else { d[i] * d[j] };
                *a = *a + gamma * product;
            }
        }
    }

    fn cap(&self, v: &[I], constraint: Option<Product>) -> Option<f64> {
        let h = quadratic::joint(&self.linear, &self.quadratic, v)?;
        let mut best = upper(self.base + I::point(h))?;
        let Some(Product {
            h,
            s,
            center_h: x,
            center_s: y,
            limits,
            ratio,
        }) = constraint
        else {
            return Some(best);
        };
        let gh = self.linear[h].midpoint();
        let gs = self.linear[s].midpoint();
        // These are just trial multipliers. Include lambda=0 above.
        let (a, b) = (v[h].magnitude(), v[s].magnitude());
        let mut lin = self.linear.clone();
        let mut curv = self.quadratic.clone();
        let key = pairs(v.len()).position(|(i, j)| i == h.min(s) && j == h.max(s))?;
        if ratio {
            // The admissible wedge satisfies H <= hi*s and H >= lo*s.
            // Any nonnegative multiple of the slack can be added.
            for (sign, edge) in [(1., limits.1), (-1., limits.0)] {
                for l in [
                    gh,
                    -gs / edge,
                    (gh * a * a - gs * edge * b * b) / (a * a + (edge * b).powi(2)),
                ] {
                    if !l.is_finite() || sign * l <= 0. {
                        continue;
                    }
                    let l = I::point(l);
                    let edge = I::point(edge);
                    let bias = self.base + l * (edge * I::point(y) - I::point(x));
                    lin[h] = self.linear[h] - l;
                    lin[s] = self.linear[s] + l * edge;
                    if let Some(t) =
                        quadratic::joint(&lin, &curv, v).and_then(|u| upper(bias + I::point(u)))
                    {
                        best = best.min(t);
                    }
                }
            }
            return Some(best);
        }
        for l in [
            gh / y,
            gs / x,
            (gh * y * a * a + gs * x * b * b) / ((y * a).powi(2) + (x * b).powi(2)),
        ] {
            if !l.is_finite() || l == 0. {
                continue;
            }
            let edge = if l > 0. { limits.1 } else { limits.0 };
            let l = I::point(l);
            let bias = self.base + l * (I::point(edge) - I::point(x) * I::point(y));
            lin[h] = self.linear[h] - l * I::point(y);
            lin[s] = self.linear[s] - l * I::point(x);
            curv[key] = self.quadratic[key] - I::point(0.5) * l;
            if let Some(t) =
                quadratic::joint(&lin, &curv, v).and_then(|u| upper(bias + I::point(u)))
            {
                best = best.min(t);
            }
        }
        Some(best)
    }
}

/// Upper bound in raw price units, with no division by the cohort size.
pub(super) fn cap(scores: &[OdeScore], log_reference: &[I], displacement: &[I]) -> Option<f64> {
    cap_to(scores, log_reference, displacement, 0.)
}

/// The optional shortcut returns the independent bound if it already
/// clears the target. Neither a target nor an ordinary float estimate
/// is used as a certificate.
pub(super) fn cap_to(
    scores: &[OdeScore],
    log_reference: &[I],
    displacement: &[I],
    goal: f64,
) -> Option<f64> {
    constrain(scores, log_reference, displacement, goal, None)
}
pub(super) fn constrain(
    scores: &[OdeScore],
    log_reference: &[I],
    displacement: &[I],
    goal: f64,
    constraint: Option<Product>,
) -> Option<f64> {
    bounded(scores, log_reference, displacement, goal, constraint, &[])
}

pub(super) fn bounded(
    scores: &[OdeScore],
    log_reference: &[I],
    displacement: &[I],
    goal: f64,
    constraint: Option<Product>,
    slabs: &[Slab<'_>],
) -> Option<f64> {
    let n = displacement.len();
    let packed = n.checked_mul(n.checked_add(1)?)? / 2;
    if !rounding_supported()
        || scores.is_empty()
        || scores.len() != log_reference.len()
        || displacement
            .iter()
            .chain(log_reference)
            .any(|x| !x.is_valid())
        || scores.iter().any(|s| {
            let z = &s.log;
            !s.bound.is_valid()
                || !z.value.is_valid()
                || z.gradient.len() != n
                || z.curvature.len() != packed
                || z.gradient.iter().chain(&z.curvature).any(|x| !x.is_valid())
        })
    {
        return None;
    }

    let mut d = vec![I::ZERO; n];
    let mut direct = vec![I::ZERO; scores.len()];
    if goal > 0. {
        let mut cheap = I::ZERO;
        for ((s, q), saved) in scores.iter().zip(log_reference).zip(&mut direct) {
            let bound = s.bound - I::point(q.lower());
            *saved = I::point(bound.upper()).fast_exp();
            cheap = cheap + *saved;
            if !cheap.is_valid() || cheap.upper() > goal {
                break;
            }
        }
        if cheap.is_valid() && cheap.upper() <= goal {
            // Even the shortcut rejects disjoint direct and expansion
            // enclosures. No signed quadratic optimization is needed.
            for s in scores {
                let t = dot_change(&s.log, displacement, &mut d);
                intersect(s.bound, s.log.value + t)?;
            }
            return Some(cheap.upper());
        }
    }

    let mut taylor = Majorant::new(n, packed);
    let mut secant = Majorant::new(n, packed);
    for ((s, q), saved) in scores.iter().zip(log_reference).zip(&mut direct) {
        // Decreasing the reference log marginal increases the entire
        // objective. It is fixed here, independent of the displacement.
        let reference = I::point(q.lower());
        let anchor = s.log.value - reference;
        let t = change(&s.log, displacement, &mut d)?;
        let bound = s.bound - reference;
        let r = intersect(anchor + t, bound)?;
        let hi = I::point(r.upper());
        // Reuse a directed exponential from the shortcut only when
        // the additional quadratic range left its argument unchanged.
        if *saved == I::ZERO || r.upper() != bound.upper() {
            *saved = hi.fast_exp();
        }
        let top = *saved;
        upper(top)?;

        let beta = slope(I::point(r.lower()), hi, top);
        secant.add(&s.log, top + beta * (anchor - hi), beta, None);

        // Keep w as an interval since 1+t may have either sign.
        let w = anchor.fast_exp();
        if let Some(gamma) = remainder(anchor, w, hi, top) {
            taylor.add(&s.log, w, w, Some((gamma, &d)));
        } else {
            // The anchor can be outside this subcell, even above exp's
            // finite range. A constant still covers this whole patient.
            taylor.base = taylor.base + top;
        }
    }
    let independent = upper(super::super::verify::sum(direct));
    if !slabs.is_empty() && constraint.is_none() {
        return oblique::combine([&taylor, &secant], displacement, slabs, goal, independent);
    }
    [
        independent,
        secant.cap(displacement, constraint),
        taylor.cap(displacement, constraint),
    ]
    .into_iter()
    .flatten()
    .reduce(f64::min)
    .filter(|x| *x > 0.)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(a: f64, b: f64, c: f64, bound: I) -> OdeScore {
        OdeScore {
            log: OdeExpansion {
                value: I::point(a),
                gradient: vec![I::point(b)],
                curvature: vec![I::point(c)],
            },
            bound,
        }
    }

    #[test]
    fn opposite_log_slopes_have_sharp_shared_secant() {
        // e^x + e^(-x) on [-1,1]. Independent maximization gives 2e.
        let v = I::symmetric(1.);
        let z = [scalar(0., 1., 0., v), scalar(0., -1., 0., v)];
        let best = I::ONE.exp() + (-I::ONE).exp();
        let h = cap_to(&z, &[I::ZERO; 2], &[v], 3.1).unwrap();
        assert!(h >= best.lower() && h - best.upper() < 1e-12);
        let cheap = cap_to(&z, &[I::ZERO; 2], &[v], 6.).unwrap();
        assert!(cheap > 5. && cheap <= 6.);
    }

    #[test]
    fn taylor_preserves_negative_curvature_at_a_shared_peak() {
        // 2 exp(-x²) cosh(x) ≤ 2 with equality at x=0. The independent
        // and secant bounds are both strictly loose at the peak.
        let z = [-1., 1.].map(|g| scalar(10., g, -1., I::new(9., 11.)));
        let h = cap(&z, &[I::new(10., 10.5); 2], &[I::symmetric(0.25)]).unwrap();
        assert!((2.0..2.0 + 1e-12).contains(&h));
    }

    #[test]
    fn signed_mixed_curvature_interior_edge_and_singular_ridge() {
        let p = I::point;
        let g = [3., -3.].map(p);
        let c = [-2., 1., -2.].map(p);
        let u = I::symmetric(1.);
        // At (1/2,-1/2), at the opposite corner, and at (5/8,-1/4).
        for (y, flip, exact) in [
            (u, false, 1.5),
            (u, true, 12.),
            (I::new(-0.25, 1.), false, 1.40625),
        ] {
            let h = quadratic::maximum(&g, &c, &[u, y], flip).unwrap();
            assert!(h >= exact && h - exact < 1e-12);
        }
        let h = quadratic::maximum(&[I::ZERO; 2], &[-I::ONE; 3], &[u, u], false).unwrap();
        assert!((0.0..1e-12).contains(&h));
        // A diagonal relaxation alone loses the peak of −(x−3y)².
        for last in [-9.0_f64, (-9.0_f64).next_down(), (-9.0_f64).next_up()] {
            let c = [-1., 3., last].map(p);
            let h = quadratic::maximum(&[I::ZERO; 2], &c, &[u, u], false).unwrap();
            assert!((0.0..1e-12).contains(&h));
            let h = quadratic::maximum(&[p(40.), p(-120.)], &c, &[u, u], false).unwrap();
            assert!((h - 144.).abs() < 1e-12);
        }
    }

    #[test]
    fn diagonal_concave_bound_scales_beyond_orthant_enumeration() {
        let n = 32;
        let g = vec![I::point(1. / 32.); n];
        let c = pairs(n)
            .map(|(i, j)| if i == j { I::point(-2.) } else { I::ZERO })
            .collect::<Vec<_>>();
        let h = quadratic::maximum(&g, &c, &vec![I::symmetric(1.); n], false).unwrap();
        let exact = 1. / 256.;
        assert!(h >= exact && h - exact < 1e-12);
    }

    #[test]
    fn correlated_peak_preserves_the_negative_squares() {
        // −(x−3y)²−y²−z². Bounding each interaction by magnitudes
        // loses the peak even though the quadratic is strictly concave.
        let g = [I::ZERO; 3];
        let c = [-1., 3., 0., -10., 0., -1.].map(I::point);
        let v = [I::symmetric(1.); 3];
        assert!(quadratic::maximum(&g, &c, &v, false).unwrap() >= 2.);
        let h = quadratic::joint(&g, &c, &v).unwrap();
        assert!((0.0..1e-12).contains(&h));
    }

    #[test]
    fn extremal_logs_are_not_silently_removed() {
        let p = I::point;
        for a in [-1200., 1200.] {
            // The chosen cell only contains x=1. The anchor need not
            // have a representable exponential for this price to be finite.
            let z = scalar(a, -a, 0., I::symmetric(1.));
            let h = cap(&[z], &[I::ZERO], &[I::ONE]).unwrap();
            assert!((1.0..1.0 + 1e-10).contains(&h));
        }
        let price = |a| cap(&[scalar(a, 0., 0., p(a))], &[I::ZERO], &[I::ONE]);
        assert!(price(-1200.).unwrap() > 0.);
        assert!(price(1200.).is_none());
        let wide = scalar(0., 0., 0., I::symmetric(1200.));
        assert_eq!(cap_to(&[wide], &[I::ZERO], &[I::ONE], 1.5), Some(1.));

        // A negative 1+t forbids replacing the anchor weight by its
        // upper endpoint. The direct range only covers the subcell.
        let mut shifted = scalar(-1., -2., 0., p(-3.));
        shifted.log.value = I::symmetric(1.);
        let fixed = scalar(0., 0., 0., I::ZERO);
        let h = cap(&[shifted, fixed], &[I::ZERO; 2], &[I::ONE]).unwrap();
        let exact = I::ONE + p(-3.).exp();
        assert!(h >= exact.lower() && h - exact.upper() < 1e-12);
    }

    #[test]
    fn malformed_scores_cannot_use_the_shortcut() {
        let mut z = scalar(0., 0., 0., I::ZERO);
        assert!(cap(&[], &[], &[I::ZERO]).is_none());
        assert!(cap(std::slice::from_ref(&z), &[], &[I::ZERO]).is_none());
        z.log.curvature.clear();
        let check = |z| cap_to(&[z], &[I::ZERO], &[I::ZERO], 10.);
        assert!(check(z.clone()).is_none());
        z.log.curvature.push(I::point(f64::NAN));
        assert!(check(z).is_none());
        let inconsistent = scalar(0., 0., 0., -I::ONE);
        assert!(check(inconsistent.clone()).is_none());
        assert!(cap(&[inconsistent], &[I::ZERO], &[I::ZERO]).is_none());
    }

    #[test]
    fn common_price_and_signed_ranges_cover_dyadic_realizations() {
        // Evaluate exact dyadic polynomials independently of the packed
        // iterator. Only exp and the price sum need directed rounding.
        let mut seed = 120391u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 60) as f64
        };
        for n in [1, 2, 3, 7, 12] {
            let mut coefficient = |scale| {
                let x = (draw() - 8.) * scale;
                I::new(x - scale, x + scale)
            };
            let scores: Vec<_> = (0..5)
                .map(|_| OdeScore {
                    log: OdeExpansion {
                        value: coefficient(1. / 16.),
                        gradient: (0..n).map(|_| coefficient(1. / 16.)).collect(),
                        curvature: (0..n * (n + 1) / 2)
                            .map(|_| coefficient(1. / 128.))
                            .collect(),
                    },
                    bound: I::symmetric(32.),
                })
                .collect();
            let refs = [I::new(-0.25, 0.5); 5];
            let v: Vec<_> = (0..n)
                .map(|i| match i % 3 {
                    0 => I::new(-0.75, 0.5),
                    1 => I::new(-1., -0.125),
                    _ => I::new(0.25, 0.75),
                })
                .collect();
            let h = cap(&scores, &refs, &v).unwrap();
            let ranges: Vec<_> = scores
                .iter()
                .map(|z| {
                    let r = change(&z.log, &v, &mut vec![I::ZERO; n]).unwrap();
                    let h = quadratic::joint(&z.log.gradient, &z.log.curvature, &v).unwrap();
                    I::new(r.lower(), r.upper().min(h))
                })
                .collect();
            let mut pick = |x: I| match draw() as u32 % 3 {
                0 => x.lower(),
                1 => x.midpoint(),
                _ => x.upper(),
            };
            for _ in 0..128 {
                let x: Vec<_> = v.iter().copied().map(&mut pick).collect();
                let mut price = I::ZERO;
                for ((s, range), q) in scores.iter().zip(&ranges).zip(refs) {
                    let (mut lo, mut hi) = (0., 0.);
                    // Set each coefficient adversarially at both extremes.
                    let mut add = |monomial: f64, a: I| {
                        let l = monomial * a.lower();
                        let u = monomial * a.upper();
                        lo += l.min(u);
                        hi += l.max(u);
                    };
                    for i in 0..n {
                        add(x[i], s.log.gradient[i]);
                        for j in i..n {
                            let index = i * (2 * n - i - 1) / 2 + j;
                            let mult = if i == j { 1. } else { 2. };
                            add(mult * x[i] * x[j], s.log.curvature[index]);
                        }
                    }
                    assert!(range.contains(lo) && range.contains(hi));
                    price = price + I::point(s.log.value.upper() + hi - q.lower()).exp();
                }
                assert!(h >= price.lower());
            }
        }
    }
}

#[cfg(test)]
mod product_constraints {
    use super::*;
    #[test]
    fn wedge_slacks_are_nonnegative_on_both_faces() {
        let v = [I::symmetric(1.), I::symmetric(0.25)];
        for (dir, edge) in [(1., 2.5), (-1., 1.5)] {
            let constraint = Product {
                h: 0,
                s: 1,
                center_h: 2.,
                center_s: 1.,
                limits: (1.5, 2.5),
                ratio: true,
            };
            let mut m = Majorant::new(2, 3);
            // 10 + dir * (H - edge*s), including both signs.
            m.base = I::point(10. + dir * (2. - edge));
            m.linear[0] = I::point(dir);
            m.linear[1] = I::point(-dir * edge);
            assert!(m.cap(&v, None).unwrap() > 10.1);
            let u = m.cap(&v, Some(constraint)).unwrap();
            assert!((10.0..10.0000001).contains(&u));
        }
    }

    #[test]
    fn signs_and_indices_of_the_lagrange_multiplier() {
        for n in [2, 3] {
            for (s, h) in [(0, n - 1), (n - 1, 0)] {
                let (x, y) = (3., 1.25);
                let mut v = vec![I::symmetric(0.75); n];
                v[s] = I::symmetric(0.25);
                let restriction = Product {
                    h,
                    s,
                    center_h: x,
                    center_s: y,
                    limits: (3.5, 4.),
                    ratio: false,
                };
                for a in [-1., 1.] {
                    let mut m = Majorant::new(n, n * (n + 1) / 2);
                    m.base = I::point(10. + a * x * y);
                    m.linear[h] = I::point(a * y);
                    m.linear[s] = I::point(a * x);
                    let idx = pairs(n)
                        .position(|(i, j)| i == h.min(s) && j == h.max(s))
                        .unwrap();
                    m.quadratic[idx] = I::point(a * 0.5);
                    let exact = if a > 0. { 14. } else { 6.5 };
                    assert!(m.cap(&v, None).unwrap() > exact + 0.2);
                    let tight = m.cap(&v, Some(restriction)).unwrap();
                    assert!(tight >= exact && tight < exact + 1e-12);
                }
            }
        }
    }
}
