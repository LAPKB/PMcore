//! Two subsets of readings with different response scales. For a common
//! inverse scale s, a proven relative divisor R and optional gain F,
//! v=sF/R lies in s times the enclosed ratio. Sum patient products
//! before maximizing over the common pair.
//! Direct and tangent inequalities are valid independently for each piece.
use super::{gaussian, I};
use pharmsol::regions::{rounding_supported, GaussianBand, OdeCircuit};
use std::{cmp::Ordering, collections::BinaryHeap};
mod axis;
mod logs;
mod profile;
use axis::Axis;

pub(super) struct Group {
    pub axis: usize,
    pub(super) mask: Vec<Vec<bool>>,
    pub gain: Option<(usize, OdeCircuit)>,
}
#[cfg(test)]
fn partition(x: I, n: usize) -> Option<Vec<I>> {
    if !x.is_valid() || x.lower() < 0. || n == 0 {
        return None;
    }
    if x.lower() == x.upper() {
        return Some(vec![x]);
    }
    let mut lo = x.lower();
    let mut out = vec![];
    for i in 1..n {
        // Arbitrary breakpoints are safe. The pieces use identical
        // endpoints and include both ends of the original interval.
        let w = i as f64 / n as f64;
        let hi = if x.lower() > 0. && x.upper() / x.lower() < 128. {
            ((1. - w) * x.lower().ln() + w * x.upper().ln()).exp()
        } else {
            w * w * x.upper()
        };
        if lo < hi && hi < x.upper() {
            out.push(I::new(lo, hi));
            lo = hi;
        }
    }
    out.push(I::new(lo, x.upper()));
    Some(out)
}
#[derive(Clone, Copy)]
struct Piece {
    cap: f64,
    ends: [f64; 2],
    sample: f64,
}
fn exp_upper(x: f64) -> Option<f64> {
    // Rounding support is checked on entry. With subnormals,
    // exp(-746) < 2^-1074 since 1074 log(2) < 1074 * 0.694 < 746.
    if x.is_finite() && x <= -746. {
        Some(f64::from_bits(1))
    } else {
        gaussian::exp(x)
    }
}
#[cfg(test)]
fn bounds(data: &[(I, I)], mask: &[bool], group: bool, base: f64, s: I) -> Option<Piece> {
    if mask.len() != data.len() {
        return None;
    }
    piece(
        data.iter()
            .zip(mask)
            .filter_map(|(&v, &g)| (g == group).then_some(v)),
        base,
        s,
    )
}
fn piece(readings: impl Iterator<Item = (I, I)>, base: f64, s: I) -> Option<Piece> {
    let mut hi = base;
    let (a, b) = (s.lower(), s.upper());
    let m = s.midpoint();
    let mut c = base;
    let mut sample = base;
    let mut g = 0f64;
    for (y, p) in readings {
        let (l, h) = (p.lower(), p.upper());
        let left = (l * if l >= 0. { a } else { b }).next_down();
        let right = (h * if h >= 0. { b } else { a }).next_up();
        let r = (left - y.upper())
            .max(y.lower() - right)
            .next_down()
            .max(0.);
        if r > 0. {
            hi = (hi - ((r * r).next_down().max(0.) * 0.5).next_down().max(0.)).next_up();
        }
        let below = y.lower() - m * h;
        let above = y.upper() - m * l;
        let (v, obs, x) = if below > 0. {
            (below, y.lower(), h)
        } else if above < 0. {
            (above, y.upper(), l)
        } else {
            continue;
        };
        if !v.is_finite() {
            return None;
        }
        sample -= 0.5 * v * v;
        c = ((c + ((v * v).next_up() * 0.5).next_up()).next_up() - (v * obs).next_down()).next_up();
        g = (g + (v * x).next_up()).next_up();
    }
    let sample = sample.exp();
    let cap = exp_upper(hi)?;
    if cap == f64::from_bits(1) {
        return Some(Piece {
            cap,
            ends: [cap; 2],
            sample,
        });
    }
    let value = |x: f64| exp_upper((c + (g * x).next_up()).next_up());
    match (value(a), value(b)) {
        (Some(l), Some(h)) => Some(Piece {
            cap: cap.min(l.max(h)),
            ends: [l, h],
            sample,
        }),
        _ => Some(Piece {
            cap,
            ends: [cap; 2],
            sample,
        }),
    }
}
#[derive(Default)]
struct Sum {
    direct: f64,
    corners: [f64; 4],
}
impl Sum {
    /// Return the independent raw bound for this patient over the full
    /// rectangle. The corner values only have a joint convexity proof.
    fn add(&mut self, a: &Piece, b: &Piece) -> f64 {
        let charge = (a.cap * b.cap).next_up();
        self.direct = (self.direct + charge).next_up();
        for (k, v) in self.corners.iter_mut().enumerate() {
            *v = (*v + (a.ends[k / 2] * b.ends[k % 2]).next_up()).next_up();
        }
        charge
    }
    fn upper(self) -> Option<f64> {
        let joint = self.corners.into_iter().fold(0., f64::max);
        let u = self.direct.min(joint);
        u.is_finite().then_some(u)
    }
}
#[cfg(test)]
fn product(x: &[Piece], y: &[Piece]) -> Option<f64> {
    if x.len() != y.len() {
        return None;
    }
    let mut sum = Sum::default();
    for (a, b) in x.iter().zip(y) {
        sum.add(a, b);
    }
    sum.upper()
}
impl Group {
    pub fn detect(
        c: &OdeCircuit,
        cell: &[(f64, f64)],
        s: usize,
        partners: &[(usize, bool)],
    ) -> Option<Self> {
        let free = |i: usize| i != s && !partners.iter().any(|&(k, _)| k == i);
        let (axis, mask) = (0..cell.len())
            .filter(|&j| free(j) && cell[j].0 > 0.)
            .find_map(|j| Some((j, c.reciprocal_group(j)?)))?;
        let gain = (0..cell.len())
            .filter(|&j| free(j) && j != axis && cell[j].0 >= 0.)
            .find_map(|j| {
                let (m, c) = c.separate_transfer(j)?;
                (m == mask).then_some((j, c))
            });
        Some(Self { axis, mask, gain })
    }
    pub(super) fn guidance(&self, rows: &[GaussianBand], q: &[I], at: [f64; 2]) -> Vec<Vec<f64>> {
        let mut mass = vec![];
        let mut effect = vec![];
        let mut high = f64::NEG_INFINITY;
        for ((r, &w), flags) in rows.iter().zip(q).zip(&self.mask) {
            let mut l = r.normalization.midpoint() - w.midpoint();
            let mut scores = vec![];
            for (&(obs, u), &g) in r.readings.iter().zip(flags) {
                let t = at[usize::from(g)];
                let gap = (obs.lower() - u.upper() * t)
                    .max(u.lower() * t - obs.upper())
                    .max(0.);
                l -= 0.5 * gap * gap;
                let unit = (u.magnitude() * t + 0.1 * obs.midpoint().abs() + 1.).min(50.);
                let uncertainty = ((u.upper() - u.lower()) * t).min(10.);
                scores.push(((gap + 0.25 * uncertainty) * unit).min(50.));
            }
            high = high.max(l);
            mass.push(l);
            effect.push(scores);
        }
        for (&l, scores) in mass.iter().zip(&mut effect) {
            let w = (l - high).exp().sqrt();
            for a in scores {
                *a = 0.05 + w * (0.1 + *a);
            }
        }
        effect
    }
    #[cfg(test)]
    pub fn price(
        &self,
        rows: &[GaussianBand],
        q: &[I],
        s: I,
        ratio: I,
        n: usize,
    ) -> Option<(f64, usize)> {
        if !rounding_supported()
            || q.len() != self.mask.len()
            || q.len() != rows.len()
            || !ratio.is_valid()
            || ratio.lower() < 0.
        {
            return None;
        }
        let nonneg = |x: I| {
            if x.is_valid() {
                I::new(x.lower().max(0.), x.upper())
            } else {
                x
            }
        };
        let v = nonneg(s * ratio);
        let x = partition(s, n)?;
        let y = partition(v, n * 2)?;
        let axes = |segments: &[I], second: bool| {
            segments
                .iter()
                .map(|&u| {
                    rows.iter()
                        .zip(q)
                        .zip(&self.mask)
                        .map(|((r, t), mask)| {
                            let base = if second {
                                0.
                            } else {
                                (r.normalization.upper() - t.lower()).next_up()
                            };
                            bounds(&r.readings, mask, second, base, u)
                        })
                        .collect::<Option<Vec<_>>>()
                })
                .collect::<Option<Vec<_>>>()
        };
        let a = axes(&x, false)?;
        let b = axes(&y, true)?;
        let mut upper = 0_f64;
        let mut count = 0;
        for (i, &w) in x.iter().enumerate() {
            let allowed = nonneg(w * ratio);
            for (j, &z) in y.iter().enumerate() {
                if allowed.is_valid()
                    && (z.upper() < allowed.lower() || z.lower() > allowed.upper())
                {
                    continue;
                }
                upper = upper.max(product(&a[i], &b[j])?);
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        Some((gaussian::log_upper(upper)?, count))
    }
}
/// A hull of all scale rectangles that still need a shape split.
/// The discharged rectangles are accounted for separately, even
/// when neither endpoint of their hull will be visited again.
#[derive(Clone, Copy, Debug)]
pub(super) struct Window {
    x: I,
    y: I,
    cap: f64,
}
#[derive(Clone, Debug)]
pub(super) struct Frontier {
    pub retained: Option<[I; 2]>,
    pub closed: f64,
    pub guide: Option<[f64; 2]>,
    pub windows: Option<std::sync::Arc<[Window]>>,
    pub midpoint: Option<Vec<[f64; 5]>>,
}
impl Frontier {
    pub fn from(v: Option<I>, s: I) -> Self {
        Self {
            retained: v.map(|u| [s, u]),
            closed: f64::NEG_INFINITY,
            guide: None,
            windows: None,
            midpoint: None,
        }
    }
    fn save(&mut self, live: &BinaryHeap<Rectangle>, goal: f64) {
        self.retained = None;
        let mut windows = vec![];
        self.guide = live.peek().map(|r| [r.x.midpoint(), r.y.midpoint()]);
        for r in live {
            if r.cap <= goal {
                self.closed = self.closed.max(r.cap);
            } else {
                windows.push(Window {
                    x: r.x,
                    y: r.y,
                    cap: r.cap,
                });
                self.retained = Some(match self.retained {
                    Some([x, y]) => [x.hull(r.x), y.hull(r.y)],
                    None => [r.x, r.y],
                });
            }
        }
        // A cap after coalescing applies to the covered subset
        // inside the hull, not necessarily every point in the hull.
        // Every subsequently computed upper applies to that subset.
        const KEEP: usize = 24;
        if windows.len() > KEEP {
            windows.sort_unstable_by(|a, b| b.cap.total_cmp(&a.cap));
            let (top, tail) = windows.split_at_mut(KEEP);
            let last = &mut top[KEEP - 1];
            for v in tail {
                last.x = last.x.hull(v.x);
                last.y = last.y.hull(v.y);
            }
            windows.truncate(KEEP);
        }
        self.windows = Some(windows.into());
    }
}
struct Rectangle {
    stale: bool,
    x: I,
    y: I,
    cap: f64,
    trial: f64,
    split: bool,
}
impl Ord for Rectangle {
    fn cmp(&self, rhs: &Self) -> Ordering {
        self.cap.total_cmp(&rhs.cap)
    }
}
impl PartialOrd for Rectangle {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl PartialEq for Rectangle {
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs) == Ordering::Equal
    }
}
impl Eq for Rectangle {}
fn cutoff(s: I) -> f64 {
    let (a, b) = (s.lower(), s.upper());
    let m = if a > 0. && b > 3. * a {
        a.sqrt() * b.sqrt()
    } else {
        s.midpoint()
    };
    if a < m && m < b {
        m
    } else {
        s.midpoint()
    }
}
impl Group {
    fn rect(axes: &mut [Axis; 2], x: I, y: I, prices: &mut Vec<f64>) -> Option<Rectangle> {
        prices.clear();
        let mut sum = Sum::default();
        let (mut probe, mut dx, mut dy) = (0., 0., 0.);
        let [first, second] = axes;
        for (&u, &w) in first.at(x)?.iter().zip(second.at(y)?) {
            // Trial priorities only, never used to clip a rectangle.
            probe += u.sample * w.sample;
            dx += (u.cap - u.sample).max(0.) * w.cap;
            dy += (w.cap - w.sample).max(0.) * u.cap;
            prices.push(sum.add(&u, &w));
        }
        let cap = gaussian::log_upper(sum.upper()?)?;
        let trial = probe.ln();
        let split = if dx + dy > 0. {
            dx >= dy
        } else {
            (x.upper() - x.lower()) * y.upper() >= (y.upper() - y.lower()) * x.upper()
        };
        Some(Rectangle {
            stale: false,
            x,
            y,
            cap,
            trial,
            split,
        })
    }
    #[cfg(test)]
    pub fn adaptive(
        &self,
        rows: &[GaussianBand],
        q: &[I],
        s: I,
        ratio: I,
        goal: f64,
        limit: usize,
    ) -> Option<(f64, usize)> {
        self.refine(rows, q, s, ratio, goal, limit, |_, _, _, _| None)
    }
    /// The callback may prove another log-price bound on this rectangle.
    /// Its final argument contains raw per-patient upper prices, including
    /// normalization and reference, valid across the whole rectangle.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn refine(
        &self,
        rows: &[GaussianBand],
        q: &[I],
        s: I,
        ratio: I,
        goal: f64,
        limit: usize,
        extra: impl FnMut(I, I, f64, &[f64]) -> Option<f64>,
    ) -> Option<(f64, usize)> {
        self.narrow(
            rows,
            q,
            s,
            ratio,
            goal,
            limit,
            &mut Frontier::from(None, s),
            extra,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn narrow(
        &self,
        rows: &[GaussianBand],
        q: &[I],
        s: I,
        ratio: I,
        goal: f64,
        limit: usize,
        frontier: &mut Frontier,
        extra: impl FnMut(I, I, f64, &[f64]) -> Option<f64>,
    ) -> Option<(f64, usize)> {
        if !ratio.is_valid() || ratio.lower() < 0. {
            return None;
        }
        self.cover_pair(
            rows,
            q,
            s,
            s * ratio,
            Some(ratio),
            goal,
            limit,
            frontier,
            extra,
        )
    }

    /// Independent axes do not require a representable ratio or product.
    /// A finite optional ratio can still help the local profile inequality.
    #[allow(clippy::too_many_arguments)]
    pub fn independent(
        &self,
        rows: &[GaussianBand],
        q: &[I],
        s: I,
        t: I,
        goal: f64,
        limit: usize,
        frontier: &mut Frontier,
        extra: impl FnMut(I, I, f64, &[f64]) -> Option<f64>,
    ) -> Option<(f64, usize)> {
        if !t.is_valid() || t.lower() <= 0. {
            return None;
        }
        self.cover_pair(rows, q, s, t, None, goal, limit, frontier, extra)
    }

    #[allow(clippy::too_many_arguments)]
    fn cover_pair(
        &self,
        rows: &[GaussianBand],
        q: &[I],
        s: I,
        y: I,
        ratio: Option<I>,
        goal: f64,
        limit: usize,
        frontier: &mut Frontier,
        mut extra: impl FnMut(I, I, f64, &[f64]) -> Option<f64>,
    ) -> Option<(f64, usize)> {
        if !rounding_supported()
            || q.len() != self.mask.len()
            || q.len() != rows.len()
            || !s.is_valid()
            || s.lower() <= 0.
            || limit == 0
        {
            return None;
        }
        if q.iter().any(|r| !r.is_valid())
            || rows.iter().zip(&self.mask).any(|(r, m)| {
                !r.normalization.is_valid()
                    || r.readings.len() != m.len()
                    || r.readings
                        .iter()
                        .any(|(y, p)| !y.is_valid() || !p.is_valid())
            })
        {
            return None;
        }
        if !y.is_valid() {
            return None;
        }
        let mut axes = [false, true].map(|b| Axis::new(rows, q, &self.mask, b));
        let mut prices = Vec::with_capacity(q.len());
        let mut evaluate = |x: I, y: I, parent: f64| {
            let Some(mut r) = Self::rect(&mut axes, x, y, &mut prices) else {
                // The two factors can overflow and underflow even when
                // their product is near one. Never pass a partial prices
                // vector to the polynomial or affine refinements.
                let mut r = self.log_rect(rows, q, x, y)?;
                r.cap = r.cap.min(parent);
                return Some(r);
            };
            let coarse = r.cap;
            r.cap = r.cap.min(parent);
            // A midpoint outside the wedge is a poor stopping heuristic.
            if ratio.is_some_and(|r| !r.contains(y.midpoint() / x.midpoint())) {
                r.trial = f64::NEG_INFINITY;
            }
            // On broad or already solved cells the independent and
            // common-corner checks usually suffice.
            if r.cap > goal && coarse <= goal + 0.5 && r.trial < goal {
                let wedge = ratio.unwrap_or_else(|| y / x);
                if wedge.is_valid() && wedge.lower() >= 0. {
                    if let Some(h) = profile::upper(self, rows, q, x, y, wedge, &prices) {
                        r.cap = r.cap.min(h);
                    }
                }
            }
            if r.cap > goal && prices.iter().all(|v| v.is_finite()) {
                if let Some(h) = extra(x, y, r.cap, &prices).filter(|v| v.is_finite()) {
                    r.cap = r.cap.min(h);
                }
            }
            if let Some(data) = &frontier.midpoint {
                let (s, t) = (x.midpoint(), y.midpoint());
                let sample = data
                    .iter()
                    .map(|&[c, a, b, d, e]| (c + s * (a - s * b) + t * (d - t * e)).exp())
                    .sum::<f64>();
                r.trial = r.trial.min(sample.ln());
            }
            Some(r)
        };
        let mut y = I::new(y.lower().max(0.), y.upper());
        if let Some([_, v]) = frontier.retained {
            // The product s*(F/R) and (s*F)/R may differ by an ulp.
            // A valid disjoint intersection proves this retained slice
            // empty. Returning None here would subdivide unrelated axes.
            let Some(t) = super::clip(y, v) else {
                return Some((f64::NEG_INFINITY, 0));
            };
            y = t;
        }
        let mut live = BinaryHeap::new();
        let mut best = f64::NEG_INFINITY;
        let mut count = 0;
        if let Some(prior) = frontier.windows.as_ref() {
            for c in prior.iter() {
                let Some(u) = super::clip(c.x, s) else {
                    continue;
                };
                let Some(t) = super::clip(c.y, y) else {
                    continue;
                };
                let (u, v) = if let Some(ratio) = ratio {
                    let Some(v) = super::clip(t, u * ratio) else {
                        continue;
                    };
                    let Some(u) = super::clip(u, v / ratio) else {
                        continue;
                    };
                    (u, v)
                } else {
                    (u, t)
                };
                live.push(Rectangle {
                    stale: true,
                    x: u,
                    y: v,
                    cap: c.cap,
                    trial: f64::NEG_INFINITY,
                    split: false,
                });
            }
            if live.is_empty() {
                return Some((f64::NEG_INFINITY, 0));
            }
        } else {
            let root = evaluate(s, y, f64::INFINITY)?;
            best = root.trial;
            live.push(root);
            count += 1;
        }
        loop {
            // A parent is removed only after it has a covering pair
            // of children. A failed evaluation returns its inherited
            // cap above or below. Empty here means all intersections
            // were proven empty, including all retained rectangles.
            let Some(top) = live.peek() else {
                return Some((f64::NEG_INFINITY, count));
            };
            if top.stale && count < limit && top.cap > goal {
                let Some(r) = evaluate(top.x, top.y, top.cap) else {
                    return Some((top.cap, count + 1));
                };
                live.pop();
                best = best.max(r.trial);
                count += 1;
                live.push(r);
                continue;
            }
            let eps = (0.075 * (top.cap - goal)).clamp(0.00001, 0.055);
            if limit - count < 2 || top.cap <= goal || (best >= goal && top.cap <= best + eps) {
                frontier.save(&live, goal);
                return Some((top.cap, count));
            }
            let cut = |left| {
                let w = if left { top.x } else { top.y };
                let m = cutoff(w);
                (w.lower() < m && m < w.upper()).then_some((left, w, m))
            };
            let Some((left, w, m)) = cut(top.split).or_else(|| cut(!top.split)) else {
                return Some((top.cap, count));
            };
            let parent = live.pop()?;
            for z in [I::new(w.lower(), m), I::new(m, w.upper())] {
                let (mut u, mut v) = if left { (z, parent.y) } else { (parent.x, z) };
                if let Some(ratio) = ratio {
                    // Bound v/u by a *common* factor across both groups.
                    let Some(t) = super::clip(v, ratio * u) else {
                        continue;
                    };
                    v = t;
                    if ratio.lower() > 0. {
                        let Some(t) = super::clip(u, v / ratio) else {
                            continue;
                        };
                        u = t;
                    } else if ratio.upper() > 0. {
                        let lo = (v.lower() / ratio.upper()).next_down().max(u.lower());
                        if lo > u.upper() {
                            continue;
                        }
                        u = I::new(lo, u.upper());
                    }
                }
                count += 1;
                let Some(child) = evaluate(u, v, parent.cap) else {
                    // This parent was the highest live bound. It still
                    // covers both halves, including the failed one.
                    return Some((parent.cap, count));
                };
                best = best.max(child.trial);
                live.push(child);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_disjoint_rounded_scale_is_empty_but_a_true_touching_edge_survives() {
        let g = Group {
            axis: 1,
            mask: vec![vec![false, true]],
            gain: None,
        };
        let s = I::point(1.25);
        let f = I::point(0.125);
        let r = I::new(0.1, 1.);
        let ratio = f / r;
        let outside = (s * f / r).upper();
        assert!(outside > (s * ratio).upper());
        let rows = [GaussianBand {
            normalization: I::ZERO,
            readings: vec![(s, I::ONE), (s, I::ONE)],
        }];
        let cap = |v: I, z: I| {
            let mut retained = Frontier::from(Some(v), s);
            g.narrow(
                &rows,
                &[I::ZERO],
                s,
                z,
                0.1,
                4,
                &mut retained,
                |_, _, _, _| None,
            )
        };
        // A valid but empty intersection previously reported failure,
        // causing every irrelevant shape coordinate to split again.
        assert_eq!(cap(I::point(outside), ratio), Some((f64::NEG_INFINITY, 0)));
        let (bound, n) = cap(s, I::ONE).unwrap();
        assert!(n > 0 && bound >= 0.);
        // Indeterminate arithmetic can never establish emptiness.
        assert!(cap(s, I::ONE / I::ZERO).is_none());
    }
    #[test]
    fn shared_peak_needs_curvature_in_both_response_scales() {
        // Price = 2 exp(-1/8 - (s-1/2)^2/2 - (v-1/2)^2/2)
        //         cosh((s-1/2)/2). Since log cosh(a) <= a²/2,
        // the exact maximum occurs at s=v=1/2.
        let g = Group {
            axis: 0,
            mask: vec![vec![false, true]; 2],
            gain: None,
        };
        let rows = [0., 1.].map(|obs| GaussianBand {
            normalization: I::ZERO,
            readings: vec![(I::point(obs), I::ONE), (I::point(0.5), I::ONE)],
        });
        let s = I::new(0.25, 1.);
        let ratio = I::new(0.5, 2.);
        let truth = I::point(2.).ln() - I::point(0.125);
        let goal = truth.upper() + 1e-8;
        let (cap, cost) = g
            .adaptive(&rows, &[I::ZERO; 2], s, ratio, goal, 96)
            .unwrap();
        assert!(
            cap >= truth.lower() && cap <= goal,
            "{cap:.16} after {cost} rectangles"
        );
        assert_eq!(cost, 1);
        let (extra, checked) = g
            .refine(&rows, &[I::ZERO; 2], s, ratio, -1., 1, |_, _, _, _| {
                Some(truth.upper())
            })
            .unwrap();
        assert_eq!((extra, checked), (truth.upper(), 1));
    }

    #[test]
    fn constrained_peak_on_either_wedge_face_or_a_single_ray() {
        // The unconstrained peak (a,b) is outside the wedge. Its nearest
        // feasible point is (1/2,1/2), with log price -1/16.
        let g = Group {
            axis: 0,
            mask: vec![vec![false, true]],
            gain: None,
        };
        for (a, b, ratio) in [
            (0.25, 0.75, I::new(0.5, 1.)),
            (0.75, 0.25, I::new(1., 2.)),
            (0.25, 0.75, I::ONE),
            (0.75, 0.25, I::ONE),
        ] {
            let rows = [GaussianBand {
                normalization: I::ZERO,
                readings: vec![(I::point(a), I::ONE), (I::point(b), I::ONE)],
            }];
            let goal = -0.0625 + 1e-10;
            let (h, work) = g
                .adaptive(&rows, &[I::ZERO], I::new(0.25, 0.75), ratio, goal, 1)
                .unwrap();
            assert_eq!(work, 1);
            assert!(
                (-0.0625..=goal).contains(&h),
                "{a}, {b}, {ratio:?} gave {h}"
            );
        }
    }

    #[test]
    fn underflow_and_overflow_never_omit_a_factor() {
        assert!(rounding_supported());
        for t in [-745., -746., -747., -1200.] {
            assert!(exp_upper(t).unwrap() >= I::point(t).exp().upper());
        }
        let far = bounds(
            &[(I::point(100.), I::ONE)],
            &[false],
            false,
            0.,
            I::new(0.25, 1.),
        )
        .unwrap();
        assert_eq!(far.cap, f64::from_bits(1));
        assert_eq!(far.ends, [far.cap; 2]);
        let mut sum = Sum::default();
        assert!(sum.add(&far, &far) > 0.);
        // A tangent overflows at the left endpoint. Its direct bound
        // remains valid at both endpoints and over the entire interval.
        let wide = bounds(&[(I::ZERO, I::ONE)], &[false], false, 0., I::new(0., 100.)).unwrap();
        assert_eq!(wide.ends, [wide.cap; 2]);
        assert!(wide.cap >= 1.);
        assert!(exp_upper(f64::NAN).is_none());
    }
    // All inputs to this independent distance calculation are dyadic.
    // Evaluate the final exponentials and sums with directed arithmetic.
    fn charge(r: &GaussianBand, mask: &[bool], q: I, s: f64, v: f64) -> I {
        let mut l = r.normalization - I::point(q.lower());
        for (&(y, p), &second) in r.readings.iter().zip(mask) {
            let t = if second { v } else { s };
            let d = (t * p.lower() - y.upper())
                .max(y.lower() - t * p.upper())
                .max(0.);
            l = l - I::point(0.5) * I::point(d).square();
        }
        l.exp()
    }

    #[test]
    fn signed_and_overlapping_envelopes_cover_the_wedge_and_its_faces() {
        let mut seed = 0x5da14c67_u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 60) as f64
        };
        let s = I::new(0.25, 1.25);
        for j in 0..48 {
            let ratio = [I::ZERO, I::ONE, I::new(0., 2.), I::new(0.5, 1.5)][j % 4];
            let v = s * ratio;
            let v = I::new(v.lower().max(0.), v.upper());
            let g = Group {
                axis: 0,
                mask: vec![vec![true, false, true, false]; 3],
                gain: None,
            };
            let mut band = || {
                let a = (draw() - 8.) / 4.;
                I::new(a, a + draw() / 16.)
            };
            let rows = (0..3)
                .map(|_| GaussianBand {
                    normalization: I::point(-1.),
                    readings: (0..4).map(|_| (band(), band())).collect(),
                })
                .collect::<Vec<_>>();
            let q = [I::point(-0.75), I::new(-1.5, -1.), I::point(-1.)];
            let mut prices = Vec::new();
            let mut axes = [false, true].map(|b| Axis::new(&rows, &q, &g.mask, b));
            Group::rect(&mut axes, s, v, &mut prices).unwrap();
            let check = profile::upper(&g, &rows, &q, s, v, ratio, &prices).unwrap();
            let (h, cost) = g.adaptive(&rows, &q, s, ratio, check - 0.1, 13).unwrap();
            assert!(cost <= 13);
            for a in 0..=8 {
                let x = 0.25 + a as f64 / 8.;
                for b in 0..=8 {
                    let y = x * (ratio.lower() + (ratio.upper() - ratio.lower()) * (b as f64 / 8.));
                    let mut total = I::ZERO;
                    for i in 0..3 {
                        total = total + charge(&rows[i], &g.mask[i], q[i], x, y);
                    }
                    let lower = total.ln().lower();
                    assert!(
                        lower <= check.min(h),
                        "case {j}, ({x},{y}), {lower} > {check} or {h}"
                    );
                }
            }
        }
    }

    #[test]
    fn callback_receives_complete_raw_bounds_and_may_decline() {
        let g = Group {
            axis: 0,
            mask: vec![vec![true, false]; 2],
            gain: None,
        };
        let rows = [0.25, 0.5].map(|x| GaussianBand {
            normalization: I::point(-2.),
            readings: vec![(I::point(x), I::ONE), (I::point(-x), -I::ONE)],
        });
        let q = [I::point(-1.), I::new(-2., -1.)];
        let s = I::new(0.25, 1.);
        let ratio = I::new(0., 2.);
        let mut count = 0;
        let (h, cost) = g
            .refine(&rows, &q, s, ratio, -2., 11, |x, y, _, charges| {
                count += 1;
                assert_eq!(charges.len(), 2);
                for a in [x.lower(), x.midpoint(), x.upper()] {
                    for b in [y.lower(), y.midpoint(), y.upper()] {
                        for j in 0..2 {
                            assert!(charge(&rows[j], &g.mask[j], q[j], a, b).lower() <= charges[j]);
                        }
                    }
                }
                Some(f64::NAN)
            })
            .unwrap();
        assert!(count > 0 && count <= cost);
        assert_eq!((h, cost), g.adaptive(&rows, &q, s, ratio, -2., 11).unwrap());
    }
    #[test]
    fn interval_products_cover_real_scales_and_both_polygon_edges() {
        let g = Group {
            axis: 0,
            mask: vec![vec![true, false]; 3],
            gain: None,
        };
        let r = (0..3)
            .map(|i| {
                let y = I::point(i as f64 - 1.);
                GaussianBand {
                    normalization: I::point(-1.),
                    readings: vec![(y, I::new(-1., 0.)), (-y, I::new(0.5, 1.))],
                }
            })
            .collect::<Vec<_>>();
        let q = [I::point(-3.2); 3];
        for n in [1, 2, 5, 8] {
            let s = I::new(0.125, 2.);
            let div = I::new(0.25, 4.);
            let (grid, _) = g.price(&r, &q, s, div.reciprocal(), n).unwrap();
            let (h, _) = g
                .adaptive(&r, &q, s, div.reciprocal(), -1., n * 21)
                .unwrap();
            let limit = grid.min(h);
            for a in 0..=50 {
                let t = 0.125 + 1.875 * (a as f64 / 50.);
                for b in 0..=100 {
                    let u = t / (0.25 + 3.75 * (b as f64 / 100.));
                    let value = (-1..=1)
                        .map(|i| {
                            let y = i as f64;
                            let z0 = y - y.clamp(-u, 0.);
                            let z1 = -y - (-y).clamp(0.5 * t, t);
                            (2.2 - 0.5 * (z0 * z0 + z1 * z1)).exp()
                        })
                        .sum::<f64>();
                    assert!(value.ln() <= limit + 1e-14);
                }
            }
        }
    }
}
