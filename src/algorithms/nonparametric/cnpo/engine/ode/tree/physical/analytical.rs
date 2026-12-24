//! Physical subboxes for retained analytical structures. Each subject
//! supplies an affine enclosure in the same normalized displacement.
//! Reuse the ODE population price majorants and the same work queue.
use super::super::super::{price, verify};
use super::{Arc, Leaves, Node, OdeOptions, OdeStop, Problem, Result, Visit, I};
use crate::regions::{LogPlane, OdeExpansion, OdeScore, RegionError};
use anyhow::ensure;

pub(in super::super) struct Planes {
    domain: Vec<(f64, f64)>,
    rows: Vec<LogPlane>,
}

// The true relative displacement is in [-1,1] independently of any
// rounding in the division. Keeping the full range is always safe.
fn relative((l, h): (f64, f64), (a, b): (f64, f64)) -> I {
    let full = I::new(-1., 1.);
    if (l, h) == (a, b) {
        return full;
    }
    let v = (I::new(l, h) - I::point(a)) / (I::point(b) - I::point(a)) * I::point(2.) - I::ONE;
    price::intersect(v, full).unwrap_or(full)
}

impl Planes {
    fn new(domain: &[(f64, f64)], rows: Vec<LogPlane>, n: usize) -> Result<Self> {
        let valid =
            |slopes: &[f64]| slopes.len() == domain.len() && slopes.iter().all(|v| v.is_finite());
        ensure!(
            rows.len() == n
                && rows.iter().all(|r| r.center.is_finite()
                    && r.upper.is_finite()
                    && r.error.is_finite()
                    && r.error >= 0.
                    && valid(&r.slopes)
                    && r.tangent
                        .as_ref()
                        .is_none_or(|t| t.intercept.is_finite() && valid(&t.slopes))),
            "invalid analytical log enclosure"
        );
        Ok(Self {
            domain: domain.to_vec(),
            rows,
        })
    }

    fn price(&self, cell: &[(f64, f64)], q: &[I], target: f64) -> Result<Option<f64>> {
        ensure!(
            cell.len() == self.domain.len()
                && cell
                    .iter()
                    .zip(&self.domain)
                    .all(|(&(l, h), &(a, b))| a <= l && l <= h && h <= b),
            "analytical child outside its parent"
        );
        let u = cell
            .iter()
            .copied()
            .zip(self.domain.iter().copied())
            .map(|(x, p)| relative(x, p))
            .collect::<Vec<_>>();
        let mut bounds = Vec::with_capacity(q.len());
        let mut upper = Vec::with_capacity(q.len());
        let mut terms = vec![I::ZERO; u.len()];
        let mut linear = |base: I, slopes: &[f64]| {
            for ((term, &b), &x) in terms.iter_mut().zip(slopes).zip(&u) {
                *term = I::point(b) * x;
            }
            base + verify::sum_slice(&mut terms)
        };
        for (p, &s) in self.rows.iter().zip(q) {
            let value = I::point(p.center) + I::symmetric(p.error);
            let range = linear(value, &p.slopes);
            let mut hi = p.upper;
            if let Some(t) = &p.tangent {
                let v = linear(I::point(t.intercept), &t.slopes);
                if v.is_valid() {
                    hi = hi.min(v.upper());
                }
            }
            if range.is_valid() {
                hi = hi.min(range.upper());
                ensure!(range.lower() <= hi, "inconsistent analytical price bounds");
                bounds.push(I::new(range.lower(), hi));
            }
            upper.push(I::point(hi) - s);
        }
        let Some(separate) = verify::log_sum_exp(&upper) else {
            return Ok(None);
        };
        let mut best = separate.upper();
        // A missing affine range rules out all common-coordinate bounds.
        if best <= target || bounds.len() != q.len() {
            return Ok(Some(best));
        }
        // A common reference shift prevents overflow. All subtractions
        // and the restoration of the shift are outward rounded.
        let shift = I::point(
            upper
                .iter()
                .map(|p| p.upper())
                .fold(f64::NEG_INFINITY, f64::max),
        );
        let mut scaled = upper;
        for (t, &s) in scaled.iter_mut().zip(q) {
            *t = s + shift;
        }
        let log_cap = |value: f64| {
            let log = I::point(value).ln() + shift;
            log.is_valid().then(|| log.upper())
        };
        if let Some(v) = self.secant(&u, &bounds, &scaled).and_then(log_cap) {
            best = best.min(v);
        }
        if best <= target {
            return Ok(Some(best));
        }
        // Never allocate a whole n*d² array merely to represent zero
        // curvature. For large tensors the linear secant stands alone.
        if let Some(packed) = super::super::super::enclosed::packed(u.len(), q.len()) {
            let scores = self
                .rows
                .iter()
                .zip(bounds)
                .map(|(p, bound)| OdeScore {
                    log: OdeExpansion {
                        value: I::point(p.center) + I::symmetric(p.error),
                        gradient: p.slopes.iter().copied().map(I::point).collect(),
                        curvature: vec![I::ZERO; packed],
                    },
                    bound,
                })
                .collect::<Vec<_>>();
            if let Some(v) = price::cap(&scores, &scaled, &u).and_then(log_cap) {
                best = best.min(v);
            }
        }
        Ok(Some(best))
    }

    // Work linear in subjects and dimensions. For r in [lo,hi],
    // exp(r) <= exp(hi) + beta*(r-hi). Any upper plane for r can
    // replace r on the right. Pick a plane per subject at the cell
    // center but maximize the sum at one common displacement.
    fn secant(&self, u: &[I], bounds: &[I], scaled: &[I]) -> Option<f64> {
        let mut base = I::ZERO;
        let mut g = vec![I::ZERO; u.len()];
        for ((p, &b), &q) in self.rows.iter().zip(bounds).zip(scaled) {
            let h = b - I::point(q.lower());
            if !h.is_valid() {
                return None;
            }
            let hi = I::point(h.upper());
            let top = hi.fast_exp();
            if !top.is_valid() {
                return None;
            }
            let beta = price::slope(I::point(h.lower()), hi, top);
            let mid = |v: &[f64]| {
                v.iter()
                    .zip(u)
                    .map(|(&a, &x)| a * x.midpoint())
                    .sum::<f64>()
            };
            let mut intercept = I::point(p.center) + I::point(p.error);
            let mut slopes = p.slopes.as_slice();
            if let Some(t) = &p.tangent {
                if t.intercept + mid(&t.slopes) < intercept.upper() + mid(slopes) {
                    intercept = I::point(t.intercept);
                    slopes = &t.slopes;
                }
            }
            if b.upper() <= intercept.upper() + mid(slopes) {
                base = base + top;
            } else {
                base = base + top + beta * (intercept - I::point(q.lower()) - hi);
                for (s, &v) in g.iter_mut().zip(slopes) {
                    *s = *s + beta * I::point(v);
                }
            }
        }
        for (s, &x) in g.iter_mut().zip(u) {
            *s = *s * x;
        }
        let v = base + verify::sum(g);
        (v.is_valid() && v.upper() > 0.).then(|| v.upper())
    }

    fn guide(&self, q: &[I]) -> Option<(f64, Vec<f64>)> {
        let at = self
            .rows
            .iter()
            .zip(q)
            .map(|(p, &s)| I::point(p.center) + I::symmetric(p.error) - s)
            .collect::<Vec<_>>();
        let floor = verify::log_sum_exp(&at)?.lower();
        Some((floor, super::midpoint_site(&self.domain)))
    }
}

impl Visit {
    pub(super) fn analytical(
        &mut self,
        p: &Problem<'_>,
        mut node: Node,
        options: OdeOptions,
        threshold: f64,
    ) -> Result<()> {
        self.work.boxes += 1;
        if let Some(inherited) = &node.enclosure {
            self.work.reused += 1;
            if let Some(hi) = inherited.price(&node.cell, p.q, threshold)? {
                node.upper = node.upper.min(hi);
            }
        }
        if node.upper <= threshold {
            self.maximum = node.upper;
            return Ok(());
        }
        if options.max_patches == 0 {
            self.next = Leaves::Open(node, OdeStop::PatchLimit);
            return Ok(());
        }
        self.work.patches += 1;
        match p.model.enclose(&node.cell) {
            Ok(raw) => {
                self.work.regional_steps += raw.attempts;
                let planes = Planes::new(&node.cell, raw.patients, p.q.len())?;
                if let Some(hi) = planes.price(&node.cell, p.q, threshold)? {
                    node.upper = node.upper.min(hi);
                }
                if let Some((floor, x)) = planes.guide(p.q) {
                    ensure!(floor <= node.upper, "analytical price floor above cover");
                    self.offer_midpoint(p, x, floor);
                }
                node.enclosure = Some(Arc::new(planes));
            }
            Err(e @ RegionError::Unresolved(_)) => {
                self.work.failed_patches += 1;
                self.first_failure = Some(e.to_string());
            }
            Err(e) => return Err(e.into()),
        }
        self.finish_analytical(p, node, threshold);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regions::LogTangent;

    #[test]
    fn affine_secant_reuses_one_coordinate_even_for_huge_opposite_contributions() -> Result<()> {
        // e^(v/2)+e^(-v/2) is maximized at either face, not at both
        // patients' separate maxima. Add a common shift above exp overflow.
        let row = |sign: f64| LogPlane {
            center: 1000.,
            slopes: vec![0.5 * sign],
            error: 0.,
            lower: 999.5,
            upper: 1000.5,
            tangent: Some(LogTangent {
                intercept: 1000.,
                slopes: vec![0.5 * sign],
            }),
            proposal: None,
        };
        let planes = Planes::new(&[(1., 2.)], vec![row(1.), row(-1.)], 2)?;
        let range = I::new(999.5, 1000.5);
        let x = planes
            .secant(&[I::new(-1., 1.)], &[range; 2], &[I::point(1000.); 2])
            .unwrap();
        let exact = 2. * 0.5_f64.cosh();
        assert!(
            x >= exact - f64::EPSILON && x - exact < 1e-10,
            "{x} vs {exact}"
        );
        let got = planes.price(&[(1.25, 1.75)], &[I::ZERO; 2], -1.)?.unwrap();
        let truth = 1000. + (2. * 0.25_f64.cosh()).ln();
        assert!(got >= truth && got - truth < 1e-9, "{got} vs {truth}");
        assert!(planes.price(&[(0., 1.75)], &[I::ZERO; 2], -1.).is_err());
        // An overflowing affine range still contributes its independent cap.
        let mut bad = row(1.);
        bad.center = f64::MAX;
        bad.error = f64::MAX;
        let mixed = Planes::new(&planes.domain, vec![bad, row(-1.)], 2)?;
        let got = mixed.price(&planes.domain, &[I::ZERO; 2], -1.)?.unwrap();
        let separate = 1000.5 + 2_f64.ln();
        assert!(got >= separate && got - separate < 1e-9);
        Ok(())
    }
}
