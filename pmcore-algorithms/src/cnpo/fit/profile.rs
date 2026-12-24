//! Cheap search for a common positive output multiplier. The trajectory
//! need only be computed once at s=1. These approximate profiles are
//! never used to certify a point or to eliminate a region.
use super::LogMarginal;
use super::{log_sum, Span};
use pmcore::experimental::support::trial;
use pmcore::experimental::support::OdeScale;
use pmcore::regions::RegionalModel;

pub(super) struct Profile {
    shape: Vec<f64>,
    scale: OdeScale,
    range: (f64, f64),
    terms: Vec<[f64; 3]>,
}
impl Profile {
    pub fn from(model: &RegionalModel, x: &[f64], span: &Span, scale: OdeScale) -> Option<Self> {
        let mut shape = scale.forward(x).ok()?;
        let p = scale.pivot;
        shape[p] = 1.;
        let mut l = span.bounds[p].1.recip();
        let mut h = span.bounds[p].0.recip();
        if let Some(k) = scale.paired {
            if scale.ratio {
                l = l.max(shape[k] / span.bounds[k].1);
                h = h.min(shape[k] / span.bounds[k].0);
            } else {
                l = l.max(span.bounds[k].0 / shape[k]);
                h = h.min(span.bounds[k].1 / shape[k]);
            }
        }
        if !(l.is_finite() && h.is_finite() && 0. < l && l <= h) {
            return None;
        }
        let cell = shape.iter().map(|&m| (m, m)).collect::<Vec<_>>();
        let terms = trial::bands(model, &cell).ok()??.trial_quadratics()?;
        Some(Self {
            shape,
            scale,
            range: (l, h),
            terms,
        })
    }
    fn at(&self, span: &Span, s: f64) -> Vec<f64> {
        let mut x = self.shape.clone();
        let p = self.scale.pivot;
        let (l, h) = span.bounds[p];
        x[p] = s.recip().clamp(l, h);
        if let Some(k) = self.scale.paired {
            let (l, h) = span.bounds[k];
            x[k] = if self.scale.ratio { x[k] / s } else { x[k] * s }.clamp(l, h);
        }
        x
    }
    // A Jensen minorizer of log sum exp across *patients* gives the
    // responsibility-weighted scalar quadratic. Fixed points may be
    // local, so start at both ends and at several interior peaks.
    pub fn best(&self, span: &Span, q: &[LogMarginal]) -> Option<(f64, Vec<f64>)> {
        if self.terms.len() != q.len() {
            return None;
        }
        let (l, h) = self.range;
        let term = |[a, b, c]: [f64; 3], s: f64, v: LogMarginal| {
            v.adjusted(c, |x| x + s * (b - 0.5 * a * s))
        };
        let price = |s: f64| log_sum(self.terms.iter().zip(q).map(|(&t, &v)| term(t, s, v)));
        let mut starts = vec![l, h];
        let m = q.len().clamp(8, 32);
        for k in 1..m {
            starts.push(l + (h - l) * (k as f64) / (m as f64));
        }
        for &[a, b, _] in &self.terms {
            if a > 0. && l < b / a && b / a < h {
                starts.push(b / a);
            }
        }
        let mut starts = starts
            .into_iter()
            .map(|s| (price(s), s))
            .filter(|r| r.0.is_finite())
            .collect::<Vec<_>>();
        starts.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut best = *starts.first()?;
        let mut used = Vec::<f64>::new();
        for (mut r, mut s) in starts {
            if used.iter().any(|&v| (s - v).abs() <= 0.05 * (h - l)) {
                continue;
            }
            used.push(s);
            for _ in 0..24 {
                let (mut aa, mut bb) = (0., 0.);
                for (&t, &v) in self.terms.iter().zip(q) {
                    let p = (term(t, s, v) - r).exp();
                    aa += p * t[0];
                    bb += p * t[1];
                }
                if aa <= 0. || !aa.is_finite() || !bb.is_finite() {
                    break;
                }
                let next = (bb / aa).clamp(l, h);
                if (next - s).abs() <= 1e-10 * (h - l) {
                    break;
                }
                s = next;
                r = price(s);
                if !r.is_finite() {
                    break;
                }
                if r > best.0 {
                    best = (r, s);
                }
            }
            if used.len() >= 4 {
                break;
            }
        }
        Some((best.0 - (q.len() as f64).ln(), self.at(span, best.1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn individual_modes_and_the_joint_maximum_differ() {
        let span = Span {
            bounds: vec![(0.25, 4.), (1., 3.)],
            widths: vec![3.75, 2.],
            breaks: vec![],
        };
        let profile = Profile {
            shape: vec![1., 2.],
            scale: OdeScale {
                pivot: 0,
                paired: Some(1),
                ratio: false,
            },
            range: (0.5, 1.5),
            terms: vec![
                [1., 0.875, -0.5 * 0.875 * 0.875],
                [1., 1.125, -0.5 * 1.125 * 1.125],
            ],
        };
        let (r, x) = profile.best(&span, &[LogMarginal::plain(0.); 2]).unwrap();
        assert!((r + 0.125_f64.powi(2) / 2.).abs() < 1e-12 && (x[0] - 1.).abs() < 1e-6);
        assert!((x[0] * x[1] - 2.).abs() < 1e-14);
    }
}
