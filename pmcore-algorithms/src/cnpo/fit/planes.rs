//! Proposal-only local metric for a retained analytical source.
//! Regions return coefficients on [-1,1], while the search moves on
//! the unit parameter box. Evaluate an independent singleton for LL.
use super::{DerivativeTable, Derivatives, Search};
use pmcore::experimental::support::trial;
use pmcore::regions::RegionError;

impl Search<'_> {
    pub(super) fn plane_metric(
        &mut self,
        x: &[f64],
    ) -> Result<Option<DerivativeTable>, RegionError> {
        let d = x.len();
        let Some(packed) = super::super::enclosed::packed(d, trial::subject_count(self.model))
        else {
            return Ok(None);
        };
        let cell = x
            .iter()
            .zip(&self.span.bounds)
            .map(|(&v, &(a, b))| {
                let r = (b - a) / 262144.;
                ((v - r).max(a), (v + r).min(b))
            })
            .collect::<Vec<_>>();
        self.work.analytical_slopes += 1;
        let output = match self.model.enclose(&cell) {
            Ok(raw) => raw,
            Err(RegionError::Unresolved(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        self.work.step_attempts += output.attempts;
        let slopes = trial::slopes(output);
        if slopes.len() != trial::subject_count(self.model) {
            return Err(RegionError::Invalid("incomplete analytical metric".into()));
        }
        let mut rows = Vec::with_capacity(slopes.len());
        for slope in slopes {
            if slope.len() != d {
                return Err(RegionError::Invalid(
                    "invalid analytical slope count".into(),
                ));
            }
            let gradient = slope
                .iter()
                .enumerate()
                .map(|(j, &b)| {
                    let (l, h) = cell[j];
                    if l == h {
                        0.
                    } else {
                        (b / (h - l)) * self.span.widths[j] * 2.
                    }
                })
                .collect::<Vec<_>>();
            // A score outer product is positive semidefinite. Negating
            // it provides a proposal Hessian, never a curvature bound.
            let mut hessian = Vec::with_capacity(packed);
            for (j, &g) in gradient.iter().enumerate() {
                for &h in &gradient[j..] {
                    let v = -g * h;
                    if !v.is_finite() {
                        return Ok(None);
                    }
                    hessian.push(v);
                }
            }
            rows.push(Derivatives { gradient, hessian });
        }
        Ok(Some(rows.into()))
    }
}
