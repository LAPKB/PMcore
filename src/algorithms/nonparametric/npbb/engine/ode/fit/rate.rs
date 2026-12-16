//! Shared responses on recognised scalar analytical and stationary models.
//! Separate directed scalar columns from the numerical proposal metric.
//! Replay returned laws through the independent analytical or ODE enclosure.
use super::{DerivativeTable, Derivatives, Search, I};
use pharmsol::regions::{rounding_supported, Responses};

fn logs(r: &Responses, x: &[f64]) -> Option<Vec<I>> {
    if !rounding_supported() {
        return None;
    }
    let cell = x.iter().map(|&v| (v, v)).collect::<Vec<_>>();
    let parts = r.ranges(&cell)?;
    let &[(c, k)] = parts.as_slice() else {
        return None;
    };
    let values = (0..r.designs())
        .map(|j| {
            let raw = r.basis(j, k)?.value * c;
            let y = if r.log_scale() { raw.ln() } else { raw };
            y.is_valid().then_some(y)
        })
        .collect::<Option<Vec<_>>>()?;
    r.patients()
        .iter()
        .map(|patient| {
            let mut ll = I::ZERO;
            for row in patient {
                let z = (I::point(row.observed) - *values.get(row.design)?) * row.inv_sd;
                ll = ll + row.log_peak - I::point(0.5) * z.square();
            }
            ll.is_valid().then_some(ll)
        })
        .collect()
}

// Gauss-Newton in physical parameters followed by the unit-box change
// of variables. Cross-products couple all parameters of the same sample.
fn metric(r: &Responses, jac: &[(f64, Vec<f64>)], widths: &[f64]) -> Option<Vec<Derivatives>> {
    let d = widths.len();
    let packed = super::super::enclosed::packed(d, r.patients().len())?;
    let mut rows = Vec::with_capacity(r.patients().len());
    for patient in r.patients() {
        let mut gradient = vec![0.; d];
        let mut hessian = vec![0.; packed];
        for row in patient {
            let (y, g) = jac.get(row.design)?;
            if g.len() != d {
                return None;
            }
            let inv = row.inv_sd.midpoint();
            let z = (row.observed - y) * inv;
            let mut k = 0;
            for j in 0..d {
                let b = g[j] * inv * widths[j];
                gradient[j] += z * b;
                for l in j..d {
                    hessian[k] -= b * (g[l] * inv * widths[l]);
                    k += 1;
                }
            }
        }
        if gradient.iter().chain(&hessian).any(|x| !x.is_finite()) {
            return None;
        }
        rows.push(Derivatives { gradient, hessian });
    }
    Some(rows)
}

impl Search<'_> {
    pub(super) fn rate_column(&mut self, x: &[f64]) -> Option<Vec<I>> {
        let r = self.rate.as_ref()?;
        self.work.rate_columns += 1;
        let v = logs(r, x)?;
        (v.len() == self.model.subject_count()).then_some(v)
    }
    pub(super) fn rate_metric(&mut self, x: &[f64]) -> Option<DerivativeTable> {
        let r = self.rate.as_ref()?;
        self.work.rate_metrics += 1;
        Some(metric(r, &r.trial_jacobian(x)?, &self.span.widths)?.into())
    }
}

// A stationary expression can share the design calculation across
// subjects, regardless of how many positive components are present.
// This value is numerical only. Restore the complete DSL on replay.
impl Search<'_> {
    pub(super) fn static_trial(
        &mut self,
        x: &[f64],
        ad: bool,
    ) -> Option<pharmsol::regions::OdeProposal> {
        if self.cfg.analytical || !self.approximate {
            return None;
        }
        let r = self.rate.as_ref()?;
        self.work.static_trials += 1;
        let (ys, gradients, hessians) = if ad {
            self.work.static_metrics += 1;
            let jac = r.trial_jacobian(x)?;
            let table = metric(r, &jac, &vec![1.; x.len()])?;
            let (g, h) = table.into_iter().map(|d| (d.gradient, d.hessian)).unzip();
            (jac.into_iter().map(|p| p.0).collect::<Vec<_>>(), g, h)
        } else {
            let parts = r.trial_components(x)?;
            let ys = (0..r.designs())
                .map(|i| {
                    let raw = r.trial_response(i, &parts)?;
                    let y = if r.log_scale() { raw.ln() } else { raw };
                    y.is_finite().then_some(y)
                })
                .collect::<Option<Vec<f64>>>()?;
            (ys, Vec::new(), Vec::new())
        };
        let logs = r
            .patients()
            .iter()
            .map(|patient| {
                let mut s = 0.;
                for row in patient {
                    let z = (row.observed - *ys.get(row.design)?) * row.inv_sd.midpoint();
                    s += row.log_peak.midpoint() - 0.5 * z * z;
                }
                s.is_finite().then_some(s)
            })
            .collect::<Option<Vec<_>>>()?;
        Some(pharmsol::regions::OdeProposal {
            logs,
            gradients,
            hessians,
            attempts: 0,
        })
    }
}
