//! Optional numerical trial derivatives. A site with a known column
//! can have negligible influence for nearly every patient. Never skip
//! their column values or use this shortcut for interval bounds.
use super::{key, Derivatives, Search};
use rayon::prelude::*;

impl Derivatives {
    pub(super) fn scaled(mut g: Vec<f64>, mut h: Vec<f64>, widths: &[f64]) -> Self {
        let mut j = 0;
        for (i, &w) in widths.iter().enumerate() {
            g[i] *= w;
            for &u in &widths[i..] {
                h[j] *= w * u;
                j += 1;
            }
        }
        Self {
            gradient: g,
            hessian: h,
        }
    }
}
fn missing(logs: &[f64], q: &[f64], mask: Option<&[bool]>) -> Option<Vec<usize>> {
    if q.len() != logs.len() || q.len() < 8 || mask.is_some_and(|s| s.len() != q.len()) {
        return None;
    }
    let pivot = logs
        .iter()
        .zip(q)
        .map(|(x, y)| x - y)
        .fold(f64::NEG_INFINITY, f64::max);
    if !pivot.is_finite() {
        return None;
    }
    let mut result = Vec::new();
    for (i, (&x, &y)) in logs.iter().zip(q).enumerate() {
        if !(x - y).is_finite() {
            return None;
        }
        if x - y >= pivot - 48. && !mask.is_some_and(|s| s[i]) {
            result.push(i);
        }
    }
    (2 * result.len() < q.len()).then_some(result)
}
impl Search<'_> {
    pub(super) fn ensure_ad(&mut self, x: &[f64], q: &[f64]) -> bool {
        if !self.approximate {
            return self.ensure_site(x, true, false);
        }
        let Some(p) = self.get(x) else {
            return self.ensure_site(x, true, false);
        };
        if p.ad_tried && p.subset.is_none() {
            return true;
        }
        let refresh = missing(&p.atom.ll, q, p.subset.as_deref());
        if let Some(rows) = refresh {
            if rows.is_empty() {
                return true;
            }
            let model = self.model;
            let widths = &self.span.widths;
            let run = |&i: &usize| {
                let mut v = model.ode_patient_proposal(i, x, 2).ok()?;
                Some((
                    i,
                    Derivatives::scaled(v.gradients.pop()?, v.hessians.pop()?, widths),
                    v.attempts,
                ))
            };
            let parts = if rows.len() == 1 || rayon::current_num_threads() == 1 {
                rows.iter().map(run).collect::<Vec<_>>()
            } else {
                rows.par_iter().map(run).collect::<Vec<_>>()
            };
            self.work.sparse_calls += parts.len();
            self.work.step_attempts += parts.iter().flatten().map(|r| r.2).sum::<usize>();
            if parts.iter().all(Option::is_some) {
                let v = self.cache.get_mut(&key(x)).unwrap().as_mut().unwrap();
                if v.subset.is_some() {
                    self.work.sparse_upgrades += 1;
                }
                let mask = v.subset.get_or_insert_with(|| vec![false; q.len()]);
                let d = widths.len();
                let derivatives = v.ad.get_or_insert_with(|| {
                    vec![
                        Derivatives {
                            gradient: vec![0.; d],
                            hessian: vec![0.; d * (d + 1) / 2]
                        };
                        q.len()
                    ]
                });
                for (i, ad, _) in parts.into_iter().flatten() {
                    derivatives[i] = ad;
                    mask[i] = true;
                }
                v.ad_tried = true;
                return true;
            }
        }
        // A more diffuse profile, or an unsupported partial solve.
        // Never reuse a previous sparse mask as though it were complete.
        let v = self.cache.get_mut(&key(x)).unwrap().as_mut().unwrap();
        v.ad_tried = false;
        v.subset = None;
        self.ensure_site(x, true, false)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn changing_the_reference_can_activate_an_omitted_trajectory() {
        let logs = [-1., -2., -50., -50., -50., -50., -50., -50.];
        let q = [-3.; 8];
        assert_eq!(super::missing(&logs, &q, None), Some(vec![0, 1]));
        let mask = [true, true, false, false, false, false, false, false];
        let mut changed = q;
        changed[5] = -55.;
        assert_eq!(super::missing(&logs, &changed, Some(&mask)), Some(vec![5]));
        assert_eq!(super::missing(&logs, &logs, Some(&mask)), None);
    }
}
