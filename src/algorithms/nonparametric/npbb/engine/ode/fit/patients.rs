//! Individual starts for concentrated trajectory likelihoods. One
//! patient can suggest a location, but no likelihood column is accepted
//! until that same position has been evaluated for the entire cohort.
use super::{newton, Population, Search, Span};
use anyhow::Result;
use pharmsol::regions::RegionalModel;
use rayon::prelude::*;

struct Trial {
    x: Vec<f64>,
    value: f64,
    calls: usize,
    steps: usize,
}
// Fit a damped model of the observation map. The constraint model
// uses the gradient and the curvature of its response loss, including
// the Gaussian CDF on either side. Cache the accepted value/gradient
// and rebuild the quadratic only after a successful trial.
fn regularized(
    model: &RegionalModel,
    span: &Span,
    i: usize,
    x: Vec<f64>,
    ll: f64,
    limit: usize,
    hold: Option<usize>,
) -> Trial {
    let mut result = Trial {
        x,
        value: ll,
        calls: 1,
        steps: 0,
    };
    let Ok(mut at) = model.ode_patient_metric(i, &result.x) else {
        return result;
    };
    result.steps += at.attempts;
    let mut lambda = 0.01_f64;
    let mut fixed = hold;
    for iteration in 0..limit {
        if iteration >= (limit / 4).min(3) {
            fixed = None;
        }
        let Some(q) = super::metric::Quadratic::new(span, &result.x, &at) else {
            break;
        };
        let mut accepted = false;
        for _ in 0..8 {
            let Some((step, gain)) = q.step(lambda, fixed) else {
                break;
            };
            if gain <= 1e-10 {
                break;
            }
            let y = span.moved(&result.x, &step, 1.);
            if y == result.x {
                break;
            }
            result.calls += 1;
            if let Ok(t) = model.ode_patient_metric(i, &y) {
                result.steps += t.attempts;
                let improvement = t.log - at.log;
                let ratio = improvement / gain;
                if improvement > 1e-10 && ratio >= 1e-4 {
                    result.x = y;
                    result.value = t.log;
                    at = t;
                    let factor = if ratio > 0.75 {
                        0.25
                    } else if ratio < 0.25 {
                        4.
                    } else {
                        1.
                    };
                    lambda = (lambda * factor).clamp(1e-12, 1e8);
                    accepted = true;
                    break;
                }
            }
            lambda = (lambda * 8.).min(1e8);
        }
        if !accepted {
            if fixed.take().is_none() {
                break;
            }
            lambda = 0.01;
        }
    }
    result
}

fn individual(
    model: &RegionalModel,
    span: &Span,
    i: usize,
    x: Vec<f64>,
    ll: f64,
    limit: usize,
    hold: Option<usize>,
) -> Trial {
    let mut best = Trial {
        x,
        value: ll,
        calls: 0,
        steps: 0,
    };
    let mut axis = hold;
    for iteration in 0..limit {
        best.calls += 1;
        let Ok(mut at) = model.ode_patient_proposal(i, &best.x, 2) else {
            break;
        };
        best.steps += at.attempts;
        if iteration >= (limit / 4).min(3) {
            axis = None;
        }
        if let Some(j) = axis {
            newton::freeze(&mut at.gradients[0], &mut at.hessians[0], j);
        }
        let Some(dir) = newton::patient(span, &best.x, &at.gradients[0], &at.hessians[0]) else {
            if axis.take().is_some() {
                continue;
            }
            break;
        };
        let mut improved = false;
        for k in 0..10 {
            let y = span.moved(&best.x, &dir, 0.5_f64.powi(k));
            if y == best.x {
                break;
            }
            best.calls += 1;
            let Ok(t) = model.ode_patient_proposal(i, &y, 0) else {
                continue;
            };
            best.steps += t.attempts;
            if t.logs[0] > best.value + 1e-8 {
                best.value = t.logs[0];
                best.x = y;
                improved = true;
                break;
            }
        }
        if !improved && axis.take().is_none() {
            break;
        }
    }
    best
}
// Continue a cyclic list of axes across patients. If only F<d face
// restarts are available per patient, every axis is tried within
// ceil(d/F) patients instead of omitting the same d-F axes throughout.
fn restart_axis(patient: usize, round: usize, d: usize, faces: usize) -> usize {
    ((patient % d) * (faces % d) + round) % d
}

// Start from distinct high-likelihood columns. If the dimension and
// work allowance permit, also perturb the individual fit to each side
// of one coordinate. Let correlated coordinates adjust before release.
// All costs here are patient-level and reported separately.
fn multistart(
    model: &RegionalModel,
    span: &Span,
    i: usize,
    starts: Vec<(Vec<f64>, f64)>,
    steps: usize,
    faces: usize,
    metric: bool,
) -> Trial {
    let search = if metric { regularized } else { individual };
    let mut best = Trial {
        x: Vec::new(),
        value: f64::NEG_INFINITY,
        calls: 0,
        steps: 0,
    };
    let add = |best: &mut Trial, t: Trial| {
        if t.value > best.value {
            best.value = t.value;
            best.x = t.x;
        }
        best.calls += t.calls;
        best.steps += t.steps;
    };
    for (x, ll) in starts {
        add(&mut best, search(model, span, i, x, ll, steps, None));
    }
    let anchor = best.x.clone();
    for round in 0..faces {
        let j = restart_axis(i, round, anchor.len(), faces);
        let (lo, hi) = span.bounds[j];
        let far_high = anchor[j] < lo.midpoint(hi);
        let y = if far_high == (round < anchor.len()) {
            hi
        } else {
            lo
        };
        if y == anchor[j] {
            continue;
        }
        let mut x = anchor.clone();
        x[j] = y;
        best.calls += 1;
        if let Ok(t) = model.ode_patient_proposal(i, &x, 0) {
            best.steps += t.attempts;
            add(
                &mut best,
                search(model, span, i, x, t.logs[0], steps, Some(j)),
            );
        }
    }
    best
}
impl Search<'_> {
    pub(super) fn patient_starts(&mut self, p: &mut Population) -> Result<()> {
        if self.cfg.local_steps == 0
            || !self.approximate
            || self.cfg.exchanges == 0
            || self.cfg.max_new_sites < 3
        {
            return Ok(());
        }
        let d = self.span.widths.len();
        let launches = if d >= 4 {
            (self.cfg.max_new_sites / (self.cfg.local_steps.max(4).saturating_mul(4)))
                .clamp(1, (3 * d).min(32))
        } else {
            1
        };
        let initial = launches.div_ceil(3);
        let seeds = (0..p.q.len())
            .map(|i| {
                let mut rows = self
                    .cache
                    .values()
                    .flatten()
                    .map(|u| &u.atom)
                    .collect::<Vec<_>>();
                rows.sort_by(|x, y| y.ll[i].total_cmp(&x.ll[i]));
                let mut starts = Vec::<(Vec<f64>, f64)>::new();
                for a in rows {
                    if starts.iter().any(|(x, _)| {
                        x.iter()
                            .zip(&a.point)
                            .zip(&self.span.widths)
                            .all(|((&s, &v), &width)| (s - v).abs() < 0.25 * width)
                    }) {
                        continue;
                    }
                    starts.push((a.point.clone(), a.ll[i]));
                    if starts.len() >= initial {
                        break;
                    }
                }
                (i, starts)
            })
            .collect::<Vec<_>>();
        let model = self.model;
        let span = &self.span;
        let steps = self.cfg.local_steps;
        let proposals = seeds
            .into_par_iter()
            .map(|(i, starts)| {
                // Each family chooses its own best restart anchor. Comparing
                // only the two first steps would confound basin and speed.
                let extra = if (4..=64).contains(&d) && launches >= d {
                    Some(multistart(
                        model,
                        span,
                        i,
                        starts.clone(),
                        steps,
                        launches - initial,
                        true,
                    ))
                } else {
                    None
                };
                let mut trial =
                    multistart(model, span, i, starts, steps, launches - initial, false);
                if let Some(b) = extra {
                    trial.calls += b.calls;
                    trial.steps += b.steps;
                    if b.value > trial.value {
                        trial.x = b.x;
                        trial.value = b.value;
                    }
                }
                let value = trial.value - p.q[i];
                (value, trial)
            })
            .collect::<Vec<_>>();
        let mut offers = vec![];
        for (price, t) in proposals {
            self.work.patient_calls += t.calls;
            self.work.patient_steps += t.steps;
            if t.calls >= 2 && price.is_finite() {
                offers.push((price, t.x));
            }
        }
        // log k_i - log q_i > log n already guarantees positive price
        // in exact arithmetic. This ranking may also offer weaker sites.
        offers.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut sites = p.atoms.clone();
        let initial = sites.len();
        for (_, x) in offers.into_iter().take(self.cfg.max_new_sites / 3) {
            if self.ensure_site(&x, false, false) {
                let a = &self.get(&x).unwrap().atom;
                if a.price(&p.q) > 0. {
                    sites.push(a.clone());
                }
            }
        }
        if initial < sites.len() {
            let trial = self.correct(p, sites)?;
            if self.score(&trial)?.0 > self.score(p)?.1 {
                self.work.patient_batches += 1;
                *p = trial;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_design_rotates_without_disturbing_full_sweeps() {
        for d in 4..=20 {
            for f in 1..=2 * d {
                let mut hits = vec![0_usize; d];
                for i in 0..15 {
                    for j in 0..f {
                        let k = restart_axis(i, j, d, f);
                        if f == 2 * d {
                            assert_eq!(k, j % d);
                        }
                        hits[k] += 1;
                    }
                    assert!(hits.iter().max().unwrap() - hits.iter().min().unwrap() <= 1);
                }
            }
        }
    }
}
