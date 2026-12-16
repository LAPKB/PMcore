//! Individual starts for concentrated trajectory likelihoods. One
//! patient can suggest a location, but no likelihood column is accepted
//! until that same position has been evaluated for the entire cohort.
use super::{newton, Population, Search, Span};
use anyhow::Result;
use pharmsol::regions::RegionalModel;
use rayon::prelude::*;

pub(super) struct Trial {
    pub(super) x: Vec<f64>,
    pub(super) value: f64,
    pub(super) calls: usize,
    pub(super) steps: usize,
}
// Fit a damped model of the observation map. The constraint model
// uses the gradient and the curvature of its response loss, including
// the Gaussian CDF on either side. Cache the accepted value/gradient
// and rebuild the quadratic only after a successful trial.
pub(super) fn damped<const LOG: bool>(
    model: &RegionalModel,
    span: &Span,
    i: usize,
    x: Vec<f64>,
    ll: f64,
    limit: usize,
    hold: Option<usize>,
) -> Trial {
    damped_by::<LOG>(span, x, ll, limit, hold, |y| {
        model.ode_patient_metric(i, y).ok()
    })
}

pub(super) fn damped_by<const LOG: bool>(
    span: &Span,
    x: Vec<f64>,
    ll: f64,
    limit: usize,
    hold: Option<usize>,
    mut evaluate: impl FnMut(&[f64]) -> Option<pharmsol::regions::OdeMetric>,
) -> Trial {
    let chart = LOG.then(|| super::scaled::Chart::new(span));
    let mut result = Trial {
        x,
        value: ll,
        calls: 1,
        steps: 0,
    };
    let Some(mut at) = evaluate(&result.x) else {
        return result;
    };
    result.steps += at.attempts;
    if let Some(chart) = &chart {
        chart.transform(&result.x, &mut at);
    }
    let mut lambda = 0.01_f64;
    let mut fixed = hold;
    for iteration in 0..limit {
        if iteration >= (limit / 4).min(3) {
            fixed = None;
        }
        let z = chart.as_ref().map(|c| c.forward(&result.x));
        let axis = chart.as_ref().map_or(span, |c| &c.span);
        let Some(q) = super::metric::Quadratic::new(axis, z.as_ref().unwrap_or(&result.x), &at)
        else {
            break;
        };
        let mut accepted = false;
        for _ in 0..8 {
            let Some(step) = q.step(lambda, fixed) else {
                break;
            };
            let gain = step.gain;
            if gain <= 1e-10 {
                break;
            }
            let mut y = match (&chart, &z) {
                (Some(c), Some(v)) => c.moved(span, &result.x, v, &step.delta),
                _ => span.moved(&result.x, &step.delta, 1.),
            };
            step.restore(span, &result.x, &mut y);
            if y == result.x {
                break;
            }
            result.calls += 1;
            if let Some(t) = evaluate(&y) {
                result.steps += t.attempts;
                let improvement = t.log - at.log;
                let ratio = improvement / gain;
                if improvement > 1e-10 && ratio >= 1e-4 {
                    result.x = y;
                    result.value = t.log;
                    at = t;
                    if let Some(chart) = &chart {
                        chart.transform(&result.x, &mut at);
                    }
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

pub(super) fn individual(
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
            newton::freeze(&mut at.gradients[0], &mut at.hessians[0], j, -1.);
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
    let search = if metric { damped::<false> } else { individual };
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
                let starts = self.grid_starts(i, initial);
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
                let value = p.q[i].ratio(trial.value);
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
        self.patient_offers(p, offers)
    }
}

impl<M> super::Core<M>
where
    Self: super::Trial,
{
    pub(super) fn grid_starts(&self, i: usize, initial: usize) -> Vec<(Vec<f64>, f64)> {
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
        starts
    }
    pub(super) fn patient_offers(
        &mut self,
        p: &mut Population,
        mut offers: Vec<(f64, Vec<f64>)>,
    ) -> Result<()> {
        // log k_i - log q_i > log n already guarantees positive price
        // in exact arithmetic. This ranking may also offer weaker sites.
        offers.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut sites = p.atoms.clone();
        for (_, x) in offers.into_iter().take(self.cfg.max_new_sites / 3) {
            if let Some(a) = super::Trial::offer(self, &x) {
                if a.price(&p.q) > 0. {
                    sites.push(a.clone());
                }
            }
        }
        if self.accept_extension(p, sites)? {
            self.work.patient_batches += 1;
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
