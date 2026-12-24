//! Search a different occupied location using each support's patient profile.
//! For r_i = p_i(y)/q_i, a normalized guide a and 0 < b <= 1, use
//! log(sum a_i^(1-b) r_i^b)/b - log(n). Hölder bounds this by log price.
//! An unsuccessful restricted search cannot exclude any location. Only
//! full columns are offered to the ordinary population weight solver.
use super::{
    distinct, log_sum,
    patients::{damped_by, individual},
    scaled::Chart,
    Population, Search,
};
use anyhow::Result;
use pmcore::experimental::support::OdeMetric;
use rayon::prelude::*;

fn log_profile(mut ratios: Vec<f64>) -> Option<Vec<f64>> {
    let high = ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !high.is_finite() {
        return None;
    }
    for r in &mut ratios {
        *r -= high;
    }
    let norm = log_sum(ratios.iter().copied());
    if !norm.is_finite() {
        return None;
    }
    for r in &mut ratios {
        *r -= norm;
    }
    Some(ratios)
}

// Include cutoff ties so patient order cannot break a tie in membership.
fn retained(a: &[f64]) -> Vec<(usize, f64)> {
    let mut rows = a
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, r)| r.is_finite())
        .collect::<Vec<_>>();
    rows.sort_by(|x, y| y.1.total_cmp(&x.1));
    let mut mass = 0.;
    let mut size = 0;
    for (i, &(_, v)) in rows.iter().enumerate() {
        if i > 0 && mass >= 1. - 1e-6 && v != rows[i - 1].1 {
            break;
        }
        mass += v.exp();
        size += 1;
    }
    rows.truncate(size);
    let offset = mass.ln();
    for (_, v) in &mut rows {
        *v -= offset;
    }
    rows
}

#[derive(Default)]
struct Trials {
    calls: usize,
    steps: usize,
    points: Vec<Vec<f64>>,
    best: Option<(f64, f64, Vec<f64>)>,
}

// A guide reads one frozen population. Only the local trial record changes.
struct Guide<'a, 'm> {
    search: &'a Search<'m>,
    pop: &'a Population,
    rows: Vec<(usize, f64)>,
    limit: usize,
    trials: Trials,
}

impl Guide<'_, '_> {
    fn evaluate(&mut self, x: &[f64], b: f64, cap: usize) -> Option<OdeMetric> {
        let t = &mut self.trials;
        if self.rows.len() > cap.saturating_sub(t.calls) {
            return None;
        }
        let mut values = Vec::with_capacity(self.rows.len());
        for &(i, a) in &self.rows {
            t.calls += 1;
            // Charge a whole group even when a row fails. Reordering patients
            // should not change how many calls remain for the next trial.
            let Ok(v) = self.search.model.ode_patient_metric(i, x) else {
                continue;
            };
            t.steps += v.attempts;
            let r = self.pop.q[i].ratio(v.log);
            values.push(((1. - b) * a + b * r, r, v));
        }
        if values.len() != self.rows.len() {
            return None;
        }
        let high = values.iter().map(|u| u.0).fold(f64::NEG_INFINITY, f64::max);
        if !high.is_finite() {
            return None;
        }
        let norm = values.iter().map(|u| (u.0 - high).exp()).sum::<f64>();
        let z = high + norm.ln();
        if !z.is_finite() {
            return None;
        }
        let log_n = (self.pop.q.len() as f64).ln();
        let price = log_sum(values.iter().map(|u| u.1)) - log_n;
        if price.is_finite() && t.best.as_ref().is_none_or(|old| price > old.0) {
            t.best = Some((price, values[0].2.log, x.to_vec()));
        }
        // The score gradient is exact for this surface. The averaged
        // response metric is only a local model for proposing a step.
        let d = x.len();
        let mut out = OdeMetric {
            log: z / b - log_n,
            gradient: vec![0.; d],
            metric: vec![0.; d * (d + 1) / 2],
            attempts: 0,
        };
        for (u, _, v) in values {
            let w = (u - high).exp() / norm;
            for (g, t) in out.gradient.iter_mut().zip(v.gradient) {
                *g += w * t;
            }
            for (h, t) in out.metric.iter_mut().zip(v.metric) {
                *h += w * t;
            }
            out.attempts += v.attempts;
        }
        Some(out)
    }
    fn adapt(&mut self, x: Vec<f64>, b: f64, steps: usize, cap: usize) -> (f64, Vec<f64>) {
        let span = &self.search.span;
        let mut first = None;
        let t = damped_by::<true>(span, x, f64::NEG_INFINITY, steps, None, |y| {
            let v = self.evaluate(y, b, cap)?;
            first.get_or_insert(v.log);
            Some(v)
        });
        (
            if t.value.is_finite() {
                t.value
            } else {
                first.unwrap_or(f64::NEG_INFINITY)
            },
            t.x,
        )
    }
    fn starts(&mut self, profiles: &[Vec<f64>], j: usize) -> Vec<Vec<f64>> {
        let d = self.search.span.widths.len();
        let h = self.rows.len();
        let a = &profiles[j];
        // Rank by log Hellinger affinity. For a single retained row
        // use that patient's existing conditional likelihood instead.
        let rank = |k: usize| {
            if h == 1 {
                self.pop.atoms[k].ll[self.rows[0].0]
            } else {
                log_sum(profiles[k].iter().zip(a).map(|(x, y)| 0.5 * x + 0.5 * y))
            }
        };
        let mut other = self
            .pop
            .atoms
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != j)
            .map(|(k, site)| (rank(k), site))
            .collect::<Vec<_>>();
        other.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.compare(y.1)));
        let keep = (d + 1).min(10);
        // Try nearby patient profiles first. After an improvement, consider
        // a wider set of starts within the same remaining call allowance.
        let width = if self.search.history.profile_budget.is_some() {
            8 * d
        } else {
            (8 * d / h).max(3)
        };
        other.truncate(width);
        if other.len() > keep {
            other.truncate(self.limit / 2 / h / 2);
        }
        if other.len() <= keep {
            return other.into_iter().map(|(_, a)| a.point.clone()).collect();
        }
        // Reserve half the calls for refinement. Rank accepted endpoints
        // after a few steps rather than scoring unadapted anchors.
        let mut probe = Vec::new();
        let mut left = other.len();
        for (_, site) in other {
            let used = self.trials.calls;
            let cap = used + (self.limit / 2 - used) / left;
            let b = if h == 1 { 1. } else { 0.5 };
            let t = self.adapt(
                site.point.clone(),
                b,
                self.search.cfg.local_steps.min(4),
                cap,
            );
            if t.0.is_finite() {
                probe.push(t);
            }
            left -= 1;
        }
        probe.sort_by(|x, y| y.0.total_cmp(&x.0));
        let chart = Chart::new(&self.search.span);
        let mut used = Vec::new();
        probe
            .into_iter()
            .filter(|(_, x)| distinct(&mut used, chart.span.unit(&chart.forward(x)), 0.06))
            .take(keep)
            .map(|(_, x)| x)
            .collect()
    }
    fn run(mut self, profiles: &[Vec<f64>], j: usize) -> (usize, Trials) {
        let h = self.rows.len();
        let steps = self.search.cfg.local_steps;
        if h > 0 {
            for mut x in self.starts(profiles, j) {
                if h > self.limit.saturating_sub(self.trials.calls) {
                    break;
                }
                if h > 1 {
                    x = self.adapt(x, 0.5, steps / 2, self.limit).1;
                }
                let endpoint = self.adapt(x, 1., steps, self.limit).1;
                if h > 1 {
                    self.trials.points.push(endpoint);
                }
            }
        }
        let mut t = self.trials;
        // A small partial price does not disqualify a full-column trial.
        if let Some((price, ll, mut best)) = t.best.take() {
            if h == 1
                && price > 1e-9
                && steps.saturating_mul(11) <= self.limit.saturating_sub(t.calls)
            {
                let y = individual(
                    self.search.model,
                    &self.search.span,
                    self.rows[0].0,
                    best.clone(),
                    ll,
                    steps,
                    None,
                );
                t.calls += y.calls;
                t.steps += y.steps;
                if y.value > ll {
                    best = y.x;
                }
            }
            if !t.points.contains(&best) {
                t.points.push(best);
            }
        }
        (h, t)
    }
}
impl Search<'_> {
    pub(super) fn profile_starts(&mut self, pop: &mut Population) -> Result<bool> {
        let d = self.span.widths.len();
        let k = pop.atoms.len();
        if k < 2 || d > 64 {
            return Ok(false);
        }
        let available = self.cfg.max_new_sites.saturating_sub(self.work.new_sites);
        let cap = (64 * d * d).min(available).saturating_mul(pop.q.len());
        let initial = self.history.profile_budget.unwrap_or(cap);
        let limit = initial.saturating_sub(self.work.restart_calls).min(cap) / k;
        if limit == 0 {
            return Ok(false);
        }
        let Some(profiles) = pop
            .atoms
            .iter()
            .map(|a| log_profile(a.ll.iter().zip(&pop.q).map(|(v, m)| m.ratio(*v)).collect()))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(false);
        };
        let batch = profiles
            .par_iter()
            .enumerate()
            .map(|(j, a)| {
                Guide {
                    search: self,
                    pop,
                    rows: retained(a),
                    limit,
                    trials: Trials::default(),
                }
                .run(&profiles, j)
            })
            .collect::<Vec<_>>();
        if batch.iter().all(|(_, t)| t.calls == 0) {
            return Ok(false);
        }
        self.work.restart_batches += 1;
        let mut sites = pop.atoms.clone();
        for (h, t) in batch {
            debug_assert!(t.calls <= limit);
            self.work.restart_patients += h;
            self.work.restart_calls += t.calls;
            self.work.patient_calls += t.calls;
            self.work.patient_steps += t.steps;
            for x in t.points {
                let col = match self.get(&x) {
                    Some(c) => Some(&c.atom),
                    None => self.promote_restart(&x),
                };
                if let Some(a) = col {
                    if a.price(&pop.q) > 1e-10 && !sites.iter().any(|b| b.compare(a).is_eq()) {
                        sites.push(a.clone());
                    }
                }
            }
        }
        if self.accept_extension(pop, sites)? {
            self.history.profile_budget = Some(initial);
            self.work.restart_moves += 1;
            self.work.exchanges += 1;
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod profile_checks {
    use super::*;
    #[test]
    fn large_offsets_and_tiny_tails() {
        let v = log_profile(vec![-5e19, -5e19]).unwrap();
        assert_eq!(v, vec![-2.0_f64.ln(); 2]);
        let a = log_profile(vec![0., -800.]).unwrap();
        let b = log_profile(vec![-800., 0.]).unwrap();
        let log_affinity = log_sum(a.iter().zip(&b).map(|(x, y)| 0.5 * x + 0.5 * y));
        assert!((log_affinity - (2.0_f64.ln() - 400.)).abs() < 1e-12);
        assert!(log_profile(vec![f64::NEG_INFINITY; 2]).is_none());
    }
    #[test]
    fn equal_cutoff_and_normalization() {
        let a = [0.9999985_f64, 0.00000075, 0.00000075].map(f64::ln);
        for b in [a, [a[2], a[1], a[0]]] {
            let keep = retained(&b);
            assert_eq!(keep.len(), 3);
            assert!(log_sum(keep.iter().map(|(_, x)| *x)).abs() < 1e-12);
        }
        let one = retained(&[0., -800.]);
        assert_eq!(one, vec![(0, 0.)]);
    }
}
