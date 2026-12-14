//! A weakly weighted patient's importance can change by orders of
//! magnitude across a valley. Perturb its share in the variational
//! representation of log-sum-exp, even when the price Hessian is negative.
//! A trial (local Taylor) change is a ranking, never a proof.
use super::{
    blocks::{cohort, evaluate, Count},
    log_sum, newton, Derivatives, Point, Population, Search, Span,
};
use anyhow::Result;
use rayon::prelude::*;

struct Tilt {
    guide: f64,
    row: usize,
    weight: f64,
    x: Vec<f64>,
}

// z_j=log likelihood ratio, p_j=exp(z_j)/P. At a new site, for fixed
// t in (p_j,1) and the other shares kept proportional to the originals,
// the locational change is at least t*dz_j+(1-t)*mean_other(dz)
// minus KL(Bern(t)||Bern(p_j)). Maximizing over t gives the equivalent
// two-group log-sum-exp. Use the approximate changes to select directions.
fn quadratic(a: &Derivatives, x: &[f64]) -> f64 {
    let mut gain = 0.;
    let mut k = 0;
    for i in 0..x.len() {
        gain += a.gradient[i] * x[i];
        for j in i..x.len() {
            gain += a.hessian[k] * x[i] * x[j] * if i == j { 0.5 } else { 1. };
            k += 1;
        }
    }
    gain
}
fn two_groups(p: f64, own: f64, other: f64) -> f64 {
    log_sum([own + p.ln(), other + (-p).ln_1p()].into_iter())
}

fn choose(span: &Span, point: &Point, q: &[f64]) -> Vec<Tilt> {
    let d = span.widths.len();
    let Some(ad) = point.ad.as_ref() else {
        return vec![];
    };
    let alpha = point.atom.profile(q);
    let at = span.unit(&point.atom.point);
    let mut average = Derivatives {
        gradient: vec![0.; d],
        hessian: vec![0.; d * (d + 1) / 2],
    };
    for (&p, a) in alpha.iter().zip(ad) {
        for (u, &g) in average.gradient.iter_mut().zip(&a.gradient) {
            *u += p * g;
        }
        for (u, &h) in average.hessian.iter_mut().zip(&a.hessian) {
            *u += p * h;
        }
    }
    let mut offers = vec![];
    for (row, (&p, a)) in alpha.iter().zip(ad).enumerate() {
        if !(p > 0. && p < 0.125) || point.subset.as_ref().is_some_and(|m| !m[row]) {
            continue;
        }
        let mut best = None;
        for power in 1..=12 {
            let t = 2_f64.powi(-power);
            if t <= p {
                break;
            }
            let eps = (t - p) / (1. - p);
            let mix = |x: &[f64], y: &[f64]| {
                x.iter()
                    .zip(y)
                    .map(|(&l, &r)| l + (r - l) * eps)
                    .collect::<Vec<_>>()
            };
            let g = mix(&average.gradient, &a.gradient);
            let h = mix(&average.hessian, &a.hessian);
            let Some(v) = newton::normalized(&at, &g, &h) else {
                continue;
            };
            if v.iter().all(|u| u.abs() < 1e-3) {
                continue;
            }
            let own = quadratic(a, &v);
            let other = (quadratic(&average, &v) - p * own) / (1. - p);
            let score = two_groups(p, own, other);
            if !score.is_finite() || score < -0.5 || own <= other {
                continue;
            }
            // Downweight extreme extrapolation of a local quadratic.
            // A site anticipating a new influence of t has approximately
            // this log-odds change relative to the incumbent.
            let goal = (t / p).ln() + (-p).ln_1p() - (-t).ln_1p();
            let guide = score.min(2. * t) / (1. + (own - other - goal).abs()).max(1.);
            if best.as_ref().is_none_or(|b: &Tilt| b.guide < guide) {
                best = Some(Tilt {
                    guide,
                    row,
                    weight: t,
                    x: span.moved(&point.atom.point, &v, 1.),
                });
            }
        }
        if let Some(t) = best {
            offers.push(t);
        }
    }
    offers.sort_by(|x, y| y.guide.total_cmp(&x.guide));
    offers
}
fn weights(rows: &[(usize, f64)], j: usize, t: f64) -> Option<Vec<(usize, f64)>> {
    let other = rows
        .iter()
        .filter(|(i, _)| *i != j)
        .map(|(_, w)| w)
        .sum::<f64>();
    if other <= 0. || !other.is_finite() {
        return None;
    }
    let mut out = rows
        .iter()
        .filter(|(i, _)| *i != j)
        .map(|&(i, w)| (i, (1. - t) * w / other))
        .collect::<Vec<_>>();
    out.push((j, t));
    Some(out)
}

impl Search<'_> {
    pub(super) fn tilt_starts(&mut self, pop: &mut Population) -> Result<bool> {
        let spare = self.cfg.max_new_sites.saturating_sub(self.work.new_sites);
        // Keep the bulk of the proposal budget for ordinary pricing.
        let budget = (spare / 5).min(160);
        if !self.approximate
            || self.span.widths.len() < 4
            || budget < 16
            || self.cfg.local_steps == 0
            || self.work.tilt_rounds != 0
            || pop.q.len() < 2
        {
            return Ok(false);
        }
        let mut tasks = vec![];
        for atom in &pop.atoms {
            let Some(pt) = self.get(&atom.point) else {
                continue;
            };
            let Some(rows) = cohort(&atom.profile(&pop.q)) else {
                continue;
            };
            for t in choose(&self.span, pt, &pop.q).into_iter().take(4) {
                let Some(w) = weights(&rows, t.row, t.weight) else {
                    continue;
                };
                tasks.push((atom, t, w));
            }
        }
        if tasks.is_empty() {
            return Ok(false);
        }
        self.work.tilt_rounds += 1;
        tasks.sort_by(|a, b| b.1.guide.total_cmp(&a.1.guide));
        let mut left = 128;
        tasks.retain(|(_, _, w)| {
            if w.len() > left {
                return false;
            }
            left -= w.len();
            true
        });
        tasks.truncate((budget / 4).min(40));
        let results = tasks
            .par_iter()
            .map(|(atom, t, rows)| {
                let mut work = Count::default();
                let mut x = t.x.clone();
                let mut offers = vec![x.clone()];
                // Keep the tilted proportions frozen while crossing the
                // low-price portion of the path. Do not compare the partial
                // price to the population threshold.
                let mut room = 22usize;
                for _ in 0..self.cfg.local_steps.min(8) {
                    if room == 0 {
                        break;
                    }
                    room -= 1;
                    let Some(at) = evaluate(atom, rows, self.model, &pop.q, &x, 2, &mut work)
                    else {
                        break;
                    };
                    let Some(dir) = newton::patient(&self.span, &x, &at.g, &at.h) else {
                        break;
                    };
                    let mut moved = false;
                    for k in 0..7 {
                        let y = self.span.moved(&x, &dir, 0.5_f64.powi(k));
                        if room == 0 || y == x {
                            break;
                        }
                        room -= 1;
                        if let Some(b) = evaluate(atom, rows, self.model, &pop.q, &y, 0, &mut work)
                        {
                            if b.gain > at.gain + 1e-9 {
                                x = y;
                                moved = true;
                                break;
                            }
                        }
                    }
                    if !moved {
                        break;
                    }
                }
                if x != t.x {
                    offers.push(x);
                }
                (work, offers)
            })
            .collect::<Vec<_>>();
        let mut ranked = vec![];
        let before = self.work.new_sites;
        for (work, offers) in results {
            self.work.tilt_calls += work.calls;
            self.work.tilt_steps += work.steps;
            for y in offers {
                if self.ensure_site(&y, false, false) {
                    let score = self.get(&y).unwrap().atom.price(&pop.q);
                    ranked.push((score, y));
                }
            }
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut sites = pop.atoms.clone();
        let mut left = (before + budget - self.work.new_sites).div_ceil(10).min(10);
        let mut seen: Vec<Vec<f64>> = vec![];
        for (_, y) in ranked {
            if left == 0 {
                break;
            }
            let near = |x: &[f64]| {
                x.iter()
                    .zip(&y)
                    .zip(&self.span.widths)
                    .all(|((&u, &v), &w)| (u - v).abs() < 1e-3 * w)
            };
            if pop.atoms.iter().any(|a| near(&a.point)) || seen.iter().any(|x| near(x)) {
                continue;
            }
            seen.push(y.clone());
            let limit =
                self.work.new_sites + (before + budget - self.work.new_sites).div_ceil(left);
            left -= 1;
            self.work.tilt_launches += 1;
            if let Some(a) = self.maximize_price_to(y, &pop.q, &[], limit) {
                if a.price(&pop.q) > 1e-10 && !sites.iter().any(|v| v.point == a.point) {
                    sites.push(a);
                }
            }
        }
        self.work.tilt_sites += self.work.new_sites - before;
        if sites.len() > pop.atoms.len() {
            let next = self.correct(pop, sites)?;
            if self.score(&next)?.0 > self.score(pop)?.1 {
                self.work.tilt_batches += 1;
                *pop = next;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Atom;
    use super::*;
    #[test]
    fn changing_weak_share_finds_profitable_site_despite_initial_negative_curvature() {
        let span = Span {
            bounds: vec![(0., 1.); 4],
            widths: vec![1.; 4],
            breaks: vec![],
        };
        let mut first = Derivatives {
            gradient: vec![0.; 4],
            hessian: vec![0.; 10],
        };
        let mut other = first.clone();
        let width = 0.05_f64;
        first.hessian[0] = -1. / 3.5_f64.powi(2);
        other.gradient[0] = 0.25 / width.powi(2);
        other.hessian[0] = -1. / width.powi(2);
        let point = Point {
            atom: Atom {
                point: vec![0.4; 4],
                ll: vec![0., 0.004_f64.ln() - 0.5 * (0.25 / width).powi(2)],
            },
            error: vec![0.; 2],
            ad: Some(vec![first, other]),
            ad_tried: true,
            subset: None,
        };
        let q = [0., 0.];
        assert!(point.atom.profile(&q)[1] < 1e-7);
        let neg = newton::ridge_curvature(&span, &point, &q).unwrap();
        assert!(neg[0] > 0.);
        let steps = choose(&span, &point, &q);
        assert!(steps.iter().any(|t| {
            let x = t.x[0] - 0.4;
            (-0.5 * (x / 3.5).powi(2)).exp() + 0.004 * (-0.5 * ((x - 0.25) / width).powi(2)).exp()
                > 1.001
        }));
    }
    #[test]
    fn restricted_trial_weights_use_the_new_patient_only_once() {
        for subset in [vec![(0, 0.8), (1, 0.2)], vec![(0, 0.8), (2, 0.2)]] {
            let w = weights(&subset, 1, 0.125).unwrap();
            assert_eq!(w.iter().filter(|(i, _)| *i == 1).count(), 1);
            assert!((w.iter().map(|(_, x)| x).sum::<f64>() - 1.).abs() < 1e-15);
            assert_eq!(w.last().unwrap().1, 0.125);
        }
    }
}
