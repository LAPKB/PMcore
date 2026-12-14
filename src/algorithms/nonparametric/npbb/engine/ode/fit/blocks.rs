//! Trial-only restarts for a narrow peak with more than one conditional mode.
//! Keep one active site's well-fitted coordinates and borrow a block from
//! another. Only selected trajectories are simulated during the local search.
//! No partial column enters the dictionary or the certificate.
use super::{key, log_sum, newton, Atom, Derivatives, Population, Search, Span};
use anyhow::Result;
use pharmsol::regions::RegionalModel;
use rayon::prelude::*;
use std::collections::BTreeSet;

type Rows = Vec<(usize, f64)>;

// Let D(x) = sum_i exp(l_i(x)-q_i), a_i = exp(l_i(x)-q_i)/D(x).
// For S of mass A, Jensen gives, in exact arithmetic,
// log D(y)-log D(x) >= log A + sum_{i in S} (a_i/A)(l_i(y)-l_i(x)).
// Freeze those normalized weights during each restart. Dropping the tail
// loses tangency; a low surrogate value never rules out a profitable site.
pub(super) fn cohort(alpha: &[f64]) -> Option<Rows> {
    let mut ranked = alpha
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, a)| a > 0. && a.is_finite())
        .collect::<Rows>();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut sum = 0.;
    let mut rows = vec![];
    for (i, a) in ranked.into_iter().take(8) {
        rows.push((i, a));
        sum += a;
        if sum >= 0.999 {
            break;
        }
    }
    // A very diffuse profile is better left to the whole-cohort solver.
    if sum < 0.8 {
        return None;
    }
    for (_, w) in &mut rows {
        *w /= sum;
    }
    Some(rows)
}

// Unit-box curvature of the frozen objective. Used only to prioritize
// trial recombinations. A missing AD column leaves the geometric design.
fn curvature(d: usize, rows: &Rows, ad: Option<&[Derivatives]>) -> Vec<f64> {
    let mut h = vec![0.; d * d];
    if let Some(ad) = ad {
        for &(i, w) in rows {
            let mut k = 0;
            for a in 0..d {
                for b in a..d {
                    h[a * d + b] += w * ad[i].hessian[k];
                    h[b * d + a] = h[a * d + b];
                    k += 1;
                }
            }
        }
    }
    h
}

// Two overlapping designs. Neighbours in the derivative graph cope with
// noncontiguous couplings. Short runs of axes are a fallback when a local
// Hessian carries little information about a remote basin.
fn masks(d: usize, h: &[f64]) -> Vec<Vec<usize>> {
    let mut seen = BTreeSet::new();
    let mut out = vec![];
    let mut insert = |mut axes: Vec<usize>| {
        axes.sort_unstable();
        if seen.insert(axes.clone()) {
            out.push(axes);
        }
    };
    let mut len = 2;
    while len < d {
        for first in 0..=d - len {
            insert((first..first + len).collect());
        }
        len *= 2;
    }
    for a in 0..d {
        let scale = |i: usize| h[i * d + i].abs().max(1e-10).sqrt();
        let mut edges = (0..d)
            .filter(|&b| b != a)
            .map(|b| (h[a * d + b].abs() / (scale(a) * scale(b)), b))
            .filter(|&(c, _)| c > 0. && c.is_finite())
            .collect::<Vec<_>>();
        edges.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut group = vec![a];
        for (_, b) in edges {
            group.push(b);
            if group.len() < d && group.len().is_power_of_two() {
                insert(group.clone());
            }
        }
    }
    out
}

// Compare distances both linearly and on positive log scales. A fold
// change at the bottom of a broad range can be missed in linear units.
fn distance(span: &Span, j: usize, a: f64, b: f64) -> f64 {
    let linear = (a - b).abs() / span.widths[j];
    let (l, h) = span.bounds[j];
    if l > 0. && h / l > 4. {
        linear.max((a.ln() - b.ln()).abs() / (h.ln() - l.ln()))
    } else {
        linear
    }
}

pub(super) struct Start {
    pub(super) x: Vec<f64>,
    pub(super) pivot: usize,
    pub(super) distance: f64,
}

fn starts(span: &Span, x: &[f64], donors: &[&Atom], h: &[f64], round: usize) -> Vec<Start> {
    let d = x.len();
    let mut groups = masks(d, h);
    // Rotate the mask quota on a second invocation.
    let cap = (24 * d).min(256);
    let offset = (round * cap) % groups.len();
    groups.rotate_left(offset);
    let mut seen = BTreeSet::new();
    let mut starts = vec![];
    let count = groups.len();
    for (i, group) in groups.into_iter().enumerate() {
        let quota = cap / count + usize::from(i < cap % count);
        if quota == 0 {
            break;
        }
        let mut choices = vec![];
        for donor in donors {
            let y = &donor.point;
            let mut pivot = group[0];
            let mut far = 0.;
            let mut change = 0.;
            for &a in &group {
                let r = distance(span, a, x[a], y[a]);
                if r > far {
                    pivot = a;
                    far = r;
                }
                let da = (y[a] - x[a]) / span.widths[a];
                for &b in &group {
                    let db = (y[b] - x[b]) / span.widths[b];
                    change += da * h[a * d + b] * db;
                }
            }
            if far >= 0.15 {
                choices.push((change.abs(), pivot, far, y));
            }
        }
        // Spread the limited scalar calls over both moderate and distant
        // changes. Do not rank all donors by distance from the parent.
        choices.sort_by(|a, b| a.0.total_cmp(&b.0));
        let skip = if choices.len() > quota {
            round * (quota / 2).max(1) % choices.len()
        } else {
            0
        };
        choices.rotate_left(skip);
        let mut used = 0;
        for distant in [true, false] {
            for &(_, pivot, far, y) in &choices {
                if used >= quota || (distant && used >= quota.div_ceil(2)) {
                    break;
                }
                if distant && far < 0.55 {
                    continue;
                }
                let mut z = x.to_vec();
                for &a in &group {
                    z[a] = y[a];
                }
                if seen.insert(key(&z)) {
                    starts.push(Start {
                        x: z,
                        pivot,
                        distance: far,
                    });
                    used += 1;
                }
            }
        }
    }
    starts
}

#[derive(Default)]
pub(super) struct Count {
    pub(super) calls: usize,
    pub(super) steps: usize,
}
pub(super) struct Eval {
    pub(super) gain: f64,
    pub(super) partial: f64,
    pub(super) g: Vec<f64>,
    pub(super) h: Vec<f64>,
}

struct Task<'a> {
    atom: &'a Atom,
    rows: Rows,
    curvature: Vec<f64>,
}
pub(super) fn evaluate(
    atom: &Atom,
    rows: &Rows,
    model: &RegionalModel,
    q: &[f64],
    x: &[f64],
    order: usize,
    work: &mut Count,
) -> Option<Eval> {
    let d = if order == 2 { x.len() } else { 0 };
    let mut g = vec![0.; d];
    let mut h = vec![0.; d * (d + 1) / 2];
    let mut gain = 0.;
    let mut ratios = vec![];
    for &(i, w) in rows {
        work.calls += 1;
        let col = model.ode_patient_proposal(i, x, order).ok()?;
        work.steps += col.attempts;
        gain += w * (col.logs[0] - atom.ll[i]);
        ratios.push(col.logs[0] - q[i]);
        if order == 2 {
            for (s, &v) in g.iter_mut().zip(&col.gradients[0]) {
                *s += w * v;
            }
            for (s, &v) in h.iter_mut().zip(&col.hessians[0]) {
                *s += w * v;
            }
        }
    }
    let partial = log_sum(ratios.into_iter()) - (q.len() as f64).ln();
    (gain.is_finite() && partial.is_finite()).then_some(Eval {
        gain,
        partial,
        g,
        h,
    })
}

// Let the other axes adjust to the new basin before releasing its most
// displaced coordinate. Always finish with an unconstrained local solve
// (subject to the original bounds) if the local budget permits.
pub(super) fn polish(
    span: &Span,
    seed: Start,
    mut at: Eval,
    limit: usize,
    mut evaluate: impl FnMut(&[f64], usize) -> Option<Eval>,
) -> (f64, Vec<f64>) {
    let mut x = seed.x;
    let mut best = (at.partial, x.clone());
    let mut hold = (limit / 3).min(3);
    for _ in 0..limit {
        let Some(mut deriv) = evaluate(&x, 2) else {
            break;
        };
        let locked = hold > 0;
        if locked {
            newton::freeze(&mut deriv.g, &mut deriv.h, seed.pivot);
            hold -= 1;
        }
        let mut improved = false;
        if let Some(dir) = newton::patient(span, &x, &deriv.g, &deriv.h) {
            for back in 0..8 {
                let y = span.moved(&x, &dir, 0.5_f64.powi(back));
                if x == y {
                    break;
                }
                let Some(t) = evaluate(&y, 0) else {
                    continue;
                };
                if t.gain > at.gain + 1e-9 {
                    if t.partial > best.0 {
                        best = (t.partial, y.clone());
                    }
                    x = y;
                    at = t;
                    improved = true;
                    break;
                }
            }
        }
        if !improved {
            if !locked {
                break;
            }
            hold = 0;
        }
    }
    best
}

fn trials(
    task: &Task<'_>,
    model: &RegionalModel,
    span: &Span,
    q: &[f64],
    donors: &[&Atom],
    round: usize,
    limit: usize,
) -> (Count, Vec<(f64, Vec<f64>)>) {
    let mut work = Count::default();
    let mut evaluate =
        |x: &[f64], order| evaluate(task.atom, &task.rows, model, q, x, order, &mut work);
    let mut seeds = starts(span, &task.atom.point, donors, &task.curvature, round)
        .into_iter()
        .filter_map(|s| Some((evaluate(&s.x, 0)?, s)))
        .collect::<Vec<_>>();
    seeds.sort_by(|a, b| b.0.gain.total_cmp(&a.0.gain));
    // Reserve room for a different basin even when its initial score
    // is much worse. Permit two donors on one axis if the others differ.
    let mut launches: Vec<(Eval, Start)> = vec![];
    let cap = (2 + span.widths.len() / 4).min(5);
    for far in [true, false] {
        let mut k = 0;
        while k < seeds.len() && launches.len() < if far { cap / 2 } else { cap } {
            let x = &seeds[k].1;
            if far && (x.distance < 0.55 || launches.iter().any(|(_, u)| u.pivot == x.pivot))
                || launches.iter().any(|(_, u)| {
                    x.x.iter()
                        .zip(&u.x)
                        .enumerate()
                        .all(|(j, (&a, &b))| distance(span, j, a, b) < 0.12)
                })
            {
                k += 1;
                continue;
            }
            launches.push(seeds.remove(k));
        }
    }
    let mut offers = vec![];
    for (at, x) in launches {
        let candidate = polish(span, x, at, limit, &mut evaluate);
        offers.push(candidate);
    }
    (work, offers)
}

impl Search<'_> {
    pub(super) fn block_starts(&mut self, pop: &mut Population) -> Result<bool> {
        let d = self.span.widths.len();
        let spare = self.cfg.max_new_sites.saturating_sub(self.work.new_sites);
        if !self.approximate
            || self.cfg.exchanges == 0
            || self.cfg.local_steps == 0
            || d < 4
            || pop.atoms.len() < 2
            || spare == 0
        {
            return Ok(false);
        }
        let round = self.work.block_rounds;
        let mut order = (0..pop.atoms.len()).collect::<Vec<_>>();
        let w = pop.weights.to_vec();
        order.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
        if round > 0 && order.len() > 32 {
            order.rotate_left(32);
        }
        let donors = order
            .iter()
            .take(32)
            .map(|&i| &pop.atoms[i])
            .collect::<Vec<_>>();
        // Bound sparse trajectory work independently of the size of the
        // full cohort. Reserve most remaining full columns for refinement.
        let mut remaining = spare.clamp(8, 64);
        let mut tasks = vec![];
        for &i in &order {
            let atom = &pop.atoms[i];
            let Some(rows) = cohort(&atom.profile(&pop.q)) else {
                continue;
            };
            if rows.len() > remaining {
                continue;
            }
            remaining -= rows.len();
            let ad = self.get(&atom.point).and_then(|p| p.ad.as_deref());
            tasks.push(Task {
                atom,
                curvature: curvature(d, &rows, ad),
                rows,
            });
            if remaining == 0 {
                break;
            }
        }
        if tasks.is_empty() {
            return Ok(false);
        }
        self.work.block_rounds += 1;
        let model = self.model;
        let span = &self.span;
        let q = &pop.q;
        let limit = self.cfg.local_steps.min(16);
        // Indexed collection, serial merge: identical ordering on any pool.
        let results = tasks
            .par_iter()
            .map(|t| trials(t, model, span, q, &donors, round, limit))
            .collect::<Vec<_>>();
        let mut offers = vec![];
        for (count, candidates) in results {
            self.work.block_calls += count.calls;
            self.work.block_steps += count.steps;
            offers.extend(candidates);
        }
        offers.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut sites = pop.atoms.clone();
        let mut seen = sites.iter().map(|a| key(&a.point)).collect::<BTreeSet<_>>();
        let mut quota = spare.div_ceil(4);
        for (_, x) in offers {
            if quota == 0 {
                break;
            }
            if !seen.insert(key(&x)) {
                continue;
            }
            quota -= 1;
            if self.ensure_site(&x, false, false) {
                let a = &self.get(&x).unwrap().atom;
                if a.price(&pop.q) > 1e-10 {
                    sites.push(a.clone());
                }
            }
        }
        if sites.len() > pop.atoms.len() {
            let next = self.correct(pop, sites)?;
            if self.score(&next)?.0 > self.score(pop)?.1 {
                self.work.block_batches += 1;
                *pop = next;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_the_tail_costs_log_mass_and_diffuse_profiles_are_skipped() {
        let alpha = [0.7, 0.2995, 0.0005];
        let rows = cohort(&alpha).unwrap();
        assert_eq!(rows.len(), 2);
        let retained: f64 = rows.iter().map(|&(i, _)| alpha[i]).sum();
        let delta = [0.2, 0.2, -4.];
        let gain: f64 = rows.iter().map(|&(i, w)| w * delta[i]).sum();
        let exact = log_sum(alpha.iter().zip(delta).map(|(&w, v)| w.ln() + v));
        assert!(gain + retained.ln() <= exact && exact < gain);
        assert!(cohort(&[1. / 32.; 32]).is_none());
    }

    fn unit(d: usize) -> Span {
        Span {
            bounds: vec![(0., 1.); d],
            widths: vec![1.; d],
            breaks: vec![],
        }
    }

    // Two separated modes at x0=x2=0 and x0=x2=1. The donor itself
    // spoils coordinates 1 and 3. Either single-coordinate swap is worse.
    fn peaks(x: &[f64]) -> Eval {
        let u = (x[0] + x[2]) * 0.5;
        let v = x[0] - x[2];
        let (a, b) = (x[1] - 0.3, x[3] - 0.7);
        let gain = u * u * (-0.7 + u * (1.8 - u)) - v * v - a * a - b * b;
        let du = 0.5 * u * (-1.4 + u * (5.4 - 4. * u));
        let dd = 0.25 * (-1.4 + u * (10.8 - 12. * u));
        Eval {
            gain,
            partial: gain,
            g: vec![du - 2. * v, -2. * a, du + 2. * v, -2. * b],
            h: vec![dd - 2., 0., dd + 2., 0., -2., 0., 0., dd - 2., 0., -2.],
        }
    }

    #[test]
    fn a_noncontiguous_block_crosses_a_barrier_and_releases_the_pivot() {
        let span = unit(4);
        let x = [0., 0.3, 0., 0.7];
        let base = peaks(&x);
        assert!(newton::patient(&span, &x, &base.g, &base.h).is_none());
        let donor = Atom {
            point: vec![0.9, 0.9, 0.9, 0.1],
            ll: vec![],
        };
        assert!(peaks(&donor.point).gain < base.gain);
        for j in [0, 2] {
            let mut y = x;
            y[j] = donor.point[j];
            assert!(peaks(&y).gain < base.gain);
        }
        let ad = Derivatives {
            gradient: base.g,
            hessian: base.h,
        };
        let h = curvature(4, &vec![(0, 1.)], Some(&[ad]));
        let seed = starts(&span, &x, &[&donor], &h, 0)
            .into_iter()
            .find(|s| s.x == [0.9, 0.3, 0.9, 0.7])
            .unwrap();
        let at = peaks(&seed.x);
        assert!(at.gain > 0.);
        let (value, y) = polish(&span, seed, at, 12, |p, _| Some(peaks(p)));
        assert!(value > 0.099999);
        assert!(y[0] > 0.999 && y[2] > 0.999);
        assert_eq!((y[1], y[3]), (0.3, 0.7));
    }

    #[test]
    fn bounded_and_repeatable_without_curvature() {
        let mut span = unit(6);
        span.bounds[0] = (0.001, 1.);
        span.widths[0] = 0.999;
        assert!(distance(&span, 0, 0.001, 0.01) > 0.3);
        let x = [0.001, 0.2, 0.3, 0.4, 0.5, 0.6];
        let donor = Atom {
            point: vec![0.01, 0.9, 0.8, 0.4, 0.1, 0.6],
            ll: vec![],
        };
        let enumerate = || {
            starts(&span, &x, &[&donor, &donor], &[0.; 36], 1)
                .into_iter()
                .map(|p| key(&p.x))
                .collect::<Vec<_>>()
        };
        let keys = enumerate();
        assert_eq!(keys, enumerate());
        assert!(!keys.is_empty() && keys.len() <= 24 * x.len());
        assert_eq!(keys.len(), keys.iter().collect::<BTreeSet<_>>().len());
        assert!(!keys.contains(&key(&x)));
    }
}
