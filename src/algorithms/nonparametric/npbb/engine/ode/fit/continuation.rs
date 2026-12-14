//! Explore the price beyond a local maximum. Choose a small group of
//! patients that support an existing atom and one nearby alternative.
//! Trace local optima as the latter patient's share varies. Only the
//! original full-cohort price can justify a new column.
use super::{
    blocks::{cohort, evaluate, Count},
    newton, Atom, Population, Search, Span,
};
use anyhow::Result;
use rayon::prelude::*;

struct Task<'a> {
    root: &'a Atom,
    core: Vec<(usize, f64)>,
    extra: usize,
    prevalence: f64,
    rank: usize,
}
struct Offer {
    merit: f64,
    point: Vec<f64>,
}

fn tasks<'a>(atoms: &'a [Atom], q: &[f64], room: usize) -> Vec<Task<'a>> {
    let mut tasks = vec![];
    for atom in atoms {
        let a = atom.profile(q);
        let Some(core) = cohort(&a) else { continue };
        if core.len() > 5 {
            continue;
        }
        let mut tail = a
            .iter()
            .enumerate()
            .filter(|(i, x)| {
                **x > (-36f64).exp() && **x < 0.125 && !core.iter().any(|(j, _)| i == j)
            })
            .collect::<Vec<_>>();
        tail.sort_by(|x, y| y.1.total_cmp(x.1));
        for (rank, (extra, &prevalence)) in tail.into_iter().take(24).enumerate() {
            tasks.push(Task {
                root: atom,
                core: core.clone(),
                extra,
                prevalence,
                rank,
            });
        }
    }
    // Diversify across the existing supports before taking a second
    // extra patient. Tiny scores are candidates too, never exclusions.
    tasks.sort_by(|a, b| {
        a.rank
            .cmp(&b.rank)
            .then_with(|| b.prevalence.total_cmp(&a.prevalence))
    });
    let mut spare = room;
    tasks.retain(|a| {
        let cost = a.core.len() + 1;
        if cost > spare {
            return false;
        }
        spare -= cost;
        true
    });
    tasks
}
fn move_path(
    task: &Task<'_>,
    span: &Span,
    steps: usize,
    mut score: impl FnMut(&Vec<(usize, f64)>, &[f64], usize) -> Option<super::blocks::Eval>,
) -> Option<Offer> {
    let mut x = task.root.point.clone();
    let mut best = None;
    let mut left = steps;
    // At fixed shares the variational entropy term is constant. Carry
    // the previous maximizer over the changes of share. Rank using the
    // untempered partial sum, not the intervening auxiliary objective.
    for power in [10, 8, 6, 4, 2, 4, 6, 8, 10] {
        let t = 2f64.powi(-power);
        if t <= task.prevalence {
            continue;
        }
        let mut rows = task
            .core
            .iter()
            .map(|&(i, w)| (i, (1. - t) * w))
            .collect::<Vec<_>>();
        rows.push((task.extra, t));
        for _ in 0..4 {
            if left == 0 {
                return best;
            }
            left -= 1;
            let Some(at) = score(&rows, &x, 2) else {
                break;
            };
            let Some(dir) = newton::patient(span, &x, &at.g, &at.h) else {
                break;
            };
            let mut moved = false;
            for k in 0..6 {
                let y = span.moved(&x, &dir, 0.5f64.powi(k));
                if y == x || left == 0 {
                    break;
                }
                left -= 1;
                let Some(next) = score(&rows, &y, 0) else {
                    continue;
                };
                if next.gain > at.gain + 1e-10 {
                    if best.as_ref().is_none_or(|b: &Offer| b.merit < next.partial) {
                        best = Some(Offer {
                            merit: next.partial,
                            point: y.clone(),
                        });
                    }
                    x = y;
                    moved = true;
                    break;
                }
            }
            if !moved {
                break;
            }
        }
    }
    best
}

impl Search<'_> {
    pub(super) fn continuation(&mut self, pop: &mut Population) -> Result<bool> {
        let spare = self.cfg.max_new_sites.saturating_sub(self.work.new_sites);
        let budget = (spare / 4).min(192);
        if !self.approximate
            || self.span.widths.len() < 4
            || self.cfg.local_steps < 4
            || self.work.path_rounds > 0
            || budget < 24
            || pop.q.len() < 3
        {
            return Ok(false);
        }
        let tasks = tasks(&pop.atoms, &pop.q, (8 * budget).min(1280));
        if tasks.is_empty() {
            return Ok(false);
        }
        self.work.path_rounds += 1;
        let steps = (4 * self.cfg.local_steps.min(24)).min(84);
        let results = tasks
            .par_iter()
            .map(|task| {
                let mut count = Count::default();
                let offer = move_path(task, &self.span, steps, |rows, y, order| {
                    evaluate(task.root, rows, self.model, &pop.q, y, order, &mut count)
                });
                (count, offer)
            })
            .collect::<Vec<_>>();
        let mut ranked = vec![];
        for (cost, offer) in results {
            self.work.path_calls += cost.calls;
            self.work.path_steps += cost.steps;
            if let Some(a) = offer {
                ranked.push(a);
            }
        }
        ranked.sort_by(|a, b| b.merit.total_cmp(&a.merit));
        let before = self.work.new_sites;
        let mut sites = pop.atoms.clone();
        let quota = (budget / 8).clamp(2, 16);
        let mut full = vec![];
        for offer in ranked.into_iter().take(2 * quota) {
            let x = offer.point;
            if self.ensure_site(&x, false, false) {
                let price = self.get(&x).unwrap().atom.price(&pop.q);
                full.push((price, x));
            }
        }
        full.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut remaining = quota.min(full.len());
        for (_, x) in full {
            if remaining == 0 || self.work.new_sites >= before + budget {
                break;
            }
            let end =
                self.work.new_sites + (before + budget - self.work.new_sites).div_ceil(remaining);
            remaining -= 1;
            self.work.path_launches += 1;
            if let Some(a) = self.maximize_price_to(x, &pop.q, &[], end) {
                if a.price(&pop.q) > 1e-10 && !sites.iter().any(|b| b.point == a.point) {
                    sites.push(a);
                }
            }
        }
        self.work.path_sites += self.work.new_sites - before;
        if sites.len() > pop.atoms.len() {
            let next = self.correct(pop, sites)?;
            if self.score(&next)?.0 > self.score(pop)?.1 {
                *pop = next;
                self.work.path_batches += 1;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::super::blocks::Eval;
    use super::*;
    // The true local price has a declining shoulder before a very
    // narrow second peak. A frozen-share path can cross that shoulder.
    #[test]
    fn path_offers_use_actual_partial_price_and_respect_budget() {
        let span = Span {
            bounds: vec![(0., 1.)],
            widths: vec![1.],
            breaks: vec![],
        };
        let aux = |x: f64| 0.2_f64.ln() - 0.5 * ((x - 0.7) / 0.07).powi(2);
        let base = |x: f64| -0.5 * (x - 0.2).powi(2);
        let price = |x: f64| base(x).exp() + aux(x).exp();
        let roots = [Atom {
            point: vec![0.2],
            ll: vec![base(0.2), aux(0.2), -100.],
        }];
        let q = [0.; 3];
        let t = tasks(&roots, &q, 2);
        assert!(tasks(&roots, &q, 1).is_empty());
        assert_eq!(t.len(), 1);
        assert!(t[0].prevalence < 1e-10);
        assert!(price(0.35) < price(0.2));
        let mut calls = 0;
        let mut best = f64::NEG_INFINITY;
        let offer = move_path(&t[0], &span, 84, |rows, x, _| {
            calls += 1;
            let x = x[0];
            assert_eq!(rows.len(), 2);
            let u = rows[1].1;
            let v = 1. - u;
            assert_eq!(v, rows[0].1);
            let prec = 1. / 0.07_f64.powi(2);
            let partial = price(x).ln();
            best = best.max(partial);
            Some(Eval {
                gain: v * base(x) + u * aux(x),
                partial,
                g: vec![v * (0.2 - x) + u * prec * (0.7 - x)],
                h: vec![-v - u * prec],
            })
        })
        .unwrap();
        assert!(calls <= 84);
        assert!(offer.point[0] > 0.65 && price(offer.point[0]) > 1.07);
        assert_eq!(offer.merit, price(offer.point[0]).ln());
        assert!(offer.merit >= best - 1e-10);
        assert!(move_path(&t[0], &span, 0, |_, _, _| panic!("out of budget")).is_none());
        assert!(move_path(&t[0], &span, 12, |_, _, _| None).is_none());
    }
}
