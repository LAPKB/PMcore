//! Finite, bidirectional escapes along correlated flat directions. The
//! eigensystem and small patient subset guide starts only. Every column
//! offered to the weight solver has been simulated for the entire cohort.
use super::{
    blocks::{cohort, evaluate, polish, Count, Eval, Start},
    key, newton, Population, Search, Span,
};
use anyhow::Result;
use faer::{Mat, Side};
use rayon::prelude::*;
use std::collections::BTreeSet;

// For A = -H(log price) in unit coordinates, diagonal preconditioning
// gives B = W A W. Along v = W u, with u an eigenvector of B, compare
// |v' A v| to sum_i A_ii v_i^2. A small ratio signals cancellation by
// cross terms. A flat *independent* nuisance direction is of no interest.
fn directions(at: &[f64], a: &[f64]) -> Vec<Vec<f64>> {
    let d = at.len();
    let mut modes = vec![];
    // At a face also solve in its tangent subspace. An unrestricted
    // eigenvector can depend on an infeasible outward displacement.
    // Also use the unscaled Hessian: a strong cancellation in a very
    // stiff pair need not be the flattest direction in physical units.
    for (face, whiten) in [(false, true), (false, false), (true, true), (true, false)] {
        let w = (0..d)
            .map(|i| {
                if face && (at[i] <= 0. || at[i] >= 1.) {
                    0.
                } else if !whiten {
                    1.
                } else {
                    1. / a[i * d + i].abs().max(1.).sqrt()
                }
            })
            .collect::<Vec<_>>();
        if face && (!w.contains(&0.) || w.iter().filter(|&&s| s > 0.).count() < 2) {
            break;
        }
        let b = Mat::from_fn(d, d, |i, j| a[i.max(j) * d + i.min(j)] * w[i] * w[j]);
        let Ok(e) = b.self_adjoint_eigen(Side::Lower) else {
            continue;
        };
        for j in 0..d {
            let diag = (0..d)
                .map(|i| b[(i, i)] * e.U()[(i, j)].powi(2))
                .sum::<f64>();
            let cost = e.S()[j].abs() / diag;
            if diag <= 1e-10 || !cost.is_finite() || cost > 0.8 {
                continue;
            }
            let mut v = (0..d).map(|i| w[i] * e.U()[(i, j)]).collect::<Vec<_>>();
            let scale = v
                .iter()
                .copied()
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .unwrap();
            if scale == 0. || !scale.is_finite() {
                continue;
            }
            for s in &mut v {
                *s /= scale;
            }
            let curvature = e.S()[j].abs() / scale.powi(2);
            // The loss for a fixed unit-box excursion is also relevant.
            // Avoid rewarding a null axis with no cross terms.
            modes.push((cost * (1. + curvature).sqrt(), v));
        }
    }
    modes.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<Vec<f64>> = vec![];
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    for (_, v) in modes {
        if out
            .iter()
            .any(|u| dot(u, &v).powi(2) >= 0.95 * dot(u, u) * dot(&v, &v))
        {
            continue;
        }
        out.push(v);
        if out.len() == 2 {
            break;
        }
    }
    out
}

fn trials(
    span: &Span,
    origin: &[f64],
    modes: &[Vec<f64>],
    limit: usize,
    mut evaluate: impl FnMut(&[f64], usize) -> Option<Eval>,
) -> Vec<(f64, Vec<f64>)> {
    let mut seen = BTreeSet::from([key(origin)]);
    let mut offers = vec![];
    for v in modes {
        for sign in [-1., 1.] {
            let mut probes = vec![];
            for radius in [1. / 16., 1. / 8., 1. / 4.] {
                let x = span.moved(origin, v, sign * radius);
                if !seen.insert(key(&x)) {
                    continue;
                }
                let (pivot, distance) = x
                    .iter()
                    .zip(origin)
                    .zip(&span.widths)
                    .map(|((&a, &b), &w)| (a - b).abs() / w)
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                if distance < 1e-5 {
                    continue;
                }
                if let Some(at) = evaluate(&x, 0) {
                    probes.push((at, Start { x, pivot, distance }));
                }
            }
            if probes.is_empty() {
                continue;
            }
            // On a curved ridge even a good tangent can miss the valley
            // badly. When no raw gain is visible, correct a middle radius
            // before releasing the pivot, rather than retreat to zero.
            let best = probes
                .iter()
                .enumerate()
                .filter(|(_, (a, _))| a.gain > 0. || a.partial > 0.)
                .max_by(|(_, (a, _)), (_, (b, _))| a.partial.total_cmp(&b.partial))
                .map_or(probes.len() / 2, |(k, _)| k);
            let (at, seed) = probes.swap_remove(best);
            let mut left = 18usize;
            // Keep the best excursion before releasing the pivot. A
            // patient with negligible initial contribution may become
            // influential there. Optimizing only the original subset
            // often walks straight back to the starting point.
            let mut fixed = (at.partial, seed.x.clone());
            let pivot = seed.pivot;
            let position = seed.x[pivot];
            let released = polish(span, seed, at, limit.min(6), |x, order| {
                left = left.checked_sub(1)?;
                let a = evaluate(x, order)?;
                if order == 0 && x[pivot] == position && a.partial > fixed.0 {
                    fixed = (a.partial, x.to_vec());
                }
                Some(a)
            });
            if fixed.1 != released.1 {
                offers.push(fixed);
            }
            offers.push(released);
        }
    }
    offers
}

impl Search<'_> {
    pub(super) fn ridge_starts(&mut self, pop: &mut Population) -> Result<bool> {
        let spare = self.cfg.max_new_sites.saturating_sub(self.work.new_sites);
        let budget = (spare / 4).min(192);
        if budget < 2
            || !self.approximate
            || self.span.widths.len() < 4
            || self.cfg.local_steps == 0
            || self.cfg.exchanges == 0
            || self.work.ridge_rounds != 0
        {
            return Ok(false);
        }
        let mut order = pop
            .atoms
            .iter()
            .filter_map(|a| {
                let profile = a.profile(&pop.q);
                let rows = cohort(&profile)?;
                Some((profile[rows[0].0], a, rows))
            })
            .collect::<Vec<_>>();
        order.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut remaining = budget.min(24);
        let mut tasks = vec![];
        for (_, atom, rows) in order {
            if rows.len() > remaining {
                continue;
            }
            // Active sites were already differentiated by refinement.
            let Some(a) = self
                .get(&atom.point)
                .and_then(|p| newton::ridge_curvature(&self.span, p, &pop.q))
            else {
                continue;
            };
            let modes = directions(&self.span.unit(&atom.point), &a);
            if modes.is_empty() {
                continue;
            }
            remaining -= rows.len();
            tasks.push((atom, rows, modes));
            if remaining == 0 {
                break;
            }
        }
        if tasks.is_empty() {
            return Ok(false);
        }
        self.work.ridge_rounds += 1;
        let results = tasks
            .par_iter()
            .map(|(atom, rows, modes)| {
                let mut work = Count::default();
                let offers = trials(
                    &self.span,
                    &atom.point,
                    modes,
                    self.cfg.local_steps,
                    |x, order| evaluate(atom, rows, self.model, &pop.q, x, order, &mut work),
                );
                (work, offers)
            })
            .collect::<Vec<_>>();
        let mut offers = vec![];
        for (count, candidates) in results {
            self.work.ridge_calls += count.calls;
            self.work.ridge_steps += count.steps;
            offers.extend(candidates);
        }
        offers.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut sites = pop.atoms.clone();
        let before = self.work.new_sites;
        // Rank a short list by the complete population price **before**
        // polishing it. The partial Jensen surrogate cannot rank sites
        // reliably when a previously distant patient enters the basin.
        let mut candidates = vec![];
        let screening = (budget / 2).min(96);
        for (_, x) in offers {
            if candidates.len() >= screening || self.work.new_sites >= before + screening {
                break;
            }
            if sites.iter().any(|a| {
                x.iter()
                    .zip(&a.point)
                    .zip(&self.span.widths)
                    .all(|((&s, &t), &w)| (s - t).abs() <= 1e-4 * w)
            }) {
                continue;
            }
            if self.ensure_site(&x, false, false) {
                candidates.push((self.get(&x).unwrap().atom.price(&pop.q), x));
            }
        }
        candidates.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut left = (before + budget - self.work.new_sites).div_ceil(8).min(12);
        let mut starts = vec![];
        for (_, x) in candidates {
            if left == 0 {
                break;
            }
            let near = |y: &[f64], eps| {
                x.iter()
                    .zip(y)
                    .zip(&self.span.widths)
                    .all(|((&s, &t), &w)| (s - t).abs() <= eps * w)
            };
            if sites.iter().any(|a| near(&a.point, 1e-5))
                || starts.iter().any(|y: &Vec<f64>| near(y, 1. / 64.))
            {
                continue;
            }
            let limit =
                self.work.new_sites + (before + budget - self.work.new_sites).div_ceil(left);
            left -= 1;
            starts.push(x.clone());
            if self.ensure_site(&x, false, false) {
                self.work.ridge_launches += 1;
                if let Some(a) = self.maximize_price_to(x, &pop.q, &[], limit) {
                    if a.price(&pop.q) > 1e-10 && !sites.iter().any(|b| b.point == a.point) {
                        sites.push(a);
                    }
                }
            }
        }
        self.work.ridge_sites += self.work.new_sites - before;
        if sites.len() > pop.atoms.len() {
            let next = self.correct(pop, sites)?;
            if self.score(&next)?.0 > self.score(pop)?.1 {
                self.work.ridge_batches += 1;
                *pop = next;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Atom, Derivatives, OdeFitOptions, OdeOptions, Point, RegionalModel, Theta};
    use super::*;
    use crate::prelude::{
        AssayErrorModel, AssayErrorModels, Data, ErrorPoly, ParameterSpace, Subject,
        SubjectBuilderExt,
    };

    #[test]
    fn correlated_price_direction_comes_from_between_patient_scores() {
        // The individual log Hessians are diagonal. The price Hessian
        // additionally contains the covariance of score vectors.
        let span = Span {
            bounds: vec![(0., 1.); 4],
            widths: vec![1.; 4],
            breaks: vec![],
        };
        let mut p = Point {
            atom: Atom {
                point: vec![0.5; 4],
                ll: vec![0.; 2],
            },
            error: vec![],
            ad: Some(
                [-1., 1.]
                    .into_iter()
                    .map(|s| Derivatives {
                        gradient: vec![s, 0., 0., s],
                        hessian: vec![-2., 0., 0., 0., 0., 0., 0., -2., 0., -2.],
                    })
                    .collect(),
            ),
            ad_tried: true,
            subset: None,
        };
        let a = newton::ridge_curvature(&span, &p, &[0.; 2]).unwrap();
        let v = directions(&p.atom.point, &a);
        assert_eq!(v.len(), 1);
        assert!((v[0][0] - 1.).abs() < 1e-10 && (v[0][3] - 1.).abs() < 1e-10);
        assert!(v[0][1].abs() < 1e-10 && v[0][2].abs() < 1e-10);
        for ad in p.ad.as_mut().unwrap() {
            ad.gradient.fill(0.);
        }
        let a = newton::ridge_curvature(&span, &p, &[0.; 2]).unwrap();
        assert!(directions(&p.atom.point, &a).is_empty());
        p.ad.as_mut().unwrap()[0].hessian[0] = f64::INFINITY;
        assert!(newton::ridge_curvature(&span, &p, &[0.; 2]).is_none());
    }

    #[test]
    fn clipped_and_unresolved_probes_are_skipped_within_budget() {
        let span = Span {
            bounds: vec![(-1., 1.); 4],
            widths: vec![2.; 4],
            breaks: vec![],
        };
        let origin = [-1., 1., 0., 0.];
        let mut seen = BTreeSet::new();
        let offers = trials(
            &span,
            &origin,
            &[vec![1., -0.5, 0., 0.]],
            100,
            |x, order| {
                assert_ne!(x, origin);
                assert_eq!(order, 0);
                assert!(x.iter().all(|z| (-1. ..=1.).contains(z)));
                assert!(seen.insert(key(x)));
                None
            },
        );
        assert!(offers.is_empty());
        assert_eq!(seen.len(), 3);
    }

    #[test]
    fn ridge_starts_escape_a_curved_ridge_despite_worse_raw_probes() -> Result<()> {
        // At the supplied point g=0, -H is positive definite. The better
        // basin is separated by a dip along v=0. Tangent-only probes
        // leave v=0 to second order and all have worse likelihood.
        let source = r#"
name = curved
kind = ode
params = a,b,c,d
states = u,v
outputs = cp
init(u) = 6.0 * (a-0.5)
init(v) = (c-0.5) + 0.5*(a-0.5) - 0.9*(a-0.5)*(a-0.5)
dx(u) = 0.0
dx(v) = 0.0
out(cp) = 1.0+u*u*(0.6-u*(1.6-0.8*u))+4000.0*v*v+(b-0.5)*(b-0.5)+(d-0.5)*(d-0.5)
"#;
        let data = Data::new(vec![Subject::builder("p")
            .observation(0., 0., "cp")
            .build()]);
        let errors = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )?;
        let model = RegionalModel::new(source, &data, &errors, Default::default())?;
        let theta = Theta::from_parts(
            Mat::from_fn(1, 4, |_, _| 0.5),
            ParameterSpace::bounded()
                .add("a", 0., 1.)
                .add("b", 0., 1.)
                .add("c", 0., 1.)
                .add("d", 0., 1.),
        )?;
        let cfg = OdeFitOptions {
            verification: OdeOptions::replay_only(),
            max_new_sites: 64,
            exchanges: 1,
            ..Default::default()
        };
        let mut search = Search {
            model: &model,
            span: Span {
                bounds: vec![(0., 1.); 4],
                widths: vec![1.; 4],
                breaks: vec![],
            },
            cfg,
            approximate: true,
            profiles: vec![],
            responses: None,
            pair_cursor: 0,
            cache: Default::default(),
            history: Default::default(),
            work: Default::default(),
        };
        let x = [0.5; 4];
        assert!(search.try_site(&x, true, true)?);
        let atom = search.get(&x).unwrap().atom.clone();
        let mut pop = Population::empty(theta).correct(vec![atom])?;
        let score = |pop: &Population| {
            super::super::super::replay(&model, &pop.theta, &pop.weights).map(|b| b.reference().ll)
        };
        let before = score(&pop)?;
        search.refine(&mut pop)?;
        assert!(search.ridge_starts(&mut pop)?);
        let w = &search.work;
        assert_eq!((w.ridge_rounds, w.ridge_batches), (1, 1));
        assert!((1..=42).contains(&w.ridge_calls));
        assert!((1..=2).contains(&w.ridge_launches));
        assert!((1..=16).contains(&w.ridge_sites));
        assert!(w.ridge_sites <= w.new_sites && w.new_sites <= cfg.max_new_sites);
        assert!(score(&pop)?.0 > before.1 + 0.17);
        Ok(())
    }
}
