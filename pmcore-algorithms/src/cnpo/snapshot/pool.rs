//! Refit a finite union. No search of the surrounding parameter box.
use super::super::{domain, enclosed, panel, precision, verify, Atom, Population, I};
use super::*;
use anyhow::Context;
use pmcore::experimental::support::trial;
use rayon::prelude::*;
use std::{borrow::Cow, collections::BTreeMap};

/// Post-fit weight correction on existing locations. The finite upper
/// bounds only mixtures on those locations, even when the gap is tiny.
#[derive(Debug)]
pub struct OdePool {
    theta: Theta,
    weights: Weights,
    /// Selected population with a new point-only replay recipe.
    pub saved: SavedOdeFit,
    /// Input with the highest verified lower endpoint, zero based.
    pub best_input: usize,
    /// True only when the new weights provably beat every input.
    pub reweighted: bool,
    /// Refined total log likelihood of the selected population.
    pub likelihood_interval: (f64, f64),
    /// Upper bound on total LL for all weights on this union.
    pub finite_upper: f64,
    /// Number of distinct input sites, including sites given zero mass.
    pub distinct_sites: usize,
}

impl OdePool {
    /// Occupied locations of the selected population, in weight order.
    pub fn theta(&self) -> &Theta {
        &self.theta
    }

    /// Selected population masses, in the same order as [Self::theta].
    pub fn weights(&self) -> &Weights {
        &self.weights
    }
}

struct Proposal {
    theta: Theta,
    weights: Weights,
    plan: Vec<(usize, f64)>,
    score: I,
    native: [u64; 2],
}

fn score(table: &[Vec<I>], plan: &[(usize, f64)]) -> Result<I> {
    let ll = verify::sum(precision::marginal(table, plan)?);
    ensure!(ll.is_valid(), "invalid finite score");
    Ok(ll)
}

fn refine(old: I, table: &[Vec<I>], plan: &[(usize, f64)]) -> Result<I> {
    verify::intersect(old, score(table, plan)?).context("inconsistent refined pool score")
}

fn endpoints(ll: I) -> [u64; 2] {
    [ll.lower().to_bits(), ll.upper().to_bits()]
}

impl SavedOdeFit {
    /// Reweight positive locations from compatible snapshots using the
    /// estimator's weight solver and terminal QR. Keep the best input by
    /// lower endpoint unless the proposed gain is strictly separated.
    /// No new locations are searched and previous certificates stay with
    /// their original fits. Pass the original model and ordered bounds.
    pub fn pool(
        model: &RegionalModel,
        parameters: &ParameterSpace<BoundedParameter>,
        starts: &[Self],
    ) -> Result<OdePool> {
        ensure!(!starts.is_empty(), "empty CNPO pool");
        let mut inputs = starts
            .iter()
            .map(|s| s.checked_population(model, parameters))
            .collect::<Result<Vec<_>>>()?;
        domain(model, &inputs[0].0)?;
        let mut keys = BTreeMap::new();
        let mut points = Vec::new();
        let plans = inputs
            .iter()
            .map(|(t, w)| panel::index_law(t, w, &mut points, &mut keys))
            .collect::<Result<Vec<_>>>()?;
        let replay = points
            .par_iter()
            .map(|x| {
                ensure!(
                    pmcore::experimental::support::rounding_supported(),
                    "invalid arithmetic on CNPO pool worker"
                );
                let col = enclosed::replay(model, x)?;
                ensure!(
                    col.logs.len() == trial::subject_count(model),
                    "incomplete CNPO pool column"
                );
                Ok(col)
            })
            .collect::<Result<Vec<_>>>()?;
        let analytical = replay[0].enclosed;
        ensure!(
            replay.iter().all(|p| p.enclosed == analytical),
            "inconsistent point evaluators"
        );
        let native: Vec<_> = replay.into_iter().map(|p| p.logs).collect();
        // Keep native columns for independent replay. Only a refinement copies them.
        let mut table = Cow::Borrowed(native.as_slice());
        let mut scores = Vec::with_capacity(starts.len());
        for (s, plan) in starts.iter().zip(&plans) {
            let ll = score(&table, plan)?;
            ensure!(
                s.likelihood_bits == endpoints(ll),
                "saved CNPO likelihood differs from replay"
            );
            scores.push(ll);
        }
        const GOAL: f64 = 1e-6;
        let mut target = model.integration().remainder_target;
        let mut rounds = 0;
        let mut finite_upper = f64::INFINITY;
        let mut prior: Option<Proposal> = None;
        let (fit, best) = loop {
            let mut best = 0;
            for (i, ll) in scores.iter().enumerate().skip(1) {
                if ll.lower() > scores[best].lower() {
                    best = i;
                }
            }
            let atoms = points
                .iter()
                .zip(table.iter())
                .map(|(point, column)| Atom {
                    point: point.clone(),
                    ll: column.iter().map(|x| x.midpoint()).collect(),
                })
                .collect();
            let fit = Population::empty(inputs[best].0.clone()).correct(atoms)?;
            let fit = fit.compressed()?.unwrap_or(fit);
            ensure!(
                fit.theta.nspp() <= trial::subject_count(model),
                "pool compression failed"
            );
            let plan = panel::index_law(&fit.theta, &fit.weights, &mut points, &mut keys)?;
            ensure!(
                table.len() == points.len(),
                "pool introduced a new location"
            );
            finite_upper = finite_upper.min(upper(&table, &fit.rounded_marginals())?);
            let plain = score(&native, &plan)?;
            let mut trial = Proposal {
                theta: fit.theta,
                weights: fit.weights,
                score: if rounds == 0 {
                    plain
                } else {
                    refine(plain, &table, &plan)?
                },
                native: endpoints(plain),
                plan,
            };
            // Tighter columns need not improve the numerical weight solve or QR.
            if let Some(mut old) = prior.take() {
                old.score = refine(old.score, &table, &old.plan)?;
                if old.score.lower() >= trial.score.lower() {
                    trial = old;
                }
            }
            let lower = trial.score.lower().max(scores[best].lower());
            let gap = verify::gap(finite_upper, lower).context("inconsistent finite upper")?;
            target /= 100.;
            if analytical || gap <= GOAL || rounds >= 4 || target <= 0. {
                break (trial, best);
            }
            let guide = if trial.score.lower() > scores[best].lower() {
                &trial.plan
            } else {
                &plans[best]
            };
            // A new weight can revive a site. Screen precision by the
            // possible error in its price, independent of its current mass.
            let q = precision::marginal(&table, guide)?;
            let sites = table
                .iter()
                .enumerate()
                .filter_map(|(j, col)| {
                    let uncertainty = col
                        .iter()
                        .zip(&q)
                        .map(|(&v, a)| {
                            let m = v.midpoint();
                            let h = (v - I::point(m)).magnitude();
                            if h == 0. {
                                0.
                            } else {
                                (m - a.lower() + h + (-(-2. * h).exp_m1()).ln()).exp()
                            }
                        })
                        .sum::<f64>();
                    (!uncertainty.is_finite() || uncertainty > GOAL / 4.).then_some(j)
                })
                .collect::<Vec<_>>();
            if sites.is_empty() {
                break (trial, best);
            }
            precision::tighten(model, &points, table.to_mut(), sites, target, 0)?;
            for (ll, plan) in scores.iter_mut().zip(&plans) {
                *ll = refine(*ll, &table, plan)?;
            }
            prior = Some(trial);
            rounds += 1;
        };
        let reweighted = scores.iter().all(|x| fit.score.lower() > x.upper());
        let (t, w, ll, expected) = if reweighted {
            (fit.theta, fit.weights, fit.score, fit.native)
        } else {
            let (t, w) = inputs.swap_remove(best);
            (t, w, scores[best], starts[best].likelihood_bits)
        };
        let bound = super::super::certify_ode(model, &t, &w, OdeOptions::replay_only())?;
        let (a, b) = bound.likelihood_interval;
        ensure!(
            [a.to_bits(), b.to_bits()] == expected,
            "inconsistent pooled replay"
        );
        Ok(OdePool {
            saved: Self::from_verified(trial::fingerprint(model), &t, &w, &bound)?,
            theta: t,
            weights: w,
            best_input: best,
            reweighted,
            likelihood_interval: (ll.lower(), ll.upper()),
            finite_upper,
            distinct_sites: points.len(),
        })
    }
}

// Price all input sites, even when compression removed them.
fn upper(table: &[Vec<I>], q: &[f64]) -> Result<f64> {
    let mut maximum = f64::NEG_INFINITY;
    let mut terms = Vec::with_capacity(q.len());
    for col in table {
        ensure!(col.len() == q.len(), "incomplete finite price");
        terms.clear();
        terms.extend(col.iter().zip(q).map(|(&l, &z)| l - I::point(z)));
        maximum = maximum.max(
            verify::log_sum_exp(&terms)
                .context("invalid finite price")?
                .upper(),
        );
    }
    verify::from_maximum(maximum, q).context("invalid finite upper")
}

#[test]
fn finite_price_includes_unoccupied_sites_and_every_subject() {
    let zero = I::point(0.);
    let table = [vec![zero; 2], vec![I::point(5.); 2]];
    // Both log marginals are zero under a law supported on the first site.
    // Moving all mass to the second gives total LL 10 and attains the upper.
    let bound = upper(&table, &[0.; 2]).unwrap();
    assert!((10.0..10.00000001).contains(&bound));
    assert!(upper(&table, &[0.]).is_err());
    assert!(upper(&table, &[0.; 3]).is_err());
}
