//! Optional restarts near isolated patient–support pairs. The price
//! of the existing location is a poor way to choose among donors. At
//! the weight optimum all positive columns have the same price.
//! Rank new locations by transferring part of an occupied mass, charging
//! the full loss to all omitted patients. The full correction is unchanged.
use super::LogMarginal;
use super::{
    key,
    patients::{damped, individual},
    Population, Search, Span, Theta,
};
use anyhow::Result;
use rayon::prelude::*;

// Advance the scramble in the same 32-bit ring as the generator.
fn restart_seed(seed: u32, round: usize) -> usize {
    seed.wrapping_add(round as u32) as usize
}

struct Donor {
    i: usize,
    log_mass: f64,
    responsibilities: Vec<f64>,
    center: Vec<f64>,
}

fn dominant(tau: &[f64]) -> Option<usize> {
    let (i, &p) = tau.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    let t = tau.iter().sum::<f64>();
    (p >= 0.80 && p >= 0.80 * t && tau.iter().all(|x| (0.0..=1.0).contains(x))).then_some(i)
}

fn responsibilities(ll: &[f64], q: &[LogMarginal], mass: f64) -> Vec<f64> {
    ll.iter()
        .zip(q)
        .map(|(v, m)| {
            let u = (mass + m.ratio(*v)).exp();
            if u > 1. && u < 1. + 1e-8 {
                1.
            } else {
                u
            }
        })
        .collect()
}

fn donors(pop: &Population) -> Vec<Donor> {
    pop.atoms
        .iter()
        .zip(pop.weights.iter())
        .filter_map(|(a, w)| {
            if w <= 0. {
                return None;
            }
            let mass = w.ln();
            let tau = responsibilities(&a.ll, &pop.q, mass);
            let i = dominant(&tau)?;
            Some(Donor {
                i,
                log_mass: mass,
                responsibilities: tau,
                center: a.point.clone(),
            })
        })
        .collect()
}

// The candidate has been simulated only for row i. Contributions from
// all other rows are set to zero. Work in logs for an extreme missed fit.
fn priority(tau: &[f64], i: usize, log_added: f64) -> (f64, f64) {
    let margin = log_added - tau.iter().sum::<f64>().ln();
    if margin <= 0. || !margin.is_finite() {
        return (0., margin);
    }
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..28 {
        let t = lo.midpoint(hi);
        let mut slope = if log_added >= 0. {
            let b = (-log_added).exp();
            (1. - tau[i] * b) / (t + (1. - t * tau[i]) * b)
        } else {
            let d = log_added.exp() - tau[i];
            d / (1. + t * d)
        };
        for (h, &p) in tau.iter().enumerate() {
            if i != h {
                slope -= p / (1. - t * p);
            }
        }
        if slope > 0. {
            lo = t;
        } else {
            hi = t;
        }
    }
    let t = lo.midpoint(hi);
    let mut gain = if log_added >= 0. {
        log_added + (t + (1. - t * tau[i]) * (-log_added).exp()).ln()
    } else {
        (t * (log_added.exp() - tau[i])).ln_1p()
    };
    for (h, &p) in tau.iter().enumerate() {
        if i != h {
            gain += (-t * p).ln_1p();
        }
    }
    (gain.max(0.), margin)
}

struct Offer {
    x: Vec<f64>,
    score: (f64, f64),
    calls: usize,
    steps: usize,
}

// Use linear and log charts only on valid physical intervals. Half the
// later rows change a small block of axes together, leaving the rest at
// the donor value. This also reaches opposite edges without a 2^d sweep.
fn location(span: &Span, donor: &Donor, raw: &[f64], k: usize) -> Vec<f64> {
    let d = raw.len();
    let mut x = raw.to_vec();
    let a = (k / 4 + donor.i) % d;
    let b = (a + 1 + (k / (4 * d)) % (d - 1)) % d;
    for (j, &(l, h)) in span.bounds.iter().enumerate() {
        let u = ((raw[j] - l) / (h - l)).clamp(0., 1.);
        if k % 4 == 3 && j != a && j != b {
            x[j] = donor.center[j];
        } else if k % 4 == 2 && (j == a || j == b) {
            x[j] = if u < 0.5 { l } else { h };
        } else if l > 0. && h / l > 4. && !k.is_multiple_of(4) {
            x[j] = (l.ln() + u * (h.ln() - l.ln())).exp().clamp(l, h);
        }
    }
    x
}

// Scores are local to one donor. A partial column is never cached
// or used by the finite solver, the objective or its certificate.
fn trial(search: &Search<'_>, raw: &[Vec<f64>], donor: &Donor, pop: &Population) -> Offer {
    let steps = search.cfg.local_steps;
    let model = search.model;
    let span = &search.span;
    let q = &pop.q;
    let i = donor.i;
    let mut rows = Vec::new();
    let mut offer = Offer {
        x: vec![],
        score: (0., f64::NEG_INFINITY),
        calls: 0,
        steps: 0,
    };
    for (k, v) in raw.iter().enumerate() {
        let x = location(span, donor, v, k);
        if x == donor.center {
            continue;
        }
        offer.calls += 1;
        if let Ok(v) = model.ode_patient_proposal(i, &x, 0) {
            offer.steps += v.attempts;
            if v.logs[0].is_finite() {
                rows.push((v.logs[0], x));
            }
        }
    }
    rows.extend(pop.atoms.iter().map(|a| (a.ll[i], a.point.clone())));
    rows.sort_by(|x, y| y.0.total_cmp(&x.0));
    let chart = super::scaled::Chart::new(span);
    let mut used: Vec<Vec<f64>> = Vec::new();
    let mut best = f64::NEG_INFINITY;
    for (value, x) in rows {
        if value > best {
            best = value;
            offer.x = x.clone();
        }
        let unit = chart.span.unit(&chart.forward(&x));
        if used
            .iter()
            .any(|a| a.iter().zip(&unit).all(|(s, t)| (s - t).abs() < 0.10))
        {
            continue;
        }
        used.push(unit);
        let t = damped::<true>(model, span, i, x, value, steps, None);
        offer.calls += t.calls;
        offer.steps += t.steps;
        if t.value > best {
            best = t.value;
            offer.x = t.x;
        }
        if used.len() >= (span.widths.len() + 1).min(10) {
            break;
        }
    }
    if best.is_finite() {
        // Finish only the best start with the physical Hessian.
        let t = individual(model, span, i, offer.x.clone(), best, steps, None);
        offer.calls += t.calls;
        offer.steps += t.steps;
        if t.value > best {
            best = t.value;
            offer.x = t.x;
        }
        offer.score = priority(
            &donor.responsibilities,
            i,
            donor.log_mass + q[i].ratio(best),
        );
    }
    offer
}

impl Search<'_> {
    // A cached failure is also a completed attempt. Two donors can
    // nominate the same location before either has been evaluated.
    pub(super) fn promote_restart(&mut self, x: &[f64]) -> bool {
        if self.work.new_sites >= self.cfg.max_new_sites || self.cache.contains_key(&key(x)) {
            return false;
        }
        self.work.restart_promotions += 1;
        self.ensure_site(x, false, false)
    }

    pub(super) fn transfer_starts(&mut self, pop: &mut Population) -> Result<bool> {
        let Some(seed) = self
            .cfg
            .polish_seed
            .filter(|_| self.work.polish_baseline.is_some())
        else {
            return Ok(false);
        };
        let d = self.span.widths.len();
        let round = self.work.restart_batches;
        let remaining = self.cfg.max_new_sites - self.work.new_sites;
        if round >= 2
            || d < 4
            || d > sobol_burley::NUM_DIMENSIONS as usize
            || self.cfg.local_steps == 0
            || !self.model.ode_fixed_calendar()
            || remaining == 0
        {
            return Ok(false);
        }
        let targets = donors(pop);
        if targets.is_empty() {
            return Ok(false);
        }
        let grid = Theta::sobol_with_seed(
            pop.theta.parameters(),
            (12 * d).clamp(32, 128),
            restart_seed(seed, round),
        )?;
        let raw = grid
            .matrix()
            .row_iter()
            .map(|r| r.iter().copied().collect::<Vec<_>>())
            .collect::<Vec<_>>();
        self.work.restart_batches += 1;
        self.work.restart_patients += targets.len();
        let mut offers = targets
            .par_iter()
            .map(|r| trial(self, &raw, r, pop))
            .collect::<Vec<_>>();
        for row in &offers {
            self.work.restart_calls += row.calls;
            self.work.patient_calls += row.calls;
            self.work.patient_steps += row.steps;
        }
        offers.retain(|a| {
            !a.x.is_empty() && a.score.1.is_finite() && !self.cache.contains_key(&key(&a.x))
        });
        offers.sort_by(|a, b| {
            b.score
                .0
                .total_cmp(&a.score.0)
                .then_with(|| b.score.1.total_cmp(&a.score.1))
        });
        let mut sites = pop.atoms.clone();
        let mut reserve = 2;
        for a in offers.into_iter().take(remaining.min(2 * d + 4)) {
            if a.score.0 <= 1e-10 {
                if reserve == 0 {
                    break;
                }
                reserve -= 1;
            }
            if self.promote_restart(&a.x) {
                let col = &self.get(&a.x).unwrap().atom;
                if col.price(&pop.q) > 1e-10 {
                    sites.push(col.clone());
                }
            }
        }
        if self.accept_extension(pop, sites)? {
            self.work.exchanges += 1;
            self.work.restart_moves += 1;
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restart_advances_in_the_sobol_seed_space() {
        assert_eq!(restart_seed(u32::MAX, 0), u32::MAX as usize);
        assert_eq!(restart_seed(u32::MAX, 1), 0);
        assert_eq!(restart_seed(42, 1), 43);
    }

    #[test]
    fn both_responsibility_directions_must_be_concentrated() {
        assert_eq!(dominant(&[1., 0.]), Some(0));
        assert_eq!(dominant(&[0., 1.]), Some(1));
        assert_eq!(dominant(&[1., 0.4]), None);
        assert_eq!(dominant(&[0.6, 0.]), None);
        assert_eq!(dominant(&[f64::NAN, 0.]), None);
    }
    #[test]
    fn whole_donor_can_move_for_a_singleton_but_sharing_has_a_cost() {
        let l = 2_f64.ln();
        let pure = priority(&[1., 0.], 0, l).0;
        assert!((pure - l).abs() < 1e-8);
        let shared = priority(&[1., 0.2], 0, l).0;
        assert!(shared < pure && (shared - 1.6_f64.ln()).abs() < 1e-8);
        assert_eq!(priority(&[1., 0.2], 0, 0.).0, 0.);
        assert!((priority(&[1., 0.], 0, 2000.).0 - 2000.).abs() < 1e-8);
        assert_eq!(priority(&[1., 0.], 0, -2000.).0, 0.);
    }
    #[test]
    fn profiled_interior_transfer_has_the_analytic_gain() {
        // (1 + t)(1 - 0.6 t) has maximum 16/15 at t = 1/3.
        let (g, _) = priority(&[1., 0.6], 0, 2_f64.ln());
        assert!((g - (16_f64 / 15.).ln()).abs() < 1e-12);
    }
}
