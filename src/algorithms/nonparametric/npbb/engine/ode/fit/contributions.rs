//! Credible new locations may be close in the parameter box but assign
//! their likelihood to different patients. Separate trial basins by the
//! patient contributions to the mixture directional derivative.
use super::{Population, Search};
use anyhow::Result;

fn root_profile(ll: &[f64], q: &[f64], price: f64) -> Vec<f64> {
    let normal = price + (q.len() as f64).ln();
    ll.iter()
        .zip(q)
        .map(|(x, y)| (0.5 * (x - y - normal)).exp())
        .collect()
}
fn separated(x: &[f64], other: &[Vec<f64>]) -> bool {
    // H^2 = sum((sqrt(p)-sqrt(q))^2)/2. Accumulate only until separation.
    other.iter().all(|y| {
        let mut sum = 0.;
        for (u, v) in x.iter().zip(y) {
            sum += (u - v) * (u - v);
            if sum >= 1. / 32. {
                return true;
            }
        }
        false
    })
}
impl Search<'_> {
    pub(super) fn contributions(
        &mut self,
        pop: &mut Population,
        ranked: &[(f64, Vec<f64>)],
    ) -> Result<bool> {
        if self.cfg.contribution_starts == 0
            || self.cfg.local_steps == 0
            || !self.approximate
            || self.work.new_sites >= self.cfg.max_new_sites
            || self.work.contribution_launches > 0
        {
            return Ok(false);
        }
        let mut known = pop
            .atoms
            .iter()
            .map(|a| root_profile(&a.ll, &pop.q, a.price(&pop.q)))
            .collect::<Vec<_>>();
        let mut starts = Vec::new();
        let limit = self
            .cfg
            .contribution_starts
            .min(4 * self.span.widths.len() + 4)
            .min(32);
        for (price, x) in ranked.iter().filter(|(price, _)| price.is_finite()) {
            let Some(point) = self.get(x) else { continue };
            let v = root_profile(&point.atom.ll, &pop.q, *price);
            if separated(&v, &known) {
                known.push(v);
                starts.push(x.clone());
                if starts.len() >= limit {
                    break;
                }
            }
        }
        let stop = self
            .cfg
            .max_new_sites
            .min(self.work.new_sites + (self.cfg.max_new_sites / 12).min(512));
        let before = self.work.new_sites;
        for x in starts {
            if self.work.new_sites >= stop {
                break;
            }
            self.work.contribution_launches += 1;
            let Some(offer) = self.maximize_price_to(x, &pop.q, &[], stop) else {
                continue;
            };
            if offer.price(&pop.q) <= 1e-10 {
                continue;
            }
            let mut sites = pop.atoms.clone();
            sites.push(offer);
            let next = self.correct(pop, sites)?;
            if self.score(&next)?.0 > self.score(pop)?.1 {
                *pop = next;
                self.work.contribution_sites += self.work.new_sites - before;
                self.work.contribution_batches += 1;
                self.work.exchanges += 1;
                return Ok(true);
            }
        }
        self.work.contribution_sites += self.work.new_sites - before;
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn common_multipliers_do_not_change_basin() {
        let q = [-3., -4.];
        let score = |r: [f64; 2]| {
            let l = super::super::log_sum(r.iter().zip(q).map(|(x, y)| x - y)) - 2_f64.ln();
            root_profile(&r, &q, l)
        };
        let known = vec![score([-2., -50.])];
        assert!(!separated(&score([-502., -550.]), &known));
        assert!(separated(&score([-50., -2.]), &known));
        assert!(!separated(&score([-2., -10.]), &known));
        assert!((known[0].iter().map(|v| v * v).sum::<f64>() - 1.).abs() < 1e-13);
    }
}
