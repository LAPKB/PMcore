//! Boundary exploration after the interior and active-set trials stall.
//! A one-coordinate projection can miss a joint face completely. Use
//! a two-stage design on axes and pairs when the budget permits. For
//! larger problems sample a rotating subset before the local starts.
use super::{Population, Search, Theta};
use anyhow::Result;

fn faces(d: usize) -> Vec<Vec<(usize, usize)>> {
    let mut groups = Vec::new();
    for i in 0..d {
        for side in 0..2 {
            groups.push(vec![(i, side)]);
            for j in i + 1..d {
                for edge in 0..2 {
                    groups.push(vec![(i, side), (j, edge)]);
                }
            }
        }
    }
    groups
}
// Every unordered pair occurs exactly once in a sweep of d(d−1)/2
// circular offsets (the last offset is half as long for even d). Vary
// the signs inside each sweep and exhaust all four after four sweeps.
fn pair(d: usize, k: usize) -> [(usize, usize); 2] {
    let pairs = d * (d - 1) / 2;
    let turn = k / pairs;
    let slot = k % pairs;
    let a = slot % d;
    let offset = 1 + slot / d;
    let b = (a + offset) % d;
    [
        (a, (a + offset + turn / 2) % 2),
        (b, (a / 2 + offset + turn) % 2),
    ]
}

impl Search<'_> {
    // At most a quarter of the remaining budget and four samples per
    // axis. The midpoint design already includes every single-axis
    // face. Use these samples for pairs. Rank and refine them through
    // the same full-cohort cache as the other starts.
    pub(super) fn partial_boundary(&mut self, pop: &Population) -> Result<()> {
        let d = self.span.widths.len();
        let spare = self.cfg.max_new_sites - self.work.new_sites;
        let budget = 640.min(self.cfg.max_new_sites / 4);
        let count = (spare / 4).min(4 * d).min(128);
        if d < 4
            || self.cfg.local_steps == 0
            || count == 0
            || (budget / (2 * d * (d + 1)) >= 4 && spare >= budget / 2)
        {
            return Ok(());
        }
        let offset = self.pair_cursor;
        let design = Theta::sobol_with_seed(pop.theta.parameters(), count, 0xBB17 + offset)?;
        for (k, r) in design.matrix().row_iter().enumerate() {
            let mut x = r.iter().copied().collect::<Vec<_>>();
            let endpoints = pair(d, offset + k);
            for (j, &(a, b)) in self.span.bounds.iter().enumerate() {
                if let Some(&(_, side)) = endpoints.iter().find(|&&(axis, _)| axis == j) {
                    x[j] = if side == 0 { a } else { b };
                } else if a > 0. && b / a > 4. && k % 2 == 0 {
                    let u = (x[j] - a) / (b - a);
                    x[j] = (a.ln() + u * (b.ln() - a.ln())).exp().clamp(a, b);
                }
            }
            self.ensure_site(&x, false, false);
        }
        self.pair_cursor += count;
        Ok(())
    }

    pub(super) fn boundary(&mut self, pop: &mut Population) -> Result<bool> {
        let d = self.span.widths.len();
        if d < 2 || self.cfg.local_steps == 0 {
            return Ok(false);
        }
        // Avoid an exponential face design. Limit new boundary samples
        // independently of the size and expense of the initial solve.
        let budget = 640.min(self.cfg.max_new_sites / 4);
        let unit = budget / (2 * d * (d + 1));
        if unit < 4 || self.cfg.max_new_sites - self.work.new_sites < budget / 2 {
            return Ok(false);
        }
        let unit = unit.min(32);
        let design = Theta::sobol_with_seed(pop.theta.parameters(), 2 * unit, 0xBB16)?;
        let mut launches = Vec::new();
        for group in faces(d) {
            let count = if group.len() == d {
                1
            } else if group.len() == 2 {
                unit
            } else {
                2 * unit
            };
            let mut candidates = Vec::new();
            for (k, r) in design.matrix().row_iter().take(count).enumerate() {
                let mut x = r.iter().copied().collect::<Vec<_>>();
                for (j, &(a, b)) in self.span.bounds.iter().enumerate() {
                    if let Some(&(_, side)) = group.iter().find(|&&(axis, _)| axis == j) {
                        x[j] = if side == 0 { a } else { b };
                    } else if a > 0. && b / a > 4. && k % 2 == 0 {
                        let u = (x[j] - a) / (b - a);
                        x[j] = (a.ln() + u * (b.ln() - a.ln())).exp().clamp(a, b);
                    }
                }
                if self.ensure_site(&x, false, false) {
                    let score = self.get(&x).unwrap().atom.price(&pop.q);
                    candidates.push((score, x));
                }
            }
            candidates.sort_by(|x, y| y.0.total_cmp(&x.0));
            let mut used = Vec::<Vec<f64>>::new();
            for (score, x) in candidates {
                let u = self.span.unit(&x);
                if used
                    .iter()
                    .any(|a| a.iter().zip(&u).all(|(s, t)| (s - t).abs() < 0.10))
                {
                    continue;
                }
                used.push(u);
                let axes = group.iter().map(|&(i, _)| i).collect::<Vec<_>>();
                launches.push((score, x, axes));
                if used.len() >= if group.len() == 1 { 3 } else { 1 } {
                    break;
                }
            }
        }
        launches.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, x, axes) in launches {
            if let Some(col) = self.maximize_price(x, &pop.q, &axes) {
                if col.price(&pop.q) > 1e-10 {
                    let mut sites = pop.atoms.clone();
                    sites.push(col);
                    let next = self.correct(pop, sites)?;
                    if self.score(&next)?.0 > self.score(pop)?.1 {
                        *pop = next;
                        self.work.exchanges += 1;
                        return Ok(true);
                    }
                }
            }
            if self.work.new_sites >= self.cfg.max_new_sites {
                break;
            }
        }
        Ok(false)
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn rotating_pairs_visit_all_axis_pairs_and_sides() {
        use std::collections::BTreeSet;
        for d in 4..=20 {
            let mut seen = BTreeSet::new();
            for k in 0..2 * d * (d - 1) {
                let mut pair = super::pair(d, k);
                pair.sort_unstable();
                assert!(pair[0].0 < pair[1].0 && pair[1].0 < d);
                assert!(seen.insert(pair));
            }
        }
    }
    #[test]
    fn one_and_two_active_bounds_are_distinct() {
        for d in 2..12 {
            let mut groups = super::faces(d);
            groups.sort();
            groups.dedup();
            assert_eq!(groups.len(), 2 * d * d);
            assert!(groups.iter().all(|v| v.len() == 1 || v[0].0 < v[1].0));
        }
    }
}
