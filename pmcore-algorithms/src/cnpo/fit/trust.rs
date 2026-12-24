//! Try a joint step and a subset of its moves. Both candidates must pass
//! the normal population weight, likelihood and checkpoint checks.
use super::{log_sum, Atom, Core, Population, Span, Trial};
use anyhow::Result;

// Return the declared face exactly, even after unit-box roundoff.
fn place(span: &Span, x: &[f64], delta: &[f64], step: f64) -> Vec<f64> {
    let mut y = span.moved(x, delta, step);
    for (((u, &z), &a), &(l, h)) in y.iter_mut().zip(delta).zip(&span.unit(x)).zip(&span.bounds) {
        if z * step <= -a && z != 0. {
            *u = l;
        }
        if z * step >= 1. - a && z != 0. {
            *u = h;
        }
    }
    y
}

// Keep beneficial moves at the old masses, in support order. An updated
// prefix and untouched suffix avoid subtracting almost equal probabilities.
// This is a proposal only. The reweighted population decides acceptance.
fn select(old: &mut [Atom], trial: &[Atom], log_w: &[f64], active: &mut [bool]) -> bool {
    let n = old[0].ll.len();
    let mut tails = vec![f64::NEG_INFINITY; (old.len() + 1) * n];
    let add = |a: f64, b: f64| log_sum([a, b].into_iter());
    for j in (0..old.len()).rev() {
        for i in 0..n {
            tails[j * n + i] = add(tails[(j + 1) * n + i], old[j].ll[i] + log_w[j]);
        }
    }
    let mut prefix = vec![f64::NEG_INFINITY; n];
    let mut changed = false;
    for (j, (u, v)) in old.iter_mut().zip(trial).enumerate() {
        if active[j] {
            let mut gain = 0.;
            for (i, &p) in prefix.iter().enumerate() {
                let rest = add(p, tails[(j + 1) * n + i]);
                gain += add(rest, v.ll[i] + log_w[j]) - add(rest, u.ll[i] + log_w[j]);
            }
            if gain > 1e-12 && gain.is_finite() {
                active[j] = false;
                u.clone_from(v);
                changed = true;
            }
        }
        for (p, &x) in prefix.iter_mut().zip(&u.ll) {
            *p = add(*p, x + log_w[j]);
        }
    }
    changed
}

impl<M> Core<M>
where
    Self: Trial,
{
    pub(super) fn trust_step(
        &mut self,
        p: &Population,
        direction: &[f64],
        radius: &mut f64,
    ) -> Result<Option<Population>> {
        let d = self.span.widths.len();
        let log_w = p.weights.iter().map(f64::ln).collect::<Vec<_>>();
        let mut active = vec![true; p.atoms.len()];
        let mut combined = p.atoms.clone();
        for k in 0..8 {
            let rate = 0.5f64.powi(k);
            let mut trial = combined.clone();
            let mut any = false;
            for (j, (site, delta)) in p.atoms.iter().zip(direction.chunks_exact(d)).enumerate() {
                if !active[j] {
                    continue;
                }
                let x = place(&self.span, &site.point, delta, rate);
                if x == site.point {
                    active[j] = false;
                } else if let Some(col) = self.offer(&x) {
                    trial[j] = col.clone();
                    any = true;
                }
            }
            if !any {
                if self.work.new_sites >= self.cfg.max_new_sites {
                    break;
                }
                continue;
            }
            let changed = select(&mut combined, &trial, &log_w, &mut active);
            let mut best = self.better_move(p, trial, p)?;
            let remaining = active.contains(&true);
            if changed && remaining {
                self.work.subset_trials += 1;
                if let Some(alt) =
                    self.better_move(p, combined.clone(), best.as_ref().unwrap_or(p))?
                {
                    self.work.subset_steps += 1;
                    best = Some(alt);
                }
            }
            if best.is_some() {
                *radius = if k == 0 {
                    (*radius * 1.35).min(1.5)
                } else {
                    (*radius * 0.5).max(0.01)
                };
                return Ok(best);
            }
            if !remaining {
                break;
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_failed_site_does_not_veto_the_others() {
        let atom = |ll| Atom { point: vec![], ll };
        let mut old = [atom(vec![-1., -2000.]), atom(vec![-2000., 0.])];
        let new = [atom(vec![0., -2100.]), atom(vec![-2100., -50.])];
        let mut active = [true; 2];
        assert!(select(&mut old, &new, &[-1.; 2], &mut active));
        assert_eq!(active, [false, true]);
        assert_eq!(old[0].ll, new[0].ll);
        assert_eq!(old[1].ll, [-2000., 0.]);
    }

    #[test]
    fn clipping_hits_exactly_the_declared_physical_face() {
        let span = Span::new(vec![(0.1, 150.), (0.01, 123.)], vec![]);
        let p = [2., 16.];
        let at = span.unit(&p);
        assert_eq!(place(&span, &p, &[-at[0], 1. - at[1]], 1.), [0.1, 123.]);
    }
}
