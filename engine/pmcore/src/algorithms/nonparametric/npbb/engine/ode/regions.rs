//! Locate remaining headroom using the existing certified price routines.
//! Reprice a physical partition against one unchanged law. All quantities
//! here are conditional on that law, fixed assay, cohort and domain.
use super::{
    domain, enclosed, rounding_supported, verify, Batch, CoverRequest, OdeOptions, OdeWork,
    RegionalModel, Theta, Weights, I,
};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeSet;

type Cell = Vec<(f64, f64)>;

/// A physical region. The local upper is in units of total log likelihood.
/// It bounds gain for a competitor supported *entirely* in this region.
/// It is not the gain from adding a point or a share of the global gap.
#[derive(Clone, Debug)]
pub struct OdeGainRegion {
    pub bounds: Vec<(f64, f64)>,
    pub parent: Option<usize>,
    pub children: Option<[usize; 2]>,
    /// Independent price converted to an upper on gain. Missing is open.
    pub fresh_upper: Option<f64>,
    /// Includes the best inherited upper from all ancestors.
    pub upper: Option<f64>,
    /// A feasible location to check, when the inner search suggested one.
    pub proposal: Option<Vec<f64>>,
    pub work: OdeWork,
}

/// A split tightens a maximum across the whole frontier. It can reduce a
/// local bound without changing the global one. Compare the endpoints
/// only when both are finite. They measure resolution, not achieved gain.
#[derive(Clone, Copy, Debug)]
pub struct OdeGainSplit {
    pub children: [usize; 2],
    pub local_before: Option<f64>,
    pub local_after: Option<f64>,
    pub global_before: Option<f64>,
    pub global_after: Option<f64>,
}

/// Independent verification of a single physical point. A positive lower
/// gain is constructive for the reported mass and the unchanged law.
#[derive(Clone, Debug)]
pub struct OdeGainProbe {
    /// Log of the mean kernel-to-marginal ratio. Positive implies ascent.
    pub log_mean_ratio: (f64, f64),
    /// Fraction given to the point. Scale *all* old weights by 1-mass.
    pub mass: f64,
    pub gain: (f64, f64),
    pub steps: usize,
}

/// Inspect the possible location of a better mixture without changing a fit.
///
/// A fresh diagnostic uses lower endpoints of the fitted patient log
/// marginals for the reference. This need not be the best dual used by
/// the optimizer. The per-region budgets apply to the root and again
/// to each child. A map with s splits therefore calls the cover 1+2s
/// times. No scores, proofs or stopping criteria of the fit are changed.
/// Keep the map private. It retains patient-specific enclosures.
pub struct OdeGainMap<'a> {
    model: &'a RegionalModel,
    log_q: Vec<I>,
    dual: Vec<f64>,
    goal: f64,
    options: OdeOptions,
    enclosed: bool,
    sites: Vec<Vec<f64>>,
    baseline: (f64, f64),
    baseline_steps: usize,
    regions: Vec<OdeGainRegion>,
}

fn finite(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}
fn cap(x: Option<f64>) -> f64 {
    x.unwrap_or(f64::INFINITY)
}
fn contains(bounds: &[(f64, f64)], x: &[f64]) -> bool {
    x.len() == bounds.len() && x.iter().zip(bounds).all(|(z, &(a, b))| a <= *z && *z <= b)
}
fn global(old: impl Iterator<Item = f64>) -> Option<f64> {
    finite(old.fold(f64::NEG_INFINITY, f64::max))
}

impl<'a> OdeGainMap<'a> {
    /// Evaluate the supplied distribution once, then price the root.
    /// The tolerance affects the inner stopping rule only.
    pub fn new(
        model: &'a RegionalModel,
        theta: &Theta,
        weights: &Weights,
        options: OdeOptions,
    ) -> Result<Self> {
        options.check()?;
        ensure!(options.max_boxes > 0, "a regional diagnostic needs a cover");
        let bounds = domain(model, theta)?;
        let (batch, log_q) = Batch::with_marginals(model, theta, weights)?;
        let dual = log_q.iter().copied().map(I::lower).collect();
        let n = I::point(log_q.len() as f64);
        let goal = n.ln() + I::point(options.tolerance) / n;
        ensure!(goal.is_valid(), "invalid regional target");
        let law = batch.reference();
        let mut map = Self {
            model,
            dual,
            log_q,
            goal: goal.lower(),
            options,
            enclosed: law.enclosed,
            sites: batch.atoms.iter().map(|a| a.point.clone()).collect(),
            baseline: law.ll,
            baseline_steps: law.steps,
            regions: vec![],
        };
        let root = map.price(bounds, None)?;
        ensure!(
            cap(root.upper) >= 0.,
            "regional bound excludes its own population"
        );
        map.regions.push(root);
        Ok(map)
    }

    pub fn baseline(&self) -> (f64, f64) {
        self.baseline
    }
    pub fn baseline_work(&self) -> (usize, usize) {
        (self.sites.len(), self.baseline_steps)
    }
    /// Stable zero-based indices. Region zero is always the root.
    pub fn regions(&self) -> &[OdeGainRegion] {
        &self.regions
    }
    pub fn leaves(&self) -> impl Iterator<Item = (usize, &OdeGainRegion)> {
        self.regions
            .iter()
            .enumerate()
            .filter(|(_, r)| r.children.is_none())
    }
    /// Maximum over all current leaves, or None if any is unbounded.
    pub fn gain_upper(&self) -> Option<f64> {
        global(self.leaves().map(|(_, r)| cap(r.upper)))
    }

    fn price(&self, bounds: Cell, parent: Option<usize>) -> Result<OdeGainRegion> {
        let req = CoverRequest {
            model: self.model,
            dual: &self.dual,
            goal: self.goal,
            enclosed: self.enclosed,
            options: self.options,
        };
        let mut sites = self
            .sites
            .iter()
            .filter(|x| contains(&bounds, x))
            .take(self.options.max_patches.min(65_536))
            .cloned()
            .collect::<Vec<_>>();
        if sites.is_empty() {
            sites.push(bounds.iter().map(|(a, b)| a.midpoint(*b)).collect());
        }
        let result = req.price(&bounds, &sites, req.prepare(&bounds)?)?;
        let n = I::point(self.log_q.len() as f64);
        let fresh_upper = result.maximum.and_then(|m| {
            let u = n * (I::point(m) - n.ln());
            u.is_valid().then_some(u.upper())
        });
        let inherited = parent.and_then(|i| self.regions[i].upper);
        let upper = finite(cap(inherited).min(cap(fresh_upper)));
        let proposal = result.proposal.filter(|x| contains(&bounds, x));
        Ok(OdeGainRegion {
            bounds,
            parent,
            children: None,
            fresh_upper,
            upper,
            proposal,
            work: result.work,
        })
    }

    /// Split one live region in physical coordinates. Both closed children
    /// contain the cut. The parent stays live until both calls succeed.
    pub fn split(&mut self, leaf: usize, axis: usize, at: f64) -> Result<OdeGainSplit> {
        ensure!(rounding_supported(), "invalid arithmetic environment");
        let parent = self.regions.get(leaf).context("unknown region")?;
        ensure!(parent.children.is_none(), "region was already split");
        let &(lo, hi) = parent.bounds.get(axis).context("invalid parameter index")?;
        ensure!(lo < at && at < hi, "cut must be strictly interior");
        let (mut l, mut r) = (parent.bounds.clone(), parent.bounds.clone());
        l[axis].1 = at;
        r[axis].0 = at;
        let left = self.price(l, Some(leaf))?;
        let right = self.price(r, Some(leaf))?;
        let local_after = finite(cap(left.upper).max(cap(right.upper)));
        let global_after = global(self.leaves().map(|(i, r)| {
            if i == leaf {
                cap(local_after)
            } else {
                cap(r.upper)
            }
        }));
        ensure!(
            cap(global_after) >= 0.,
            "partition excludes its own population"
        );
        let children = [self.regions.len(), self.regions.len() + 1];
        let split = OdeGainSplit {
            children,
            local_before: parent.upper,
            local_after,
            global_before: self.gain_upper(),
            global_after,
        };
        self.regions[leaf].children = Some(children);
        self.regions.extend([left, right]);
        Ok(split)
    }

    /// Necessary total mass in a union of current leaves for any population
    /// gaining at least `target` log units. This is *not* newly added mass.
    /// Assign cut-face atoms to either containing leaf, once. Both choices
    /// obey the limits. None rules out the target even on the full domain.
    /// A returned interval need not be attainable.
    pub fn mass_range(&self, leaves: &[usize], target: f64) -> Result<Option<(f64, f64)>> {
        ensure!(rounding_supported(), "invalid arithmetic environment");
        ensure!(target.is_finite() && target >= 0., "invalid target gain");
        let ids = leaves.iter().copied().collect::<BTreeSet<_>>();
        ensure!(
            ids.len() == leaves.len()
                && ids
                    .iter()
                    .all(|i| self.regions.get(*i).is_some_and(|r| r.children.is_none())),
            "invalid or duplicate leaf"
        );
        let (mut inside, mut outside) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (i, r) in self.leaves() {
            if ids.contains(&i) {
                inside = inside.max(cap(r.upper));
            } else {
                outside = outside.max(cap(r.upper));
            }
        }
        let n = self.log_q.len();
        if target > inside.max(outside) {
            return Ok(None);
        }
        let lo = minimum_mass(n, inside, outside, target);
        let hi = (I::point(1.) - I::point(minimum_mass(n, outside, inside, target)))
            .upper()
            .min(1.);
        ensure!(lo <= hi, "inconsistent regional mass bounds");
        Ok(Some((lo, hi)))
    }

    /// Check a real point independently of the optimistic regional prices.
    /// A zero returned mass means no positive lower gain was demonstrated
    /// by this line search. The point may still help after reweighting.
    pub fn probe(&self, x: &[f64]) -> Result<OdeGainProbe> {
        ensure!(
            rounding_supported() && contains(&self.regions[0].bounds, x),
            "invalid arithmetic or point outside the domain"
        );
        let point = enclosed::replay(self.model, x)?;
        ensure!(
            point.logs.len() == self.log_q.len(),
            "incomplete trial point"
        );
        let ratios = point
            .logs
            .iter()
            .zip(&self.log_q)
            .map(|(&l, &q)| l - q)
            .collect::<Vec<_>>();
        trial(&ratios, point.steps)
    }
}

// Divide by the larger exponential first to avoid overflow. Both caps
// are upper bounds. The quotient is nonincreasing in each one in this case.
fn minimum_mass(n: usize, inside: f64, outside: f64, target: f64) -> f64 {
    if outside >= target {
        return 0.;
    }
    if outside == f64::NEG_INFINITY {
        return 1.;
    }
    if !inside.is_finite() {
        return 0.;
    }
    let rel = |u| ((I::point(u) - I::point(inside)) / I::point(n as f64)).exp();
    let out = rel(outside);
    let numerator = rel(target) - out;
    let denominator = I::point(1.) - out;
    if !numerator.is_valid() || !denominator.is_valid() || denominator.lower() <= 0. {
        return 0.;
    }
    let bound = numerator / denominator;
    if bound.is_valid() {
        bound.lower().clamp(0., 1.)
    } else {
        0.
    }
}

fn trial(ratios: &[I], steps: usize) -> Result<OdeGainProbe> {
    let price = verify::log_sum_exp(ratios).context("unresolved point price")?
        - I::point(ratios.len() as f64).ln();
    ensure!(price.is_valid(), "invalid mean price");
    let mut best = OdeGainProbe {
        log_mean_ratio: (price.lower(), price.upper()),
        mass: 0.,
        gain: (0., 0.),
        steps,
    };
    if price.upper() <= 0. {
        return Ok(best);
    }
    // Optimise a pointwise lower envelope on the line. The bisection
    // uses ordinary arithmetic to choose a mass, never for a proof.
    let mut lo = 0.;
    let mut hi = 1.;
    for _ in 0..52 {
        let a = 0.5 * (lo + hi);
        let score = ratios
            .iter()
            .map(|r| {
                let z = r.lower();
                if z >= 0. {
                    let b = -(-z).exp_m1();
                    b / (1. - (1. - a) * b)
                } else {
                    let b = z.exp_m1();
                    b / (1. + a * b)
                }
            })
            .sum::<f64>();
        if score > 0. {
            lo = a;
        } else {
            hi = a;
        }
    }
    for a in [0.5 * (lo + hi), 1.] {
        let g = if a == 1. {
            verify::sum(ratios.to_vec())
        } else {
            let keep = (I::point(1.) - I::point(a)).ln();
            let add = I::point(a).ln();
            let Some(v) = ratios
                .iter()
                .map(|r| verify::log_sum_exp(&[keep, add + *r]))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            verify::sum(v)
        };
        if g.is_valid() && g.lower() > best.gain.0 {
            best.mass = a;
            best.gain = (g.lower(), g.upper());
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_prices_can_have_different_best_gains() -> Result<()> {
        let run = |x: &[f64]| trial(&x.iter().map(|&z| I::point(z).ln()).collect::<Vec<_>>(), 0);
        let a = run(&[3.5, 0.5])?;
        let b = run(&[2., 2.])?;
        for p in [&a, &b] {
            assert!(p.log_mean_ratio.0 <= 2_f64.ln() && p.log_mean_ratio.1 >= 2_f64.ln());
        }
        // (1+2.5a)(1-.5a) is maximized at a=.8, with product 1.8.
        assert!((a.mass - 0.8).abs() < 1e-12 && (a.gain.0 - 1.8_f64.ln()).abs() < 1e-11);
        assert!(b.mass > 0.99999 && b.gain.0 > 2_f64.ln());
        Ok(())
    }

    #[test]
    fn missing_price_never_proves_a_positive_fraction() {
        for n in [1, 2, 100] {
            assert_eq!(minimum_mass(n, f64::INFINITY, 0., 0.1), 0.);
            assert_eq!(minimum_mass(n, 0.1, f64::INFINITY, 0.1), 0.);
            assert_eq!(minimum_mass(n, 0.1, f64::NEG_INFINITY, 0.1), 1.);
            assert_eq!(minimum_mass(n, 1e15, 0., 0.1), 0.);
        }
    }

    #[test]
    fn mass_needed_is_no_larger_than_constructed_mass() {
        for n in [1, 2, 250] {
            for inside in [1e-9, 1., 10., 100.] {
                for outside in [-10., 0., 0.1] {
                    for b in [0.125, 0.5, 0.8125, 1.] {
                        let nf = n as f64;
                        let target =
                            nf * (b * (inside / nf).exp() + (1. - b) * (outside / nf).exp()).ln();
                        if target > outside && target <= inside {
                            let delta = target - 1e-12 * nf;
                            assert!(minimum_mass(n, inside, outside, delta) <= b + 1e-13);
                        }
                    }
                }
            }
        }
    }
}
