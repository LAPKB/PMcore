//! Assign optional computational effort from projected likelihoods.
//! These are only priorities. All selected inequalities apply on the
//! original complete shape slab, including sites missed by the probes.
use super::super::Convolution;
use super::{OdeProjection, Shapes, Slab, Theta};

pub(super) struct Guides {
    pub scores: Vec<f64>,
    pub limits: Convolution,
    centers: Vec<f64>,
    trials: Vec<(f64, Vec<f64>)>,
    locations: Vec<f64>,
    width: Option<f64>,
}

fn proximity(s: Slab, x: f64, nominal: Option<f64>) -> f64 {
    if !x.is_finite() {
        return 0.;
    }
    let (lo, hi) = (s.bounds.0.ln(), s.bounds.1.ln());
    let d = (lo - x).max(x - hi).max(0.);
    if d == 0. {
        1.
    } else {
        (1. - d / nominal.unwrap_or(hi - lo)).clamp(0., 1.)
    }
}

impl Guides {
    pub fn new(shapes: &Shapes, p: &OdeProjection, guides: &Theta, limits: Convolution) -> Self {
        let scores = vec![f64::NEG_INFINITY; p.model.subject_count()];
        let centers = vec![f64::NAN; scores.len()];
        let mut result = Self {
            scores,
            centers,
            trials: vec![],
            locations: vec![],
            width: None,
            limits,
        };
        let Some(k) = shapes.map.paired else {
            return result;
        };
        for row in guides.matrix().row_iter() {
            let x = row.iter().copied().collect::<Vec<_>>();
            let Ok(site) = shapes.map.forward(&x) else {
                continue;
            };
            let Ok((values, _)) = p.model.ode_values(&x) else {
                continue;
            };
            let coord = site[k].ln();
            if limits.linked && coord.is_finite() {
                result.locations.push(site[k]);
            }
            for (i, v) in values.iter().enumerate() {
                if v.is_valid() && v.midpoint() > result.scores[i] {
                    result.scores[i] = v.midpoint();
                    result.centers[i] = coord;
                }
            }
            if limits.pair > 0 && result.trials.len() < 256 {
                result
                    .trials
                    .push((coord, values.into_iter().map(|v| v.midpoint()).collect()));
            }
        }
        result
    }

    pub fn adapt(&mut self, slabs: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
        if let (Some(&(a, _)), Some(&(_, b))) = (slabs.first(), slabs.last()) {
            let width = (b.ln() - a.ln()) / slabs.len() as f64;
            // Refining an occupied slab must not simultaneously discard
            // the nuisance budget just outside its new narrower face.
            self.width = (width > 0. && width.is_finite()).then_some(width);
        }
        super::adaptive::repartition(slabs, &self.locations)
    }

    pub fn individual(&self, slab: Slab) -> Vec<usize> {
        self.centers
            .iter()
            .map(|&x| {
                (proximity(slab, x, self.width) * self.limits.individual as f64).round() as usize
            })
            .collect()
    }

    /// Conditional price tables have a fixed storage budget. Retain
    /// the subjects whose local convolution was paid for first, then
    /// peers whose best retained sites are nearest this shape slab.
    /// This ranking affects only the strength of the optional bound.
    pub fn members(&self, slab: Slab, budgets: &[usize], limit: usize) -> Vec<usize> {
        let mut indices = (0..budgets.len()).collect::<Vec<_>>();
        let (l, h) = (slab.bounds.0.ln(), slab.bounds.1.ln());
        let distance = |j: usize| {
            let x = self.centers[j];
            if x.is_finite() {
                (l - x).max(x - h).max(0.)
            } else {
                f64::INFINITY
            }
        };
        indices.sort_by(|&i, &j| {
            budgets[j]
                .cmp(&budgets[i])
                .then_with(|| distance(i).total_cmp(&distance(j)))
        });
        indices.truncate(limit);
        indices
    }

    // Favor pairs with substantial retained likelihood at the same
    // site and a modest existing separation cost. Each proof calls
    // two independent convolutions, one per shifted trajectory.
    pub fn pairs(&self, slab: Slab, existing: &[Vec<f64>]) -> Vec<(usize, usize, usize)> {
        if self.limits.pair == 0 {
            return vec![];
        }
        let n = self.scores.len();
        let mut order = vec![];
        for (i, row) in existing.iter().enumerate() {
            for (j, &cost) in row.iter().take(i).enumerate() {
                let mut score = 0_f64;
                for (coord, logs) in &self.trials {
                    let nearby = proximity(slab, *coord, self.width);
                    if nearby <= 0. {
                        continue;
                    }
                    let loss = (self.scores[i] - logs[i]) + (self.scores[j] - logs[j]);
                    if !loss.is_finite() {
                        continue;
                    }
                    let w = nearby * (-0.5 * loss.max(0.) - 0.125 * (cost - 4.).max(0.)).exp();
                    score = score.max(w);
                }
                if score > 0.1 {
                    order.push((i, j, score));
                }
            }
        }
        order.sort_by(|x, y| y.2.total_cmp(&x.2));
        order
            .into_iter()
            .take(2 * n)
            .map(|(i, j, w)| {
                let amount = (self.limits.pair as f64 * w.sqrt()).round() as usize;
                (i, j, amount.clamp(1, self.limits.pair))
            })
            .collect()
    }
}
