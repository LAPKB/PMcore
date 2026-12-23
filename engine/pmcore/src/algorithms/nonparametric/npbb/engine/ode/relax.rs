//! Closed-output relaxation of a fixed-assay problem. Only the retained
//! response needs ODE boxes. The omitted parameters can still be shared
//! by all patients via a finite partition of one original coordinate.
//! A small gap on the subsystem is never a full-model certificate.
mod pair;
mod reference;
mod regions;
mod rounds;
use super::super::{kernel::log_sum, weights};
use super::{domain, tree, verify, OdeOptions, RegionalModel, Theta, I};
use anyhow::{ensure, Context, Result};
use faer::Mat;
pub(super) use pair::Conflict;
use pharmsol::regions::OdeProjection;

impl tree::ProjectedPrice for Conflict {
    fn cap(&self, weights: &[f64]) -> Option<f64> {
        Conflict::cap(self, weights)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ProjectOptions {
    /// Budget for each projected box search. Tolerance governs how
    /// accurately to price a trial dual on the relaxation.
    pub pricing: OdeOptions,
    /// Number of closed intervals of a shared, omitted parameter.
    pub bins: usize,
    /// Additional attempts to improve the dual from returned anchors.
    pub refinements: usize,
    /// Optional joint restrictions on the omitted log losses.
    pub pairs: bool,
    /// Add exploratory locations before selecting a common reference.
    pub search: bool,
    /// Limit on preliminary subdivisions of the retained parameters.
    pub slices: usize,
}
impl Default for ProjectOptions {
    fn default() -> Self {
        Self {
            pricing: OdeOptions {
                tolerance: 0.1,
                ..Default::default()
            },
            bins: 4,
            refinements: 1,
            pairs: true,
            search: true,
            slices: 1,
        }
    }
}
/// Upper bound over all well-defined laws on the full supplied domain.
/// Every component is obtained afresh from the original equations.
/// This result says nothing about the feasibility of discarded dynamics.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectBound {
    pub upper: f64,
    /// Best bound from any single round, before combining the direct
    /// or reciprocal references of completed rounds.
    /// The sampled objective, pricing excess, tail and worst-bin
    /// diagnostics all describe this single round.
    pub single_round_upper: f64,
    pub assay_upper: f64,
    /// Physical index selected by an untrusted trial partition.
    pub split: Option<usize>,
    pub cells: usize,
    /// Retained boxes screened separately for conditional gains.
    pub screenings: usize,
    /// Number of individual gains needing an outside-box correction,
    /// counted across all priced cells.
    pub tail_terms: usize,
    /// Attempted shifted pair proofs across all shape slabs.
    pub shifted_pairs: usize,
    /// Attempts improving at least one of the three whole-slab
    /// inequalities, before the baseline bins are considered.
    pub improved_pairs: usize,
    /// Nuisance table comparisons improving at least one existing
    /// inequality before the narrower baseline bins are considered.
    pub linked_pairs: usize,
    /// Compressed conditional loss rows across all anchors and shape
    /// slabs, before reusing them in individual omitted bins.
    pub linked_rows: usize,
    /// Increase in the selected round's bound from restoring those terms,
    /// in total log likelihood units. Diagnostic only.
    pub tail_excess: Option<f64>,
    pub slices: usize,
    pub rounds: usize,
    /// Number of positive unweighted input pair bounds. Some are
    /// already absorbed by the individual losses or unused by a screen.
    pub pair_constraints: usize,
    pub trials: usize,
    /// Sampled objective of the reference giving the best verified
    /// upper. Diagnostic only: this value has no bound semantics.
    pub trial_objective: Option<f64>,
    /// Value at the first finite reference before any continuous cover.
    /// Diagnostic only, including when a budget cannot verify any price.
    pub initial_trial: Option<f64>,
    /// Numerical difference of the best single round and its sampled
    /// objective. Diagnostic only. Neither endpoint here is a feasible
    /// full-model likelihood, so this is not an optimality gap.
    pub pricing_excess: Option<f64>,
    /// Remaining coarse shapes in the worst bin of the selected round.
    pub worst_open: Option<usize>,
    /// Supremum search outcome for that bin.
    pub worst_status: Option<super::OdeStop>,
    pub patches: usize,
    pub boxes: usize,
    /// Number of complete rounds in which at least one subdomain
    /// had no finite bound. Such rounds cannot supply an upper.
    pub incomplete: usize,
}
#[derive(Clone, Copy, Default)]
struct Convolution {
    individual: usize,
    local_boxes: usize,
    pair: usize,
    linked: bool,
}
#[derive(Clone)]
struct Trial {
    x: Vec<f64>,
    ll: Vec<f64>,
    in_cell: Vec<bool>,
}

fn ranges(a: f64, b: f64, m: usize) -> Vec<(f64, f64)> {
    let mut last = a;
    let mut r = vec![];
    for i in 1..=m {
        let y = if i == m {
            b
        } else {
            (a + (b - a) * ((i as f64) / (m as f64))).clamp(last, b)
        };
        if y > last {
            r.push((last, y));
        }
        last = y;
    }
    r
}
fn envelopes(
    model: &RegionalModel,
    base: &OdeProjection,
    box_: &[(f64, f64)],
    m: usize,
) -> Result<(Option<usize>, Vec<Vec<f64>>)> {
    let mut axis = None;
    let mut best = 0.;
    let mut selected = vec![base.order_gain.clone()];
    if m < 2 {
        return Ok((axis, selected));
    }
    let mut region = box_.to_vec();
    for (j, &(a, b)) in box_.iter().enumerate() {
        if base.parameters.contains(&j) {
            continue;
        }
        let mut offsets = vec![];
        for bounds in ranges(a, b, m) {
            region[j] = bounds;
            let part = model.ode_ordered_projection(&base.outputs, &region)?;
            let costs = part
                .order_gain
                .iter()
                .zip(&base.order_gain)
                .map(|(&x, &y)| x.max(y))
                .collect::<Vec<_>>();
            offsets.push(costs);
        }
        region[j] = (a, b);
        let score = offsets
            .iter()
            .map(|z| {
                z.iter()
                    .zip(&base.order_gain)
                    .map(|(x, y)| (x - y).min(20.))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / offsets.len() as f64;
        if score > best {
            best = score;
            axis = Some(j);
            selected = offsets;
        }
    }
    Ok((axis, selected))
}

/// Bound the original full population objective via a projected model.
/// `guides` is a grid or a fitted support in projected parameter order.
/// Its finite correction is used solely to select a dual reference. All
/// price bounds cover the continuous projected domain, including the
/// faces. If no completed round gives a finite upper, the assay ceiling
/// remains valid. Errors constructing the model or reference propagate.
pub fn bound_ode_projection(
    model: &RegionalModel,
    box_: &[(f64, f64)],
    keep: &[usize],
    guides: &Theta,
    cfg: ProjectOptions,
) -> Result<ProjectBound> {
    bound(model, box_, keep, guides, cfg, None)
}

impl ProjectOptions {
    /// Partition a paired shape of the retained equations into closed
    /// slabs. Recompute the omitted-response restrictions in each slab
    /// after proving that a compensating transformation of parameters
    /// and hidden states preserves every omitted output. The reference
    /// and the mixing law remain common to the entire cover.
    ///
    /// This opt-in path requires automatic coordinates and an extensible
    /// paired scaling. Use [bound_ode_projection] for the physical partition.
    pub fn bound_scaled_projection(
        self,
        model: &RegionalModel,
        box_: &[(f64, f64)],
        keep: &[usize],
        guides: &Theta,
    ) -> Result<ProjectBound> {
        ensure!(
            self.pricing.coordinates == super::OdeCoordinates::Automatic,
            "paired projection requires automatic scaling"
        );
        bound(
            model,
            box_,
            keep,
            guides,
            self,
            Some(Convolution::default()),
        )
    }

    /// As [Self::bound_scaled_projection], with a signed convolution
    /// bound on omitted inhibitory cascades. Each subject can receive
    /// up to `splits` additional subdivisions per slab, prioritizing
    /// slabs close to a favorable retained guide. Other slabs still
    /// receive the full projected cover and all ordinary restrictions.
    pub fn bound_convolution_projection(
        self,
        model: &RegionalModel,
        box_: &[(f64, f64)],
        keep: &[usize],
        guides: &Theta,
        splits: usize,
    ) -> Result<ProjectBound> {
        ensure!(
            self.pricing.coordinates == super::OdeCoordinates::Automatic,
            "paired projection requires automatic scaling"
        );
        ensure!((1..=65_535).contains(&splits), "invalid convolution budget");
        bound(
            model,
            box_,
            keep,
            guides,
            self,
            Some(Convolution {
                individual: splits,
                ..Default::default()
            }),
        )
    }

    /// Compute each signed convolution over a retained neighborhood.
    /// Up to `screens` boxes per slab bound retained likelihoods outside
    /// those neighborhoods. Their price contribution is always restored
    /// before the common dual is evaluated.
    pub fn bound_local_convolution_projection(
        self,
        model: &RegionalModel,
        box_: &[(f64, f64)],
        keep: &[usize],
        guides: &Theta,
        splits: usize,
        screens: usize,
    ) -> Result<ProjectBound> {
        ensure!(
            self.pricing.coordinates == super::OdeCoordinates::Automatic,
            "paired projection requires automatic scaling"
        );
        ensure!(
            (1..=65_535).contains(&splits) && (1..=65_535).contains(&screens),
            "invalid local projection budget"
        );
        bound(
            model,
            box_,
            keep,
            guides,
            self,
            Some(Convolution {
                individual: splits,
                local_boxes: screens,
                pair: 0,
                linked: false,
            }),
        )
    }

    /// Compute additional pair inequalities at a common site by
    /// shifting both measurement vectors before bounding their
    /// residual trajectories. The two subdivision budgets are for
    /// individual and shifted trajectories respectively. Set screens
    /// to zero to disable retained localization.
    pub fn bound_shifted_projection(
        self,
        model: &RegionalModel,
        box_: &[(f64, f64)],
        keep: &[usize],
        guides: &Theta,
        splits: (usize, usize),
        screens: usize,
    ) -> Result<ProjectBound> {
        ensure!(
            self.pairs && self.pricing.coordinates == super::OdeCoordinates::Automatic,
            "shifted projection requires pair restrictions and automatic scaling"
        );
        let (individual, pair) = splits;
        ensure!(
            (1..=65_535).contains(&individual) && (1..=65_535).contains(&pair) && screens <= 65_535,
            "invalid shifted projection budget"
        );
        bound(
            model,
            box_,
            keep,
            guides,
            self,
            Some(Convolution {
                individual,
                pair,
                local_boxes: screens,
                linked: false,
            }),
        )
    }

    /// Reuse the individual convolution leaves to compare each pair
    /// at a shared turnover and compatible inhibition odds. Also
    /// require the participating peers to match one common anchor
    /// mark, including a common baseline when proved. Local tables
    /// apply on intersecting neighborhoods. The full omitted
    /// contribution outside each used neighborhood is restored. The
    /// second subdivision limit optionally adds shifted pair proofs.
    pub fn bound_linked_projection(
        self,
        model: &RegionalModel,
        box_: &[(f64, f64)],
        keep: &[usize],
        guides: &Theta,
        splits: (usize, usize),
        screens: usize,
    ) -> Result<ProjectBound> {
        ensure!(
            self.pairs && self.pricing.coordinates == super::OdeCoordinates::Automatic,
            "linked projection requires pair restrictions and automatic scaling"
        );
        let (individual, pair) = splits;
        ensure!(
            (1..=65_535).contains(&individual) && pair <= 65_535 && screens <= 65_535,
            "invalid linked projection budget"
        );
        bound(
            model,
            box_,
            keep,
            guides,
            self,
            Some(Convolution {
                individual,
                pair,
                local_boxes: screens,
                linked: true,
            }),
        )
    }
}

fn bound(
    model: &RegionalModel,
    box_: &[(f64, f64)],
    keep: &[usize],
    guides: &Theta,
    cfg: ProjectOptions,
    convolution: Option<Convolution>,
) -> Result<ProjectBound> {
    let scaled = convolution.is_some();
    cfg.pricing.check()?;
    ensure!(
        cfg.pricing.max_patches > 0
            && cfg.bins > 0
            && cfg.bins <= 256
            && cfg.refinements <= 64
            && (1..=64).contains(&cfg.slices)
            && cfg.slices * cfg.bins <= 1024,
        "invalid projected search settings"
    );
    ensure!(
        box_.len() == model.parameters().len()
            && box_.iter().all(|&(a, b)| a < b && (b - a).is_finite()),
        "invalid full ODE domain"
    );
    let projection = model.ode_ordered_projection(keep, box_)?;
    let m = &projection.model;
    let cell = domain(m, guides)?;
    ensure!(
        projection
            .parameters
            .iter()
            .map(|&j| box_[j])
            .eq(cell.iter().copied()),
        "projected parameter domain mismatch"
    );
    let regions::Partition {
        axis: split,
        cells,
        offsets,
        caps: conflicts,
        tails,
        screenings,
        shifted_pairs,
        improved_pairs,
        linked_pairs,
        linked_rows,
        slabs,
        pairs: pair_constraints,
        slices,
    } = regions::plan(
        model,
        &projection,
        box_,
        cfg,
        scaled,
        convolution
            .filter(|c| c.individual > 0)
            .map(|c| (guides, c)),
    )?;
    let n = I::point(model.subject_count() as f64);
    let goal = n.ln() + I::point(cfg.pricing.tolerance) / n;
    ensure!(goal.is_valid(), "invalid projected goal");
    let peak = verify::sum(projection.omitted.clone());
    ensure!(peak.is_valid(), "invalid omitted peak");
    let assay_upper = model.ode_projection(&[])?.lift(0.)?;
    let mut report = ProjectBound {
        upper: assay_upper,
        single_round_upper: assay_upper,
        assay_upper,
        split,
        cells: offsets.len(),
        screenings,
        tail_terms: tails.iter().map(Vec::len).sum(),
        shifted_pairs,
        improved_pairs,
        linked_pairs,
        linked_rows,
        tail_excess: None,
        slices,
        rounds: 0,
        pair_constraints,
        trials: 0,
        trial_objective: None,
        initial_trial: None,
        pricing_excess: None,
        worst_status: None,
        worst_open: None,
        patches: 0,
        boxes: 0,
        incomplete: 0,
    };
    let mut trials = vec![];
    let evaluate = |x: Vec<f64>| -> Result<Trial> {
        let v = m.ode_values(&x)?.0;
        ensure!(
            v.len() == model.subject_count() && v.iter().all(|z| z.is_valid()),
            "invalid projection replay"
        );
        let in_cell = cells
            .iter()
            .zip(&slabs)
            .map(|(region, slab)| {
                x.iter().zip(region).all(|(&u, &(l, h))| l <= u && u <= h)
                    && slab.is_none_or(|s| s.contains(&x))
            })
            .collect::<Vec<_>>();
        ensure!(
            in_cell.iter().any(|&v| v),
            "proposal outside projected cover"
        );
        Ok(Trial {
            x,
            in_cell,
            ll: v.iter().map(|r| r.midpoint()).collect(),
        })
    };
    for row in guides.matrix().row_iter() {
        trials.push(evaluate(row.iter().copied().collect())?);
    }
    ensure!(!trials.is_empty(), "empty projection dictionary");
    // Reconcile the finite guide with nearby continuous maxima.
    // These trials only influence the choice of reference and anchors.
    if cfg.search
        && m.subject_count() <= 64
        && cell.len() <= 4
        && offsets.len() <= 32 * slices
        && offsets.len() <= 256
        && conflicts.iter().any(Option::is_some)
        && trials.len() <= 128
        && m.ode_bands(&cell).ok().flatten().is_some()
    {
        for pass in 0..2 {
            let Ok(a) = reference::dual(&trials, &offsets, &conflicts) else {
                break;
            };
            let tasks = reference::starts(&trials, &offsets, &conflicts, &a.s, pass == 0);
            let before = trials.len();
            for y in super::fit::projected_trials(m, &cell, tasks) {
                if !trials.iter().any(|t| {
                    t.x.iter()
                        .zip(&y)
                        .zip(&cell)
                        .all(|((&l, &r), &(a, b))| (l - r).abs() <= 1e-6 * (b - a))
                }) {
                    if let Ok(t) = evaluate(y) {
                        trials.push(t);
                    }
                }
            }
            if trials.len() == before {
                break;
            }
        }
        if scaled && slices > 1 {
            if let Ok(a) = reference::dual(&trials, &offsets, &conflicts) {
                for y in reference::proposals(m, &cell, &trials, &a.s, &slabs, &offsets, &conflicts)
                {
                    if !trials.iter().any(|t| t.x == y) {
                        if let Ok(t) = evaluate(y) {
                            trials.push(t);
                        }
                    }
                }
            }
        }
    }
    let combine = convolution.is_some_and(|c| c.linked) && cfg.refinements > 0;
    let mut prices = vec![];
    let mut references = vec![];
    let mut restored = vec![];
    for r in 0..=cfg.refinements {
        let reference::Reference { mut s, mut anchors } =
            reference::dual(&trials, &offsets, &conflicts).context("projected trial mass solve")?;
        reference::normalize(&trials, &offsets, &conflicts, &mut s);
        if combine
            && cfg.search
            && m.subject_count() <= 64
            && cell.len() <= 4
            && offsets.len() <= 256
            && trials.len() <= 256
        {
            let before = trials.len();
            for y in reference::coupled(m, &cell, &trials, &s, &slabs, &offsets, &conflicts) {
                if !trials.iter().any(|t| t.x == y) {
                    if let Ok(t) = evaluate(y) {
                        trials.push(t);
                    }
                }
            }
            if trials.len() > before {
                if let Ok(next) = reference::dual(&trials, &offsets, &conflicts) {
                    s = next.s;
                    anchors = next.anchors;
                    reference::normalize(&trials, &offsets, &conflicts, &mut s);
                } else {
                    trials.truncate(before);
                }
            }
        }
        if r == 0 {
            let t = peak.midpoint() + s.iter().sum::<f64>();
            report.initial_trial = t.is_finite().then_some(t);
        }
        let mut maximum = f64::NEG_INFINITY;
        let mut raw_maximum = f64::NEG_INFINITY;
        let mut worst = (None, None);
        let mut extra = vec![];
        let mut row = vec![];
        let mut log_prices = vec![];
        for (((((off, starts), cap), subdomain), slab), correction) in offsets
            .iter()
            .zip(anchors)
            .zip(&conflicts)
            .zip(&cells)
            .zip(&slabs)
            .zip(&tails)
        {
            let q = s
                .iter()
                .zip(off)
                .map(|(&a, &g)| I::point(a) + I::point(g))
                .collect::<Vec<_>>();
            ensure!(
                q.iter().all(|v| v.is_valid()),
                "projected reference overflow"
            );
            let q = q.iter().map(|v| v.lower()).collect::<Vec<_>>();
            let cap = cap.as_ref().map(|c| c as &dyn tree::ProjectedPrice);
            let outcome = if let Some(s) = slab {
                tree::shape_slab(
                    m,
                    subdomain,
                    &starts,
                    &q,
                    goal.lower(),
                    cfg.pricing,
                    (s.map, s.bounds, cap),
                )?
            } else {
                tree::coupled(m, subdomain, &starts, &q, goal.lower(), cfg.pricing, cap)?
            };
            report.boxes += outcome.work.boxes;
            report.patches += outcome.work.patches;
            let price = outcome.maximum.unwrap_or(f64::INFINITY);
            raw_maximum = raw_maximum.max(price);
            let price = regions::local::Tail::restore(correction, price, &s);
            if combine {
                if let Some(h) = verify::from_maximum(price, &s) {
                    let u = peak + I::point(h);
                    if u.is_valid() {
                        row.push(u.upper());
                        log_prices.push(price);
                    }
                }
            }
            if price > maximum {
                maximum = price;
                worst = (Some(outcome.stop), Some(outcome.work.open));
            }
            if let Some(y) = outcome.proposal {
                if r < cfg.refinements && !extra.contains(&y) && !trials.iter().any(|a| a.x == y) {
                    extra.push(y);
                }
            }
        }
        report.rounds += 1;
        if combine && row.len() == offsets.len() {
            prices.push(row);
            references.push(s.clone());
            restored.push(log_prices);
        }
        if let Some(h) = verify::from_maximum(maximum, &s) {
            let limit = peak + I::point(h);
            if limit.is_valid() && limit.upper() < report.upper {
                report.upper = limit.upper();
                if raw_maximum.is_finite() {
                    report.tail_excess =
                        Some(model.subject_count() as f64 * (maximum - raw_maximum));
                }
                (report.worst_status, report.worst_open) = worst;
                let v = peak.midpoint() + s.iter().sum::<f64>();
                if v.is_finite() {
                    report.trial_objective = Some(v);
                    report.pricing_excess = Some(limit.upper() - v);
                }
            }
        } else {
            report.incomplete += 1;
        }
        if maximum <= goal.lower() || extra.is_empty() {
            break;
        }
        for y in extra {
            if let Ok(t) = evaluate(y) {
                trials.push(t);
            }
        }
    }
    report.trials = trials.len();
    report.single_round_upper = report.upper;
    if let Some(u) = rounds::upper(&prices) {
        report.upper = report.upper.min(u);
    }
    if let Some(u) = rounds::reciprocal::upper(&references, &restored) {
        let bound = peak + I::point(u);
        if bound.is_valid() {
            report.upper = report.upper.min(bound.upper());
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    #[test]
    fn interval_partition_keeps_every_face() {
        for n in [1, 3, 7, 128] {
            for (a, b) in [(-0.75, 2.), (1., 1.0_f64.next_up()), (0.1, 15.)] {
                let r = super::ranges(a, b, n);
                assert_eq!(r.first().unwrap().0, a);
                assert_eq!(r.last().unwrap().1, b);
                assert!(r.iter().all(|(l, h)| l < h) && r.windows(2).all(|x| x[0].1 == x[1].0));
            }
        }
    }
}
