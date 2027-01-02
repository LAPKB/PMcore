//! Process the most promising physical regions in deterministic waves.
//! The queue owns every pending cell. A worker returns either a priced
//! removal (or verified emptiness), two children, or the unchanged open
//! region with its latest valid upper. Never retire an unfinished job.
//! Thread counts affect scheduling only. The wave size is part of replay.
use super::super::{OdeCoordinates, OdeCover};
use super::{
    local, log_price, trim, Arc, BinaryHeap, Local, Node, OdeOptions, OdeStop, OdeWork, Outcome,
    RegionalModel, Result, I,
};
use crate::regions::rounding_supported;
use anyhow::ensure;
use rayon::prelude::*;

pub(super) mod analytical;
pub(super) mod rate;
pub(super) enum Mode<'a> {
    Ode(super::Purpose),
    Analytical,
    Rate(&'a rate::RateCover),
}
struct Problem<'a> {
    model: &'a RegionalModel,
    domain: &'a [(f64, f64)],
    sites: &'a [Vec<f64>],
    breaks: &'a [(usize, f64)],
    q: &'a [I],
    goal: f64,
}
enum Leaves {
    Closed,
    Split([Node; 2]),
    Open(Node, OdeStop),
}
struct Visit {
    next: Leaves,
    work: OdeWork,
    maximum: f64,
    floor: f64,
    best_new: f64,
    proposal: Option<Vec<f64>>,
    first_failure: Option<String>,
}
fn midpoint_site(cell: &[(f64, f64)]) -> Vec<f64> {
    cell.iter().map(|&(l, h)| l.midpoint(h)).collect()
}

impl Visit {
    fn new() -> Self {
        Self {
            next: Leaves::Closed,
            work: OdeWork::default(),
            maximum: f64::NEG_INFINITY,
            floor: f64::NEG_INFINITY,
            best_new: f64::NEG_INFINITY,
            proposal: None,
            first_failure: None,
        }
    }

    // Both analytical covers supply a lower price at the real midpoint.
    // The rounded midpoint is only a proposal and must be rescored.
    fn offer_midpoint(&mut self, p: &Problem<'_>, x: Vec<f64>, floor: f64) {
        self.floor = floor;
        if !p.sites.contains(&x) {
            self.best_new = floor;
            self.proposal = Some(x);
        }
    }

    fn finish_analytical(&mut self, p: &Problem<'_>, node: Node, threshold: f64) {
        if node.upper <= threshold {
            self.maximum = node.upper;
        } else if let Some((axis, at)) = node
            .event_cut(p.breaks)
            .or_else(|| node.midpoint(p.domain, p.q))
        {
            self.next = Leaves::Split(node.split(axis, at, p.sites, 0));
        } else {
            self.next = Leaves::Open(node, OdeStop::ResolutionLimit);
        }
    }

    fn price(
        &mut self,
        problem: &Problem<'_>,
        mut node: Node,
        options: OdeOptions,
        mut threshold: f64,
    ) {
        let Problem {
            model,
            domain,
            sites,
            breaks,
            q,
            goal,
        } = *problem;
        if node.upper <= threshold {
            self.maximum = self.maximum.max(node.upper);
            return;
        }
        self.work.boxes += 1;
        if let Some(c) = &node.chart {
            if !c.contract(&mut node.cell) {
                return;
            }
        } else if let Some((j, at)) = node
            .event_cut(breaks)
            .or_else(|| node.separate(sites, domain))
        {
            self.next = Leaves::Split(node.split(j, at, sites, 0));
            return;
        }
        // Keep the parent in its original coordinates. Before buying a
        // new integration, price the projected child and one cheap split.
        // A successful rejection must use the whole enclosing box.
        let reuse = matches!(
            options.coordinates,
            OdeCoordinates::Automatic | OdeCoordinates::Reuse
        );
        let mut source = None;
        let mut postpone = false;
        if let (Some(c), Some(p)) = (&node.chart, &node.physical) {
            let Some(mapped) = c.physical(&node.cell) else {
                return;
            };
            self.work.reused += 1;
            if let Some(upper) = p.cap(&mapped, q, threshold, None) {
                node.upper = node.upper.min(upper);
                if node.upper <= threshold {
                    self.maximum = self.maximum.max(node.upper);
                    return;
                }
            }
            postpone = node.depth == 1;
            if !postpone {
                source = p.inherit(&mapped, q, options.tolerance, None);
            }
        }
        // Try a direct comparison theorem on the original ODE. On a
        // broad cell a loose but finite upper is often better value than
        // repeated attempts to prove high-order differentiability. A
        // direct rejection has no effect on this cell's coverage.
        let mut direct = false;
        if node.patch.is_none() && node.chart.is_none() {
            if let Ok(Some(logs)) = model.ode_screen(&node.cell) {
                if let Some(upper) = log_price(logs.iter().copied(), q).map(I::upper) {
                    direct = true;
                    self.work.screens += 1;
                    node.upper = node.upper.min(upper);
                    if node.upper <= threshold {
                        self.maximum = self.maximum.max(node.upper);
                        return;
                    }
                    // If the direct band already rules out a patient to
                    // working precision, keep its entire price contribution
                    // as a charge. This also applies before any rotation.
                    if reuse {
                        source = local::Inherited::choose(logs, q, options.tolerance);
                    }
                }
            }
        }
        // Cheap descendants can shrink the displacement but cannot
        // repair a broad parent remainder at a fixed point away from
        // its anchor. Probe one such point before buying another solve.
        let mut refresh = !postpone
            && node.patch.is_none()
            && (!direct || self.work.patches < options.max_patches);
        if direct
            && domain.len() >= 3
            && node.upper > threshold + 0.5
            && !node.depth.is_multiple_of(6)
        {
            // Reserve expensive second-order propagation for regions in
            // which the cheaper comparison is starting to localize.
            refresh = false;
        }
        let mut counted = false;
        if let Some(p) = &node.patch {
            self.work.reused += 1;
            counted = true;
            if let Some(upper) = p.cap(&node.cell, q, threshold, node.chart.as_deref()) {
                node.upper = node.upper.min(upper);
            }
            if node.upper <= threshold {
                self.maximum = self.maximum.max(node.upper);
                return;
            }
            if node.depth >= 2 || node.upper > goal + 1. {
                let center = node
                    .cell
                    .iter()
                    .map(|&(l, h)| l.midpoint(h))
                    .collect::<Vec<_>>();
                let point = center.iter().map(|&m| (m, m)).collect::<Vec<_>>();
                let probe = p
                    .logs(&point)
                    .ok()
                    .and_then(|logs| log_price(logs.into_iter(), q));
                if let Some(price) = probe {
                    let guide = price.lower();
                    let feasible = match &node.chart {
                        Some(c) => c.feasible_image(&center),
                        None => Some(center),
                    };
                    if let Some(x) = feasible {
                        if guide > self.best_new && !sites.contains(&x) {
                            self.best_new = guide;
                            self.proposal = Some(x);
                        }
                        self.floor = self.floor.max(guide);
                    }
                    if self.floor > goal {
                        threshold =
                            threshold.max(self.floor + options.tolerance / (q.len() as f64));
                    }
                    refresh = price.upper() > threshold && node.depth >= 2;
                } else {
                    refresh = true;
                }
            }
            refresh |= node.depth >= domain.len().max(3);
        }
        if refresh
            && self.work.patches < options.max_patches
            && trim::prune(
                &mut node,
                q,
                threshold,
                &mut self.maximum,
                &mut self.work,
                options.max_boxes,
            )
        {
            return;
        }
        let mut fresh = false;
        // A broad reused remainder can stay nonzero even on a point.
        // On exhausting the integration budget, permit a few cheap
        // refinements. Do not subdivide a stale patch indefinitely.
        if refresh
            && (node.patch.is_none()
                || self.work.patches < options.max_patches
                || node.depth >= domain.len().max(3))
        {
            if self.work.patches >= options.max_patches {
                self.next = Leaves::Open(node, OdeStop::PatchLimit);
                return;
            }
            self.work.patches += 1;
            let anchor = if let Some(&j) = node.indices.first() {
                if node.chart.is_some() {
                    vec![0.; domain.len()]
                } else {
                    sites[j].clone()
                }
            } else {
                node.cell.iter().map(|&(a, b)| a.midpoint(b)).collect()
            };
            // A second-order term matters most near a stationary
            // price maximum. In the rest of an oriented region try
            // a single O(d) enclosure of the nonlinear remainder.
            let contract = options.coordinates == OdeCoordinates::Contracted
                && node.chart.is_some()
                && node.indices.is_empty();
            if contract {
                self.work.contracted += 1;
            }
            let inherited = if reuse && node.chart.is_some() {
                node.patch
                    .as_ref()
                    .and_then(|p| {
                        p.inherit(
                            &node.cell,
                            q,
                            options.tolerance,
                            node.indices.is_empty().then_some(threshold),
                        )
                    })
                    .or(source)
            } else {
                source
            };
            let trial = Local::solve(
                model,
                &node.cell,
                &anchor,
                node.chart.as_deref(),
                contract,
                inherited,
            );
            match trial {
                Ok(patch) => {
                    self.work.regional_steps += patch.attempts();
                    self.work.patient_reuses += patch.reused();
                    if let Some(guide) = patch
                        .anchor_logs()
                        .ok()
                        .and_then(|ll| log_price(ll.into_iter(), q))
                        .map(I::lower)
                    {
                        let feasible = match &node.chart {
                            Some(c) => c.feasible_image(&anchor),
                            None => Some(anchor),
                        };
                        if let Some(x) = feasible {
                            if node.indices.is_empty() && guide > self.best_new {
                                self.proposal = Some(x);
                                self.best_new = guide;
                            }
                            self.floor = self.floor.max(guide);
                        }
                        // Coupled guides can change the requested resolution
                        // only. The reported upper still covers every cell.
                        if self.floor > goal {
                            threshold =
                                threshold.max(self.floor + options.tolerance / (q.len() as f64));
                        }
                    }
                    node.physical = None;
                    node.patch = Some(Arc::new(patch));
                    node.depth = 0;
                    fresh = true;
                }
                Err(e) => {
                    self.work.failed_patches += 1;
                    if contract {
                        self.work.contracted_failures += 1;
                    }
                    self.first_failure.get_or_insert_with(|| e.to_string());
                    node.depth = 0;
                }
            }
        }
        if fresh || !counted {
            if let Some(p) = &node.patch {
                if let Some(upper) = p.cap(&node.cell, q, threshold, node.chart.as_deref()) {
                    node.upper = node.upper.min(upper);
                }
            }
        }
        if node.upper <= threshold {
            self.maximum = self.maximum.max(node.upper);
            return;
        }
        // A site may lie on a long, thin curved ridge. Rotate once per
        // separated cell. No leaf of the enclosing chart is discarded on
        // the authority of the numerical metric. Retain the old upper.
        if fresh
            && (3..=10).contains(&domain.len())
            && node.chart.is_none()
            && !direct
            && breaks.is_empty()
            && model.ode_fixed_calendar()
        {
            if let Some((c, cell)) = node.patch.as_ref().and_then(|p| p.chart(q)) {
                node.cell = cell;
                node.chart = Some(Arc::new(c));
                let prior = node.patch.take();
                if reuse {
                    node.physical = prior;
                }
            }
        }
        let Some((j, at)) = node.midpoint(domain, q) else {
            self.next = Leaves::Open(node, OdeStop::ResolutionLimit);
            return;
        };
        self.next = Leaves::Split(node.split(j, at, sites, 0));
    }
}
const WIDTH: usize = 32;

pub(super) fn cover(search: super::Search<'_>, mode: Mode<'_>) -> Result<Outcome> {
    let (model, domain, sites) = (search.model, search.domain, search.sites);
    let (goal, options) = (search.goal, search.options);
    let cover = match mode {
        Mode::Ode(_) => OdeCover::Physical,
        Mode::Analytical => OdeCover::Analytical,
        Mode::Rate(_) => OdeCover::AnalyticalRate,
    };
    let breaks = model.ode_breaks(domain)?;
    let q = search.prices();
    let mut work = OdeWork {
        cover,
        ..Default::default()
    };
    if let Mode::Rate(r) = mode {
        work.rate_nodes = r.nodes();
    }
    let mut queue = BinaryHeap::from([Node::root(domain.to_vec(), sites.len(), vec![])]);
    let mut maximum = f64::NEG_INFINITY;
    let mut next = 1;
    let mut first_failure = None;
    let mut best_new = f64::NEG_INFINITY;
    let mut floor = f64::NEG_INFINITY;
    let mut proposal = None;
    let mut reason = OdeStop::TargetNotMet;
    let mut threshold = goal;

    let problem = Problem {
        model,
        domain,
        sites,
        breaks: &breaks,
        q: &q,
        goal,
    };
    // Each visit prices one box, at most ceil(d/2) side strips and
    // one contracted box, and purchases at most one integration.
    let max_cost = if matches!(mode, Mode::Rate(_)) {
        1
    } else {
        2 + domain.len().div_ceil(2)
    };
    let width =
        if matches!(mode, Mode::Rate(_)) || (domain.len() >= 3 && options.max_patches >= 256) {
            WIDTH
        } else {
            1
        };
    // With unit waves, a shorter replay makes exactly the same decisions
    // through the last integration if at least max_cost boxes were available
    // when it started. No later visit can use trim or spend multiple boxes.
    let may_finish = width == 1
        && options.coordinates == OdeCoordinates::Responses
        && matches!(mode, Mode::Ode(purpose) if purpose.estimating());
    let mut next_scan = 2047;
    let mut progress = super::Progress::default();
    while let Some(head) = queue.peek() {
        progress.record(&work, next, queue.len(), false);
        if head.upper <= threshold {
            maximum = maximum.max(head.upper);
            queue.clear();
            break;
        }
        let boxes = options.max_boxes - work.boxes;
        if boxes == 0 {
            reason = OdeStop::BoxLimit;
            break;
        }
        let patches = options.max_patches - work.patches;
        if may_finish {
            if patches > 0 {
                next_scan = next_scan.max(work.boxes.saturating_add(max_cost));
            } else if work.boxes >= next_scan {
                // A fresh anchor needs a solve. A midpoint needs an inherited
                // patch. With neither, no descendant can change the proposal.
                // All open cells retain their upper bounds in the heap.
                if queue.iter().all(|node| node.patch.is_none()) {
                    reason = OdeStop::BoxLimit;
                    break;
                }
                next_scan = work.boxes.saturating_mul(2);
            }
        }
        let size = width
            .min(queue.len())
            .min((boxes / max_cost).max(1))
            .min(patches.max(1));
        let local = OdeOptions {
            max_boxes: boxes.min(max_cost),
            max_patches: patches.min(1),
            ..options
        };
        let run = |node| {
            ensure!(
                rounding_supported(),
                "invalid physical-cover worker arithmetic"
            );
            let mut visit = Visit::new();
            match mode {
                Mode::Analytical => visit.analytical(&problem, node, local, threshold)?,
                Mode::Rate(r) => visit.rate(&problem, node, r, local, threshold)?,
                Mode::Ode(_) => visit.price(&problem, node, local, threshold),
            }
            Ok::<_, anyhow::Error>(visit)
        };
        let mut merge = |v: Visit, queue: &mut BinaryHeap<Node>| {
            work.patches += v.work.patches;
            work.failed_patches += v.work.failed_patches;
            work.contracted += v.work.contracted;
            work.contracted_failures += v.work.contracted_failures;
            work.patient_reuses += v.work.patient_reuses;
            work.regional_steps += v.work.regional_steps;
            work.boxes += v.work.boxes;
            work.reused += v.work.reused;
            work.screens += v.work.screens;
            work.rate_nodes += v.work.rate_nodes;
            maximum = maximum.max(v.maximum);
            if first_failure.is_none() {
                first_failure = v.first_failure;
            }
            if v.best_new > best_new {
                best_new = v.best_new;
                proposal = v.proposal;
            }
            floor = floor.max(v.floor);
            match v.next {
                Leaves::Closed => {}
                Leaves::Split(mut pair) => {
                    pair[0].serial = next;
                    pair[1].serial = next + 1;
                    next += 2;
                    queue.extend(pair);
                }
                Leaves::Open(leaf, why) => {
                    queue.push(leaf);
                    if reason == OdeStop::TargetNotMet {
                        reason = why;
                    }
                }
            }
        };
        if size == 1 {
            let result = run(queue.pop().unwrap())?;
            merge(result, &mut queue);
        } else {
            let pending = (0..size).map(|_| queue.pop().unwrap()).collect::<Vec<_>>();
            // Results are merged in heap order, including all open leaves
            // after a failed resolution check in any other task.
            let results = if rayon::current_num_threads() > 1 {
                pending.into_par_iter().map(run).collect::<Vec<_>>()
            } else {
                pending.into_iter().map(run).collect::<Vec<_>>()
            };
            for v in results {
                merge(v?, &mut queue);
            }
        }
        debug_assert!(work.patches <= options.max_patches && work.boxes <= options.max_boxes);
        if floor > goal {
            threshold = floor + options.tolerance / q.len() as f64;
        }
        if reason != OdeStop::TargetNotMet {
            break;
        }
    }
    if queue.is_empty() && floor > goal {
        reason = OdeStop::ReferenceLimit;
    }
    work.open = queue.len();
    progress.record(&work, next, queue.len(), true);
    work.unbounded = queue.iter().filter(|n| !n.upper.is_finite()).count();
    if let Some(node) = queue.peek() {
        maximum = maximum.max(node.upper);
    }
    Ok(Outcome {
        maximum: maximum.is_finite().then_some(maximum),
        stop: reason,
        work,
        first_failure,
        proposal,
    })
}
