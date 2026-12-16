//! The same cover and budget accounting for independent multipliers
//! and the acyclic transfer representation. Workers never mutate the heap.
use super::{
    endpoints,
    groups::{Frontier, Window},
    range, Cell, OdeOptions, OdeStop, OdeWork, Outcome, Result, I,
};
use anyhow::ensure;
use rayon::prelude::*;
use std::{cmp::Ordering, collections::BinaryHeap, sync::Arc};

pub(super) struct Task<C = ()> {
    pub cached: C,
    pub cell: Cell,
    pub upper: f64,
    pub windows: Option<Arc<[Window]>>,
    pub hint: Option<[f64; 2]>,
    pub depth: usize,
    pub serial: usize,
}
impl<C> Task<C> {
    pub(super) fn unit(&self, pivots: [usize; 2]) -> (Cell, [I; 2]) {
        let scales = pivots.map(|i| range(self.cell[i]));
        let mut unit = self.cell.clone();
        for j in pivots {
            unit[j] = (1., 1.);
        }
        (unit, scales)
    }

    pub(super) fn retain(&mut self, pivots: [usize; 2], cap: f64, frontier: Frontier) -> f64 {
        self.upper = self.upper.min(cap);
        self.windows = frontier.windows;
        self.hint = frontier.guide;
        if let Some(scales) = frontier.retained {
            for (j, scale) in pivots.into_iter().zip(scales) {
                self.cell[j] = endpoints(scale);
            }
        }
        frontier.closed
    }

    pub(super) fn finish(self, work: Count, closed: f64, cut: Option<(usize, f64)>) -> Step<C> {
        Step {
            task: self,
            work,
            closed,
            cut,
        }
    }
}

impl<C> Ord for Task<C> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.upper
            .total_cmp(&other.upper)
            .then_with(|| other.serial.cmp(&self.serial))
    }
}
impl<C> PartialOrd for Task<C> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<C> Eq for Task<C> {}
impl<C> PartialEq for Task<C> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

#[derive(Default)]
pub(super) struct Count {
    pub checks: usize,
    pub screens: usize,
    pub patches: usize,
    pub failed: usize,
    pub reused: usize,
    pub steps: usize,
    pub failure: Option<String>,
}

pub(super) struct Step<C = ()> {
    pub task: Task<C>,
    pub work: Count,
    pub closed: f64,
    pub cut: Option<(usize, f64)>,
}

pub(super) trait Planner: Sync + Sized {
    type Cache: Clone + Send + Default;
    const WAVE: usize = 16;
    const ALLOWANCE: usize = 96;
    const OFFERS: usize = 24;

    fn domain(&self) -> &Cell;
    fn count(&self) -> usize;
    fn goal(&self) -> f64;
    fn raise(&mut self, goal: f64);
    fn wants(&self, t: &Task<Self::Cache>) -> bool;
    fn need_patch(&self, _: &Task<Self::Cache>) -> bool {
        false
    }
    fn step(&self, t: Task<Self::Cache>, limit: usize, patches: bool) -> Result<Step<Self::Cache>>;
    fn trial(&self, t: &Task<Self::Cache>) -> Option<Vec<f64>>;
    fn price_at(&self, x: &[f64], work: &mut OdeWork) -> Option<f64>;

    // Final offers cannot alter the cover or its threshold.
    fn offers(
        &self,
        given: &[Vec<f64>],
        mut queue: BinaryHeap<Task<Self::Cache>>,
        work: &mut OdeWork,
        mut best: Option<(f64, Vec<f64>)>,
    ) -> Option<Vec<f64>> {
        let mut seen = Vec::new();
        for _ in 0..queue.len().min(Self::OFFERS) {
            let t = queue.pop()?;
            let Some(x) = self.trial(&t) else {
                continue;
            };
            if given.contains(&x)
                || seen.contains(&x)
                || best.as_ref().is_some_and(|(_, v)| v == &x)
            {
                continue;
            }
            if let Some(price) = self.price_at(&x, work) {
                if best.as_ref().is_none_or(|(p, _)| price > *p) {
                    best = Some((price, x.clone()));
                }
            }
            seen.push(x);
        }
        best.map(|(_, point)| point)
    }
    fn run(
        mut self,
        options: OdeOptions,
        mut work: OdeWork,
        given: &[Vec<f64>],
    ) -> Result<Outcome> {
        let wave = Self::WAVE;
        let mut first_failure = None;
        let mut queue = BinaryHeap::from([Task {
            cached: Default::default(),
            cell: self.domain().clone(),
            upper: f64::INFINITY,
            windows: None,
            hint: None,
            depth: 0,
            serial: 0,
        }]);
        let mut serial = 1;
        let mut maximum = f64::NEG_INFINITY;
        let mut stop = OdeStop::TargetNotMet;
        let mut stuck = false;
        let requested = self.goal();
        let mut floor = f64::NEG_INFINITY;
        let mut best = None;
        let mut next_probe = wave;
        let mut progress = super::super::Progress::default();
        while let Some(head) = queue.peek() {
            progress.record(&work, serial, queue.len(), false);
            if head.upper <= self.goal() {
                // The heap maximum alone covers every remaining task.
                maximum = maximum.max(head.upper);
                queue.clear();
                break;
            }
            if work.boxes >= options.max_boxes {
                stop = OdeStop::BoxLimit;
                break;
            }
            // A bad dual may have a true maximum above the requested
            // threshold. Searching forever for a smaller upper cannot
            // help. Probe sparingly and charge the in-search work.
            if work.shapes >= next_probe
                && head.hint.is_some()
                && options.max_boxes - work.boxes > 1
            {
                next_probe = work.shapes.saturating_add(8 * wave);
                work.boxes += 1;
                work.price_probes += 1;
                if let Some(x) = self.trial(head) {
                    if let Some(price) = self.price_at(&x, &mut work) {
                        if price > floor {
                            floor = price;
                            let raised = floor + options.tolerance / (self.count() as f64);
                            if floor > requested && raised.is_finite() {
                                self.raise(raised);
                            }
                        }
                        if !given.contains(&x) && best.as_ref().is_none_or(|(p, _)| price > *p) {
                            best = Some((price, x));
                        }
                    }
                }
            }
            if work.patches >= options.max_patches && self.need_patch(head) {
                stop = OdeStop::PatchLimit;
                break;
            }
            let mut boxes = options.max_boxes - work.boxes;
            let mut patches = options.max_patches - work.patches;
            let mut batch = Vec::with_capacity(wave);
            while batch.len() < wave && boxes > 0 {
                let Some(t) = queue.pop() else {
                    break;
                };
                if patches == 0 && self.need_patch(&t) {
                    queue.push(t);
                    break;
                }
                let quota = boxes.min(Self::ALLOWANCE);
                boxes -= quota;
                let ad = patches > 0 && self.wants(&t);
                patches -= usize::from(ad);
                batch.push((t, quota - 1, ad));
            }
            let run = |(t, limit, ad)| self.step(t, limit, ad);
            // The serial compositor owns every priority, serial number,
            // cap, quota and cut. Results arrive in submission order.
            let parts: Vec<_> = if batch.len() == 1 || rayon::current_num_threads() == 1 {
                batch.into_iter().map(run).collect()
            } else {
                batch.into_par_iter().map(run).collect()
            };
            for part in parts {
                let Step {
                    task,
                    work: w,
                    closed,
                    cut,
                } = part?;
                work.shapes += 1;
                work.boxes += w.checks + 1;
                work.scale_checks += w.checks;
                work.screens += w.screens;
                work.patches += w.patches;
                work.failed_patches += w.failed;
                work.reused += w.reused;
                work.regional_steps += w.steps;
                if first_failure.is_none() {
                    first_failure = w.failure;
                }
                maximum = maximum.max(closed);
                if task.upper <= self.goal() {
                    maximum = maximum.max(task.upper);
                    continue;
                }
                let Some((i, m)) = cut else {
                    stuck = true;
                    queue.push(task);
                    continue;
                };
                let mut right = task.cell;
                let mut left = right.clone();
                left[i].1 = m;
                right[i].0 = m;
                for child in [left, right] {
                    queue.push(Task {
                        cached: task.cached.clone(),
                        cell: child,
                        upper: task.upper,
                        windows: task.windows.clone(),
                        hint: task.hint,
                        depth: task.depth + 1,
                        serial,
                    });
                    serial += 1;
                }
            }
            if stuck {
                stop = OdeStop::ResolutionLimit;
                break;
            }
        }
        work.open = queue.len();
        progress.record(&work, serial, queue.len(), true);
        work.unbounded = queue.iter().filter(|x| !x.upper.is_finite()).count();
        if let Some(t) = queue.peek() {
            maximum = maximum.max(t.upper);
        }
        ensure!(maximum > f64::NEG_INFINITY, "empty scale cover");
        if queue.is_empty() && floor > requested {
            stop = OdeStop::ReferenceLimit;
        }
        let proposal = self.offers(given, queue, &mut work, best);
        Ok(Outcome {
            maximum: maximum.is_finite().then_some(maximum),
            stop,
            work,
            first_failure,
            proposal,
        })
    }
}
