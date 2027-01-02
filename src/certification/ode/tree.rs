//! Best-first cover. A failed trial leaves a hole until both children
//! have valid bounds. Once a cell is bounded, all descendants inherit it.
use super::{price, verify, OdeOptions, OdeStop, OdeWork, RegionalModel, Result, I};
use crate::regions::{OdePatch, OdeScore};
use std::{cmp::Ordering, collections::BinaryHeap, sync::Arc};

mod chart;
mod local;
mod physical;
mod trim;
use local::Local;
mod scaled;

// Sample the ordered merge, never individual worker tasks. Each binary
// subdivision assigns two child serials. Extra box checks assign none.
#[derive(Default)]
struct Progress(usize);
impl Progress {
    fn record(&mut self, work: &OdeWork, next: usize, open: usize, done: bool) {
        if !done && work.boxes < self.0 {
            return;
        }
        tracing::debug!(target: "pmcore::cnpo::progress",
            stage = "cover", boxes = work.boxes, splits = (next - 1) / 2,
            patches = work.patches, open, done);
        // Keep early detail, then bound the volume of diagnostic output.
        self.0 = work.boxes.saturating_add(work.boxes.clamp(1, 64));
    }
}

use chart::Chart;
type Cell = Vec<(f64, f64)>;
#[derive(Clone)]
struct Node {
    cell: Cell,
    indices: Vec<usize>,
    enclosure: Option<Arc<physical::analytical::Planes>>,
    windows: Vec<scaled::Window>,
    patch: Option<Arc<Local>>,
    // Physical patch valid before rotation. Release on the first
    // successful local solve in the new coordinates.
    physical: Option<Arc<Local>>,
    chart: Option<Arc<Chart>>,
    depth: usize,
    serial: usize,
    upper: f64,
}
impl Ord for Node {
    fn cmp(&self, rhs: &Self) -> Ordering {
        self.upper
            .total_cmp(&rhs.upper)
            .then_with(|| rhs.serial.cmp(&self.serial))
    }
}
impl PartialOrd for Node {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl PartialEq for Node {
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs) == Ordering::Equal
    }
}
impl Eq for Node {}
impl Node {
    fn root(cell: Cell, count: usize, windows: Vec<scaled::Window>) -> Self {
        Self {
            cell,
            indices: (0..count).collect(),
            windows,
            patch: None,
            enclosure: None,
            physical: None,
            chart: None,
            depth: 0,
            serial: 0,
            upper: f64::INFINITY,
        }
    }

    fn split(mut self, j: usize, at: f64, sites: &[Vec<f64>], serial: usize) -> [Self; 2] {
        let (a, b) = self.cell[j];
        debug_assert!(a < at && at < b);
        // Both children inherit every valid bound and patch. Partition
        // the anchors first so cloning never duplicates their storage.
        let mapped = self.chart.is_some();
        let indices = std::mem::take(&mut self.indices);
        let (first, second) =
            indices
                .into_iter()
                .partition(|&i| if mapped { 0. <= at } else { sites[i][j] <= at });
        self.depth += 1;
        self.serial = serial;
        let mut left = self.clone();
        left.cell[j].1 = at;
        left.indices = first;
        self.cell[j].0 = at;
        self.indices = second;
        self.serial += 1;
        [left, self]
    }
    /// Cut at event-order changes before fitting a smooth patch. Adjacent
    /// closed slabs both retain the face, even when it carries no anchor.
    fn event_cut(&self, cuts: &[(usize, f64)]) -> Option<(usize, f64)> {
        let inside = cuts.iter().copied().filter(|&(j, t)| {
            let (lo, hi) = self.cell[j];
            lo < t && t < hi
        });
        inside.clone().nth(inside.count() / 2)
    }
    fn separate(&self, sites: &[Vec<f64>], domain: &[(f64, f64)]) -> Option<(usize, f64)> {
        if self.indices.len() < 2 {
            return None;
        }
        (0..domain.len())
            .filter_map(|j| {
                let mut values = self
                    .indices
                    .iter()
                    .map(|&i| sites[i][j])
                    .collect::<Vec<_>>();
                values.sort_by(f64::total_cmp);
                let priority = (values.last()? - values[0]) / (domain[j].1 - domain[j].0);
                let cut = values
                    .windows(2)
                    .enumerate()
                    .filter_map(|(k, r)| {
                        let m = r[0].midpoint(r[1]);
                        (r[0] < m && m < r[1]).then_some(((2 * (k + 1)).abs_diff(values.len()), m))
                    })
                    .min_by_key(|r| r.0)?;
                Some((priority, j, cut.1))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, j, at)| (j, at))
    }
    fn midpoint(&self, domain: &[(f64, f64)], q: &[I]) -> Option<(usize, f64)> {
        let estimate = self
            .chart
            .as_ref()
            .and_then(|_| self.patch.as_ref()?.pressures(&self.cell, q))
            .and_then(|w| {
                let peak = w.iter().copied().fold(0., f64::max);
                (peak > 0.).then_some((w, peak))
            });
        self.cell
            .iter()
            .zip(domain)
            .enumerate()
            .filter_map(|(j, (&(l, h), &(a, b)))| {
                let m = l.midpoint(h);
                let size = match &self.chart {
                    Some(c) => {
                        let guide = (h - l) * c.priority[j];
                        match &estimate {
                            Some((w, peak)) => guide.sqrt() * (0.01 + w[j] / peak).powf(0.25),
                            None => guide,
                        }
                    }
                    None => (h - l) / (b - a),
                };
                (l < m && m < h).then_some((size, j, m))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, j, m)| (j, m))
    }
}

pub(super) struct Outcome {
    pub maximum: Option<f64>,
    pub stop: OdeStop,
    pub work: OdeWork,
    pub first_failure: Option<String>,
    pub proposal: Option<Vec<f64>>,
}

fn log_price(logs: impl Iterator<Item = I>, q: &[I]) -> Option<I> {
    let v = logs.zip(q).map(|(r, &s)| r - s).collect::<Vec<_>>();
    if v.len() != q.len() {
        return None;
    }
    verify::log_sum_exp(&v)
}

fn normal_log_upper(raw: f64) -> Option<f64> {
    let log = I::point(raw).ln();
    (raw.is_normal() && log.is_valid()).then_some(log.upper())
}

// A raw price can overflow or underflow while the logarithm is finite.
// Full, contracted and rotated patches use the same fallback.
// The unrotated centered retry skips this fallback.
fn score_cap(raw: Option<f64>, scores: &[OdeScore], q: &[I]) -> Option<f64> {
    raw.and_then(normal_log_upper)
        .or_else(|| log_price(scores.iter().map(|s| s.bound), q).map(I::upper))
}

fn cap(
    patch: &OdePatch,
    cell: &[(f64, f64)],
    q: &[I],
    goal: f64,
    chart: Option<&Chart>,
) -> Option<f64> {
    let upper = match chart {
        Some(c) => c.price_cap(patch, cell, q, goal, false),
        None => restricted(patch, cell, q, goal, None),
    };
    if cell.len() >= 2
        && upper.is_none_or(|u| u > goal)
        && cell
            .iter()
            .zip(patch.anchor())
            .any(|(&(a, b), &x)| x < a || b < x)
    {
        if let Some(c) = chart {
            if let Some(p) = c.price_cap(patch, cell, q, goal, true) {
                return Some(upper.unwrap_or(f64::INFINITY).min(p));
            }
        } else if let Ok((scores, w)) = patch.centered_scores(cell) {
            let target = I::point(goal).exp().lower();
            let raw = price::cap_to(&scores, q, &w, target).and_then(normal_log_upper);
            return upper.into_iter().chain(raw).reduce(f64::min);
        }
    }
    upper
}
fn restricted(
    patch: &OdePatch,
    cell: &[(f64, f64)],
    q: &[I],
    goal: f64,
    constraint: Option<price::Product>,
) -> Option<f64> {
    let (scores, v) = patch.price_scores(cell).ok()?;
    let target = I::point(goal).exp().lower();
    let raw = price::bounded(&scores, q, &v, target, constraint, &[]);
    score_cap(raw, &scores, q)
}

pub(super) use physical::rate::RateCover;

/// Only an estimator may stop when this search cannot offer any more points.
/// Verification and saved witnesses always run the full recorded budget.
#[derive(Clone, Copy)]
pub(super) enum Purpose {
    #[cfg(feature = "experimental")]
    Estimate,
    Verify,
}

impl Purpose {
    pub(super) fn estimating(self) -> bool {
        !matches!(self, Self::Verify)
    }
}

// A change of coordinates cannot change the physical domain, the dual
// or the split budget. Pass them together to every cover.
pub(super) struct Search<'a> {
    model: &'a RegionalModel,
    domain: &'a [(f64, f64)],
    sites: &'a [Vec<f64>],
    dual: &'a [f64],
    goal: f64,
    options: OdeOptions,
}

impl<'a> Search<'a> {
    pub(super) fn new(
        model: &'a RegionalModel,
        domain: &'a [(f64, f64)],
        sites: &'a [Vec<f64>],
        dual: &'a [f64],
        goal: f64,
        options: OdeOptions,
    ) -> Self {
        Self {
            model,
            domain,
            sites,
            dual,
            goal,
            options,
        }
    }

    fn prices(&self) -> Vec<I> {
        self.dual.iter().map(|&x| I::point(x)).collect()
    }

    pub(super) fn analytical(self, rate: Option<&RateCover>) -> Result<Outcome> {
        physical::cover(
            self,
            rate.map_or(physical::Mode::Analytical, physical::Mode::Rate),
        )
    }

    pub(super) fn cover(self, purpose: Purpose) -> Result<Outcome> {
        let (model, domain, options) = (self.model, self.domain, self.options);
        if options.coordinates == super::OdeCoordinates::Responses {
            if let Some(pair) = model.ode_response_pair(domain)? {
                return scaled::responses::cover(self, pair);
            }
        }
        if domain.len() >= 2
            && matches!(
                options.coordinates,
                super::OdeCoordinates::Automatic
                    | super::OdeCoordinates::Rescale
                    | super::OdeCoordinates::Circuit
            )
        {
            let scale =
                if options.coordinates == super::OdeCoordinates::Rescale {
                    model.ode_scalings(domain)?.into_iter().min_by(|a, b| {
                        let width = |i: usize| (domain[i].1 / domain[i].0).ln();
                        a.partners
                            .len()
                            .cmp(&b.partners.len())
                            .then_with(|| width(a.pivot).total_cmp(&width(b.pivot)))
                    })
                } else {
                    model.ode_scales(domain)?.into_iter().next().map(|s| {
                        crate::regions::OdeScaling {
                            pivot: s.pivot,
                            partners: s.paired.map(|k| (k, s.ratio)).into_iter().collect(),
                        }
                    })
                };
            if let Some(scale) = scale {
                return scaled::cover(self, scale);
            }
        }
        physical::cover(self, physical::Mode::Ode(purpose))
    }
}
