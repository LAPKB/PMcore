//! Best-first cover. A failed trial leaves a hole until both children
//! have valid bounds. Once a cell is bounded, all descendants inherit it.
use super::{price, verify, OdeOptions, OdeStop, OdeWork, RegionalModel, Result, I};
use pharmsol::regions::OdePatch;
use std::{cmp::Ordering, collections::BinaryHeap, sync::Arc};

mod chart;
mod local;
mod physical;
mod trim;
use local::Local;
mod scaled;
use chart::Chart;
type Cell = Vec<(f64, f64)>;
struct Node {
    cell: Cell,
    indices: Vec<usize>,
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
    fn split(self, j: usize, at: f64, sites: &[Vec<f64>], serial: usize) -> [Self; 2] {
        let (a, b) = self.cell[j];
        debug_assert!(a < at && at < b);
        let mut left = self.cell.clone();
        let mut right = self.cell;
        left[j].1 = at;
        right[j].0 = at;
        let mapped = self.chart.is_some();
        let (first, second) =
            self.indices
                .into_iter()
                .partition(|&i| if mapped { 0. <= at } else { sites[i][j] <= at });
        let depth = self.depth + 1;
        let upper = self.upper;
        [
            Self {
                cell: left,
                indices: first,
                windows: self.windows.clone(),
                patch: self.patch.clone(),
                physical: self.physical.clone(),
                chart: self.chart.clone(),
                serial,
                depth,
                upper,
            },
            Self {
                cell: right,
                indices: second,
                windows: self.windows,
                patch: self.patch,
                physical: self.physical,
                chart: self.chart,
                serial: serial + 1,
                depth,
                upper,
            },
        ]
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
            .and_then(|_| self.patch.as_ref()?.pressures(&self.cell, q));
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
                            Some(w) => {
                                let peak = w.iter().copied().fold(0., f64::max);
                                if peak > 0. {
                                    guide.sqrt() * (0.01 + w[j] / peak).powf(0.25)
                                } else {
                                    guide
                                }
                            }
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
    if v.len() != q.len() || v.iter().any(|r| !r.is_valid()) {
        return None;
    }
    let shifted = |end: fn(I) -> f64| {
        let shift = I::point(v.iter().copied().map(end).fold(f64::NEG_INFINITY, f64::max));
        shift
            + verify::sum(
                v.iter()
                    .copied()
                    .map(|r| (I::point(end(r)) - shift).fast_exp())
                    .collect(),
            )
            .ln()
    };
    let p = I::new(shifted(I::lower).lower(), shifted(I::upper).upper());
    p.is_valid().then_some(p)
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
            let target = I::point(goal).fast_exp().lower();
            let raw = price::cap_to(&scores, q, &w, target).and_then(|p| {
                let v = I::point(p).ln();
                (p.is_normal() && v.is_valid()).then_some(v.upper())
            });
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
    let target = I::point(goal).fast_exp().lower();
    let raw = if constraint.is_some() {
        price::constrain(&scores, q, &v, target, constraint)
    } else if target > 0. {
        price::cap_to(&scores, q, &v, target)
    } else {
        price::cap(&scores, q, &v)
    };
    // A very small reference or log-kernel far from its mode can
    // overflow even when a log price remains perfectly representable.
    let logs = scores.iter().map(|s| s.bound);
    raw.and_then(|p| {
        let l = I::point(p).ln();
        (l.is_valid() && p.is_normal()).then_some(l.upper())
    })
    .or_else(|| log_price(logs, q).map(I::upper))
}

pub(super) fn cover(
    model: &RegionalModel,
    domain: &[(f64, f64)],
    sites: &[Vec<f64>],
    dual: &[f64],
    goal: f64,
    options: OdeOptions,
) -> Result<Outcome> {
    if options.coordinates == super::OdeCoordinates::Responses {
        if let Some(pair) = model.ode_response_pair(domain)? {
            return scaled::responses::cover(model, domain, sites, dual, goal, options, pair);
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
                    pharmsol::regions::OdeScaling {
                        pivot: s.pivot,
                        partners: s.paired.map(|k| (k, s.ratio)).into_iter().collect(),
                    }
                })
            };
        if let Some(scale) = scale {
            return scaled::cover(model, domain, sites, dual, goal, options, scale);
        }
    }
    physical::cover(model, domain, sites, dual, goal, options)
}
