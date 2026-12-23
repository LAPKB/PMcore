//! Physical response chart for eligible scalar ODE outputs.
mod chart;
mod elementary;
mod price;
mod projected;
mod stationary;
mod taylor;
mod tree;

use super::{verify, RegionalModel};
use anyhow::{ensure, Context, Result};
use chart::Chart;
use pharmsol::regions::{rounding_supported, Interval as I, Responses};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
use taylor::{Curve, Tables};

#[inline]
fn p(x: f64) -> I {
    I::point(x)
}

#[inline]
fn valid(x: I) -> Option<I> {
    x.is_valid().then_some(x)
}

#[inline]
fn width(x: I) -> f64 {
    x.upper() - x.lower()
}

// An empty intersection between two *valid* intervals can exclude a
// preimage. Any arithmetic failure must instead stop or skip the shortcut.
#[inline]
fn clip(x: &mut I, y: I) -> Option<bool> {
    valid(*x)?;
    valid(y)?;
    let lo = x.lower().max(y.lower());
    let hi = x.upper().min(y.upper());
    if lo > hi {
        return Some(false);
    }
    *x = I::new(lo, hi);
    Some(true)
}

#[inline]
fn both(x: I, y: I) -> Option<I> {
    let mut z = x;
    clip(&mut z, y)?.then_some(z)
}

#[inline]
fn mix(t: I, a: I, b: I) -> I {
    // Requires 0 <= t <= 1. Monotonicity in a,b gives a tighter
    // interval than repeating t in t*a + (1-t)*b.
    if !t.is_valid() || t.lower() < 0. || t.upper() > 1. || !a.is_valid() || !b.is_valid() {
        return I::new(1., 0.);
    }
    let low = p(b.lower()) + t * (p(a.lower()) - p(b.lower()));
    let high = p(b.upper()) + t * (p(a.upper()) - p(b.upper()));
    if !low.is_valid() || !high.is_valid() {
        return I::new(1., 0.);
    }
    I::new(low.lower(), high.upper())
}

#[inline]
fn ends(t: I) -> [f64; 2] {
    [t.lower(), t.upper()]
}

#[inline]
fn unit() -> I {
    I::new(0., 1.)
}

struct Problem {
    chart: Chart,
    table: Tables,
    patients: Vec<price::Patient>,
}
impl Problem {
    fn recognize(model: &RegionalModel, limits: &[(f64, f64)], q: &[f64]) -> Result<Option<Self>> {
        ensure!(
            rounding_supported(),
            "unsupported arithmetic for physical chart"
        );
        let Some(r) = model.responses() else {
            return Ok(None);
        };
        let Some((chart, table)) = Chart::new(&r, limits) else {
            return Ok(None);
        };
        ensure!(
            r.patients().len() == q.len() && q.len() == model.subject_count(),
            "incomplete physical price reference"
        );
        let mut patients = vec![];
        for (person, &s) in r.patients().iter().zip(q) {
            let mut log_factor = -p(s);
            let mut rows = vec![];
            for obs in person {
                log_factor = log_factor + obs.log_peak;
                ensure!(
                    obs.inv_sd.is_valid() && obs.inv_sd.lower() > 0.,
                    "invalid assay"
                );
                rows.push(price::Record {
                    design: obs.design,
                    observed: p(obs.observed),
                    precision: obs.inv_sd,
                });
            }
            ensure!(log_factor.is_valid(), "invalid patient factor");
            patients.push(price::Patient {
                log_scale: r.log_scale(),
                log_factor,
                rows,
            });
        }
        ensure!(patients.len() == q.len(), "missing trajectories");
        Ok(Some(Self {
            chart,
            table,
            patients,
        }))
    }
}

type Cache = HashMap<(bool, u64, u64), Arc<Curve>>;

#[derive(Clone, Copy)]
struct PhysicalOptions {
    max_nodes: usize,
    shards: usize,
}

// Automatic bridge for a recognized static observation expression. No
// dataset names or stoichiometric assumptions enter this selection. The
// compiled chart proves the necessary response, order and separation facts.
pub(super) struct ResponseChart {
    problem: Problem,
    goal: f64,
    settings: PhysicalOptions,
}

pub(super) struct ChartCover {
    #[cfg(feature = "npbb-diagnostics")]
    pub coordinates: ([usize; 3], u64, u64),
    pub maximum_log_price: f64,
    pub nodes: usize,
    pub pending: usize,
    pub unresolved: usize,
}

impl ResponseChart {
    pub(super) fn recognize(
        model: &RegionalModel,
        domain: &[(f64, f64)],
        q: &[f64],
        log_goal: f64,
        max_nodes: usize,
    ) -> Result<Option<Self>> {
        ensure!(
            rounding_supported() && log_goal.is_finite() && max_nodes > 0,
            "invalid response chart inputs"
        );
        let Some(problem) = Problem::recognize(model, domain, q)? else {
            return Ok(None);
        };
        let target = p(log_goal).exp();
        if !target.is_valid() || target.lower() <= 0. {
            return Ok(None);
        }
        // The tree works with unlogged prices. Keep the general log-space
        // method when even a sum of unpenalized patient peaks can overflow.
        let peaks = verify::sum(
            problem
                .patients
                .iter()
                .map(|s| s.log_factor.exp())
                .collect(),
        );
        if !peaks.is_valid() {
            return Ok(None);
        }
        let [lo, hi] = ends(problem.chart.root[0]);
        // The first batch visits every root, even for a one-box limit.
        // Reduce the partition if the anchor interval is extremely narrow.
        let mut shards = max_nodes.min(64);
        loop {
            let at = |i| {
                if i == shards {
                    hi
                } else {
                    lo + (hi - lo) * (i as f64 / shards as f64)
                }
            };
            if (0..shards).all(|i| at(i) < at(i + 1)) {
                break;
            }
            if shards == 1 {
                return Ok(None);
            }
            shards /= 2;
        }
        Ok(Some(Self {
            problem,
            goal: target.lower(),
            settings: PhysicalOptions { max_nodes, shards },
        }))
    }

    pub(super) fn run(self) -> Result<ChartCover> {
        let slabs = tree::run(&self.problem, self.goal, self.settings)?;
        // Every root is visited, and every admitted split has a finite
        // cap. An excluded node may omit all its nonstationary points.
        // Only the maximum over *all* slabs bounds the global price.
        ensure!(
            slabs.iter().all(|s| s.nodes > 0 && s.maximum.is_finite()),
            "uncovered response chart root"
        );
        let peak = slabs.iter().map(|s| s.maximum).fold(0., f64::max);
        let price = valid(p(peak).ln()).context("invalid physical log price")?;
        #[cfg(feature = "npbb-diagnostics")]
        let [early, late] = self.problem.table.anchors;
        Ok(ChartCover {
            #[cfg(feature = "npbb-diagnostics")]
            coordinates: (
                [early, late, self.problem.chart.third],
                self.problem.table.eta.to_bits(),
                self.problem.chart.det_lo.to_bits(),
            ),
            maximum_log_price: price.upper(),
            nodes: slabs.iter().map(|s| s.nodes).sum(),
            pending: slabs.iter().map(|s| s.pending).sum(),
            unresolved: slabs.iter().map(|s| s.unresolved).sum(),
        })
    }
}
