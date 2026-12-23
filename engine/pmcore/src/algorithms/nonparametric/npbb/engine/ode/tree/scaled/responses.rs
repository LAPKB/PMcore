//! Two independent output scales for general ODEs. Unlike the transfer
//! circuit, either scale may act on nonlinear hidden states. Only the
//! verified symmetry, never the numerical trajectory, moves a scale.
use super::{
    bivariate::{Count, Planner, Step, Task},
    clip,
    groups::{Frontier, Group},
    log_price, shape_axis,
    strip::Strip,
    Cell, OdeOptions, OdeScaling, OdeWork, Outcome, RegionalModel, Result, I,
};
use anyhow::ensure;
use pharmsol::regions::{rounding_supported, GaussianBand, OdePatch, OdeResponsePair};
use std::sync::Arc;

fn range((l, h): (f64, f64)) -> I {
    I::new(l, h)
}
fn endpoints(x: I) -> (f64, f64) {
    (x.lower(), x.upper())
}

#[derive(Default, Clone)]
struct Cache {
    data: Option<(usize, Arc<OdePatch>)>,
    needs_solver: bool,
}

struct Search<'a> {
    model: &'a RegionalModel,
    physical: &'a [(f64, f64)],
    domain: Cell,
    map: OdeResponsePair,
    group: Group,
    linear: OdeScaling,
    dual: Vec<I>,
    goal: f64,
}

impl Search<'_> {
    /// For w=+1, H = k*s. For w=-1, k = H*s. Never remove a
    /// region because an auxiliary operation overflowed.
    fn contract(&self, cell: &mut Cell) -> Option<()> {
        for (p, w) in self.map.pivots().into_iter().zip(self.map.powers()) {
            let mut s = range(cell[p]);
            for _ in 0..2 {
                for (j, &d) in w.iter().enumerate() {
                    if d == 0 || p == j {
                        continue;
                    }
                    let k = range(self.physical[j]);
                    let h = clip(range(cell[j]), if d == 1 { k * s } else { k / s })?;
                    s = clip(s, if d == 1 { h / k } else { k / h })?;
                    cell[j] = endpoints(h);
                }
            }
            cell[p] = endpoints(s);
        }
        Some(())
    }

    fn evaluate_patch(
        &self,
        patch: &OdePatch,
        u: &Cell,
        scales: [I; 2],
        hint: Option<[f64; 2]>,
    ) -> Option<(Vec<GaussianBand>, Option<Strip>)> {
        let center = hint.unwrap_or_else(|| scales.map(I::midpoint));
        let r = patch.response_contact(u, scales, &self.group.mask, center)?;
        let strip = Strip::affine(
            &r.bands,
            &r.forms,
            u,
            &self.dual,
            &self.group.mask,
            &self.linear,
            self.physical,
            None,
            hint,
        );
        Some((r.bands, strip))
    }

    fn evaluate(
        &self,
        t: &mut Task<Cache>,
        unit: &Cell,
        scales: [I; 2],
        ad: bool,
        work: &mut Count,
    ) -> Option<(Vec<GaussianBand>, Option<Strip>)> {
        // Re-evaluate the whole translated polynomial. Cache only the
        // trajectories and discard the old censoring majorants.
        if let Some((_, patch)) = &t.cached.data {
            if let Some(v) = self.evaluate_patch(patch, unit, scales, t.hint) {
                work.reused += 1;
                return Some(v);
            }
            t.cached.data = None;
        }
        let bands = self.model.ode_bands(unit).ok().flatten().and_then(|b| {
            b.gaussians()
                .or_else(|| b.quadratic_upper(scales, &self.group.mask))
        });
        t.cached.needs_solver = bands.is_none();
        if bands.is_some() {
            work.screens += 1;
        }
        if ad && (bands.is_none() || t.upper <= self.goal + 0.35) {
            work.patches += 1;
            let anchor = unit.iter().map(|&(a, b)| a.midpoint(b)).collect::<Vec<_>>();
            match self.model.ode_slice_patch(unit, &anchor) {
                Ok(patch) => {
                    work.steps += patch.attempts();
                    if let Some(v) = self.evaluate_patch(&patch, unit, scales, t.hint) {
                        t.cached.data = Some((t.depth, Arc::new(patch)));
                        return Some(v);
                    }
                    work.failure = Some("response interval evaluation".into());
                }
                Err(e) => work.failure = Some(e.to_string()),
            }
            work.failed += 1;
        }
        bands.map(|r| (r, None))
    }

    fn axis(
        &self,
        t: &Task<Cache>,
        u: &Cell,
        weights: &[f64],
        prefer_scale: bool,
    ) -> Option<(usize, f64)> {
        let [p, q] = self.map.pivots();
        let shape = shape_axis(u, &self.domain, p, weights).map(|(i, m, _)| (i, m));
        if shape.is_some() && !prefer_scale && (t.depth < 24 || !t.depth.is_multiple_of(5)) {
            return shape;
        }
        [p, q]
            .into_iter()
            .filter_map(|j| {
                let (l, h) = t.cell[j];
                let m = if h > 4. * l {
                    l.sqrt() * h.sqrt()
                } else {
                    l.midpoint(h)
                };
                let m = if l < m && m < h { m } else { l.midpoint(h) };
                (l < m && m < h).then_some((j, m, (h - l) / h))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(j, m, _)| (j, m))
            .or(shape)
    }
}
impl Planner for Search<'_> {
    type Cache = Cache;
    const WAVE: usize = 4;
    const ALLOWANCE: usize = 128;
    const OFFERS: usize = 2;
    fn domain(&self) -> &Cell {
        &self.domain
    }
    fn count(&self) -> usize {
        self.dual.len()
    }
    fn goal(&self) -> f64 {
        self.goal
    }
    fn raise(&mut self, goal: f64) {
        self.goal = goal;
    }
    fn wants(&self, t: &Task<Cache>) -> bool {
        t.cached.data.is_none()
    }
    fn need_patch(&self, t: &Task<Cache>) -> bool {
        t.cached.needs_solver && self.wants(t)
    }
    fn step(&self, mut task: Task<Cache>, limit: usize, ad: bool) -> Result<Step<Cache>> {
        ensure!(
            rounding_supported(),
            "unsupported arithmetic on response worker"
        );
        let mut work = Count::default();
        let mut closed = f64::NEG_INFINITY;
        if self.contract(&mut task.cell).is_none() {
            task.upper = f64::NEG_INFINITY;
            return Ok(Step {
                task,
                work,
                closed,
                cut: None,
            });
        }
        let pivots = self.map.pivots();
        let [p, q] = pivots;
        let scales = pivots.map(|j| range(task.cell[j]));
        let [s, t] = scales;
        let mut u = task.cell.clone();
        u[p] = (1., 1.);
        u[q] = (1., 1.);
        let mut weights = vec![1.; u.len()];
        let mut prefer_scale = false;
        if let Some((rows, strip)) = (limit > 0)
            .then(|| self.evaluate(&mut task, &u, scales, ad, &mut work))
            .flatten()
        {
            let mut guide = Frontier::from(Some(t), s);
            guide.guide = task.hint;
            guide.windows = task.windows.clone();
            guide.midpoint = strip.as_ref().map(Strip::guess);
            work.checks = 1;
            if let Some((cap, n)) = self.group.independent(
                &rows,
                &self.dual,
                s,
                t,
                self.goal,
                limit,
                &mut guide,
                |x, y, h, terms| {
                    if h > self.goal + 0.5 {
                        return None;
                    }
                    let r = strip.as_ref()?;
                    work.reused += 1;
                    r.upper(x, y, terms)
                },
            ) {
                work.checks = n;
                task.upper = task.upper.min(cap);
                task.windows = guide.windows;
                task.hint = guide.guide;
                closed = guide.closed;
                if let Some([a, b]) = guide.retained {
                    task.cell[p] = endpoints(a);
                    task.cell[q] = endpoints(b);
                }
                if let (Some(a), Some(at)) = (strip.as_ref(), task.hint) {
                    let diff = a.cancellation(at);
                    let peak = diff.iter().copied().fold(0., f64::max);
                    if peak > 0. && peak.is_finite() {
                        for (v, b) in weights.iter_mut().zip(diff) {
                            *v += 3. * b / peak;
                        }
                    }
                }
            } else {
                prefer_scale = true;
            }
        }
        let cut = if task.upper > self.goal {
            self.axis(&task, &u, &weights, prefer_scale)
        } else {
            None
        };
        if let Some((depth, _)) = task.cached.data.as_ref() {
            // A scale-only subdivision has exactly the same shape.
            if task.depth >= depth + 2 && cut.is_some_and(|(j, _)| !pivots.contains(&j)) {
                task.cached.data = None;
            }
        }
        Ok(Step {
            task,
            work,
            closed,
            cut,
        })
    }

    // The inverse of a rectangular hull may be infeasible. A proposed
    // site always returns to the physical domain before pricing.
    fn trial(&self, t: &Task<Cache>) -> Option<Vec<f64>> {
        let mut cell = t.cell.clone();
        self.contract(&mut cell)?;
        let mut x = cell.iter().map(|&(a, b)| a.midpoint(b)).collect::<Vec<_>>();
        let pivots = self.map.pivots();
        let uv = t.hint.unwrap_or_else(|| pivots.map(|p| x[p]));
        for ((p, w), s) in pivots.into_iter().zip(self.map.powers()).zip(uv) {
            let s = s.clamp(cell[p].0, cell[p].1);
            for (j, &d) in w.iter().enumerate() {
                if d == 0 {
                    continue;
                }
                let h = if j == p { 1. } else { x[j] };
                let k = if d == 1 { h / s } else { h * s };
                if !k.is_finite() {
                    return None;
                }
                x[j] = k.clamp(self.physical[j].0, self.physical[j].1);
            }
        }
        Some(x)
    }

    fn price_at(&self, x: &[f64], work: &mut OdeWork) -> Option<f64> {
        let (logs, steps) = self.model.ode_values(x).ok()?;
        work.screens += 1;
        work.regional_steps += steps;
        log_price(logs.into_iter(), &self.dual).map(I::lower)
    }
}
pub(in super::super) fn cover(
    model: &RegionalModel,
    physical: &[(f64, f64)],
    given: &[Vec<f64>],
    dual: &[f64],
    goal: f64,
    options: OdeOptions,
    map: OdeResponsePair,
) -> Result<Outcome> {
    let [p, q] = map.pivots();
    let domain = map.transform(physical)?;
    let group = Group {
        axis: q,
        mask: map.second().to_vec(),
        gain: None,
    };
    let linear = OdeScaling {
        pivot: p,
        partners: map.powers()[0]
            .iter()
            .enumerate()
            .filter_map(|(j, &w)| (w != 0 && j != p).then_some((j, w == 1)))
            .collect(),
    };
    let work = OdeWork {
        cover: super::super::super::OdeCover::ResponsePair,
        ..Default::default()
    };
    let dual = dual.iter().map(|&x| I::point(x)).collect();
    Search {
        model,
        physical,
        domain,
        map,
        group,
        linear,
        dual,
        goal,
    }
    .run(options, work, given)
}
