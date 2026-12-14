//! Two-scale pricing in deterministic batches. An item represents the
//! entire part of the original physical domain still covered by one
//! shape and two scale intervals. No candidate can alter a shared dual.
use super::{
    clip,
    groups::{Frontier, Group},
    shape_axis,
    strip::Strip,
    Cell, OdeOptions, OdeScaling, OdeWork, Outcome, Result, I,
};
use anyhow::ensure;
use pharmsol::regions::{rounding_supported, OdeCircuit};

mod coordinates;
mod refinement;
#[cfg(test)]
mod tests;
use coordinates::{pair, range, Coordinates};

use super::bivariate::{Count, Planner, Step, Task};

struct Search<'a> {
    original: &'a OdeCircuit,
    circuit: &'a OdeCircuit,
    companion: Option<OdeCircuit>,
    coords: Coordinates<'a>,
    group: &'a Group,
    q: &'a [I],
    goal: f64,
    weights: &'a [f64],
    // Only the constraints still expressed by the original shape.
    linear: OdeScaling,
}
impl Search<'_> {
    fn step(&self, mut task: Task, limit: usize, patches: bool) -> Result<Step> {
        ensure!(
            rounding_supported(),
            "unsupported arithmetic on scale worker"
        );
        let mut work = Count::default();
        let mut closed = f64::NEG_INFINITY;
        let mut pressure = self.weights.to_vec();
        let coord = &self.coords;
        if !coord.contract(&mut task.cell) {
            task.upper = f64::NEG_INFINITY;
            return Ok(Step {
                task,
                work,
                closed,
                cut: None,
            });
        }
        let (p, j) = (coord.scale.pivot, coord.second);
        let s = range(task.cell[p]);
        let v = range(task.cell[j]);
        let mut u = task.cell.clone();
        u[p] = (1., 1.);
        u[j] = (1., 1.);
        let mut guide = Frontier::from(Some(v), s);
        if let Some(window) = task
            .windows
            .as_ref()
            .filter(|w| w.len() <= 6 && patches && task.upper < self.goal + 0.002)
        {
            guide.windows = Some(window.clone());
        }
        guide.guide = task.hint;
        let mut split_scale = false;
        if let Some((cap, n)) = self.price(
            &u,
            s,
            limit,
            patches,
            task.upper,
            &mut guide,
            &mut work,
            &mut pressure,
        ) {
            task.upper = task.upper.min(cap);
            work.checks = n;
            task.windows = guide.windows;
            task.hint = guide.guide;
            closed = guide.closed;
            if let Some([a, b]) = guide.retained {
                task.cell[p] = pair(a);
                task.cell[j] = pair(b);
            }
            split_scale = pressure.iter().copied().fold(0., f64::max) < 1e-8;
        } else if work.checks > 0 {
            // The shape resolved but its scale rectangle did not.
            // Try a scale split first. Keep the full inherited cap.
            split_scale = true;
        }
        if task.upper <= self.goal {
            return Ok(Step {
                task,
                work,
                closed,
                cut: None,
            });
        }
        let max = pressure.iter().copied().fold(0., f64::max);
        for (u, &w) in pressure.iter_mut().zip(self.weights) {
            *u = if max.is_finite() && max > 0. {
                (0.008 + *u / max).powf(1.3) * (w + 0.5).sqrt()
            } else {
                w
            };
        }
        // The width is already present in the sensitivity. Retain a
        // geometric factor of width^0.65 to avoid neglecting quiet axes.
        let mode = 0.35;
        {
            for (j, sc) in pressure.iter_mut().enumerate() {
                if Some(j) == coord.difference.map(|p| p.0) {
                    continue;
                }
                let (l, h) = u[j];
                let (a, b) = coord.domain[j];
                let span = if a > 0. && b / a > 4. {
                    (h / l).ln() / (b / a).ln()
                } else {
                    (h - l) / (b - a)
                };
                if span > 0. && span.is_finite() {
                    *sc /= span.powf(mode);
                }
            }
        }
        let mut chosen = None;
        if let Some((a, _)) = coord.difference {
            let (lo, hi) = u[a];
            let (l, h) = coord.domain[a];
            let unit = (h - l) * 0.005;
            let coord = |x: f64| (x / unit).asinh();
            let m = if lo < 0. && hi > 0. {
                0.
            } else {
                unit * coord(lo).midpoint(coord(hi)).sinh()
            };
            let m = if lo < m && m < hi { m } else { lo.midpoint(hi) };
            if lo < m && m < hi {
                let gain = (coord(hi) - coord(lo)) / (coord(h) - coord(l));
                if gain > 0. && gain.is_finite() {
                    chosen = Some((a, m, pressure[a] * gain.powf(1. - mode)));
                    pressure[a] = 0.;
                }
            }
        }
        let shape = shape_axis(&u, &coord.domain, p, &pressure)
            .into_iter()
            .chain(chosen)
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(i, m, _)| (i, m));
        let cut = if shape.is_none() || split_scale || task.depth >= 48 && task.depth % 6 == 0 {
            [p, j]
                .into_iter()
                .filter_map(|k| {
                    let (l, h) = task.cell[k];
                    let m = if l > 0. && h > 4. * l {
                        l.sqrt() * h.sqrt()
                    } else {
                        l.midpoint(h)
                    };
                    let m = if l < m && m < h { m } else { l.midpoint(h) };
                    (l < m && m < h).then_some((k, m, (h - l) / h))
                })
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .map(|(i, m, _)| (i, m))
                .or(shape)
        } else {
            shape
        };
        Ok(Step {
            task,
            work,
            closed,
            cut,
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn price(
        &self,
        u: &Cell,
        s: I,
        limit: usize,
        patches: bool,
        parent: f64,
        guide: &mut Frontier,
        work: &mut Count,
        pressure: &mut Vec<f64>,
    ) -> Option<(f64, usize)> {
        if limit == 0 {
            return None;
        }
        let (bands, trace) = if let Some(h) = self.coords.hidden(u, s) {
            self.circuit.mixed_trace(u, h)
        } else {
            self.circuit.trace(u)
        }
        .ok()?;
        let mut rows = bands.gaussians().or_else(|| {
            // The majorant covers the full two-scale rectangle carried
            // by this task, including its retained original faces.
            bands.quadratic_upper([s, guide.retained?[1]], &self.group.mask)
        })?;
        work.screens = 1;
        let ratio = self.coords.ratio(u);
        let strip = if patches {
            work.patches = 1;
            let center = u.iter().map(|&(l, h)| l.midpoint(h)).collect::<Vec<_>>();
            let gain = self
                .coords
                .gain
                .map(|k| (k, range(self.coords.physical[self.coords.second])));
            let built = trace
                .affine()
                .ok()
                .and_then(|mut forms| {
                    refinement::tighten(&mut rows, &forms, u);
                    if let Some(other) = self
                        .companion
                        .as_ref()
                        .filter(|_| parent <= self.goal + 0.006 || !self.circuit.all_measured())
                    {
                        let importance =
                            guide.guide.map(|at| self.group.guidance(&rows, self.q, at));
                        let time = trace
                            .priorities_with_time(|i, j| {
                                importance.as_ref().map_or(1., |w| w[i][j])
                            })
                            .1;
                        if (time >= 0.18 || (time >= 0.01 && parent <= self.goal + 0.006))
                            && refinement::refine(
                                other,
                                u,
                                self.coords.hidden(u, s),
                                &mut rows,
                                &mut forms,
                                &self.group.mask,
                                [s, guide.retained?[1]],
                            )
                            .is_some()
                        {
                            work.screens += 1;
                        }
                    }
                    Strip::affine(
                        &rows,
                        &forms,
                        u,
                        self.q,
                        &self.group.mask,
                        &self.linear,
                        self.coords.physical,
                        gain,
                        guide.guide,
                    )
                })
                .or_else(|| {
                    self.circuit.patch(u, &center).ok().and_then(|patch| {
                        Strip::from(
                            &patch,
                            u,
                            self.q,
                            &self.group.mask,
                            &self.linear,
                            self.coords.physical,
                            gain,
                        )
                    })
                });
            work.failed = usize::from(built.is_none());
            built
        } else {
            None
        };
        let mut strip = strip;
        if let Some(r) = &mut strip {
            let rate = self.coords.blend.and_then(|j| {
                let ratio = self.coords.scale.partners.iter().find(|p| p.0 == j)?.1;
                Some((j, self.coords.gain?, range(self.coords.physical[j]), ratio))
            });
            let delta = self
                .coords
                .difference
                .map(|(a, b)| (a, b, range(self.coords.physical[a])));
            r.links(rate, delta);
        }
        guide.midpoint = strip.as_ref().map(Strip::guess);
        // A failed root still consumed one scale attempt. On success
        // step() replaces this reservation by the exact count, which
        // can be zero if the scale contractor proves infeasibility.
        work.checks = 1;
        // A ratio test alone cannot recognize a short second-scale
        // interval touching zero. The maximum predicted swing in
        // assay units is a second diagnostic for invoking the bound.
        let mut second_size = f64::INFINITY;
        let sy = guide.retained?[1];
        if strip.is_some() && self.coords.gain.is_some() && sy.upper() > 1.6 * sy.lower() {
            second_size = 0.;
            for (p, flags) in rows.iter().zip(&self.group.mask) {
                for ((_, x), &flag) in p.readings.iter().zip(flags) {
                    if flag {
                        second_size = second_size.max(x.magnitude());
                    }
                }
            }
        }
        let answer = self.group.narrow(
            &rows,
            self.q,
            s,
            ratio,
            self.goal,
            limit,
            guide,
            |x, y, h, terms| {
                if h > self.goal + 0.5
                    || x.upper() > 1.4 * x.lower()
                    || (y.upper() > 1.6 * y.lower()
                        && (!second_size.is_finite()
                            || (y.upper() - y.lower()) * second_size > 0.125))
                {
                    return None;
                }
                let r = strip.as_ref()?;
                work.reused += 1;
                r.upper(x, y, terms)
            },
        )?;
        *pressure = if let Some(at) = guide.guide {
            let importance = self.group.guidance(&rows, self.q, at);
            trace.priorities(|i, j| importance[i][j])
        } else {
            trace.priorities(|_, _| 1.)
        };
        if let (Some(a), Some(at)) = (strip.as_ref(), guide.guide) {
            // A large disagreement of signed patient slopes indicates
            // that independent interval bounds waste a shared constraint.
            // Retain a geometric search even under perfect cancellation.
            let diff = a.cancellation(at);
            let peak = diff.iter().copied().fold(0., f64::max);
            let old = pressure.iter().copied().fold(0., f64::max);
            if old > 0. && peak > 0. && peak.is_finite() && old.is_finite() {
                for (u, r) in pressure.iter_mut().zip(diff) {
                    *u = 0.4 * (*u) + 0.6 * old * r / peak;
                }
            }
        }
        Some(answer)
    }
    // A trial inverse can leave a transformed cell. Only the original
    // physical box and the original, unnormalized circuit matter here.
    fn trial(&self, task: &Task) -> Option<Vec<f64>> {
        let mut cell = task.cell.clone();
        if !self.coords.contract(&mut cell) {
            return None;
        }
        self.coords.trial(&cell, task.hint)
    }

    fn price_at(&self, original: &OdeCircuit, x: &[f64], work: &mut OdeWork) -> Option<f64> {
        let point = x.iter().map(|&v| (v, v)).collect::<Vec<_>>();
        let bands = original.bands(&point).ok()?;
        work.screens += 1;
        let scores = bands.logs(I::ONE).ok()?;
        super::log_price(scores.into_iter(), self.q).map(I::lower)
    }
}
impl Planner for Search<'_> {
    type Cache = ();
    fn domain(&self) -> &Cell {
        &self.coords.domain
    }
    fn count(&self) -> usize {
        self.q.len()
    }
    fn goal(&self) -> f64 {
        self.goal
    }
    fn raise(&mut self, goal: f64) {
        self.goal = goal;
    }
    fn wants(&self, t: &Task) -> bool {
        t.upper <= self.goal + 0.35
    }
    fn step(&self, t: Task, limit: usize, patches: bool) -> Result<Step> {
        Search::step(self, t, limit, patches)
    }
    fn trial(&self, t: &Task) -> Option<Vec<f64>> {
        Search::trial(self, t)
    }
    fn price_at(&self, x: &[f64], work: &mut OdeWork) -> Option<f64> {
        Search::price_at(self, self.original, x, work)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cover(
    model: &pharmsol::regions::RegionalModel,
    original: &OdeCircuit,
    g: &Group,
    given: &[Vec<f64>],
    physical: &[(f64, f64)],
    scale: &OdeScaling,
    domain: &Cell,
    q: &[I],
    goal: f64,
    weights: &[f64],
    options: OdeOptions,
    preconditioner: &OdeWork,
) -> Option<Result<Outcome>> {
    let c = g.gain.as_ref().map_or(original, |x| &x.1);
    let gain = g.gain.as_ref().map(|x| x.0);
    let mixed = scale.partners.first().and_then(|&(k, _)| {
        let f = gain?;
        if domain[f].1 > 1. || domain[k].0 <= 0. {
            return None;
        }
        Some((k, c.mixed_rate(k, f)?))
    });
    let blend = mixed.as_ref().map(|(k, _)| *k);
    let mut coords = Coordinates::new(physical, scale, domain, g.axis, gain, blend)?;
    let circuit = mixed.as_ref().map_or(c, |(_, c)| c);
    let free = (0..domain.len())
        .filter(|&j| {
            j != scale.pivot
                && j != g.axis
                && Some(j) != gain
                && !scale.partners.iter().any(|&(k, _)| j == k)
        })
        .collect::<Vec<_>>();
    let contrasted = circuit.contrast_pair(&free).and_then(|(a, b)| {
        let result = circuit.contrast(a, b)?;
        coords.offset(a, b)?;
        Some(result)
    });
    let circuit = contrasted.as_ref().unwrap_or(circuit);
    let mut linear = scale.clone();
    linear.partners.retain(|&(k, _)| Some(k) != blend);
    let companion = if original.has_time_variation() {
        refinement::companion(model, g, &coords, !original.all_measured())
    } else {
        None
    };
    let mut work = preconditioner.clone();
    work.cover = super::super::super::OdeCover::TwoScales;
    Some(
        Search {
            original,
            circuit,
            companion,
            coords,
            group: g,
            q,
            goal,
            weights,
            linear,
        }
        .run(options, work, given),
    )
}
