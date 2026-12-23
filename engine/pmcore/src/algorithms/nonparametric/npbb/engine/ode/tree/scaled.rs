//! Cover shapes first. If the compiled equations admit a common scale,
//! every scale interval in a shape box shares the underlying trajectories.
//! A box's unresolved windows travel with BOTH children when shape splits.
use super::{
    coupling, log_price, price, restricted, BinaryHeap, Cell, Node, OdeOptions, OdeStop, OdeWork,
    Outcome, RegionalModel, Result, I,
};
mod bivariate;
mod gaussian;
mod groups;
mod partners;
mod planes;
pub(super) mod responses;
mod strip;
mod tangent;
mod twin;
use super::{local::Inherited, Conflict};
use anyhow::ensure;
use pharmsol::regions::{OdeBands, OdeScaling};

#[derive(Clone, Copy)]
pub(super) struct Window {
    s: I,
    upper: f64,
}
// Restrict only by a proven physical constraint on the scale or shape.
// The transformed rectangle can be larger than the true image.
fn clip(s: I, v: I) -> Option<I> {
    if !v.is_valid() {
        return Some(s);
    }
    let (a, b) = (s.lower().max(v.lower()), s.upper().min(v.upper()));
    (a <= b).then(|| I::new(a, b))
}
fn log_cap(logs: impl Iterator<Item = f64>, q: &[I]) -> Option<f64> {
    let mut total = I::ZERO;
    let mut n = 0;
    for (l, &v) in logs.zip(q) {
        total = total + (I::point(l) - v).fast_exp();
        n += 1;
    }
    let h = total.ln();
    (n == q.len() && h.is_valid()).then_some(h.upper())
}
fn direct(b: &OdeBands, s: I, q: &[I], goal: f64, conflict: Option<&Conflict>) -> Option<f64> {
    let logs = b.logs(s).ok()?;
    let raw = log_cap(logs.iter().map(|r| r.upper()), q)
        .or_else(|| log_price(logs.iter().copied(), q).map(I::upper));
    let raw = coupling::tighten(raw, logs.into_iter(), q, conflict)?;
    if raw <= goal || raw > goal + 2. || s.lower() == s.upper() {
        return Some(raw);
    }
    let Some(t) = b.tangent(s).ok().flatten() else {
        return Some(raw);
    };
    // At fixed attenuation the tangent sum is convex in scale. Each
    // endpoint may be bounded independently for all allowed attenuations.
    let side = |j| {
        let raw = log_cap(t.iter().map(|v| v[j]), q);
        coupling::tighten(raw, t.iter().map(|v| I::point(v[j])), q, conflict)
    };
    match (side(0), side(1)) {
        (Some(a), Some(b)) => Some(raw.min(a.max(b))),
        _ => Some(raw),
    }
}
/// The caps are in log-price units. A failed cap always retains
/// the inherited value (possibly infinity). Midpoint tests only
/// govern whether to spend more time on scale or return to shape.
struct Budget {
    work: OdeWork,
    options: OdeOptions,
    maximum: f64,
    threshold: f64,
}
impl Budget {
    fn room(&self) -> bool {
        self.work.boxes < self.options.max_boxes
    }
    /// A subset upper is never compared with the goal until all
    /// frozen patient contributions have been restored, even on a
    /// zero-width scale probe.
    fn reduce_live(
        &mut self,
        windows: &mut Vec<Window>,
        limit: usize,
        charge: Option<&Inherited>,
        mut eval: impl FnMut(I) -> Option<f64>,
    ) {
        self.reduce(windows, limit, |s| {
            let p = eval(s)?;
            match charge {
                Some(h) => h.restore(p),
                None => Some(p),
            }
        });
    }
    fn reduce(
        &mut self,
        windows: &mut Vec<Window>,
        limit: usize,
        mut eval: impl FnMut(I) -> Option<f64>,
    ) {
        let mut todo = windows.drain(..).rev().map(|r| (r, 0)).collect::<Vec<_>>();
        let mut tries = 0;
        while let Some((mut w, level)) = todo.pop() {
            if w.upper <= self.threshold {
                self.maximum = self.maximum.max(w.upper);
                continue;
            }
            if !self.room() || tries >= limit {
                windows.push(w);
                windows.extend(todo.into_iter().rev().map(|v| v.0));
                break;
            }
            self.work.boxes += 1;
            self.work.scale_checks += 1;
            tries += 1;
            if let Some(u) = eval(w.s).filter(|x| x.is_finite()) {
                w.upper = w.upper.min(u);
            }
            if w.upper <= self.threshold {
                self.maximum = self.maximum.max(w.upper);
                continue;
            }
            let m = w.s.midpoint();
            if level >= 8 || !self.room() || tries >= limit || !(w.s.lower() < m && m < w.s.upper())
            {
                windows.push(w);
                continue;
            }
            self.work.boxes += 1;
            self.work.scale_checks += 1;
            tries += 1;
            if eval(I::point(m)).is_some_and(|x| {
                x <= self.threshold || (w.upper > x + 0.15 && windows.len() + todo.len() < 24)
            }) {
                todo.push((
                    Window {
                        s: I::new(m, w.s.upper()),
                        ..w
                    },
                    level + 1,
                ));
                todo.push((
                    Window {
                        s: I::new(w.s.lower(), m),
                        ..w
                    },
                    level + 1,
                ));
            } else {
                windows.push(w);
            }
        }
    }
}

// An inexpensive, untrusted diagonal preconditioner for shape splitting.
// Estimate the total change in standardized outputs for equal changes
// in each chart coordinate. A derivative can guide a split, never
// justify eliminating a cell. Skipped and failed probes use unit weights.
fn chart_weights(
    model: &RegionalModel,
    domain: &Cell,
    p: usize,
    sites: &[Vec<f64>],
    b: &mut Budget,
) -> Vec<f64> {
    let d = domain.len();
    let unit = || vec![1.; d];
    if !(3..=16).contains(&d) || sites.is_empty() || b.options.max_boxes < 8192 {
        return unit();
    }
    let mut weight = vec![0.; d];
    let mut count = 0;
    for site in sites.iter().step_by(sites.len().div_ceil(3)) {
        let mut vec = vec![0.; d];
        for (j, &(a, h)) in domain.iter().enumerate() {
            if j == p {
                continue;
            }
            let mut probe = |t: f64| -> Option<Vec<f64>> {
                let mut x = site.iter().map(|&v| (v, v)).collect::<Vec<_>>();
                let c = if a > 0. && h / a > 4. && (h / a).is_finite() {
                    (site[j].ln() + t * (h / a).ln()).exp().clamp(a, h)
                } else {
                    (site[j] + t * (h - a)).clamp(a, h)
                };
                x[j] = (c, c);
                x[p] = (1., 1.);
                if !b.room() {
                    return None;
                }
                b.work.boxes += 1;
                let band = model.ode_bands(&x).ok()??;
                b.work.screens += 1;
                let rows = band.gaussians()?;
                Some(
                    rows.into_iter()
                        .flat_map(|r| r.readings.into_iter().map(|(_, a)| a.midpoint()))
                        .collect(),
                )
            };
            let (Some(left), Some(right)) = (probe(-0.005), probe(0.005)) else {
                return unit();
            };
            vec[j] = left
                .into_iter()
                .zip(right)
                .map(|(x, y)| (x - y).abs())
                .sum::<f64>();
        }
        let total: f64 = vec.iter().sum();
        if total > 0. && total.is_finite() {
            count += 1;
            for (to, r) in weight.iter_mut().zip(vec) {
                *to += r / total;
            }
        }
    }
    if count == 0 {
        return unit();
    }
    for v in &mut weight {
        *v = (*v * (d - 1) as f64 / (count as f64)).clamp(0.1, 5.);
    }
    weight[p] = 1.;
    weight
}

fn shape_axis(cell: &Cell, domain: &Cell, p: usize, weights: &[f64]) -> Option<(usize, f64, f64)> {
    cell.iter()
        .zip(domain)
        .enumerate()
        .filter_map(|(j, (&(l, h), &(a, b)))| {
            if j == p {
                return None;
            }
            let log = a > 0. && b / a > 4. && (b / a).is_finite();
            let m = if log {
                l.sqrt() * h.sqrt()
            } else {
                l.midpoint(h)
            };
            let m = if l < m && m < h { m } else { l.midpoint(h) };
            let width = if log {
                (h / l).ln() / (b / a).ln()
            } else {
                (h - l) / (b - a)
            };
            (l < m && m < h).then_some((j, m, width * weights[j]))
        })
        .max_by(|a, b| a.2.total_cmp(&b.2))
}

fn inherited(bands: &OdeBands, windows: &[Window], q: &[I], eps: f64) -> Option<Inherited> {
    let scale = windows.iter().map(|w| w.s).reduce(I::hull)?;
    let global = bands.logs(scale).ok()?;
    // Widely separated groups of scale windows are common. Refine
    // the hull by at most four closed groups. A failed trial keeps the
    // valid whole-scale charge.
    if windows.len() >= 2 && scale.upper() > scale.lower() * 1.08 {
        let mut combined: Option<Vec<I>> = None;
        for group in windows.chunks(windows.len().div_ceil(4)) {
            let range = group.iter().map(|w| w.s).reduce(I::hull)?;
            let Ok(logs) = bands.logs(range) else {
                return Inherited::choose(global, q, eps);
            };
            if let Some(r) = &mut combined {
                if r.len() != logs.len() {
                    return None;
                }
                for (v, w) in r.iter_mut().zip(logs) {
                    *v = v.hull(w);
                }
            } else {
                combined = Some(logs);
            }
        }
        Inherited::choose(combined?, q, eps)
    } else {
        Inherited::choose(global, q, eps)
    }
}

fn peak(w: &[Window]) -> f64 {
    w.iter().map(|r| r.upper).fold(f64::NEG_INFINITY, f64::max)
}

type ReducedDomain<'a> = (
    OdeScaling,
    Option<&'a Conflict>,
    Option<(usize, (f64, f64))>,
);

pub(super) fn cover(
    model: &RegionalModel,
    physical: &[(f64, f64)],
    given: &[Vec<f64>],
    dual: &[f64],
    goal: f64,
    options: OdeOptions,
    (scale, conflict, slab): ReducedDomain<'_>,
) -> Result<Outcome> {
    let p = scale.pivot;
    let domain = scale.transform(physical)?;
    // Keep the original shape widths for deciding when to integrate
    // and how to split. A thin slab is already a refinement of that box.
    let mut root = domain.clone();
    if let Some((k, (l, h))) = slab {
        ensure!(
            domain[k].0 <= l && l < h && h <= domain[k].1,
            "invalid transformed shape interval"
        );
        root[k] = (l, h);
    }
    let norm = |cell: &Cell| {
        let mut b = cell.clone();
        b[p] = (1., 1.);
        b
    };
    let breaks = model.ode_breaks(&norm(&domain))?;
    let q = dual.iter().map(|&x| I::point(x)).collect::<Vec<_>>();
    let mut sites = given
        .iter()
        .map(|x| scale.forward(x))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if let Some((k, (l, h))) = slab {
        // Only the untrusted anchors are rounded. The search domain
        // above is the entire closed slab including its two faces.
        sites.retain(|x| l <= x[k] && x[k] <= h);
    }
    let shape_sites = sites
        .iter()
        .map(|x| {
            let mut a = x.clone();
            a[p] = domain[p].0;
            a
        })
        .collect::<Vec<_>>();
    let mut queue = BinaryHeap::from([Node {
        cell: root,
        indices: (0..sites.len()).collect(),
        patch: None,
        enclosure: None,
        physical: None,
        chart: None,
        depth: 0,
        serial: 0,
        upper: f64::INFINITY,
        windows: vec![Window {
            s: I::new(domain[p].0, domain[p].1),
            upper: f64::INFINITY,
        }],
    }]);
    let mut b = Budget {
        work: OdeWork {
            cover: super::super::OdeCover::OneScale,
            ..Default::default()
        },
        options,
        maximum: f64::NEG_INFINITY,
        threshold: goal,
    };
    let weights = chart_weights(model, &domain, p, &sites, &mut b);
    use super::super::OdeCoordinates;
    let forced = options.coordinates == OdeCoordinates::Circuit;
    let can_pair = slab.is_none() && conflict.is_none();
    let automatic =
        options.coordinates == OdeCoordinates::Automatic && can_pair && model.output_count() > 1;
    let circuit = if forced || automatic {
        model.ode_circuit()?
    } else {
        None
    };
    if let Some(c) = circuit.as_ref().filter(|_| can_pair) {
        if let Some(g) = groups::Group::detect(c, &domain, p, &scale.partners) {
            if let Some(result) = twin::cover(
                model, c, &g, given, physical, &scale, &domain, &q, goal, &weights, options,
                &b.work,
            ) {
                return result;
            }
        }
    }
    // A speculative second scale can fail or not exist. Preserve the
    // ordinary one-scale algorithm in Automatic mode in that case.
    let circuit = circuit.filter(|_| forced);
    let mut next = 1;
    let mut reason = OdeStop::TargetNotMet;
    let mut first_failure = None;
    let mut proposal = None;
    let mut best_new = f64::NEG_INFINITY;
    let mut floor = f64::NEG_INFINITY;
    while let Some(mut node) = queue.pop() {
        if node.upper <= b.threshold {
            b.maximum = b.maximum.max(node.upper);
            continue;
        }
        if !b.room() {
            queue.push(node);
            reason = OdeStop::BoxLimit;
            break;
        }
        b.work.boxes += 1;
        b.work.shapes += 1;
        if let Some((j, at)) = node
            .event_cut(&breaks)
            .or_else(|| node.separate(&shape_sites, &domain))
        {
            queue.extend(node.split(j, at, &shape_sites, next));
            next += 2;
            continue;
        }
        let mut cell = node.cell.clone();
        for &(k, ratio) in &scale.partners {
            let h = I::new(cell[k].0, cell[k].1);
            let allowed = I::new(physical[k].0, physical[k].1);
            node.windows.retain_mut(|w| {
                if let Some(y) = clip(w.s, if ratio { h / allowed } else { allowed / h }) {
                    w.s = y;
                    true
                } else {
                    false
                }
            });
        }
        if !partners::contract(&mut node, &scale, physical) {
            continue;
        }
        if scale.partners.len() > 1 {
            cell.clone_from(&node.cell);
            node.indices.retain(|&j| {
                sites[j]
                    .iter()
                    .zip(&cell)
                    .all(|(&x, &(l, h))| l <= x && x <= h)
            });
        }
        let bands = circuit
            .as_ref()
            .and_then(|c| c.bands(&norm(&cell)).ok())
            .or_else(|| model.ode_bands(&norm(&cell)).ok().flatten());
        let fast = bands.as_ref().and_then(OdeBands::gaussians);
        if let Some(band) = &bands {
            b.work.screens += 1;
            let target = b.threshold;
            b.reduce(&mut node.windows, 256, |s| {
                fast.as_ref()
                    .and_then(|rows| gaussian::cap(rows, &q, s, target, conflict))
                    .or_else(|| direct(band, s, &q, target, conflict))
            });
            if node.windows.is_empty() {
                continue;
            }
            node.upper = peak(&node.windows);
        }
        let axis = shape_axis(&cell, &domain, p, &weights);
        let width = axis.map_or(0., |r| r.2);
        // A broad direct enclosure is useful even if no Taylor solve
        // is possible on this shape. Save AD for the narrow regions.
        let threshold = b.threshold;
        let interested = bands.is_none() || node.upper <= threshold + 0.3 || width < 0.015;
        if interested && b.work.patches < options.max_patches && b.room() {
            let mut center = if let Some(&j) = node.indices.first() {
                sites[j].clone()
            } else {
                cell.iter().map(|&(l, h)| l.midpoint(h)).collect::<Vec<_>>()
            };
            let largest = node
                .windows
                .iter()
                .max_by(|a, b| a.upper.total_cmp(&b.upper))
                .unwrap();
            if node.indices.is_empty() || !node.windows.iter().any(|w| w.s.contains(center[p])) {
                center[p] = largest.s.midpoint();
            }
            b.work.patches += 1;
            // The direct scale bands already cover the entire shape
            // and every surviving scale. Each new window is a subset.
            // Only independent patient prices can use this restriction.
            let reuse = if conflict.is_none()
                && fast.is_some()
                && options.coordinates == super::super::OdeCoordinates::Automatic
            {
                bands
                    .as_ref()
                    .and_then(|bands| inherited(bands, &node.windows, &q, options.tolerance))
            } else {
                None
            };
            let run = match &reuse {
                None => model.ode_shape_patch(&scale, &cell, &center),
                Some(r) => model.ode_shape_subset(&scale, &cell, &center, &r.live),
            };
            match run {
                Ok(patch) => {
                    b.work.regional_steps += patch.attempts();
                    let n = q.len();
                    let q = reuse.as_ref().map_or(&q, |r| &r.q);
                    b.work.patient_reuses += n - q.len();
                    let mut fast = fast;
                    if let (Some(r), Some(rows)) = (&reuse, &mut fast) {
                        let mut i = 0;
                        rows.retain(|_| {
                            let yes = r.live.binary_search(&i).is_ok();
                            i += 1;
                            yes
                        });
                    }
                    // A lower price from selected patients is a lower
                    // for the whole sum by positivity. It never eliminates
                    // a region. Use the original count for total tolerance.
                    if let Some(guide) = patch
                        .anchor_logs()
                        .ok()
                        .and_then(|v| coupling::guide(v.into_iter(), q, conflict))
                    {
                        let mut feasible = true;
                        let mut x = center.clone();
                        let v = I::point(center[p]).reciprocal();
                        feasible &= v.is_valid()
                            && v.lower() >= physical[p].0
                            && v.upper() <= physical[p].1;
                        x[p] = center[p].recip().clamp(physical[p].0, physical[p].1);
                        for &(k, ratio) in &scale.partners {
                            let a = if ratio {
                                I::point(center[k]) / I::point(center[p])
                            } else {
                                I::point(center[p]) * I::point(center[k])
                            };
                            feasible &= a.is_valid()
                                && a.lower() >= physical[k].0
                                && a.upper() <= physical[k].1;
                            x[k] = if ratio {
                                center[k] / center[p]
                            } else {
                                center[p] * center[k]
                            }
                            .clamp(physical[k].0, physical[k].1);
                        }
                        if conflict.is_none() && guide > best_new && !given.contains(&x) {
                            // The projection can move a point, e.g. on
                            // K=H*s at an active physical face. Rank by
                            // a lower price at the actual proposed point.
                            let point = x.iter().map(|&z| (z, z)).collect::<Vec<_>>();
                            let value = scale
                                .transform(&point)
                                .ok()
                                .and_then(|y| patch.scores(&y).ok())
                                .and_then(|scores| log_price(scores.iter().map(|s| s.bound), q));
                            if let Some(v) = value.filter(|v| v.lower() > best_new) {
                                best_new = v.lower();
                                proposal = Some(x.clone());
                            }
                        }
                        if feasible {
                            // Without a coupling, this is a feasible log
                            // price. With one it is a trial tolerance for
                            // the relaxation only. Neither rejects a node.
                            if conflict.is_some() && guide > best_new && !given.contains(&x) {
                                // This is an untrusted guide for the relaxed problem.
                                // Its actual column will be replayed before attempting
                                // another dual reference. The highest uncoupled price
                                // may be irrelevant after applying pair inequalities.
                                proposal = Some(x);
                                best_new = guide;
                            }
                            floor = floor.max(guide);
                        }
                        if floor > goal {
                            b.threshold = floor + options.tolerance / (n as f64);
                        }
                    }
                    let before = b.work.scale_checks;
                    let target = reuse
                        .as_ref()
                        .map_or(b.threshold, |r| r.active_goal(b.threshold));
                    let shared = tangent::Tangent::new(&patch, p, q, &cell);
                    let planes =
                        if (shared.is_none() || !scale.partners.is_empty()) && fast.is_some() {
                            planes::Planes::new(&patch, &scale, q, &cell, physical)
                        } else {
                            None
                        };
                    if shared.is_some() || planes.is_some() {
                        b.reduce_live(&mut node.windows, 160, reuse.as_ref(), |s| {
                            let a = shared.as_ref().and_then(|t| t.coupled_cap(s, conflict));
                            if a.is_some_and(|x| x <= target) {
                                return a;
                            }
                            let limit = planes
                                .as_ref()
                                .zip(fast.as_deref())
                                .and_then(|(v, rows)| v.cap(s, rows));
                            a.into_iter().chain(limit).reduce(f64::min)
                        });
                    }
                    // If the direct and tangent tests both remain very
                    // loose a shape split is preferable to a costly
                    // quadratic aggregation on every scale window.
                    if (shared.is_none() && planes.is_none())
                        || peak(&node.windows) <= target + 0.08
                        || width < 0.009
                    {
                        b.reduce_live(&mut node.windows, 512, reuse.as_ref(), |s| {
                            cell[p] = (s.lower(), s.upper());
                            let mut restriction = None;
                            for &(k, ratio) in &scale.partners {
                                let (a, d) = node.cell[k];
                                let limits = physical[k];
                                let allowed = I::new(limits.0, limits.1);
                                let h = clip(
                                    I::new(a, d),
                                    if ratio { allowed * s } else { allowed / s },
                                )?;
                                cell[k] = (h.lower(), h.upper());
                                if restriction.is_none() {
                                    restriction = Some(price::Product {
                                        h: k,
                                        s: p,
                                        center_h: center[k],
                                        center_s: s.midpoint(),
                                        limits,
                                        ratio,
                                    });
                                }
                            }
                            if scale.partners.len() > 1 {
                                if let Some(h) = partners::cap(
                                    &patch, &scale, physical, &cell, q, target, conflict,
                                ) {
                                    return Some(h);
                                }
                            }
                            restricted(&patch, &cell, q, target, restriction, conflict)
                        });
                    }
                    b.work.reused += b.work.scale_checks - before;
                }
                Err(e) => {
                    b.work.failed_patches += 1;
                    first_failure.get_or_insert_with(|| e.to_string());
                }
            }
        } else if bands.is_none() && b.work.patches >= options.max_patches {
            queue.push(node);
            reason = OdeStop::PatchLimit;
            break;
        }
        if node.windows.is_empty() {
            continue;
        }
        node.upper = peak(&node.windows);
        if node.upper <= b.threshold {
            b.maximum = b.maximum.max(node.upper);
            continue;
        }
        let Some((j, at, _)) = axis else {
            queue.push(node);
            reason = OdeStop::ResolutionLimit;
            break;
        };
        queue.extend(node.split(j, at, &shape_sites, next));
        next += 2;
    }
    if queue.is_empty() && floor > goal {
        reason = OdeStop::ReferenceLimit;
    }
    b.work.open = queue.len();
    b.work.unbounded = queue.iter().filter(|n| !n.upper.is_finite()).count();
    if let Some(node) = queue.peek() {
        b.maximum = b.maximum.max(node.upper);
    }
    ensure!(b.maximum != f64::NEG_INFINITY, "empty scaled ODE cover");
    Ok(Outcome {
        maximum: b.maximum.is_finite().then_some(b.maximum),
        stop: reason,
        work: b.work,
        first_failure,
        proposal,
    })
}
