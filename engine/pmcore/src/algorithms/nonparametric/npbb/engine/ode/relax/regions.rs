//! Optional subdivision of the retained parameters before re-computing
//! the omitted-response losses. The same closed cells are used for every
//! omitted bin. A dictionary can miss a cell, the upper cover cannot.
use super::{
    envelopes, ranges, Conflict, OdeProjection, ProjectOptions, RegionalModel, Result, Theta,
};
use anyhow::{ensure, Context};
use pharmsol::regions::{OdeScale, OdeScaling};
mod adaptive;
mod conditioned;
mod guides;
pub(super) mod local;

type Cell = Vec<(f64, f64)>;
// A single common residual embedding gives
//   w C_i+C_j >= w h_i+h_j+w/(1+w) D_ij.
// h and D must come from the same shift. Only the resulting *total*
// cost may be combined with independent outer relaxations by maximum.
//
// Why 15? Put x=sqrt((C_i-h_i)/D), y=(C_j-h_j)/D. On [0,1] the
// tangents to (1-x)^2 in x^2 at t=1/(1+w) miss by (x-t)^2/t.
// The w=3 tangent starts at t0=1/4. Over [0,t0] adding a steeper
// tangent leaves worst error max(t,(sqrt(t0)-sqrt(t))^2), minimized
// at t=t0/4 or w=15. This choice never enters the validity proof.
fn include_distances(
    simple: &mut [Vec<f64>],
    weighted: &mut [Vec<f64>],
    steep: &mut [Vec<f64>],
    shifts: &[f64],
    distance: &[Vec<f64>],
) {
    use super::I;
    let n = shifts.len();
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let a = I::point(shifts[i]);
            let b = I::point(shifts[j]);
            let d = I::point(distance[i][j]);
            let s = a + b + I::point(0.5) * d;
            let t = I::point(3.) * a + b + I::point(0.75) * d;
            if s.is_valid() {
                simple[i][j] = simple[i][j].max(s.lower());
            }
            if t.is_valid() {
                weighted[i][j] = weighted[i][j].max(t.lower());
            }
            if !steep.is_empty() {
                let z = I::point(15.) * a + b + I::point(0.9375) * d;
                if z.is_valid() {
                    steep[i][j] = steep[i][j].max(z.lower());
                }
            }
        }
    }
}
struct Slice {
    domain: Cell,
    gain: Vec<f64>,
    fraction: f64,
}

#[derive(Clone, Copy)]
pub(super) struct Slab {
    pub map: OdeScale,
    pub bounds: (f64, f64),
}

impl Slab {
    // Trial membership is only for the reference and the anchors. Use
    // the same rounded coordinate as the scaled search for these guides.
    pub fn contains(&self, x: &[f64]) -> bool {
        let Some(k) = self.map.paired else {
            return false;
        };
        self.map
            .forward(x)
            .is_ok_and(|z| self.bounds.0 <= z[k] && z[k] <= self.bounds.1)
    }
}

pub(super) struct Partition {
    pub axis: Option<usize>,
    pub cells: Vec<Cell>,
    pub offsets: Vec<Vec<f64>>,
    pub caps: Vec<Option<Conflict>>,
    pub tails: Vec<Vec<local::Tail>>,
    pub screenings: usize,
    pub shifted_pairs: usize,
    pub improved_pairs: usize,
    pub linked_pairs: usize,
    pub linked_rows: usize,
    pub slabs: Vec<Option<Slab>>,
    pub pairs: usize,
    pub slices: usize,
}

// Partition the exact projected image, not its physical bounding box.
// The endpoints are choices of real cuts. Only their order and the two
// enclosing outer faces are required for coverage.
fn log_slabs((l, h): (f64, f64), count: usize) -> Result<Vec<(f64, f64)>> {
    ensure!(
        l > 0. && l < h && h.is_finite() && count > 0,
        "invalid projection shape"
    );
    let mut left = l;
    let mut intervals = vec![];
    for j in 1..count {
        let f = j as f64 / count as f64;
        let x = ((1. - f) * l.ln() + f * h.ln()).exp();
        if left < x && x < h {
            intervals.push((left, x));
            left = x;
        }
    }
    intervals.push((left, h));
    Ok(intervals)
}

struct Shapes {
    map: OdeScale,
    full: OdeScaling,
    partner: usize,
    physical: Cell,
}

impl Shapes {
    fn new(model: &RegionalModel, p: &OdeProjection, domain: &[(f64, f64)]) -> Result<Self> {
        let physical = p.parameters.iter().map(|&j| domain[j]).collect::<Cell>();
        for map in p.model.ode_scales(&physical)? {
            let Some(k) = map.paired else {
                continue;
            };
            if let Some(full) = model.ode_projection_scaling(&p.outputs, domain, map)? {
                return Ok(Self {
                    map,
                    full,
                    partner: p.parameters[k],
                    physical,
                });
            }
        }
        anyhow::bail!("no paired scaling preserves the omitted outputs");
    }

    fn parts(
        &self,
        model: &RegionalModel,
        p: &OdeProjection,
        domain: &[(f64, f64)],
        count: usize,
        work: Option<&mut guides::Guides>,
    ) -> Result<Vec<Slice>> {
        let mut normalized = self.full.transform(domain)?;
        // The inverse scale is for retained prediction pricing. The
        // actual normalized equations have pivot one in every slab.
        normalized[self.full.pivot] = (1., 1.);
        let mut parts = vec![];
        let mut slabs = log_slabs(normalized[self.partner], count)?;
        if let Some(guide) = work.filter(|g| g.limits.linked) {
            slabs = guide.adapt(slabs);
        }
        for bounds in slabs {
            normalized[self.partner] = bounds;
            let local = model.ode_ordered_projection(&p.outputs, &normalized)?;
            let gain = local
                .order_gain
                .iter()
                .zip(&p.order_gain)
                .map(|(&a, &b)| a.max(b))
                .collect();
            parts.push(Slice {
                domain: normalized.clone(),
                gain,
                fraction: 1. / count as f64,
            });
        }
        Ok(parts)
    }
}

fn bisect(l: f64, h: f64) -> Option<f64> {
    let x = if l > 0. && h / l > 2. {
        l.sqrt() * h.sqrt()
    } else {
        l.midpoint(h)
    };
    (x > l && x < h).then_some(x)
}

impl Slice {
    fn candidate(
        &self,
        model: &RegionalModel,
        p: &OdeProjection,
    ) -> Result<Option<(f64, Self, Self)>> {
        let mut best = None;
        let mut score = 0.;
        let mut child = self.domain.clone();
        for &j in &p.parameters {
            let (l, h) = self.domain[j];
            let Some(x) = bisect(l, h) else {
                continue;
            };
            let mut evaluate = |a, b| -> Result<Slice> {
                child[j] = (a, b);
                let projection = model.ode_ordered_projection(&p.outputs, &child)?;
                let gain = projection
                    .order_gain
                    .iter()
                    .zip(&self.gain)
                    .map(|(&x, &y)| x.max(y))
                    .collect();
                Ok(Slice {
                    domain: child.clone(),
                    gain,
                    fraction: self.fraction * 0.5,
                })
            };
            let low = evaluate(l, x)?;
            let high = evaluate(x, h)?;
            child[j] = (l, h);
            let mut value = low
                .gain
                .iter()
                .zip(&high.gain)
                .zip(&self.gain)
                .map(|((&a, &b), &c)| (a - c).min(20.) + (b - c).min(20.))
                .sum::<f64>()
                * self.fraction;
            if value <= 0. {
                // A wide interval can mask the effect of any single cut
                // until its children are cut again. Probe its endpoints
                // for prioritization only. Both real children still use
                // the entire closed halves when proving their losses.
                let mut probe = self.domain.clone();
                for y in [l, h] {
                    probe[j] = (y, y);
                    let edge = model.ode_ordered_projection(&p.outputs, &probe)?;
                    let at = edge
                        .order_gain
                        .iter()
                        .zip(&self.gain)
                        .map(|(a, b)| (a - b).clamp(0., 20.))
                        .sum::<f64>();
                    value += at * 0.1 * self.fraction;
                }
            }
            if value > score {
                score = value;
                best = Some((score, low, high));
            }
        }
        Ok(best)
    }
}

pub(super) fn plan(
    model: &RegionalModel,
    p: &OdeProjection,
    box_: &[(f64, f64)],
    cfg: ProjectOptions,
    scaled: bool,
    convolution: Option<(&Theta, super::Convolution)>,
) -> Result<Partition> {
    let (axis, ordinary) = envelopes(model, p, box_, cfg.bins)?;
    let shapes = scaled.then(|| Shapes::new(model, p, box_)).transpose()?;
    let mut work = shapes
        .as_ref()
        .zip(convolution)
        .map(|(s, (dictionary, limits))| guides::Guides::new(s, p, dictionary, limits));
    let mut parts = if let Some(s) = &shapes {
        s.parts(model, p, box_, cfg.slices, work.as_mut())?
    } else {
        vec![Slice {
            domain: box_.to_vec(),
            gain: p.order_gain.clone(),
            fraction: 1.,
        }]
    };
    let mut next = Vec::new();
    if shapes.is_none() && cfg.slices > 1 {
        next.push(parts[0].candidate(model, p)?);
    }
    while parts.len() < cfg.slices {
        let Some((j, _)) = next
            .iter()
            .enumerate()
            .filter_map(|(j, t)| Some((j, t.as_ref()?.0)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            break;
        };
        let (_, low, high) = next.swap_remove(j).unwrap();
        parts.swap_remove(j);
        if parts.len() + 2 < cfg.slices {
            next.push(low.candidate(model, p)?);
            next.push(high.candidate(model, p)?);
        }
        parts.push(low);
        parts.push(high);
    }
    let slices = parts.len();
    let n = model.subject_count();
    // Bound the memory used by dense optional pair tables. Any omitted
    // pair inequality only enlarges the relaxation.
    let pair_ok = cfg.pairs && n <= 512 && n * n * slices * ordinary.len() <= 1_048_576;
    // Each ordered pair contributes at most six finite switching
    // locations, each with n f64 coefficients. Limit their total storage
    // across the complete cover, not separately within each region.
    let cache = pair_ok && n <= 64 && n * n * n * slices * ordinary.len() <= 2_097_152;
    // One extra switch per pair in the linked profile only. Respect
    // the same total storage ceiling across all cells.
    let steep_ok = cache
        && convolution.is_some_and(|(_, c)| c.linked)
        && n * n * n * slices * ordinary.len() * 7 <= 6 * 2_097_152;
    let base = if pair_ok {
        model.ode_pair_costs(&p.outputs, box_)?
    } else {
        vec![]
    };
    let mut offsets = vec![];
    let mut cells = vec![];
    let mut caps = vec![];
    let mut tails = vec![];
    let mut screenings = 0;
    let mut shifted_pairs = 0;
    let mut improved_pairs = 0;
    let mut linked_pairs = 0;
    let mut linked_rows = 0;
    let mut slabs = vec![];
    // A compensating omitted coordinate may itself be partitioned.
    // Transform each *physical* bin afresh, with its full pivot range.
    let grid = axis
        .map(|j| -> Result<_> {
            let mut g = ranges(box_[j].0, box_[j].1, cfg.bins);
            if let Some(s) = &shapes {
                let mut domain = box_.to_vec();
                for bounds in &mut g {
                    domain[j] = *bounds;
                    *bounds = s.full.transform(&domain)?[j];
                }
            }
            Ok(g)
        })
        .transpose()?;
    let mut seen = base.clone();
    let mut remaining = 2_097_152_usize;
    for mut part in parts {
        let retained = if let Some(s) = &shapes {
            s.physical.clone()
        } else {
            p.parameters
                .iter()
                .map(|&j| part.domain[j])
                .collect::<Cell>()
        };
        let slab = shapes.as_ref().map(|s| Slab {
            map: s.map,
            bounds: part.domain[s.partner],
        });
        let mut conditional = vec![];
        let mut labels = conditioned::Conditional::default();
        let mut linked = vec![];
        let mut profiles = vec![];
        if let Some((guide, s)) = work.as_ref().zip(slab) {
            let budgets = guide.individual(s);
            let limit = guide.limits.local_boxes;
            let link = guide.limits.linked && pair_ok && n <= 64;
            if budgets.iter().any(|&v| v > 0) {
                if link && steep_ok {
                    labels = conditioned::Conditional::new(
                        &part.domain,
                        axis,
                        grid.as_deref(),
                        guide.members(
                            s,
                            &budgets,
                            budgets
                                .iter()
                                .filter(|&&b| b > 0)
                                .count()
                                .clamp(12, super::pair::labels::LIMIT),
                        ),
                        &mut remaining,
                    );
                }
                let local = shapes.as_ref().filter(|_| limit > 0).and_then(|shapes| {
                    local::neighborhoods(shapes, p, &part.domain, &guide.scores, &budgets, limit)
                });
                if let Some((regions, count)) = local {
                    screenings += count;
                    let mut only = vec![0; budgets.len()];
                    let group = if link {
                        let domains = regions.iter().map(|r| r.domain.clone()).collect::<Vec<_>>();
                        let (costs, constraints, marks) =
                            labels.collect(model, &p.outputs, &domains, &budgets)?;
                        linked = constraints;
                        profiles = marks;
                        Some(costs)
                    } else {
                        None
                    };
                    for (j, region) in regions.into_iter().enumerate() {
                        if budgets[j] == 0 {
                            continue;
                        }
                        let g = if let Some(gains) = &group {
                            gains[j]
                        } else {
                            only[j] = budgets[j];
                            let g =
                                model.ode_convolution_costs(&p.outputs, &region.domain, &only)?[j];
                            only[j] = 0;
                            g
                        };
                        if let Some(t) = region.outside {
                            conditional.push((j, g, t));
                        } else {
                            part.gain[j] = part.gain[j].max(g);
                        }
                    }
                } else {
                    // This cost holds over the entire unbinned omitted
                    // domain. Reuse it in each physical bin by maximum.
                    let extra = if link {
                        let domains = vec![part.domain.clone(); n];
                        let (costs, constraints, marks) =
                            labels.collect(model, &p.outputs, &domains, &budgets)?;
                        linked = constraints;
                        profiles = marks;
                        costs
                    } else {
                        model.ode_convolution_costs(&p.outputs, &part.domain, &budgets)?
                    };
                    for (g, x) in part.gain.iter_mut().zip(extra) {
                        *g = g.max(x);
                    }
                }
            }
        }
        let localized = slices > 1 || shapes.is_some();
        let mut pairs = if localized && pair_ok {
            let mut b = model.ode_pair_costs(&p.outputs, &part.domain)?;
            for ((row, orig), all) in b.iter_mut().zip(&base).zip(&mut seen) {
                for ((v, &old), present) in row.iter_mut().zip(orig).zip(all) {
                    *v = v.max(old);
                    *present = present.max(*v);
                }
            }
            b
        } else {
            base.clone()
        };
        let mut tilted = if pair_ok {
            model.ode_weighted_pair_costs(&p.outputs, &part.domain, 3.)?
        } else {
            vec![]
        };
        if let Some((guide, s)) = work.as_ref().zip(slab).filter(|_| pair_ok) {
            let requests = guide.pairs(s, &pairs);
            if !requests.is_empty() {
                // Unlike the individual gains, these costs cover the
                // entire slab. No local tail is needed for a pair.
                let shifted = if guide.limits.linked {
                    model.ode_linked_shifted_pair_costs(&p.outputs, &part.domain, &requests)?
                } else {
                    model.ode_shifted_pair_costs(&p.outputs, &part.domain, &requests)?
                };
                shifted_pairs += requests.len();
                for ((i, j, _), [both, left, right]) in requests.into_iter().zip(shifted) {
                    if both > pairs[i][j] || left > tilted[i][j] || right > tilted[j][i] {
                        improved_pairs += 1;
                    }
                    for (a, b, w) in [(i, j, left), (j, i, right)] {
                        pairs[a][b] = pairs[a][b].max(both);
                        seen[a][b] = seen[a][b].max(both);
                        tilted[a][b] = tilted[a][b].max(w);
                    }
                }
            }
        }
        // A conditional row can use a subject even when every scalar
        // pair gain was already attained by a whole-domain constraint.
        // Restore the entire omitted contribution of each local table
        // outside its own box before combining any anchor profiles.
        if !cache {
            profiles.clear();
        }
        let mut off_box = vec![false; n];
        // A conditional pair may improve only after subdividing.
        // Restore every participant's entire off-domain contribution.
        labels.mark(&mut off_box);
        for (i, rows) in &profiles {
            linked_rows += rows.len();
            off_box[*i] = true;
            for row in rows {
                for (active, &cost) in off_box.iter_mut().zip(row) {
                    *active |= cost > 0.;
                }
            }
        }
        for (i, j, [both, left, right]) in linked {
            if both <= pairs[i][j] && left <= tilted[i][j] && right <= tilted[j][i] {
                continue;
            }
            linked_pairs += 1;
            for (a, b, w) in [(i, j, left), (j, i, right)] {
                off_box[a] = true;
                pairs[a][b] = pairs[a][b].max(both);
                seen[a][b] = seen[a][b].max(both);
                tilted[a][b] = tilted[a][b].max(w);
            }
        }
        for (i, cost) in ordinary.iter().enumerate() {
            let mut value = cost
                .iter()
                .zip(&part.gain)
                .map(|(&a, &b)| a.max(b))
                .collect::<Vec<_>>();
            let mut here = None;
            if let Some(j) = axis {
                part.domain[j] = grid.as_ref().context("missing omitted grid")?[i];
                if localized {
                    let local = model.ode_ordered_projection(&p.outputs, &part.domain)?;
                    for (g, x) in value.iter_mut().zip(local.order_gain) {
                        *g = g.max(x);
                    }
                }
                // Costs from a broad parent remain valid. A narrower
                // common baseline can strengthen a pair even when both
                // individual costs were already bounded in this bin.
                if pair_ok {
                    let mut a = model.ode_pair_costs(&p.outputs, &part.domain)?;
                    let mut b = model.ode_weighted_pair_costs(&p.outputs, &part.domain, 3.)?;
                    for u in 0..n {
                        for v in 0..n {
                            a[u][v] = a[u][v].max(pairs[u][v]);
                            b[u][v] = b[u][v].max(tilted[u][v]);
                            seen[u][v] = seen[u][v].max(a[u][v]);
                        }
                    }
                    here = Some((a, b));
                }
            }
            let mut steep = if steep_ok {
                model.ode_weighted_pair_costs(&p.outputs, &part.domain, 15.)?
            } else {
                vec![]
            };
            if cache {
                let gains = if scaled {
                    model.ode_shape_filter_costs(&p.outputs, &part.domain, 12)?
                } else {
                    model.ode_filter_costs(&p.outputs, &part.domain, 12)?
                };
                for (g, x) in value.iter_mut().zip(gains) {
                    *g = g.max(x);
                }
                let (simple, weighted) =
                    here.get_or_insert_with(|| (pairs.clone(), tilted.clone()));
                for shifted in [false, true] {
                    if let Ok((h, d)) = model.ode_group_distances(&p.outputs, &part.domain, shifted)
                    {
                        include_distances(simple, weighted, &mut steep, &h, &d);
                    }
                }
            }
            let mut correction = vec![];
            for &(j, g, t) in &conditional {
                if off_box[j] {
                    correction.push(local::Tail::whole(j, value[j], t));
                    value[j] = value[j].max(g);
                } else if g > value[j] {
                    correction.push(local::Tail::new(j, value[j], g, t));
                    value[j] = g;
                }
            }
            tails.push(correction);
            let (pi, pj) = here.as_ref().map_or((&pairs, &tilted), |(a, b)| (a, b));
            let mut cap = if !profiles.is_empty() {
                Conflict::prepare_linked(pi, pj, &steep, &profiles, &value, cache)
            } else if steep.is_empty() {
                Conflict::prepare(pi, pj, &value, cache)
            } else {
                Conflict::prepare_steep(pi, pj, &steep, &value, cache)
            };
            labels.attach(i, &mut cap, &value, pi, pj, &steep);
            caps.push(cap);
            offsets.push(value);
            cells.push(retained.clone());
            slabs.push(slab);
        }
    }
    let pairs = seen.iter().flatten().filter(|&&c| c > 0.).count() / 2;
    Ok(Partition {
        axis,
        cells,
        offsets,
        caps,
        tails,
        screenings,
        shifted_pairs,
        improved_pairs,
        linked_pairs,
        linked_rows,
        slabs,
        pairs,
        slices,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn transformed_slabs_include_both_faces_even_at_adjacent_floats() {
        for (lo, hi) in [(0.001, 12.), (1., 1_f64.next_up()), (1e-310, 1e-300)] {
            for n in [1, 3, 64] {
                let slabs = super::log_slabs((lo, hi), n).unwrap();
                assert_eq!(slabs.first().unwrap().0, lo);
                assert_eq!(slabs.last().unwrap().1, hi);
                assert!(slabs.iter().all(|&(a, b)| a < b));
                assert!(slabs.windows(2).all(|p| p[0].1 == p[1].0));
            }
        }
    }
}
