//! A structural single-rate response bound for the ordinary physical
//! queue. Each parameter box maps to a rectangle containing every
//! (rate, coefficient) pair. No inversion or independence is assumed.
mod gaussian;
use super::{Node, Problem, RegionalModel, Result, Visit};
use anyhow::ensure;
use pharmsol::regions::{rounding_supported, Interval as I, Jet, Responses};
use rayon::prelude::*;
type Rect = [I; 2];
// Each knot stores a value and two derivatives, each interval one
// second derivative. Bound the total payload even on large calendars.
fn bands(designs: usize) -> Option<usize> {
    let capacity = 262_144_usize.checked_div(designs)?.checked_sub(1)?.min(512);
    (capacity > 0).then(|| 1usize << capacity.ilog2())
}
fn p(x: f64) -> I {
    I::point(x)
}
fn valid(x: I) -> Option<I> {
    x.is_valid().then_some(x)
}
fn intersect(x: I, y: I) -> Option<I> {
    valid(x)?;
    valid(y)?;
    valid(I::new(x.lower().max(y.lower()), x.upper().min(y.upper())))
}
fn half(x: I) -> I {
    (p(x.upper()) - p(x.lower())) * p(0.5)
}
fn centre(x: I) -> I {
    p(x.lower()) * p(0.5) + p(x.upper()) * p(0.5)
}
#[derive(Clone, Copy)]
struct Line {
    k: I,
    g: Rect,
}
impl Line {
    fn constant(x: I) -> Self {
        Self {
            k: x,
            g: [I::ZERO; 2],
        }
    }
    fn add(self, r: Self) -> Self {
        Self {
            k: self.k + r.k,
            g: [self.g[0] + r.g[0], self.g[1] + r.g[1]],
        }
    }
    fn mul(self, d: I) -> Self {
        Self {
            k: self.k * d,
            g: [self.g[0] * d, self.g[1] * d],
        }
    }
    fn range(self) -> I {
        self.k + I::symmetric(self.g[0].magnitude()) + I::symmetric(self.g[1].magnitude())
    }
    fn checked(self) -> Option<Self> {
        valid(self.range())?;
        Some(self)
    }
}
// Exact-form derivatives with respect to normalized box coordinates.
struct Shape {
    corners: [I; 4],
    first: Rect,
    second: Rect,
}
struct Prediction {
    shape: Option<Shape>,
    // All coordinates use the same normalized displacement.
    range: I,
    line: Line,
}
impl Prediction {
    fn new(raw: I, line: Line, log: bool) -> Option<Self> {
        let raw = intersect(raw, line.range())?;
        if !log {
            return Some(Self {
                range: raw,
                line,
                shape: None,
            });
        }
        let range = valid(raw.ln())?;
        // Concave log lies above its chord and below a parallel
        // tangent. Bound log(x)-s*x via its stationary point and endpoints.
        let s = if raw.lower() == raw.upper() {
            1. / raw.lower()
        } else {
            (range.upper() - range.lower()) / (raw.upper() - raw.lower())
        };
        if !s.is_finite() || s <= 0. {
            return Some(Self {
                shape: None,
                range,
                line: Line::constant(range),
            });
        }
        let s = p(s);
        let l = p(range.lower()) - s * p(raw.lower());
        // At the right endpoint use a downward log for the lower bound.
        let h0 = p(raw.upper()).ln() - s * p(raw.upper());
        let upper = -s.ln() - I::ONE;
        valid(l)?;
        valid(h0)?;
        valid(upper)?;
        let error = valid(I::new(l.lower().min(h0.lower()), upper.upper()))?;
        Some(Self {
            shape: None,
            range,
            line: line.mul(s).add(Line::constant(error)).checked()?,
        })
    }
}
struct Scalar {
    // Endpoint values and second derivatives on a uniform grid.
    knots: Vec<f64>,
    nodes: Vec<Vec<Jet>>,
    curvature: Vec<Vec<I>>,
}
fn lattice(range: I, n: usize) -> Option<Vec<f64>> {
    let (a, b) = (range.lower(), range.upper());
    if !range.is_valid() || a >= b {
        return None;
    }
    let mut knots = vec![a];
    for i in 1..n {
        let t = i as f64 / n as f64;
        let x = a + (b - a) * t;
        if !x.is_finite() || x <= knots[i - 1] || x >= b {
            return None;
        }
        knots.push(x);
    }
    knots.push(b);
    Some(knots)
}
impl Scalar {
    fn build(r: &Responses, k: I) -> Option<Self> {
        let mut n = bands(r.designs())?;
        let knots = loop {
            if let Some(v) = lattice(k, n) {
                break v;
            }
            if n == 1 {
                return None;
            }
            n /= 2;
        };
        let rows = (0..r.designs())
            .into_par_iter()
            .map(|j| {
                if !rounding_supported() {
                    return None;
                }
                let mut v = vec![];
                let mut c = vec![];
                for (i, &x) in knots.iter().enumerate() {
                    v.push(r.basis(j, p(x))?);
                    if i > 0 {
                        c.push(r.basis(j, I::new(knots[i - 1], x))?.second);
                    }
                }
                Some((v, c))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Option<Vec<_>>>()?;
        let (nodes, curvature) = rows.into_iter().unzip();
        Some(Self {
            knots,
            nodes,
            curvature,
        })
    }
    fn predictions(
        &self,
        [k, c]: Rect,
        r: &Responses,
        calls: &mut usize,
    ) -> Option<Vec<Prediction>> {
        let left = self
            .knots
            .partition_point(|&x| x <= k.lower())
            .saturating_sub(1)
            .min(self.knots.len() - 2);
        let right = self
            .knots
            .partition_point(|&x| x < k.upper())
            .max(left + 1)
            .min(self.knots.len() - 1);
        let mid = k.midpoint();
        let mut base = self.knots.partition_point(|&x| x < mid).clamp(left, right);
        if base > left && mid - self.knots[base - 1] < self.knots[base] - mid {
            base -= 1;
        }
        let delta = centre(k) - p(self.knots[base]);
        let radius = half(k);
        // A fixed knot can be a finite distance from a limiting point.
        // Refresh the midpoint jet when Taylor transport from that knot
        // is longer than twice the local radius. This restores contraction.
        let renew = delta.magnitude() > 2. * radius.magnitude();
        let edge = |x: f64| {
            let i = self.knots.partition_point(|&v| v < x).clamp(left, right);
            let j = if i > left && x - self.knots[i - 1] < self.knots[i] - x {
                i - 1
            } else {
                i
            };
            (j, p(x) - p(self.knots[j]))
        };
        let endpoints = [edge(k.lower()), edge(k.upper())];
        let c0 = centre(c);
        let ch = half(c);
        self.nodes
            .iter()
            .enumerate()
            .map(|(j, nodes)| {
                let (z, origin, delta) = if renew {
                    *calls += 1;
                    let origin = centre(k);
                    (r.basis(j, origin)?, origin, I::ZERO)
                } else {
                    (nodes[base], p(self.knots[base]), delta)
                };
                let d2 = self.curvature[j][left..right]
                    .iter()
                    .copied()
                    .reduce(I::hull)?;
                // Transport the Taylor data to the actual cell midpoint.
                let v = z.value + delta * z.first + p(0.5) * d2 * delta.square();
                let dv = (z.first + d2 * delta) * radius;
                let rem = p(0.5) * d2 * I::new(0., radius.square().upper());
                let line = Line {
                    k: v * c0 + c * rem + I::symmetric((dv * ch).magnitude()),
                    g: [dv * c0, v * ch],
                }
                .checked()?;
                // A broad linear image can cross zero even when every
                // physical response is positive. Prove positivity from
                // the direct interval expression before taking a log.
                let raw = if r.log_scale() && line.range().lower() <= 0. {
                    *calls += 1;
                    c * r.basis(j, k)?.value
                } else {
                    line.range()
                };
                let mut pred = Prediction::new(raw, line, r.log_scale())?;
                if !r.log_scale() {
                    let [lo, hi] = [0usize, 1].map(|edge| {
                        let (i, d) = endpoints[edge];
                        let (y, d) = if renew {
                            let end = if edge == 0 { k.lower() } else { k.upper() };
                            (z, p(end) - origin)
                        } else {
                            (nodes[i], d)
                        };
                        y.value + d * y.first + p(0.5) * d2 * d.square()
                    });
                    let slope = z.first + d2 * (k - origin);
                    let value = v + I::symmetric(dv.magnitude()) + rem;
                    let [l, h] = [p(c.lower()), p(c.upper())];
                    pred.shape = Some(Shape {
                        corners: [l * lo, l * hi, h * lo, h * hi],
                        first: [c * slope * radius, ch * value],
                        second: [c * d2 * radius.square(), I::ZERO],
                    });
                }
                Some(pred)
            })
            .collect()
    }
}
struct Patient {
    peak: f64,
    floor: f64,
    aff: Line,
    curvature: Rect,
    vertex: [I; 4],
}
struct BoxPrice {
    patients: Vec<Patient>,
}
impl BoxPrice {
    fn price(&self, q: &[f64]) -> Option<f64> {
        if self.patients.is_empty() {
            return Some(f64::NEG_INFINITY);
        }
        if self.patients.len() != q.len() || !rounding_supported() {
            return None;
        }
        let shift = self
            .patients
            .iter()
            .zip(q)
            .map(|(r, &s)| r.peak - s)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut weights = Vec::with_capacity(q.len());
        let mut scalar = I::ZERO;
        let mut joint = Line::constant(I::ZERO);
        for (row, &s) in self.patients.iter().zip(q) {
            let height = valid((p(row.peak) - p(s) - p(shift)).fast_exp())?;
            weights.push(height);
            scalar = scalar + height;
            joint = joint.add(row.aff.mul(height));
        }
        let mut x = valid(scalar)?.upper().min(valid(joint.range())?.upper());
        if let Some(y) = gaussian::clipped(&self.patients, &weights) {
            x = x.min(y);
        }
        if self.patients.iter().any(|r| r.curvature != [I::ZERO; 2]) {
            if let Some(y) = gaussian::interpolated(&self.patients, &weights) {
                x = x.min(y);
            }
        }
        valid(p(x).ln() + p(shift)).map(I::upper)
    }
}

pub(crate) struct RateCover {
    table: Scalar,
    model: Responses,
    root: Rect,
}

impl RateCover {
    pub(crate) fn build(model: &RegionalModel, domain: &[(f64, f64)]) -> Option<Self> {
        if !rounding_supported() {
            return None;
        }
        let map = model.responses()?;
        let parts = map.ranges(domain)?;
        let &[(c, k)] = parts.as_slice() else {
            return None;
        };
        if map.patients().len() != model.subject_count() || map.designs() == 0 {
            return None;
        }
        let table = Scalar::build(&map, k)?;
        Some(Self {
            table,
            model: map,
            root: [k, c],
        })
    }

    pub(super) fn nodes(&self) -> usize {
        self.model.designs() * (2 * self.table.knots.len() - 1)
    }

    fn price(&self, cell: &[(f64, f64)], q: &[I], calls: &mut usize) -> Option<(f64, Option<f64>)> {
        let parts = self.model.ranges(cell)?;
        let &[(c, k)] = parts.as_slice() else {
            return None;
        };
        // Clamp the outward image to the proven root image. Taylor
        // transport cannot leave the grid covered by the remainder table.
        let rect = [intersect(k, self.root[0])?, intersect(c, self.root[1])?];
        let pred = self.table.predictions(rect, &self.model, calls)?;
        let patients = self
            .model
            .patients()
            .iter()
            .map(|rows| {
                gaussian::patient(rows, &pred, true)
                    .or_else(|| gaussian::patient(rows, &pred, false))
            })
            .collect::<Option<Vec<_>>>()?;
        let floors = patients.iter().map(|r| p(r.floor));
        let floor = super::super::log_price(floors, q).map(I::lower);
        let reference = q.iter().map(|s| s.lower()).collect::<Vec<_>>();
        let cap = BoxPrice { patients }.price(&reference)?;
        Some((cap, floor))
    }
}

impl Visit {
    pub(super) fn rate(
        &mut self,
        p: &Problem<'_>,
        mut node: Node,
        cover: &RateCover,
        options: super::OdeOptions,
        threshold: f64,
    ) -> Result<()> {
        let Some((hi, floor)) = cover.price(&node.cell, p.q, &mut self.work.rate_nodes) else {
            // A failed numerical shortcut cannot remove any part of the box.
            return self.analytical(p, node, options, threshold);
        };
        self.work.screens += 1;
        self.work.boxes += 1;
        node.upper = node.upper.min(hi);
        if let Some(lo) = floor {
            ensure!(lo <= node.upper, "rate floor exceeds inherited cap");
            self.offer_midpoint(p, super::midpoint_site(&node.cell), lo);
        }
        self.finish_analytical(p, node, threshold);
        Ok(())
    }
}

#[test]
fn the_grid_scales_to_large_and_inexact_calendars() {
    assert_eq!(bands(0), None);
    assert_eq!(bands(1), Some(512));
    assert_eq!(bands(511), Some(512));
    assert_eq!(bands(512), Some(256));
    assert_eq!(bands(10000), Some(16));
    assert_eq!(bands(131072), Some(1));
    assert_eq!(bands(131073), None);
    assert_eq!(bands(usize::MAX), None);
}
