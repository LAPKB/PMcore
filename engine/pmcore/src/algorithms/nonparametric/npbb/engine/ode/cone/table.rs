//! Verified enclosure of an entire signed contrast of response curves.
//! The *same* scalar rate multiplies every reading within one component.
use super::{p, region::Region, valid, Responses, Row, I};
use anyhow::{ensure, Context, Result};
use pharmsol::regions::rounding_supported;
use rayon::prelude::*;

type Poly = [I; 9];

struct Band {
    rate: I,
    delta: I,
    basis: Vec<Poly>,
}

pub(super) struct Table {
    // All coefficient and rate ranges are simultaneous outer bounds.
    components: Vec<(I, I)>,
    total: I,
    pub vertices: Vec<Vec<I>>,
    bands: Vec<Band>,
}

fn evaluate(poly: &Poly, x: I) -> I {
    let mut y = poly[8];
    for a in poly[..8].iter().rev() {
        y = y * x + *a;
    }
    y
}

fn minimum(poly: &Poly, delta: I) -> Option<f64> {
    let left = I::new(delta.lower(), 0.);
    let right = I::new(0., delta.upper());
    Some(
        valid(evaluate(poly, left))?
            .lower()
            .min(valid(evaluate(poly, right))?.lower()),
    )
}

fn plus_scaled(dest: &mut Poly, x: I, h: &Poly) {
    for k in 0..=8 {
        dest[k] = dest[k] + x * h[k];
    }
}

fn touches(x: I, y: I) -> bool {
    x.lower() <= y.upper() && y.lower() <= x.upper()
}

fn knots(range: I, bins: usize) -> Option<Vec<f64>> {
    let (a, b) = (range.lower(), range.upper());
    if a == b {
        return Some(vec![a, b]);
    }
    let mut x = vec![a];
    for j in 1..bins {
        let w = j as f64 / bins as f64;
        let v = if a > 0. {
            ((1. - w) * a.ln() + w * b.ln()).exp()
        } else {
            (1. - w) * a + w * b
        };
        // Interior cuts are heuristics. Original endpoints and a shared
        // bit pattern on both sides of each cut give complete coverage.
        if v.is_finite() && v > *x.last()? && v < b {
            x.push(v);
        }
    }
    x.push(b);
    Some(x)
}

impl Band {
    fn build(r: &Responses, rate: I) -> Result<Self> {
        ensure!(rounding_supported(), "invalid response worker arithmetic");
        let center = p(rate.midpoint());
        let delta = valid(rate - center).context("invalid rate displacement")?;
        let mut basis = Vec::with_capacity(r.designs());
        for j in 0..r.designs() {
            let mut jet = r
                .basis_taylor(j, center)
                .context("response anchor unavailable")?;
            jet[8] = r
                .basis_taylor(j, rate)
                .context("response remainder unavailable")?[8];
            ensure!(
                evaluate(&jet, delta).is_valid(),
                "unresolved response segment"
            );
            basis.push(jet);
        }
        Ok(Self { rate, delta, basis })
    }
}

pub(super) struct Contrast {
    pub floor: f64,
    pub shift: Option<f64>,
}

impl Table {
    pub fn new(r: &Responses, vertices: &[Vec<(I, I)>], bins: usize) -> Result<Self> {
        let first = vertices.first().context("missing component vertices")?;
        ensure!(
            !first.is_empty() && first.len() == r.component_count(),
            "empty response"
        );
        let mut components = first.clone();
        let sum = |row: &[(I, I)]| super::verify::sum(row.iter().map(|v| v.0).collect());
        let mut total = sum(first);
        for row in &vertices[1..] {
            ensure!(
                row.len() == components.len(),
                "inconsistent component count"
            );
            total = total.hull(sum(row));
            for ((c, k), (d, l)) in components.iter_mut().zip(row) {
                *c = c.hull(*d);
                *k = k.hull(*l);
            }
        }
        ensure!(
            total.is_valid()
                && components
                    .iter()
                    .all(|(c, k)| c.is_valid() && c.lower() >= 0. && k.is_valid()),
            "invalid rate or coefficient"
        );
        let range = components.iter().map(|x| x.1).reduce(I::hull).unwrap();
        let grid = knots(range, bins).context("invalid rate grid")?;
        ensure!(
            r.designs()
                .checked_mul(grid.len() - 1)
                .is_some_and(|n| n <= 2_000_000),
            "response table too large, reduce segments"
        );
        let bands = grid
            .par_windows(2)
            .map(|pair| Band::build(r, I::new(pair[0], pair[1])))
            .collect::<Result<Vec<_>>>()?;
        // The global nonnegative coefficient vector remains in the convex
        // hull of these shared vertices even inside a smaller rate cell.
        // Equal interval vectors give identical bounds on a linear form.
        let mut coeffs = Vec::new();
        for row in vertices {
            let item = row.iter().map(|(x, _)| *x).collect::<Vec<_>>();
            if !coeffs.contains(&item) {
                coeffs.push(item)
            }
        }
        let table = Self {
            vertices: coeffs,
            components,
            total,
            bands,
        };
        if r.log_scale() {
            for j in 0..r.designs() {
                let v = table
                    .component_floor(|band| minimum(&band.basis[j], band.delta))
                    .context("invalid response range")?;
                ensure!(v > 0., "positive log argument not established");
            }
        }
        Ok(table)
    }

    pub fn root(&self) -> Region {
        Region {
            bands: self
                .components
                .iter()
                .map(|&(_, r)| {
                    let a = self.bands.iter().position(|b| touches(b.rate, r)).unwrap();
                    let z = self.bands.iter().rposition(|b| touches(b.rate, r)).unwrap();
                    (a, z)
                })
                .collect(),
        }
    }
    pub fn segments(&self) -> usize {
        self.bands.len()
    }

    // Bound a linear combination of components. Even when the rate
    // ranges overlap, every term retains its own coefficient interval.
    fn component_floor(&self, mut lower: impl FnMut(&Band) -> Option<f64>) -> Option<f64> {
        let mut mins = vec![f64::INFINITY; self.components.len()];
        for band in &self.bands {
            let m = lower(band)?;
            for (slot, &(_, r)) in mins.iter_mut().zip(&self.components) {
                if touches(band.rate, r) {
                    *slot = slot.min(m);
                }
            }
        }
        let mut least = f64::INFINITY;
        let mut sum = I::ZERO;
        for (&(coeff, _), lo) in self.components.iter().zip(mins) {
            least = least.min(lo);
            sum = sum + coeff * p(lo);
        }
        Some(
            valid(sum)?
                .lower()
                .max(valid(self.total * p(least))?.lower()),
        )
    }

    // For ordinary arithmetic proposals only. The proof always re-evaluates
    // a signed combination on the full rate intervals, including endpoints.
    pub fn trials(&self, rows: &[&Row]) -> Vec<Vec<f64>> {
        let mut grid = Vec::new();
        for band in &self.bands {
            for q in [0., 0.25, 0.5, 0.75] {
                let t = band.delta.lower() + q * (band.delta.upper() - band.delta.lower());
                grid.push(
                    rows.iter()
                        .map(|row| {
                            let a = &band.basis[row.design];
                            a[..8]
                                .iter()
                                .rev()
                                .fold(a[8].midpoint(), |v, k| v * t + k.midpoint())
                        })
                        .collect(),
                );
            }
        }
        if let Some(b) = self.bands.last() {
            grid.push(
                rows.iter()
                    .map(|row| evaluate(&b.basis[row.design], p(b.delta.upper())).midpoint())
                    .collect(),
            );
        }
        grid
    }

    // P(r) = sum a_j h_j(r), W(r) = sum w_j h_j(r).
    // If W is positive, P + delta W >= 0 on every band follows
    // from delta >= max(0, -min(P) / min(W)) band by band.
    pub fn contrast(
        &self,
        rows: &[&Row],
        a: &[(I, I)],
        region: Option<&Region>,
    ) -> Option<Contrast> {
        if rows.len() != a.len() {
            return None;
        }
        if let Some(sub) = region {
            return self.sub_contrast(rows, a, sub);
        }
        let mut shift = Some(0_f64);
        let floor = self.component_floor(|band| {
            let mut poly = [I::ZERO; 9];
            let mut weights = [I::ZERO; 9];
            for (x, &(g, w)) in rows.iter().zip(a) {
                plus_scaled(&mut poly, g, &band.basis[x.design]);
                plus_scaled(&mut weights, w, &band.basis[x.design]);
            }
            let value = minimum(&poly, band.delta)?;
            if let Some(d) = shift {
                let w = minimum(&weights, band.delta)?;
                shift = if w > 0. {
                    valid(p((-value).max(0.)) / p(w)).map(|r| r.upper().max(d))
                } else {
                    None
                };
            }
            Some(value)
        })?;
        Some(Contrast { floor, shift })
    }
}

impl Table {
    // On a component cell, minimize each signed contrast over that
    // component's bands, then minimize the full linear form over common
    // coefficient vertices. Never choose a different vertex per component.
    fn sub_contrast(&self, rows: &[&Row], a: &[(I, I)], region: &Region) -> Option<Contrast> {
        let mut lines = vec![(0., 0.); self.bands.len()];
        for (i, b) in self.bands.iter().enumerate() {
            if !region.contains(i) {
                continue;
            }
            let mut poly = [I::ZERO; 9];
            let mut weights = [I::ZERO; 9];
            for (row, &(g, w)) in rows.iter().zip(a) {
                plus_scaled(&mut poly, g, &b.basis[row.design]);
                plus_scaled(&mut weights, w, &b.basis[row.design]);
            }
            lines[i] = (minimum(&poly, b.delta)?, minimum(&weights, b.delta)?);
        }
        let min = |d: f64, w_only: bool| -> Option<f64> {
            let mut q = Vec::with_capacity(region.bands.len());
            for &(l, r) in &region.bands {
                let mut v = f64::INFINITY;
                for &(m, w) in &lines[l..=r] {
                    v = v.min(if w_only {
                        w
                    } else {
                        valid(p(m) + p(d) * p(w))?.lower()
                    })
                }
                q.push(v);
            }
            let mut v = f64::INFINITY;
            for vert in &self.vertices {
                let mut total = I::ZERO;
                for (&c, &u) in vert.iter().zip(&q) {
                    total = total + c * p(u)
                }
                v = v.min(valid(total)?.lower());
            }
            Some(v)
        };
        let floor = min(0., false)?;
        // Numerical iterations only suggest d. For any proposed d >= 0,
        // B=min(d,false) bounds P+dW, D=min(0,true) bounds W. If D>0 then
        // d+max(0,-B)/D is safe, with the correction rounded upwards. If
        // this optional step fails the unshifted price is still valid.
        let shift = (|| {
            if floor >= 0. {
                Some(0.)
            } else {
                let d0 = min(0., true)?;
                if d0 <= 0. {
                    None
                } else {
                    let mut d = 0_f64;
                    for _ in 0..12 {
                        let fees = region
                            .bands
                            .iter()
                            .map(|&(l, r)| {
                                lines[l..=r]
                                    .iter()
                                    .copied()
                                    .min_by(|&(g, w), &(v, t)| (g + d * w).total_cmp(&(v + d * t)))
                                    .unwrap()
                            })
                            .collect::<Vec<_>>();
                        let mut next = d;
                        for v in &self.vertices {
                            let (mut aa, mut bb) = (0., 0.);
                            for (&c, &(x, y)) in v.iter().zip(&fees) {
                                aa += c.midpoint() * x;
                                bb += c.midpoint() * y;
                            }
                            if bb > 0. {
                                next = next.max(-aa / bb)
                            }
                        }
                        if next <= d {
                            break;
                        }
                        d = next;
                    }
                    let slop = min(d, false)?;
                    valid(p(d) + p((-slop).max(0.)) / p(d0)).map(|z| z.upper())
                }
            }
        })();
        Some(Contrast { floor, shift })
    }
}
