//! Intersect the other label bounds with a shared filtered response.
//! Each covering row supplies simultaneous caps f_i on the remaining
//! attenuation z_i. For positive f_i, put y_i=z_i/f_i. Then 0<=y_i<=1
//! and y_i y_j <= a_ij/(f_i f_j). Reprice every surviving row with
//! these normalized constraints before taking their maximum.
use super::{discount, factor, Edge, Products, I};

pub(in super::super::super) type Curves = Vec<Vec<f64>>;

pub(super) struct Images {
    rows: Vec<Vec<f64>>,
    unit: Vec<u128>,
    offers: Vec<Vec<f32>>,
}
impl Images {
    pub fn new(
        curves: &[Vec<f64>],
        ids: &[usize],
        gain: &[f64],
        already: &[f64],
        edges: &[Edge],
        products: &[Products],
    ) -> Option<Self> {
        if curves.is_empty() || curves.len() > 128 || ids.len() > 64 {
            return None;
        }
        let mut rows: Vec<Vec<f64>> = vec![];
        for curve in curves {
            if curve.len() != already.len() {
                return None;
            }
            let bounds = ids
                .iter()
                .enumerate()
                .map(|(i, &j)| {
                    let base = gain.get(i).copied().unwrap_or(already[j]);
                    factor(I::point(curve[j]) - I::point(base)).1
                })
                .collect::<Vec<_>>();
            // A componentwise larger row covers the entire smaller
            // box intersected with the same original pair constraints.
            let covers = |x: &[f64], y: &[f64]| x.iter().zip(y).all(|(a, b)| a >= b);
            if rows.iter().any(|r| covers(r, &bounds)) {
                continue;
            }
            rows.retain(|r| !covers(&bounds, r));
            rows.push(bounds);
        }
        // A shared cubic storage allowance bounds the cache of
        // contact discounts. Merge neighboring rows by taking every
        // coordinate's larger cap. This covers both entire boxes.
        let limit = (8 * gain.len().pow(3) / edges.len().max(1)).max(1);
        if rows.len() > limit {
            rows = rows
                .chunks(rows.len().div_ceil(limit))
                .map(|chunk| {
                    let mut high = chunk[0].clone();
                    for r in &chunk[1..] {
                        for (h, &x) in high.iter_mut().zip(r) {
                            *h = h.max(x);
                        }
                    }
                    high
                })
                .collect();
        }
        if rows.iter().any(|r| r.iter().all(|&x| x == 1.)) {
            return None;
        }
        let sum = |v: &[f64]| v.iter().sum::<f64>();
        rows.sort_by(|a, b| sum(b).total_cmp(&sum(a)));
        let mut unit = vec![0_u128; ids.len()];
        for (index, row) in rows.iter().enumerate() {
            for (mask, &f) in unit.iter_mut().zip(row) {
                if f == 1. {
                    *mask |= 1_u128 << index;
                }
            }
        }
        let mut offers = Vec::with_capacity(rows.len());
        for row in &rows {
            let mut costs = Vec::with_capacity(edges.len());
            for (&(i, j, cap), &[a, b, c]) in edges.iter().zip(products) {
                // The old discount on z_i+z_j-1 need not bound z_i z_j.
                // Recompute contacts from the actual product inequalities.
                let (x, y) = (row[i], row[j]);
                let value = if x == 1. && y == 1. {
                    cap
                } else {
                    let both = (x * y).next_down();
                    let cube = |f: f64| (both * (f * f).next_down()).next_down();
                    let divide = |u: f64, d: f64| {
                        if d <= u {
                            1.
                        } else {
                            (u / d).next_up().min(1.)
                        }
                    };
                    discount([divide(a, both), divide(b, cube(x)), divide(c, cube(y))])?
                };
                // Store upwards. The exact raw unit-cap discount can
                // still be used when neither coefficient changed.
                costs.push((value as f32).next_up().min(1.));
            }
            offers.push(costs);
        }
        Some(Self { rows, unit, offers })
    }

    pub fn improve(
        &self,
        v: &[f64],
        edges: &[Edge],
        restored: f64,
        current: f64,
    ) -> Option<(f64, &[f64])> {
        // For each price, restore negligible coefficients in full.
        // This only relaxes the proof. A common unrestricted row on
        // the others can trigger immediate fallback to the prior cap.
        let cutoff = current * 2_f64.powi(-36);
        let mut active = [0_usize; 64];
        let mut len = 0;
        let mut full = u128::MAX;
        let mut outside = restored;
        for (i, &w) in v.iter().enumerate() {
            if w <= cutoff {
                outside = (outside + w).next_up();
            } else {
                active[len] = i;
                len += 1;
                full &= self.unit[i];
            }
        }
        if full != 0 || outside >= current {
            return None;
        }
        let active = &active[..len];
        // Edges in the original order, only on the active set.
        let mut ord = [0_u16; 64 * 63 / 2];
        let mut used = 0;
        for (idx, &(i, j, _)) in edges.iter().enumerate() {
            if v[i] > cutoff && v[j] > cutoff {
                ord[used] = idx as u16;
                used += 1;
            }
        }
        let ord = &ord[..used];
        let mut r = [0.; 64];
        let mut best = 0_f64;
        let mut winner = None;
        for (row, offers) in self.rows.iter().zip(&self.offers) {
            let mut sum = outside;
            for &i in active {
                r[i] = (v[i] * row[i]).next_up();
                sum = (sum + r[i]).next_up();
            }
            if sum <= best {
                continue;
            }
            if !sum.is_finite() {
                return None;
            }
            let mut bound = outside;
            let mut left = len;
            for &idx in ord {
                if left <= 1 {
                    break;
                }
                let (i, j, cap) = edges[idx as usize];

                if r[i] <= 0. || r[j] <= 0. {
                    continue;
                }
                let beta = if row[i] == 1. && row[j] == 1. {
                    cap
                } else {
                    offers[idx as usize] as f64
                };
                if beta >= 1. {
                    continue;
                }
                let (s, t) = if r[i] <= r[j] { (i, j) } else { (j, i) };
                let mass = r[s];
                bound = (bound + (mass + (mass * beta).next_up()).next_up()).next_up();
                left -= 1;
                r[t] = if r[t] == mass {
                    left -= 1;
                    0.
                } else {
                    (r[t] - mass).next_up()
                };
                r[s] = 0.;
            }
            let value = active
                .iter()
                .fold(bound, |s, &i| (s + r[i]).next_up())
                .min(sum);
            if value > best {
                best = value;
                if best >= current {
                    return None;
                }
                winner = Some(row.as_slice());
            }
        }
        winner.map(|f| (best, f))
    }
}
