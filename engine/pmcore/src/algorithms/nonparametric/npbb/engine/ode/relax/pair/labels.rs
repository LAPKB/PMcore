//! Price each shared omitted-coordinate label before taking their
//! maximum. A site has a single label even when the individually best
//! labels disagree. Dropping pair restrictions involving an unselected
//! patient requires restoring that patient's entire price coefficient.
use super::{contacts::Switches, factor, I};
mod images;
pub(in super::super) use images::Curves;
use images::Images;
type Edge = (usize, usize, f64);
type Products = [f64; 3];
type Graph = (Vec<Edge>, Vec<Products>);
fn discount([a, b, c]: Products) -> Option<f64> {
    let mut sum = 0_f64;
    for tilt in [b, c] {
        for t in super::contacts(a, tilt)?
            .into_iter()
            .chain([super::Contact::ONE])
        {
            sum = sum.max((t.high + t.peer(a, tilt)).next_up());
        }
    }
    Some(a.min((sum - 1.).next_up().max(0.)))
}

pub(in super::super) type Label = (Vec<f64>, Vec<(usize, usize, [f64; 5])>);
pub(in super::super) const LIMIT: usize = 32;

struct Case {
    factor: Vec<f64>,
    switches: Switches,
    edges: Vec<Edge>,
    images: Option<Images>,
    // These are excesses above the OUTER gains for untrusted trial
    // columns. Proved switch contacts use the extra label gains too.
    cuts: [Vec<Vec<f64>>; 3],
    delta: Vec<f64>,
}
// Within one label the scalar gains have already been charged to the
// weights. For both orientations the two leader bounds give an upper
// on z_i + z_j - 1. Unselected subjects may still contribute to the
// packing, using only pre-existing GLOBAL pair costs, with no new
// scalar gain for them.
fn edges(
    rows: &[Vec<Vec<f64>>; 3],
    ids: &[usize],
    gain: &[f64],
    already: &[f64],
    simple: &[Vec<f64>],
    weighted: &[Vec<f64>],
) -> Option<Graph> {
    let mut list = vec![];
    let g = |i: usize| I::point(gain.get(i).copied().unwrap_or(already[ids[i]]));
    for i in 0..ids.len() {
        for j in 0..i {
            let internal = i < gain.len();
            let a = factor(if internal {
                I::point(rows[0][i][j])
            } else {
                I::point(simple[ids[i]][ids[j]]) - g(i) - g(j)
            })
            .1;
            let tilted = |(p, q): (usize, usize)| {
                factor(if internal {
                    I::point(rows[1][p][q])
                } else {
                    I::point(weighted[ids[p]][ids[q]]) - I::point(3.) * g(p) - g(q)
                })
                .1
            };
            let products = [a, tilted((i, j)), tilted((j, i))];
            let cap = discount(products)?;
            if cap < 1. {
                list.push(((i, j, cap), products));
            }
        }
    }
    list.sort_by(|(x, _), (y, _)| x.2.total_cmp(&y.2));
    Some(list.into_iter().unzip())
}

pub(super) struct Labels {
    group: Vec<usize>,
    outside: Vec<usize>,
    packed: usize,
    cases: Vec<Case>,
}
impl Labels {
    #[cfg(test)]
    pub(super) fn new(
        group: &[usize],
        labels: &[Label],
        already: &[f64],
        simple: &[Vec<f64>],
        weighted: &[Vec<f64>],
        steep: &[Vec<f64>],
    ) -> Option<Self> {
        Self::with_images(group, labels, &[], already, [simple, weighted, steep])
    }
    pub(super) fn with_images(
        group: &[usize],
        labels: &[Label],
        images: &[Curves],
        already: &[f64],
        [simple, weighted, steep]: [&[Vec<f64>]; 3],
    ) -> Option<Self> {
        let n = already.len();
        let k = group.len();
        if labels.is_empty() || k == 0 || k > LIMIT {
            return None;
        }
        let mut position = vec![None; n];
        for (i, &p) in group.iter().enumerate() {
            if position.get_mut(p)?.replace(i).is_some() {
                return None;
            }
        }
        let outside: Vec<usize> = (0..n).filter(|&p| position[p].is_none()).collect();
        let extract = |t: &[Vec<f64>]| {
            group
                .iter()
                .map(|&i| group.iter().map(|&j| t[i][j]).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        if [simple, weighted, steep]
            .iter()
            .any(|t| t.len() != n || t.iter().any(|r| r.len() != n))
        {
            return None;
        }
        // Keep the edge count within the same cubic storage bound
        // as the internal switch tables. The rest are charged in full.
        let packed = if n <= 64 && n * n <= k * k * k { n } else { k };
        let ids = group
            .iter()
            .chain(&outside)
            .take(packed)
            .copied()
            .collect::<Vec<_>>();
        let matrices = [extract(simple), extract(weighted), extract(steep)];
        let mut cases = Vec::with_capacity(labels.len());
        for (index, (g, pairs)) in labels.iter().enumerate() {
            if g.len() != n {
                return None;
            }
            let gain = group
                .iter()
                .map(|&i| already[i].max(g[i]))
                .collect::<Vec<_>>();
            let mut rows = matrices.clone();
            for &(i, j, [s, l, r, a, b]) in pairs {
                let (Some(x), Some(y)) = (position[i], position[j]) else {
                    continue;
                };
                if x == y {
                    return None;
                }
                for (u, v, t, z) in [(x, y, l, a), (y, x, r, b)] {
                    rows[0][u][v] = rows[0][u][v].max(s);
                    rows[1][u][v] = rows[1][u][v].max(t);
                    rows[2][u][v] = rows[2][u][v].max(z);
                }
            }
            let delta = g
                .iter()
                .zip(already)
                .map(|(x, y)| (x - y).max(0.))
                .collect::<Vec<_>>();
            let mut cuts = rows.clone();
            for (m, w) in cuts.iter_mut().zip([1., 3., 15.]) {
                for (i, row) in m.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = (*v - w * already[group[i]] - already[group[j]]).max(0.);
                    }
                }
            }
            // Every pair cost bounds a total loss. Subtract the NEW
            // common gains once from all of them, including the ones
            // inherited from broader boxes.
            for (matrix, w) in rows.iter_mut().zip([1., 3., 15.]) {
                for (i, row) in matrix.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = if i == j {
                            0.
                        } else {
                            factor(
                                I::point(*v) - I::point(w) * I::point(gain[i]) - I::point(gain[j]),
                            )
                            .0
                        };
                    }
                }
            }
            let (edges, products) = edges(&rows, &ids, &gain, already, simple, weighted)?;
            let images = images
                .get(index)
                .and_then(|curves| Images::new(curves, &ids, &gain, already, &edges, &products));
            let factor = group
                .iter()
                .zip(gain)
                .map(|(&i, g)| factor(I::point(g) - I::point(already[i])).1)
                .collect();
            let mut switches = Switches::new(&rows[0], &rows[1], &rows[2])?;
            switches.pivots = super::pivots::Pivots::new(&rows[0], &rows[1], &rows[2]);
            cases.push(Case {
                images,
                edges,
                factor,
                switches,
                cuts,
                delta,
            });
        }
        // Only a heuristic ordering. The first large contact can
        // discard many later labels by independent price alone.
        let sum = |c: &Case| c.factor.iter().sum::<f64>();
        cases.sort_by(|x, y| sum(y).total_cmp(&sum(x)));
        Some(Self {
            group: group.to_vec(),
            outside,
            packed,
            cases,
        })
    }

    pub(super) fn improve(&self, w: &[f64], current: f64, proposal: Option<&mut [f64]>) -> f64 {
        let k = self.group.len();
        let outside = self.outside.iter().fold(0., |s, &j| (s + w[j]).next_up());
        let restored = if k == self.packed { outside } else { 0. };
        if restored >= current {
            return current;
        }
        let mut v = [0.; 64];
        let v = &mut v[..self.packed];
        for (x, &i) in v[k..].iter_mut().zip(&self.outside) {
            *x = w[i];
        }
        let mut scratch = [0.; 64];
        let mut best = 0_f64;
        let mut winner = None;
        for case in &self.cases {
            let mut sum = outside;
            for ((x, &j), &f) in v.iter_mut().zip(&self.group).zip(&case.factor) {
                *x = (w[j] * f).next_up();
                sum = (sum + *x).next_up();
            }
            if sum <= best {
                continue;
            }
            if !sum.is_finite() {
                return current;
            }
            let spare = &mut scratch[..v.len()];
            spare.copy_from_slice(v);
            let pack = (super::Conflict::packed(&case.edges, spare) + restored).next_up();
            if pack <= best {
                continue;
            }
            let leader = (case.switches.upper(&v[..k]) + outside).next_up();
            let mut cap = sum.min(pack).min(leader);
            if cap <= best {
                continue;
            }
            let mut row = None;
            if let Some((s, f)) = case
                .images
                .as_ref()
                .and_then(|c| c.improve(v, &case.edges, restored, cap))
            {
                cap = s;
                row = Some(f);
            }
            if cap > best {
                best = cap;
                if best >= current {
                    return current;
                }
                winner = Some((case, row));
            }
        }
        let trial = best;
        if let (Some(h), Some((case, row))) = (proposal, winner.filter(|_| trial < current)) {
            for ((x, &j), &f) in v.iter_mut().zip(&self.group).zip(&case.factor) {
                *x = (w[j] * f).next_up();
            }
            h.fill(1.);
            if let Some(row) = row {
                for (i, &j) in self
                    .group
                    .iter()
                    .chain(&self.outside)
                    .take(self.packed)
                    .enumerate()
                {
                    h[j] = row[i] * case.factor.get(i).copied().unwrap_or(1.);
                }
            } else {
                let profile = case.switches.profile(&v[..k]);
                for ((&j, &f), g) in self.group.iter().zip(&case.factor).zip(profile) {
                    h[j] = f * g;
                }
            }
            // Trial only. Keep the unselected independent coefficients
            // intact unless an outer pair explicitly covers them.
            let all =
                (row.is_some() && self.packed > k) || case.edges.iter().any(|&(i, _, _)| i >= k);
            let count = if all { self.packed } else { k };
            let target = if all { best } else { (best - outside).max(0.) };
            let ids = self.group.iter().chain(&self.outside).take(count);
            let sum = ids.clone().map(|&i| h[i] * w[i]).sum::<f64>();
            if sum > target {
                let scale = target / sum;
                for &j in ids {
                    h[j] *= scale;
                }
            }
        }
        current.min(trial)
    }
}

// Greedy columns only select a common dual reference. The price
// checker still visits every label, independently of these proposals.
impl Labels {
    pub(super) fn propose(
        &self,
        c: &super::Conflict,
        order: &[usize],
        scores: &[f64],
    ) -> Vec<Vec<f64>> {
        let mut rank = vec![None; scores.len()];
        for (i, &j) in self.group.iter().enumerate() {
            rank[j] = Some(i);
        }
        let mut out = vec![];
        let mut best = f64::NEG_INFINITY;
        let mut shift = vec![];
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for case in &self.cases {
            let mut d = case.delta.clone();
            for (p, &i) in order.iter().enumerate() {
                for &j in &order[..p] {
                    let v = d[j];
                    let next = if let (Some(a), Some(b)) = (rank[i], rank[j]) {
                        let m = &case.cuts;
                        (m[0][a][b] - v)
                            .max(m[1][b][a] - 3. * v)
                            .max((m[1][a][b] - v) / 3.)
                            .max(m[2][b][a] - 15. * v)
                            .max((m[2][a][b] - v) / 15.)
                    } else {
                        c.remaining(i, j, v)
                    };
                    d[i] = d[i].max(next);
                }
            }
            let price = d
                .iter()
                .zip(scores)
                .map(|(x, q)| (q - max - x).exp())
                .sum::<f64>();
            if price > best {
                best = price;
                shift = d;
            }
        }
        if !shift.is_empty() {
            out.push(shift);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trial_columns_use_one_label_and_keep_prior_global_pair_costs() {
        let a = vec![vec![0., 1., 0.], vec![1., 0., 4.], vec![0., 4., 0.]];
        let g = vec![0.; 3];
        let mut c = super::super::Conflict::prepare_steep(&a, &a, &a, &g, true).unwrap();
        let labels = vec![
            (vec![0., 5., 0.], vec![(0, 1, [6., 6., 6., 6., 6.])]),
            (vec![5., 0., 0.], vec![]),
        ];
        c.condition(&[1, 0], &labels, &[], &g, [&a, &a, &a]);
        for order in [[0, 1, 2], [1, 0, 2], [2, 1, 0]] {
            let hints = c.trial_losses(&order, &[0., -0.1, -3.]);
            assert!(!hints.is_empty());
            for h in hints {
                assert!(h[0] >= 5. || h[1] >= 5.);
                assert!(h[1] + h[2] >= 4.);
                if h[0] < 5. {
                    assert!(h[0] + h[1] >= 6.);
                }
            }
        }
    }

    #[test]
    fn one_common_label_charges_an_excluded_subject_in_full() {
        let g = [0.25, 0.5, 1.];
        let none = vec![vec![0.; 3]; 3];
        let pieces = [(vec![0.25, 0.5, 9.], vec![]), (vec![8.25, 0.5, 1.], vec![])];
        let labels = Labels::new(&[2, 0], &pieces, &g, &none, &none, &none).unwrap();
        let mut h = [0.; 3];
        let cap = labels.improve(&[1., 2., 1.], 4., Some(&mut h));
        assert!(cap >= 3. + (-8f64).exp() && cap < 3.001, "{cap}");
        assert_eq!(h[1], 1.);
        assert_eq!(labels.improve(&[1., 2., 1.], 2.7, None), 2.7);
        assert!(Labels::new(&[2, 2], &pieces, &g, &none, &none, &none).is_none());
        assert!(Labels::new(&[0, 3], &pieces, &g, &none, &none, &none).is_none());
        assert!(Labels::new(&[0, 1], &[], &g, &none, &none, &none).is_none());
    }
    #[test]
    fn disjoint_pairs_can_change_with_the_common_label() {
        let n = 5;
        let zero = vec![vec![0.; n]; n];
        let shifts = vec![0.25; n];
        let pair = |i: usize, j: usize| (i, j, [9.5; 5]);
        let pieces = vec![
            (shifts.clone(), vec![pair(0, 1), pair(2, 3)]),
            (shifts, vec![pair(0, 2), pair(1, 3)]),
        ];
        let labels = Labels::new(&[2, 0, 3, 1], &pieces, &[0.; 5], &zero, &zero, &zero).unwrap();
        let mut h = [0.; 5];
        let price = labels.improve(&[1., 1., 1., 1., 2.], 6., Some(&mut h));
        // A leader alone can miss the second incompatible pair.
        // On either label, one 9-unit penalty per disjoint pair is
        // feasible. Subject 4 is restored at its full weight.
        let exact = 2. + 2. * (-0.25_f64).exp() * (1. + (-9_f64).exp());
        assert!(price >= exact && price <= exact + 1e-12, "{price} {exact}");
        assert_eq!(h[4], 1.);
    }

    #[test]
    fn packing_at_an_excluded_subject_uses_only_the_outer_constraints() {
        let n = 6;
        let mut a = vec![vec![0.; n]; n];
        a[0][4] = 10.;
        a[4][0] = 10.;
        a[1][5] = 9.;
        a[5][1] = 9.;
        let pieces = vec![(
            vec![1., 0., 0., 0., 999., 999.],
            vec![(2, 3, [9.; 5]), (0, 4, [999.; 5])],
        )];
        let labels = Labels::new(&[2, 0, 3, 1], &pieces, &[0.; 6], &a, &a, &a).unwrap();
        let price = labels.improve(&[1_f64.exp(), 1., 1., 1., 1., 1.], f64::INFINITY, None);
        // Every pair can attain (1,e^-9) in the adjusted coordinates.
        // The extra costs attached to excluded subjects do not apply.
        let exact = 3. * (1. + (-9_f64).exp());
        assert!(price >= exact && price <= exact + 1e-12, "{price} {exact}");
    }

    #[test]
    fn gains_are_recentered_before_charging_each_total_pair_cost() {
        let global = [0.25, 0.5, 1.];
        let zero = vec![vec![0.; 3]; 3];
        let step = |i: usize, j: usize, g: [f64; 3], d: f64| {
            [(1., 1.), (3., 1.), (1., 3.), (15., 1.), (1., 15.)]
                .map(|(a, b)| a * g[i] + b * g[j] + 0.5 * a * b / (a + b) * d * d)
        };
        let mut base = zero.clone();
        let mut weighted = zero.clone();
        let mut steep = zero.clone();
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    continue;
                }
                let [a, b, _, c, _] = step(i, j, global, i.abs_diff(j) as f64);
                (base[i][j], weighted[i][j], steep[i][j]) = (a, b, c);
            }
        }
        let pieces = (0..4)
            .map(|p| {
                let k = p as f64;
                let gain = [0.25 + 0.125 * k, 0.5 + 0.25 * (3. - k), 1. + k];
                let mut rows = vec![];
                for i in 0_usize..3 {
                    for j in 0..i {
                        rows.push((i, j, step(i, j, gain, (1. + k) * i.abs_diff(j) as f64)));
                    }
                }
                (gain.to_vec(), rows)
            })
            .collect::<Vec<_>>();
        let labels = Labels::new(&[2, 1, 0], &pieces, &global, &base, &weighted, &steep).unwrap();
        for w in [
            [1., 1., 1.],
            [0.2, 0.1, 4.],
            [1e-100, 1e-5, 0.],
            [8., 0.2, 0.25],
        ] {
            let cap = labels.improve(&w, f64::INFINITY, None);
            for (p, (gain, _)) in pieces.iter().enumerate() {
                for k in -256..=256 {
                    let sum = w
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| {
                            let x = k as f64 / 32. + (1. + p as f64) * (i as f64 - 1.);
                            v * (global[i] - gain[i] - 0.5 * x * x).exp()
                        })
                        .sum::<f64>();
                    assert!(sum <= cap + 1e-14, "{sum} {cap} {p} {k} {w:?}");
                }
            }
        }
    }

    #[test]
    fn response_rows_and_inherited_products_are_priced_on_the_same_site() {
        let n = 4;
        let mut simple = vec![vec![0.; n]; n];
        for (i, j) in [(0, 1), (2, 3)] {
            simple[i][j] = 9.;
            simple[j][i] = 9.;
        }
        let pieces = vec![(vec![0.; n], vec![])];
        let curves = vec![vec![vec![0., 0., 9., 9.], vec![9., 9., 0., 0.]]];
        let g = vec![0.; n];
        let old = Labels::new(&[0, 1, 2, 3], &pieces, &g, &simple, &simple, &simple).unwrap();
        let new = Labels::with_images(
            &[0, 1, 2, 3],
            &pieces,
            &curves,
            &g,
            [&simple, &simple, &simple],
        )
        .unwrap();
        let w = vec![1.; n];
        let prior = old.improve(&w, 4., None);
        let price = new.improve(&w, 4., None);
        let exact = 1. + 3. * (-9_f64).exp();
        assert!(
            prior > 1.99 && price >= exact && price <= exact + 1e-12,
            "{prior} {price} {exact}"
        );
    }

    #[test]
    fn a_contact_discount_is_not_a_product_bound_after_caps_change() {
        let g = vec![0.; 2];
        let zero = vec![g.clone(); 2];
        let h = 2_f64.ln();
        let tilt = vec![vec![0., 4. * h], vec![4. * h, 0.]];
        let pieces = vec![(g.clone(), vec![])];
        let curves = vec![vec![vec![h, h]]];
        let labels =
            Labels::with_images(&[0, 1], &pieces, &curves, &g, [&zero, &tilt, &zero]).unwrap();
        // Both attenuations can be 1/2. Their product is 1/4,
        // although z_0+z_1-1 <= 1/16 at all unit-box contacts.
        let price = labels.improve(&[1., 1.], 2., None);
        assert!(price >= 1. && price < 1. + 1e-12, "{price}");
    }

    #[test]
    fn response_packing_covers_synthetic_sites_after_all_gain_changes() {
        let n = 7;
        let mut seed = 1257346u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 31) as f64 / (1u64 << 33) as f64
        };
        for size in [2, 3, 4, 7] {
            let ids = [2, 5, 0, 1, 6, 3, 4];
            for _ in 0..96 {
                let cost = (0..n).map(|_| 12. * draw()).collect::<Vec<_>>();
                let g = cost.iter().map(|&x| x * draw()).collect::<Vec<_>>();
                let inner = cost
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        if ids[..size].contains(&i) {
                            x * draw()
                        } else {
                            999.
                        }
                    })
                    .collect::<Vec<_>>();
                let mut a = vec![vec![0.; n]; n];
                let mut b = a.clone();
                let mut d = a.clone();
                let mut pairs = vec![];
                for i in 0..n {
                    for j in 0..i {
                        let terms = [
                            cost[i] + cost[j],
                            3. * cost[i] + cost[j],
                            cost[i] + 3. * cost[j],
                            15. * cost[i] + cost[j],
                            cost[i] + 15. * cost[j],
                        ];
                        let mut reduce = |v: f64| v * (1. - 0.2 * draw());
                        let [s, t, u, h, k] = terms.map(&mut reduce);
                        a[i][j] = s;
                        a[j][i] = s;
                        b[i][j] = t;
                        b[j][i] = u;
                        d[i][j] = h;
                        d[j][i] = k;
                        if ids[..size].contains(&i) && ids[..size].contains(&j) {
                            pairs.push((i, j, terms.map(&mut reduce)));
                        }
                    }
                }
                let labels = vec![(inner, pairs)];
                let correct = cost
                    .iter()
                    .map(|&x| x * (1. - 0.1 * draw()))
                    .collect::<Vec<_>>();
                let other = (0..n).map(|_| 50. * draw()).collect::<Vec<_>>();
                let curves = vec![vec![correct.clone(), other, correct]];
                let bounds =
                    Labels::with_images(&ids[..size], &labels, &curves, &g, [&a, &b, &d]).unwrap();
                for _ in 0..4 {
                    let weight = (0..n).map(|_| (-42. * draw()).exp()).collect::<Vec<_>>();
                    let true_price = weight
                        .iter()
                        .zip(&cost)
                        .zip(&g)
                        .map(|((&w, &c), &x)| w * (x - c).exp())
                        .sum::<f64>();
                    let price = bounds.improve(&weight, weight.iter().sum::<f64>().next_up(), None);
                    assert!(
                        price >= true_price * (1. - 2e-13),
                        "size {size} {price} {true_price}"
                    );
                }
            }
        }
    }

    #[test]
    fn both_cubic_products_are_renormalized_for_a_shared_response() {
        let g = vec![0.; 2];
        let none = vec![g.clone(); 2];
        let loss = 256_f64.ln();
        let tilted = vec![vec![0., loss], vec![loss, 0.]];
        let pieces = vec![(g.clone(), vec![])];
        let cost = -0.75_f64.ln();
        let curves = vec![vec![vec![cost, cost]]];
        let labels =
            Labels::with_images(&[0, 1], &pieces, &curves, &g, [&none, &tilted, &none]).unwrap();
        let price = labels.improve(&[1., 1.], 2., None);
        // z_i,z_j <= 3/4 and both cubic bounds are 1/256.
        // On the rescaled unit box the two products are <=1/81.
        let exact = 0.75 * (1. + 1. / 81.);
        assert!(price >= exact && price <= exact + 1e-8, "{price} {exact}");
    }

    #[test]
    fn a_reduced_response_table_still_covers_every_original_row() {
        let g = vec![0.; 2];
        let pair = vec![vec![0., 4.], vec![4., 0.]];
        let none = vec![g.clone(); 2];
        let pieces = vec![(g.clone(), vec![])];
        let curves = vec![(0..128)
            .map(|k| {
                let x = (k as f64 + 0.5) / 32.;
                vec![x, 4. - x]
            })
            .collect::<Vec<_>>()];
        let labels =
            Labels::with_images(&[0, 1], &pieces, &curves, &g, [&pair, &none, &none]).unwrap();
        for w in [[1., 1.], [2., 0.125], [1e-19, 3.], [1e-6, 1e-13]] {
            let price = labels.improve(&w, 10., None);
            for r in &curves[0] {
                let exact = w[0] * (-r[0]).exp() + w[1] * (-r[1]).exp();
                assert!(price >= exact * (1. - 2e-14), "{price} {exact}");
            }
        }
    }
}
