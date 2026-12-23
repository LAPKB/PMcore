//! A different cell can determine the maximum in each pricing round.
//! For any nonnegative weights summing to one, mix the *references*
//! first. For fixed θ the log of the positive support price is convex
//! in the reference by Hölder's inequality. This survives a supremum
//! over a fixed cell, the linear reference sum and additive constants.
//! If U_rc bounds the cell-c expression at reference r, a single valid
//! global upper is max_c Σ_r p_r U_rc. Every round must cover every
//! cell, including all corrections, in the same original partition.
use super::{verify, I};
pub(super) mod reciprocal;

// A small floating point packing LP proposes weights. Translate and
// rescale to positive entries M_rc. The simplex problem min_p max_c pM
// then amounts to max Σ x_r with x>=0 and xM<=1, via p=x/Σ x_r.
// Neither pivot choices nor LP feasibility enter the final proof.
fn propose(rows: &[Vec<f64>]) -> Option<Vec<f64>> {
    let n = rows.len();
    let m = rows.first()?.len();
    if n < 2
        || m == 0
        || rows
            .iter()
            .any(|r| r.len() != m || r.iter().any(|v| !v.is_finite()))
    {
        return None;
    }
    let low = rows.iter().flatten().copied().fold(f64::INFINITY, f64::min);
    let high = rows
        .iter()
        .flatten()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let width = high - low;
    if width <= 0. || !width.is_finite() {
        return None;
    }
    let mut table = (0..m)
        .map(|j| {
            rows.iter()
                .map(|r| 1. + (r[j] - low) / width)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut basic = (n..n + m).collect::<Vec<_>>();
    let mut free = (0..n).collect::<Vec<_>>();
    let mut rhs = vec![1.; m];
    let mut cost = vec![1_f64; n];
    for _ in 0..(16 * n).max(64) {
        let Some(col) = (0..n).filter(|&j| cost[j] > 1e-12).min_by_key(|&j| free[j]) else {
            break;
        };
        let Some(p) = (0..m).filter(|&i| table[i][col] > 1e-14).min_by(|&i, &j| {
            let ratio = |k: usize| rhs[k] / table[k][col];
            ratio(i).total_cmp(&ratio(j)).then(basic[i].cmp(&basic[j]))
        }) else {
            break;
        };
        let pivot = table[p][col];
        rhs[p] /= pivot;
        table[p][col] = 1.;
        for x in &mut table[p] {
            *x /= pivot;
        }
        let row = table[p].clone();
        for i in 0..m {
            if i == p {
                continue;
            }
            let amount = table[i][col];
            rhs[i] -= amount * rhs[p];
            table[i][col] = 0.;
            for (x, &v) in table[i].iter_mut().zip(&row) {
                *x -= amount * v;
            }
        }
        let amount = cost[col];
        cost[col] = 0.;
        for (x, &v) in cost.iter_mut().zip(&row) {
            *x -= amount * v;
        }
        std::mem::swap(&mut basic[p], &mut free[col]);
    }
    let mut x = vec![0.; n];
    for (i, v) in basic.into_iter().zip(rhs) {
        if i < n {
            x[i] = v.max(0.);
        }
    }
    Some(x)
}

fn certify(rows: &[Vec<f64>], weights: &[f64]) -> Option<f64> {
    let m = rows.first()?.len();
    if m == 0
        || rows.len() != weights.len()
        || rows.iter().any(|r| r.len() != m)
        || weights.iter().any(|&v| !v.is_finite() || v < 0.)
    {
        return None;
    }
    let mass = verify::sum(weights.iter().copied().map(I::point).collect());
    if !mass.is_valid() || mass.lower() <= 0. {
        return None;
    }
    let mut bound = f64::NEG_INFINITY;
    for j in 0..m {
        let score = verify::sum(
            rows.iter()
                .zip(weights)
                .map(|(r, &v)| I::point(v) * I::point(r[j]))
                .collect(),
        ) / mass;
        if !score.is_valid() {
            return None;
        }
        bound = bound.max(score.upper());
    }
    Some(bound)
}

pub(super) fn upper(rows: &[Vec<f64>]) -> Option<f64> {
    certify(rows, &propose(rows)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixing_references_covers_a_population_spanning_opposite_cells() {
        let sites = [[0_f64, -20.], [-20., 0.]];
        let references = [[1_f64, -1.], [-1., 1.]];
        let rows = references.map(|q| {
            sites
                .iter()
                .map(|x| {
                    let price = (x[0] - q[0]).exp() + (x[1] - q[1]).exp();
                    q[0] + q[1] + 2. * (0.5 * price).ln() + 1e-12
                })
                .collect::<Vec<_>>()
        });
        let mixed = upper(&rows).unwrap();
        let a = (-20_f64).exp();
        let feasible = |p: f64| (p + (1. - p) * a).ln() + ((1. - p) + p * a).ln();
        for i in 0..=512 {
            assert!(mixed >= feasible(i as f64 / 512.));
        }
        assert!(mixed < feasible(0.5) + 1e-6);
        // Choosing the best reference in each cell separately would
        // incorrectly exclude the equal mixture.
        let wrong = rows[0][0].min(rows[1][0]).max(rows[0][1].min(rows[1][1]));
        assert!(wrong < feasible(0.5) - 1.);
    }
    #[test]
    fn different_limiting_cells_can_certify_a_stronger_common_reference() {
        let x = vec![vec![-15., -18., -50.], vec![-18., -16., -51.]];
        // max(-18+3p,-16-2p) has its minimum at p=2/5.
        let u = upper(&x).unwrap();
        assert!(u >= -16.8 && u < -16.8 + 1e-10, "{u}");
        let y = vec![vec![3., 0., 0.], vec![0., 3., 0.], vec![0., 0., 3.]];
        let u = upper(&y).unwrap();
        assert!(u >= 1. && u < 1. + 1e-10, "{u}");
    }

    #[test]
    fn every_weight_vector_needs_one_positive_normalizer_and_every_cell() {
        let x = vec![vec![0., 3.], vec![4., 0.]];
        for w in [[1., 1.], [1e-90, 2e-90], [0., 3.], [2e70, 1e69]] {
            let u = certify(&x, &w).unwrap();
            let exact = (4. * w[1]).max(3. * w[0]) / (w[0] + w[1]);
            assert!(u >= exact - 1e-14 && u < exact + 1e-12);
        }
        for w in [[0., 0.], [1., -0.1], [f64::NAN, 0.]] {
            assert!(certify(&x, &w).is_none());
        }
        assert!(upper(&[vec![1., 2.], vec![1.]]).is_none());
        assert!(upper(&[vec![1., 2.], vec![1., f64::INFINITY]]).is_none());
    }
}
