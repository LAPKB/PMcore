//! Sparse correction on a finite likelihood matrix. Rows are rescaled before entry.
//! Maximize sum log(Aw) on the probability simplex. Only positive sites participate
//! in a Newton step. Every column is priced before returning a solution.
use anyhow::{bail, ensure, Result};
use faer::linalg::solvers::Solve;
use faer::{Col, Mat, Side};

/// A numerical budget exit. Keep it distinguishable from invalid
/// inputs, an inconsistent bound or any other structural failure.
#[derive(Debug)]
pub(super) struct WeightLimit(pub(super) usize);

impl std::fmt::Display for WeightLimit {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            fmt,
            "weight check missed its requested tolerance after {} passes",
            self.0
        )
    }
}
impl std::error::Error for WeightLimit {}

pub(super) struct Solution {
    pub mass: Vec<f64>,
    pub gap: f64,
    pub passes: usize,
}

fn mix(a: &Mat<f64>, active: &[usize], w: &[f64], q: &mut [f64]) {
    q.fill(0.);
    for &j in active {
        for (x, &v) in q.iter_mut().zip(a.col(j).iter()) {
            *x += w[j] * v;
        }
    }
}

fn scale(active: &[usize], w: &mut [f64]) {
    let total = active.iter().map(|&j| w[j]).sum::<f64>();
    for &j in active {
        w[j] /= total;
    }
}

// Use the largest mass as origin on the affine simplex. For the other sites
// the relative patient changes form D_ij=(A_ij-A_i0)/q_i. The quadratic
// approximation to gain is 1'Dz - ||Dz||^2/2. Solve after column scaling.
fn newton(a: &Mat<f64>, active: &mut Vec<usize>, w: &mut [f64], q: &[f64], z: &mut [f64]) -> bool {
    if active.len() <= 1 {
        return false;
    }
    let pivot = (0..active.len())
        .max_by(|&u, &v| w[active[u]].total_cmp(&w[active[v]]))
        .unwrap();
    active.swap(0, pivot);
    let pivot = active[0];
    let m = active.len() - 1;
    let mut d = Mat::from_fn(q.len(), m, |i, j| {
        (a[(i, active[j + 1])] - a[(i, pivot)]) / q[i]
    });
    let mut scales = Vec::with_capacity(m);
    let mut g = Col::zeros(m);
    for j in 0..m {
        let scale = d.col(j).norm_l2().max(1e-100);
        for v in d.col_mut(j).iter_mut() {
            *v /= scale;
        }
        g[j] = d.col(j).iter().copied().sum::<f64>();
        scales.push(scale);
    }
    let mut h = d.transpose() * &d;
    let factor = match h.llt(Side::Lower) {
        Ok(f) => f,
        Err(_) => {
            for j in 0..m {
                h[(j, j)] += 1e-12;
            }
            let Ok(f) = h.llt(Side::Lower) else {
                return false;
            };
            f
        }
    };
    let sol = factor.solve(&g);
    let slope = (0..m).map(|j| sol[j] * g[j]).sum::<f64>();
    if !(slope.is_finite() && slope > 0.) {
        return false;
    }
    let mut p = Vec::with_capacity(m + 1);
    p.push(0.);
    for j in 0..m {
        p.push(sol[j] / scales[j]);
    }
    p[0] = -p[1..].iter().sum::<f64>();
    let mut step = 1.0;
    let mut hit = None;
    for (j, (&site, &v)) in active.iter().zip(&p).enumerate() {
        if v < 0. && w[site] / -v <= step {
            step = w[site] / -v;
            hit = Some(j);
        }
    }
    if !(step > 0. && step.is_finite()) {
        return false;
    }
    let mut trial = vec![0.0; w.len()];
    for _ in 0..28 {
        for (&j, &v) in active.iter().zip(&p) {
            trial[j] = v.mul_add(step, w[j]).max(0.0);
        }
        if let Some(ix) = hit {
            trial[active[ix]] = 0.;
        }
        scale(active, &mut trial);
        mix(a, active, &trial, z);
        let gain = q
            .iter()
            .zip(z.iter())
            .map(|(old, new)| ((new - old) / old).ln_1p())
            .sum::<f64>();
        if gain.is_finite() && gain + 8. * f64::EPSILON * q.len() as f64 >= 1e-4 * step * slope {
            w.copy_from_slice(&trial);
            active.retain(|&j| w[j] > 0.);
            return true;
        }
        hit = None;
        step *= 0.5;
    }
    false
}

fn towards(active: &mut Vec<usize>, w: &mut [f64], j: usize, r: &[f64]) {
    let mut l = 0.0;
    let mut h = 1.0;
    for _ in 0..50 {
        let t = (l + h) * 0.5;
        let slope = r.iter().map(|v| v / (1. + t * v)).sum::<f64>();
        if slope > 0. {
            l = t;
        } else {
            h = t;
        }
    }
    if w[j] == 0. {
        active.push(j);
    }
    for &k in active.iter() {
        w[k] *= 1. - l;
    }
    w[j] += l;
    active.retain(|&k| w[k] > 0.);
    scale(active, w);
}

/// Exact likelihood is checked at trial weights. The only success exit is a
/// finite-dictionary upper bound. Values in a must be nonnegative and row-scaled.
pub(super) fn solve(a: &Mat<f64>, mut w: Vec<f64>, tol: f64) -> Result<Solution> {
    let (n, m) = a.shape();
    ensure!(n > 0 && m > 0 && w.len() == m);
    let mut active: Vec<_> = (0..m).filter(|&j| w[j] > 0.).collect();
    let mut q = vec![0.; n];
    mix(a, &active, &w, &mut q);
    // Cold start, or a new candidate that vastly improves a previously
    // impossible patient's density. Add enough sites to cover all rows.
    for i in 0..n {
        if q[i] > 1e-4 / (n as f64) {
            continue;
        }
        let j = (0..m)
            .max_by(|&j, &k| a[(i, j)].total_cmp(&a[(i, k)]))
            .unwrap();
        ensure!(a[(i, j)] > 0., "zero row in NPBB correction");
        if w[j] <= 0. {
            active.push(j);
        }
        let add = 1. / n as f64;
        w[j] += add;
        for (v, &x) in q.iter_mut().zip(a.col(j).iter()) {
            *v += add * x;
        }
    }
    scale(&active, &mut w);
    // Trial mixtures, inverse marginals and directional ratios are used
    // at disjoint times. Each fully overwrites this patient buffer.
    let mut scratch = vec![0.; n];
    let limit = (20 * (n.min(m) + 1)).clamp(128, 5000);
    for pass in 1..=limit {
        // Optimize the current face. Drop sites at zero mass, but allow them
        // to re-enter at every price check. No candidate is discarded by size.
        for _ in 0..(2 * active.len() + 10).min(256) {
            mix(a, &active, &w, &mut q);
            ensure!(
                q.iter().all(|v| v.is_finite() && *v > 0.),
                "zero patient mixture"
            );
            let max = active
                .iter()
                .map(|&j| a.col(j).iter().zip(&q).map(|(x, q)| x / q).sum::<f64>())
                .fold(0., f64::max);
            if max - n as f64 <= 0.2 * tol || !newton(a, &mut active, &mut w, &q, &mut scratch) {
                break;
            }
        }
        mix(a, &active, &w, &mut q);
        ensure!(
            q.iter().all(|v| v.is_finite() && *v > 0.),
            "nonfinite NPBB prices"
        );
        for (inv, x) in scratch.iter_mut().zip(&q) {
            *inv = 1. / x;
        }
        let inv = &scratch;
        let mut top = 0.;
        let mut best = 0;
        for j in 0..m {
            let v = a.col(j).iter().zip(inv).map(|(&x, &r)| x * r).sum::<f64>();
            if v > top {
                top = v;
                best = j;
            }
        }
        let gap = (n as f64) * (top / (n as f64)).ln();
        ensure!(gap.is_finite() && gap >= -tol, "invalid mixture bound");
        if gap <= tol {
            return Ok(Solution {
                mass: w,
                gap,
                passes: pass,
            });
        }
        for ((ratio, v), z) in scratch.iter_mut().zip(a.col(best).iter()).zip(&q) {
            *ratio = v / z - 1.;
        }
        towards(&mut active, &mut w, best, &scratch);
    }
    bail!(WeightLimit(limit))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reused_mixture_contains_only_the_current_active_sites() {
        let a = Mat::identity(2, 2);
        let mut q = [f64::NAN; 2];
        mix(&a, &[1, 0], &[0.25, 0.75], &mut q);
        assert_eq!(q, [0.25, 0.75]);
        mix(&a, &[1], &[0., 1.], &mut q);
        assert_eq!(q, [0., 1.]);
        mix(&a, &[], &[0., 0.], &mut q);
        assert_eq!(q, [0., 0.]);
    }

    #[test]
    fn zero_mass_can_reenter_and_duplicate_columns_do_not_change_the_optimum() -> Result<()> {
        // First two patients prefer the first location. The third prefers
        // either copy of the other location. The MLE is 2/3 and 1/3.
        let a = Mat::from_fn(3, 4, |i, j| match j {
            0 => {
                if i < 2 {
                    1.
                } else {
                    0.
                }
            }
            1 | 2 => {
                if i == 2 {
                    1.
                } else {
                    0.
                }
            }
            _ => 0.1,
        });
        for w in [[0.; 4], [0., 0., 0., 1.], [0.2, 0.2, 0.4, 0.2]] {
            let fit = solve(&a, w.into(), 1e-8)?;
            assert!((fit.mass[0] - 2. / 3.).abs() < 1e-8);
            assert!((fit.mass[1] + fit.mass[2] - 1. / 3.).abs() < 1e-8);
            assert!(fit.mass[3] < 1e-10);
            assert!(fit.gap <= 1e-8);
        }
        Ok(())
    }
    #[test]
    fn refuses_an_uncovered_subject() {
        let a = Mat::from_fn(2, 2, |i, _| i as f64);
        assert!(solve(&a, vec![1., 0.], 1e-8).is_err());
    }
}
