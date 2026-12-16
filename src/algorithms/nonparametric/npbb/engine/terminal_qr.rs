//! Terminal reduction of a probability mixture on its existing support.
//! Row scaling cancels in a kernel null direction. With more than N+1 atoms
//! also preserve total mass. On the last step choose the direction which
//! decreases unnormalized mass, then normalize. Every patient marginal can
//! only increase in exact arithmetic. At a fixed-support maximum it is equal.
use anyhow::{ensure, Context, Result};
use faer::Mat;

pub(super) fn reduce(
    n: usize,
    weights: &[f64],
    log_kernel: impl Fn(usize, usize) -> f64,
) -> Result<(Vec<usize>, Vec<f64>)> {
    ensure!(n > 0 && weights.iter().all(|w| w.is_finite() && *w >= 0.0));
    let mass = weights.iter().sum::<f64>();
    ensure!((mass - 1.0).abs() <= 1e-8, "NPBB mixture is not normalized");
    let mut ids: Vec<_> = (0..weights.len()).filter(|&j| weights[j] > 0.0).collect();
    let mut w: Vec<_> = ids.iter().map(|&j| weights[j]).collect();
    if ids.len() <= n {
        return Ok((ids, w));
    }
    let marginal = |i, ids: &[usize], w: &[f64]| {
        let term = |(&j, &p): (&usize, &f64)| log_kernel(i, j) + p.ln();
        let peak = ids
            .iter()
            .zip(w)
            .map(term)
            .fold(f64::NEG_INFINITY, f64::max);
        peak + ids
            .iter()
            .zip(w)
            .map(|pair| (term(pair) - peak).exp())
            .sum::<f64>()
            .ln()
    };
    let before: Vec<_> = (0..n).map(|i| marginal(i, &ids, &w)).collect();
    ensure!(
        before.iter().all(|x| x.is_finite()),
        "invalid training marginal"
    );
    while ids.len() > n {
        let rows = if ids.len() > n + 1 { n + 1 } else { n };
        let block = rows + 1;
        let scale: Vec<_> = (0..n)
            .map(|i| {
                ids[..block]
                    .iter()
                    .map(|&j| log_kernel(i, j))
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect();
        let a = Mat::from_fn(rows, block, |i, j| {
            if i == n {
                1.0
            } else if scale[i] == f64::NEG_INFINITY {
                0.0
            } else {
                (log_kernel(i, ids[j]) - scale[i]).exp()
            }
        });
        let qr = a.col_piv_qr();
        let r = qr.R();
        let p = qr.P().arrays().0;
        let tol = f64::EPSILON * rows as f64 * r[(0, 0)].abs();
        let rank = (0..rows).take_while(|&j| r[(j, j)].abs() > tol).count();
        let mut d = vec![0.0; block];
        d[p[rank]] = 1.0;
        for i in (0..rank).rev() {
            d[p[i]] = -(i + 1..=rank).map(|j| r[(i, j)] * d[p[j]]).sum::<f64>() / r[(i, i)];
        }
        if rows == n && d.iter().sum::<f64>() < 0.0 {
            for v in &mut d {
                *v = -*v;
            }
        }
        let (drop, step) = d
            .iter()
            .enumerate()
            .filter(|(_, v)| **v > 0.0)
            .map(|(j, v)| (j, w[j] / v))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .context("no feasible terminal QR step")?;
        ensure!(step.is_finite(), "nonfinite terminal QR step");
        for (v, dir) in w.iter_mut().zip(d) {
            *v = (-step).mul_add(dir, *v).max(0.0);
        }
        w.remove(drop);
        ids.remove(drop);
    }
    let mass: f64 = w.iter().sum();
    ensure!(mass.is_finite() && mass > 0.0);
    let (ids, w): (Vec<_>, Vec<_>) = ids
        .into_iter()
        .zip(w)
        .filter(|(_, p)| *p > 0.0)
        .map(|(j, p)| (j, p / mass))
        .unzip();
    let mut delta = 0.0;
    for (i, old) in before.iter().enumerate() {
        let change = marginal(i, &ids, &w) - old;
        ensure!(
            change.is_finite() && change >= -1e-8,
            "terminal QR reduced patient {i} log likelihood by {}",
            -change
        );
        delta += change;
    }
    ensure!(
        delta >= -1e-8,
        "terminal QR reduced training log likelihood by {}",
        -delta
    );
    Ok((ids, w))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_dependence_and_off_optimum_last_step() -> Result<()> {
        let (j, w) = reduce(1, &[0.4, 0.6], |_, j| [-9000., -9001.][j])?;
        assert_eq!((j, w), (vec![0], vec![1.]));
        let logs = [
            [-8000., -8000., -8000., -8000.],
            [-5000., -5000., -5000., -5000.],
        ];
        let (ids, w) = reduce(2, &[0.25; 4], |i, j| logs[i][j])?;
        assert!(ids.len() <= 2 && w.iter().all(|p| *p > 0.0));
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert_eq!(
            reduce(2, &[0.2, 0., 0.8], |_, _| unreachable!())?,
            (vec![0, 2], vec![0.2, 0.8])
        );
        Ok(())
    }
}
