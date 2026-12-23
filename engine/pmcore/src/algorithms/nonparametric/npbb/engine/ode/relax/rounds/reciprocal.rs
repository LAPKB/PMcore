//! Cell-wise convex combinations of reciprocal references.
//!
//! Let f_i be each site's retained likelihood times omitted attenuation.
//! Every saved, fully corrected log-price P_rc gives
//!     Σ_i f_i exp(-s_ri) <= exp(P_rc)  on cell c.
//! Choose an arbitrary finite center a. Set
//!     A_cir = n exp(a_i-s_ri-P_rc).
//! For any simplex weights w_cr *separately in each cell*, let
//!     h_i = min_c Σ_r w_cr A_cir.
//! Then Σ_i f_i exp(-a_i) h_i <= n on every cell. The single reference
//! a_i-log(h_i) covers the original domain, hence the retained objective
//! is at most Σ_i (a_i-log(h_i)). The caller restores the omitted peak.
//! This differs from choosing an unrelated reference in each cell,
//! which cannot certify a mixture supported on multiple cells.
use super::{verify, I};

type Coefficients = Vec<Vec<Vec<f64>>>; // cell, subject, round
type Weights = Vec<Vec<f64>>; // cell, round

struct Cover {
    center: Vec<f64>,
    lower: Coefficients,
}

impl Cover {
    fn new(references: &[Vec<f64>], prices: &[Vec<f64>]) -> Option<Self> {
        let n = references.first()?.len();
        let m = prices.first()?.len();
        let r = references.len();
        if n == 0
            || m == 0
            || r < 2
            || prices.len() != r
            || n.saturating_mul(m).saturating_mul(r) > 65_536
            || references.iter().any(|v| v.len() != n)
            || prices.iter().any(|v| v.len() != m)
            || references
                .iter()
                .chain(prices)
                .flatten()
                .any(|x| !x.is_finite())
        {
            return None;
        }
        let log_n = I::point(n as f64).ln();
        // Roughly unit coefficients on the first round's worst cell.
        // No accuracy claim is needed for this change of origin.
        let shift = prices[0].iter().copied().fold(f64::NEG_INFINITY, f64::max) - log_n.midpoint();
        let center = references[0].iter().map(|x| x + shift).collect::<Vec<_>>();
        let mut lower = vec![vec![vec![0.; r]; n]; m];
        for (c, rows) in lower.iter_mut().enumerate() {
            for (i, col) in rows.iter_mut().enumerate() {
                for (j, a) in col.iter_mut().enumerate() {
                    let x =
                        I::point(center[i]) - I::point(references[j][i]) - I::point(prices[j][c])
                            + log_n;
                    if !x.is_valid() {
                        return None;
                    }
                    // Capping a positive coefficient downwards is safe.
                    let y = I::point(x.lower().min(60.)).fast_exp();
                    if !y.is_valid() {
                        return None;
                    }
                    *a = y.lower().max(0.);
                }
            }
        }
        Some(Self { center, lower })
    }

    fn certify(&self, weights: &[Vec<f64>]) -> Option<f64> {
        if self.lower.len() != weights.len() {
            return None;
        }
        let mut h = vec![f64::INFINITY; self.center.len()];
        for (rows, w) in self.lower.iter().zip(weights) {
            if w.len() != rows[0].len() || w.iter().any(|x| !x.is_finite() || *x < 0.) {
                return None;
            }
            let mass = verify::sum(w.iter().copied().map(I::point).collect());
            if !mass.is_valid() || mass.lower() <= 0. {
                return None;
            }
            for (t, row) in h.iter_mut().zip(rows) {
                let v = verify::sum(
                    row.iter()
                        .zip(w)
                        .map(|(&a, &b)| I::point(a) * I::point(b))
                        .collect(),
                ) / mass;
                if !v.is_valid() || v.lower() <= 0. {
                    return None;
                }
                *t = t.min(v.lower());
            }
        }
        let score = verify::sum(
            self.center
                .iter()
                .zip(h)
                .map(|(&a, b)| I::point(a) - I::point(b).ln())
                .collect(),
        );
        score.is_valid().then_some(score.upper())
    }

    // Heuristic only. Smooth min_c log H_ci by negative log-sum-exp
    // and return its gradient, retaining the actual unsmoothed score.
    fn trial(&self, w: &Weights, tau: f64) -> Option<(f64, f64, Weights)> {
        let mut gradient = vec![vec![0.; w[0].len()]; w.len()];
        let mut logs = vec![0.; w.len()];
        let (mut merit, mut raw) = (0., 0.);
        for i in 0..self.center.len() {
            let mut least = f64::INFINITY;
            for (c, row) in self.lower.iter().enumerate() {
                logs[c] = row[i]
                    .iter()
                    .zip(&w[c])
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    .ln();
                least = least.min(logs[c]);
            }
            let mass = logs.iter().map(|v| ((least - v) / tau).exp()).sum::<f64>();
            if !mass.is_finite() || mass <= 0. {
                return None;
            }
            raw += least;
            merit += least - tau * mass.ln();
            for ((g, &v), rows) in gradient.iter_mut().zip(&logs).zip(&self.lower) {
                let factor = ((least - v) / tau - v).exp() / mass;
                for (x, a) in g.iter_mut().zip(&rows[i]) {
                    *x += factor * a;
                }
            }
        }
        Some((merit, raw, gradient))
    }

    fn propose(&self) -> Option<Weights> {
        let r = self.lower[0][0].len();
        let mut w = vec![vec![1. / r as f64; r]; self.lower.len()];
        let mut best = w.clone();
        let mut score = f64::NEG_INFINITY;
        let mut step = 1_f64;
        for tau in [0.02, 0.002, 0.0002, 2e-5, 2e-6, 2e-7] {
            let mut current = self.trial(&w, tau)?;
            for _ in 0..32 {
                if current.1 > score {
                    score = current.1;
                    best.clone_from(&w);
                }
                let mut next = w.clone();
                for (x, g) in next.iter_mut().zip(&current.2) {
                    for (y, z) in x.iter_mut().zip(g) {
                        *y += step * z;
                    }
                    project(x);
                }
                if let Some(t) = self.trial(&next, tau).filter(|v| v.0 >= current.0) {
                    w = next;
                    current = t;
                    step = (step * 1.6).min(1e8);
                } else {
                    step *= 0.25;
                }
            }
        }
        Some(best)
    }
}

// Floating point projection onto a probability simplex. The verifier
// rechecks nonnegativity and divides by the outward sum in each cell.
fn project(x: &mut [f64]) {
    let mut order = x.to_vec();
    order.sort_by(|a, b| b.total_cmp(a));
    let mut total = -1.;
    let mut shift = f64::NEG_INFINITY;
    for (i, &v) in order.iter().enumerate() {
        total += v;
        shift = shift.max(total / ((i + 1) as f64));
    }
    for y in x {
        *y = (*y - shift).max(0.);
    }
}

pub(in super::super) fn upper(references: &[Vec<f64>], prices: &[Vec<f64>]) -> Option<f64> {
    let cover = Cover::new(references, prices)?;
    cover.certify(&cover.propose()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prices(sites: &[Vec<f64>], references: &[Vec<f64>]) -> Vec<Vec<f64>> {
        references
            .iter()
            .map(|s| {
                let shift = s[0];
                sites
                    .iter()
                    .map(|x| {
                        let price = x
                            .iter()
                            .zip(s)
                            .map(|(&v, &a)| v * (shift - a).exp())
                            .sum::<f64>();
                        price.ln() - shift + 1e-10
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn cell_specific_weights_admit_the_optimal_joint_law_and_improve_holder() {
        let sites = vec![vec![1.4, 0.6], vec![0.6, 1.4]];
        for offset in [0., 800., -800.] {
            let s = vec![
                vec![offset + 1., offset - 1.],
                vec![-offset - 1., -offset + 1.],
            ];
            let p = prices(&sites, &s);
            let u = upper(&s, &p).unwrap();
            let rows = p
                .iter()
                .zip(&s)
                .map(|(r, t)| {
                    r.iter()
                        .map(|&x| t.iter().sum::<f64>() + 2. * (x - 2_f64.ln()))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            assert!(super::super::upper(&rows).unwrap() > 0.5);
            // Both columns have mass two. Their equal mixture has
            // predictions (1,1) and log likelihood exactly zero.
            assert!((0. ..1e-4).contains(&u), "{offset} {u}");
            for k in 0..=512 {
                let v = 0.6 + 0.8 * (k as f64 / 512.);
                assert!(u >= v.ln() + (2. - v).ln());
            }
        }
    }

    #[test]
    fn directed_weights_cover_mixtures_even_with_extreme_row_normalizations() {
        let sites = vec![vec![1., 0.1, 3.], vec![0.01, 2., 0.8], vec![1.5, 0.5, 0.9]];
        let refs = vec![vec![0.1, -0.5, 0.75], vec![-1., 2., -3.], vec![3., 1., 0.]];
        let p = prices(&sites, &refs);
        let cover = Cover::new(&refs, &p).unwrap();
        let weights = [
            vec![1e80, 0., 1.5e80],
            vec![0., 3e-80, 1e-80],
            vec![0., 0., 1.],
        ];
        for cap in [cover.certify(&weights).unwrap(), upper(&refs, &p).unwrap()] {
            for j in 0..=32 {
                for k in 0..=32 - j {
                    let law = [j as f64, k as f64, (32 - j - k) as f64];
                    let ll = (0..3)
                        .map(|i| {
                            sites
                                .iter()
                                .zip(law)
                                .map(|(v, t)| v[i] * t / 32.)
                                .sum::<f64>()
                                .ln()
                        })
                        .sum::<f64>();
                    assert!(cap >= ll);
                }
            }
        }
        for bad in [
            vec![0.; 3],
            vec![1., 0., -1.],
            vec![f64::NAN, 1., 2.],
            vec![1., 1.],
        ] {
            assert!(cover
                .certify(&[bad, weights[1].clone(), weights[2].clone()])
                .is_none());
        }
        assert!(cover.certify(&weights[..2]).is_none());
        assert!(Cover::new(&refs, &p[..2]).is_none());
        assert!(Cover::new(&refs, &[p[0].clone(), p[1].clone(), vec![1.]]).is_none());
    }
}
