//! Joint price from exclusion of simultaneous patient peaks.
//! O(n²) memory. Maximize the price for positive numerical weights at
//! every leader and every switch. Certify the selected weights separately.
use super::{p, valid, verify, I};

struct Leader {
    // At switch j, people at positions <= j have multiplier fall[j].
    // Everyone later has multiplier rise[j]*attenuation[k].
    ids: Vec<usize>,
    fall: Vec<f64>,
    rise: Vec<f64>,
    attenuation: Vec<f64>,
}

impl Leader {
    fn new(cost: &[f64], paid: &[f64], i: usize) -> Option<Self> {
        let n = paid.len();
        if cost.len() != n || i >= n {
            return None;
        }
        let d = cost
            .iter()
            .zip(paid)
            .enumerate()
            .map(|(j, (&c, &g))| {
                if i == j {
                    return Some(0.);
                }
                // Weakening a very strong exclusion avoids exponent overflow.
                Some(valid(p(c) - p(g) - p(paid[i]))?.lower().clamp(0., 64.))
            })
            .collect::<Option<Vec<_>>>()?;
        let mut ids = (0..n).collect::<Vec<_>>();
        ids.sort_by(|&a, &b| d[a].total_cmp(&d[b]));
        let mut fall = Vec::with_capacity(n);
        let mut rise = Vec::with_capacity(n);
        let mut attenuation = Vec::with_capacity(n);
        for &j in &ids {
            // Ordered by the exact delta, even if a half is subnormal.
            let t = p(d[j]) * p(0.5);
            fall.push(valid((-t).exp())?.upper());
            rise.push(valid(t.exp())?.upper());
            attenuation.push(valid((-p(d[j])).exp())?.upper());
        }
        Some(Self {
            ids,
            fall,
            rise,
            attenuation,
        })
    }

    fn price(&self, w: &[f64]) -> Option<f64> {
        let n = self.ids.len();
        let mut suffix = vec![I::ZERO; n + 1];
        for j in (0..n).rev() {
            suffix[j] = suffix[j + 1] + p(w[self.ids[j]]) * p(self.attenuation[j]);
        }
        let mut head = I::ZERO;
        let mut maximum = 0_f64;
        for j in 0..n {
            head = head + p(w[self.ids[j]]);
            let z = head * p(self.fall[j]) + suffix[j + 1] * p(self.rise[j]);
            maximum = maximum.max(valid(z)?.upper());
        }
        Some(maximum)
    }

    // Ordinary arithmetic. Used only to propose dual prices.
    fn trial(&self, w: &[f64], tail: &mut [f64], profile: &mut [f64], value: &mut f64) {
        let n = self.ids.len();
        for j in (0..n).rev() {
            tail[j] = tail[j + 1] + w[self.ids[j]] * self.attenuation[j];
        }
        let mut active = None;
        let mut head = 0.;
        for j in 0..n {
            head += w[self.ids[j]];
            let z = head * self.fall[j] + tail[j + 1] * self.rise[j];
            if z > *value {
                *value = z;
                active = Some(j);
            }
        }
        if let Some(j) = active {
            for (k, &id) in self.ids.iter().enumerate() {
                profile[id] = if k <= j {
                    self.fall[j]
                } else {
                    self.rise[j] * self.attenuation[k]
                };
            }
        }
    }
}

fn bound(all: &[Leader], w: &[f64]) -> Option<f64> {
    if !w.iter().all(|v| v.is_finite() && *v > 0.) {
        return None;
    }
    let n = p(w.len() as f64);
    let mut m = 0_f64;
    for row in all {
        m = m.max(row.price(w)?);
    }
    let logs = verify::sum(w.iter().map(|&v| p(v).ln()).collect());
    Some(valid(n * (p(m) / n).ln() - logs)?.upper().min(0.))
}

pub(super) fn correction(cost: &[Vec<f64>], paid: &[f64], iterations: usize) -> Option<f64> {
    let n = paid.len();
    if cost.len() != n || n < 2 {
        return Some(0.);
    }
    let leaders = cost
        .iter()
        .enumerate()
        .map(|(i, c)| Leader::new(c, paid, i))
        .collect::<Option<Vec<_>>>()?;
    let mut profile = vec![0.; n];
    let mut tail = vec![0.; n + 1];
    let mut acc = vec![1.; n];
    let mut best = vec![1.; n];
    let uniform = bound(&leaders, &best)?;
    let mut best_obj = uniform;
    for _ in 0..iterations {
        let w = acc.iter().map(|&x| 1. / x).collect::<Vec<f64>>();
        let mut maximum = 0.;
        for row in &leaders {
            row.trial(&w, &mut tail, &mut profile, &mut maximum);
        }
        let objective =
            n as f64 * (maximum / n as f64).ln() - w.iter().map(|v| v.ln()).sum::<f64>();
        if objective < best_obj {
            best_obj = objective;
            best = w;
        }
        for (x, y) in acc.iter_mut().zip(&profile) {
            *x += *y;
        }
    }
    Some(uniform.min(bound(&leaders, &best)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sweep_covers_every_leader_and_each_competing_attenuation() {
        for n in [2, 3, 7, 65] {
            let weights = (0..n)
                .map(|k| ((k * 11) % 23) as f64 + 0.1)
                .collect::<Vec<_>>();
            for i in 0..n {
                let costs = (0..n)
                    .map(|k| {
                        if i == k {
                            0.
                        } else {
                            ((k * 3 + i * 7) % 29) as f64 / 2.
                        }
                    })
                    .collect::<Vec<_>>();
                let line = Leader::new(&costs, &vec![0.; n], i).unwrap();
                let bound = line.price(&weights).unwrap();
                let brute = (0..=500)
                    .map(|k| 0.02 * k as f64)
                    .chain(costs.iter().map(|v| 0.5 * v))
                    .map(|x| {
                        costs
                            .iter()
                            .zip(&weights)
                            .map(|(c, w)| w * (-x.max(c - x)).exp())
                            .sum::<f64>()
                    })
                    .fold(0., f64::max);
                assert!(
                    brute <= bound + 1e-12 && bound <= brute + 1e-10,
                    "{i} {brute} {bound}"
                );
            }
        }
    }
}
