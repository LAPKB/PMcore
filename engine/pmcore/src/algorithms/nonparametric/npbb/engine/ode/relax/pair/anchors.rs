//! Joint prices from the nuisance table of a single anchor subject.
//!
//! For each anchor i we have a small family of rows. If i is inside
//! its local box, at least one of its rows satisfies z_j <= a_j
//! simultaneously for all j. Here z_j is attenuation after deducting
//! the individual gain, set to zero outside the local box whenever
//! a subject participates. The caller restores those full outside terms.
//! We can therefore choose i as either of two leaders. A positive
//! leader is necessarily local. If all eligible leaders have zero
//! attenuation, their total contributes zero.
use super::{factor, I};

struct Row {
    raw: Vec<f64>,
    leader: Vec<f64>,
}

pub(super) struct Anchors {
    rows: Vec<Vec<Row>>,
}
#[derive(Clone, Copy)]
pub(super) struct Choice<'a> {
    pub sum: f64,
    pub factors: &'a [f64],
}

impl Anchors {
    pub(super) fn new(
        profiles: &[(usize, Vec<Vec<f64>>)],
        already: &[f64],
        excess: &[Vec<f64>],
        weighted: &[Vec<f64>],
        steep: &[Vec<f64>],
    ) -> Option<Self> {
        if profiles.is_empty() {
            return None;
        }
        let n = already.len();
        let mut rows = (0..n).map(|_| vec![]).collect::<Vec<_>>();
        for (i, costs) in profiles {
            let i = *i;
            if i >= n || !rows[i].is_empty() || costs.is_empty() {
                return None;
            }
            // With z_i >= z_j every product constraint bounds z_j
            // independently. Include both weighted orientations.
            let common = (0..n)
                .map(|j| {
                    let mut loss = (I::point(excess[i][j]) * I::point(0.5)).lower().max(
                        (I::point(weighted[i][j].max(weighted[j][i])) * I::point(0.25)).lower(),
                    );
                    if !steep.is_empty() {
                        loss = loss.max(
                            (I::point(steep[i][j].max(steep[j][i])) * I::point(0.0625)).lower(),
                        );
                    }
                    factor(I::point(loss)).1
                })
                .collect::<Vec<_>>();
            for cost in costs {
                if cost.len() != n || cost.iter().any(|v| v.is_nan() || *v < 0.) {
                    return None;
                }
                let raw = cost
                    .iter()
                    .zip(already)
                    .map(|(&c, &g)| {
                        // There is no compatible on-domain mark in this
                        // column. The off-domain term is fully restored.
                        if c == f64::INFINITY {
                            0.
                        } else {
                            factor(I::point(c) - I::point(g)).1
                        }
                    })
                    .collect::<Vec<_>>();
                let leader = raw
                    .iter()
                    .zip(&common)
                    .map(|(&x, &c)| x.min(raw[i]).min(c))
                    .collect();
                rows[i].push(Row { raw, leader });
            }
        }
        Some(Self { rows })
    }

    /// The first choice applies when i has the largest attenuation
    /// in the selected group. The second applies when i maximizes
    /// w_j z_j over the *profiled* members of that same group.
    pub(super) fn cases(&self, i: usize, group: &[usize], w: &[f64]) -> Option<[Choice<'_>; 2]> {
        let first = self.rows[i].first()?;
        let mut by_z = Choice {
            sum: 0.,
            factors: &first.leader,
        };
        let mut by_price = Choice {
            sum: 0.,
            factors: &first.raw,
        };
        for row in &self.rows[i] {
            let cap = (w[i] * row.raw[i]).next_up();
            let (mut z, mut p) = (0., 0.);
            for &j in group {
                z = (z + (w[j] * row.leader[j]).next_up()).next_up();
                let contribution = if self.rows[j].is_empty() {
                    w[j]
                } else {
                    cap.min((w[j] * row.raw[j]).next_up())
                };
                p = (p + contribution).next_up();
            }
            if z > by_z.sum {
                by_z = Choice {
                    sum: z,
                    factors: &row.leader,
                };
            }
            if p > by_price.sum {
                by_price = Choice {
                    sum: p,
                    factors: &row.raw,
                };
            }
        }
        Some([by_z, by_price])
    }

    // Only the numerical proposal uses this division. The bound
    // above checks every contribution directly in price units.
    pub(super) fn proposal(
        &self,
        i: usize,
        group: &[usize],
        w: &[f64],
        a: &[f64],
        out: &mut [f64],
    ) {
        let cap = w[i] * a[i];
        for &j in group {
            out[j] = if self.rows[j].is_empty() || w[j] == 0. {
                1.
            } else {
                a[j].min(cap / w[j])
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Conflict;

    #[test]
    fn three_possible_pairs_need_not_give_a_common_triple() {
        let n = 3;
        let costs = vec![vec![0.; n]; n];
        let gains = [0.25, 0.5, 0.75];
        let profiles = (0..n)
            .map(|i| {
                let rows = (0..n)
                    .map(|j| {
                        let mut row = gains.to_vec();
                        row[j] += 4.;
                        row
                    })
                    .collect::<Vec<_>>();
                (i, rows)
            })
            .collect::<Vec<_>>();
        assert!(Conflict::prepare(&costs, &[], &gains, true).is_none());
        let c = Conflict::prepare_linked(&costs, &[], &[], &profiles, &gains, true).unwrap();
        for w in [[1., 1., 1.], [0.125, 2., 5.], [4., 0.25, 3.]] {
            let p = c.cap(&w).unwrap();
            let exact = w.iter().sum::<f64>()
                - w.iter().copied().fold(f64::INFINITY, f64::min) * (1. - (-4_f64).exp());
            assert!(p + 1e-14 >= exact && p < exact + 1e-12, "{p} {exact}");
        }
    }

    #[test]
    fn all_active_subsets_and_unprofiled_subjects_remain_covered() {
        let mut state = 418u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 56) as f64 / 64.
        };
        for n in [3, 6, 15] {
            let gains = (0..n).map(|_| draw()).collect::<Vec<_>>();
            let count = 6.min(n - 1);
            let sites: Vec<Vec<f64>> = (0..1 << count)
                .map(|mask| {
                    (0..n)
                        .map(|j| {
                            if j < count && mask & (1 << j) == 0 {
                                f64::INFINITY
                            } else {
                                gains[j] + draw()
                            }
                        })
                        .collect()
                })
                .collect();
            let profiles = (0..count)
                .map(|i| {
                    (
                        i,
                        sites
                            .iter()
                            .filter(|v| v[i].is_finite())
                            .map(|v| {
                                v.iter()
                                    .enumerate()
                                    .map(|(j, &z)| if j < count { z } else { 0. })
                                    .collect()
                            })
                            .collect(),
                    )
                })
                .collect::<Vec<_>>();
            let pair = |u: f64| {
                (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| {
                                sites
                                    .iter()
                                    .map(|z| u * z[i] + z[j])
                                    .fold(f64::INFINITY, f64::min)
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            };
            let cap =
                Conflict::prepare_linked(&pair(1.), &pair(3.), &pair(15.), &profiles, &gains, true)
                    .unwrap();
            for _ in 0..64 {
                let w = (0..n).map(|_| (-draw() * 7.).exp()).collect::<Vec<_>>();
                let upper = cap.cap(&w).unwrap();
                for z in &sites {
                    let exact = (0..n).map(|i| w[i] * (gains[i] - z[i]).exp()).sum::<f64>();
                    assert!(upper + 1e-14 >= exact, "{n} {upper} {exact}");
                }
            }
        }
    }
}
