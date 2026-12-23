//! Upper support of a collection of unknown response attenuations:
//! 0<=z_i<=1, z_i z_j<=a_ij, z_i^3 z_j<=b_ij and optionally z_i^15 z_j<=d_ij.
//! A change of references
//! in a price calculation does not change this admissible set.
use super::I;
mod anchors;
mod contacts;
pub(in super::super) mod labels;
mod pivots;

#[derive(Clone, Copy)]
struct Contact {
    high: f64,
    inv: f64,
    inv3: f64,
}

impl Contact {
    const ONE: Self = Self {
        high: 1.,
        inv: 1.,
        inv3: 1.,
    };
    fn new(t: I) -> Option<Self> {
        if !t.is_valid() || t.lower() <= 0. {
            return None;
        }
        let inv = t.lower().recip().next_up();
        Some(Self {
            high: t.upper().min(1.),
            inv,
            inv3: ((inv * inv).next_up() * inv).next_up(),
        })
    }
    fn peer(self, a: f64, b: f64) -> f64 {
        self.high
            .min((a * self.inv).next_up())
            .min((b * self.inv3).next_up())
    }
}

/// For fixed leader i, t=z_i, every other row is bounded by
/// min(t,a/t,b/t^3). Between switches, each of its pieces is convex.
/// Every internal switch is sqrt(a), b^(1/4) or sqrt(b/a). All roots
/// are evaluated using upper factors and outward-rounded intervals.
fn contacts(a: f64, b: f64) -> Option<Vec<Contact>> {
    if a == 1. && b == 1. {
        return Some(vec![]);
    }
    let mut list = Vec::with_capacity(2);
    if b >= a {
        list.push(Contact::new(I::point(a).sqrt())?);
    } else {
        let aa = I::point(a).square();
        if b <= aa.upper() {
            list.push(Contact::new(I::point(b).sqrt().sqrt())?);
        }
        if b >= aa.lower() {
            list.push(Contact::new(I::point(a).sqrt())?);
            list.push(Contact::new((I::point(b) / I::point(a)).sqrt())?);
        }
    }
    (!list.is_empty()).then_some(list)
}

pub(in super::super) struct Conflict {
    pub excess: Vec<Vec<f64>>,
    pub weighted: Vec<Vec<f64>>,
    pub steep: Vec<Vec<f64>>,
    factors: Vec<Vec<f64>>,
    heavy: Vec<Vec<f64>>,
    events: Vec<Vec<Vec<Contact>>>,
    edges: Vec<(usize, usize, f64)>,
    switches: Option<contacts::Switches>,
    labels: Option<labels::Labels>,
}

fn factor(z: I) -> (f64, f64) {
    if !z.is_valid() || z.lower() <= 0. {
        return (0., 1.);
    }
    let r = I::point(-z.lower()).fast_exp();
    if r.is_valid() && r.upper() > 0. && r.upper() < 1. {
        (z.lower(), r.upper())
    } else {
        (0., 1.)
    }
}

impl Conflict {
    #[cfg(test)]
    pub fn new(cost: &[Vec<f64>], already: &[f64]) -> Option<Self> {
        Self::asymmetric(cost, &[], already)
    }
    #[cfg(test)]
    pub fn asymmetric(cost: &[Vec<f64>], extra: &[Vec<f64>], already: &[f64]) -> Option<Self> {
        Self::prepare(cost, extra, already, true)
    }
    pub fn prepare(
        cost: &[Vec<f64>],
        extra: &[Vec<f64>],
        already: &[f64],
        cache: bool,
    ) -> Option<Self> {
        Self::prepare_steep(cost, extra, &[], already, cache)
    }
    pub fn prepare_steep(
        cost: &[Vec<f64>],
        extra: &[Vec<f64>],
        additional: &[Vec<f64>],
        already: &[f64],
        cache: bool,
    ) -> Option<Self> {
        Self::prepare_linked(cost, extra, additional, &[], already, cache)
    }

    pub fn prepare_linked(
        cost: &[Vec<f64>],
        extra: &[Vec<f64>],
        additional: &[Vec<f64>],
        profiles: &[(usize, Vec<Vec<f64>>)],
        already: &[f64],
        cache: bool,
    ) -> Option<Self> {
        let n = already.len();
        if cost.len() != n || cost.iter().any(|r| r.len() != n) {
            return None;
        }
        let tilted = extra.len() == n && extra.iter().all(|r| r.len() == n);
        let sharp = cache && additional.len() == n && additional.iter().all(|r| r.len() == n);
        let mut steep = if sharp { vec![vec![0.; n]; n] } else { vec![] };
        let mut has_steep = false;
        let mut edges = Vec::new();
        let mut excess = vec![vec![0.; n]; n];
        let mut weighted = vec![vec![0.; n]; n];
        let mut factors = vec![vec![1.; n]; n];
        let mut heavy = vec![vec![1.; n]; n];
        let mut events = vec![vec![Vec::<Contact>::new(); n]; n];
        for i in 0..n {
            events[i][i].push(Contact::ONE);
            for j in 0..i {
                let (d, a) =
                    factor(I::point(cost[i][j]) - I::point(already[i]) - I::point(already[j]));
                let mut pair_sum = 0_f64;
                for (u, v) in [(i, j), (j, i)] {
                    let (e, b) = if tilted {
                        factor(
                            I::point(extra[u][v])
                                - I::point(3.) * I::point(already[u])
                                - I::point(already[v]),
                        )
                    } else {
                        (0., 1.)
                    };
                    excess[u][v] = d;
                    weighted[u][v] = e;
                    if sharp {
                        let (s, _) = factor(
                            I::point(additional[u][v])
                                - I::point(15.) * I::point(already[u])
                                - I::point(already[v]),
                        );
                        steep[u][v] = s;
                        has_steep |= s > 0.;
                    }
                    factors[u][v] = a;
                    heavy[u][v] = b;
                    events[u][v] = contacts(a, b)?;
                    for &p in events[u][v].iter().chain([&Contact::ONE]) {
                        pair_sum = pair_sum.max((p.high + p.peer(a, b)).next_up());
                    }
                }
                // Unit capacities cannot cost more than 1+a. The
                // oriented leader bounds provide a second verified sum.
                let cap = a.min((pair_sum - 1.).next_up().max(0.));
                if cap < 1. {
                    edges.push((i, j, cap));
                }
            }
        }
        edges.sort_by(|x, y| x.2.total_cmp(&y.2));
        (!edges.is_empty() || has_steep || !profiles.is_empty()).then(|| Self {
            labels: None,
            switches: cache
                .then(|| {
                    let mut s = contacts::Switches::new(&excess, &weighted, &steep)?;
                    s.pivots = pivots::Pivots::new(&excess, &weighted, &steep);
                    s.anchors =
                        anchors::Anchors::new(profiles, already, &excess, &weighted, &steep);
                    Some(s)
                })
                .flatten(),
            excess,
            weighted,
            steep,
            factors,
            heavy,
            events,
            edges,
        })
    }

    pub fn condition(
        &mut self,
        group: &[usize],
        pieces: &[labels::Label],
        images: &[labels::Curves],
        already: &[f64],
        constraints: [&[Vec<f64>]; 3],
    ) {
        self.labels = labels::Labels::with_images(group, pieces, images, already, constraints);
    }

    fn remaining(&self, i: usize, j: usize, paid: f64) -> f64 {
        let base = (self.excess[i][j] - paid)
            .max(self.weighted[j][i] - 3. * paid)
            .max((self.weighted[i][j] - paid) / 3.);
        if self.steep.is_empty() {
            base
        } else {
            base.max(self.steep[j][i] - 15. * paid)
                .max((self.steep[i][j] - paid) / 15.)
        }
    }

    pub fn trial_losses(&self, order: &[usize], scores: &[f64]) -> Vec<Vec<f64>> {
        if let Some(labels) = &self.labels {
            let trials = labels.propose(self, order, scores);
            if !trials.is_empty() {
                return trials;
            }
        }
        let mut d = vec![0.; order.len()];
        for (l, &i) in order.iter().enumerate() {
            d[i] = order[..l]
                .iter()
                .map(|&j| self.remaining(i, j, d[j]))
                .fold(0., f64::max);
        }
        vec![d]
    }

    // z_i + z_j <= 1 + z_i z_j <= 1 + a_ij. Spend an arbitrary
    // common part of two current coefficients, then charge the residual
    // capacities. No ordering or optimal matching assumption.
    fn paired(&self, v: &[f64]) -> f64 {
        Self::packed(&self.edges, &mut v.to_vec())
    }
    fn packed(edges: &[(usize, usize, f64)], r: &mut [f64]) -> f64 {
        let mut bound = 0.;
        let mut left = r.len();
        for &(i, j, a) in edges {
            if left <= 1 {
                break;
            }
            if r[i] <= 0. || r[j] <= 0. {
                continue;
            }
            let (s, t) = if r[i] <= r[j] { (i, j) } else { (j, i) };
            let mass = r[s];
            bound = (bound + (mass + (mass * a).next_up()).next_up()).next_up();
            r[t] = if r[t] == mass {
                left -= 1;
                0.
            } else {
                (r[t] - mass).next_up()
            };
            r[s] = 0.;
            left -= 1;
        }
        r.iter().fold(bound, |s, &t| (s + t).next_up())
    }

    // On any subset, fix the index with the largest attenuation t.
    // Charge all unselected terms with their independent upper.
    fn leaders(&self, v: &[f64]) -> f64 {
        const LIMIT: usize = 6;
        let mut chosen = [0; LIMIT];
        let mut len = 0;
        let mut outside = 0.;
        for (i, &w) in v.iter().enumerate() {
            let small = if len == 0 { 0. } else { v[chosen[len - 1]] };
            if len == LIMIT && w <= small {
                outside = (outside + w).next_up();
                continue;
            }
            if len == LIMIT {
                outside = (outside + small).next_up();
            } else {
                len += 1;
            }
            let mut j = len - 1;
            while j > 0 && v[chosen[j - 1]] < w {
                chosen[j] = chosen[j - 1];
                j -= 1;
            }
            chosen[j] = i;
        }
        let group = &chosen[..len];
        let mut best = 0_f64;
        for &i in group {
            for &k in group {
                for &t in &self.events[i][k] {
                    let mut h = 0.;
                    for &j in group {
                        let cap = t.peer(self.factors[i][j], self.heavy[i][j]);
                        h = (h + (v[j] * cap).next_up()).next_up();
                    }
                    best = best.max(h);
                }
            }
        }
        (outside + best).next_up()
    }

    /// A near-active column for the finite dual search only. If the
    /// independent packing bound is smaller, scale down the column at
    /// this reference. There is no feasibility or subgradient claim.
    pub fn trial_profile(&self, w: &[f64]) -> Option<Vec<f64>> {
        let mut h = self.switches.as_ref()?.profile(w);
        let sum = h.iter().zip(w).map(|(&a, &b)| a * b).sum::<f64>();
        let charge = self.paired(w);
        if !(sum.is_finite() && sum > 0. && charge > 0.) {
            return None;
        }
        if charge < sum {
            for x in &mut h {
                *x *= charge / sum;
            }
        }
        if let Some(labels) = &self.labels {
            labels.improve(w, sum.min(charge), Some(&mut h));
        }
        Some(h)
    }

    /// The caller provides one independent coefficient upper per
    /// patient at the same physical cell or majorant vertex.
    pub fn cap(&self, v: &[f64]) -> Option<f64> {
        if v.len() != self.factors.len() || v.iter().any(|&a| a < 0. || !a.is_finite()) {
            return None;
        }
        let a = self.paired(v);
        let b = self
            .switches
            .as_ref()
            .map_or_else(|| self.leaders(v), |s| s.upper(v));
        let price = self
            .labels
            .as_ref()
            .map_or_else(|| a.min(b), |l| l.improve(v, a.min(b), None));
        price.is_finite().then_some(price)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn steep_tangent_tightens_unequal_prices_and_subtracts_the_common_shift() {
        let shifts = [0.125, 0.25];
        let costs = |w: f64, fraction: f64| {
            let z = 2. * fraction;
            [
                vec![0., w * shifts[0] + shifts[1] + z],
                vec![w * shifts[1] + shifts[0] + z, 0.],
            ]
        };
        let (a, b, d) = (costs(1., 0.5), costs(3., 0.75), costs(15., 0.9375));
        let old = Conflict::prepare(&a, &b, &shifts, true).unwrap();
        let new = Conflict::prepare_steep(&a, &b, &d, &shifts, true).unwrap();
        let steep = Conflict::prepare_steep(&costs(1., 0.), &[], &d, &shifts, true).unwrap();
        for v in [[3., 1.], [1., 3.]] {
            let h = new.cap(&v).unwrap();
            let only = steep.cap(&v).unwrap();
            assert!(h + 0.05 < old.cap(&v).unwrap());
            assert!(only < 4.);
            for j in 0..=1024 {
                let x = j as f64 / 1024.;
                let price = v[0] * (-2. * x * x).exp() + v[1] * (-2. * (1. - x).powi(2)).exp();
                assert!(price <= h.min(only));
            }
        }
    }

    #[test]
    fn subtract_already_counted_losses_and_retain_shared_sites() {
        assert!(Conflict::new(&[vec![0., 3.], vec![3., 0.]], &[1., 2.]).is_none());
        let c = Conflict::new(&[vec![0., 7.], vec![7., 0.]], &[1., 2.]).unwrap();
        for v in [[1_f64, 1.], [2., 7.], [6., 3.]] {
            let exact = v[0].max(v[1]) + (-4.0_f64).exp() * v[0].min(v[1]);
            let h = c.cap(&v).unwrap();
            assert!(h >= exact && h < exact + 1e-12);
        }
    }
    #[test]
    fn every_shared_cost_vector_is_covered() {
        let mut seed = 721_u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 57) as f64) / 16.
        };
        for k in [3, 6, 9, 16, 32] {
            for _ in 0..100 {
                let c = (0..k).map(|_| draw()).collect::<Vec<_>>();
                let base = c.iter().map(|&x| x * 0.25).collect::<Vec<_>>();
                let pair = c
                    .iter()
                    .map(|&x| c.iter().map(|&y| x + y).collect::<Vec<_>>())
                    .collect::<Vec<_>>();
                let p = Conflict::new(&pair, &base).unwrap();
                let w = (0..k).map(|_| draw()).collect::<Vec<_>>();
                let value = c
                    .iter()
                    .zip(&w)
                    .map(|(&x, &a)| a * (-0.75 * x).exp())
                    .sum::<f64>();
                assert!(value <= p.paired(&w) + 1e-12 && value <= p.leaders(&w) + 1e-12);
            }
        }
    }
}

#[cfg(test)]
mod weighted_tests {
    use super::*;
    #[test]
    fn both_unequal_penalty_directions_sharpen_the_price() {
        // Identical predictions, SD one, measured difference four.
        // C1+C2>=4, 3*C1+C2>=6 and C1+3*C2>=6.
        let p = Conflict::asymmetric(
            &[vec![0., 4.], vec![4., 0.]],
            &[vec![0., 6.], vec![6., 0.]],
            &[0., 0.],
        )
        .unwrap();
        let limit = p.cap(&[1., 1.]).unwrap();
        assert!(limit < 1.003 && limit > 1.);
        for k in -200..=600 {
            let x = k as f64 / 100.;
            let a = (-0.5 * x * x).exp();
            let b = (-0.5 * (4. - x).powi(2)).exp();
            assert!(a + b <= limit);
        }
    }

    #[test]
    fn every_weighted_constraint_covers_its_source_losses() {
        let mut state = 12345_u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 56) as f64 / 32.
        };
        for n in [2, 3, 6, 9, 23] {
            for _ in 0..100 {
                let c = (0..n).map(|_| draw()).collect::<Vec<_>>();
                let g = c.iter().map(|&v| 0.125 * v).collect::<Vec<_>>();
                let simple = c
                    .iter()
                    .map(|&x| c.iter().map(|&y| x + y).collect::<Vec<_>>())
                    .collect::<Vec<_>>();
                let weighted = c
                    .iter()
                    .map(|&x| c.iter().map(|&y| 3. * x + y).collect::<Vec<_>>())
                    .collect::<Vec<_>>();
                let p = Conflict::asymmetric(&simple, &weighted, &g).unwrap();
                let w = (0..n).map(|_| draw()).collect::<Vec<_>>();
                let exact = c
                    .iter()
                    .zip(&w)
                    .map(|(&x, &t)| t * (-0.875 * x).exp())
                    .sum::<f64>();
                assert!(p.leaders(&w) + 1e-12 >= exact && p.paired(&w) + 1e-12 >= exact);
            }
        }
    }
}
