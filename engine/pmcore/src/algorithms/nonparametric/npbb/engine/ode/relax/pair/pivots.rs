//! An unconditional pivot need not lead in any attenuation order.
//! At pivot loss u >= 0, the other losses satisfy the maximum of
//! (p-q u)/r for a fixed set of lines including zero. The price is
//! convex between switches. Include u=0 and the limit u=infinity.
use super::I;

#[derive(Clone, Copy)]
struct Line {
    p: I,
    q: f64,
    r: f64,
}
impl Line {
    fn new(p: f64, q: f64, r: f64) -> Self {
        Self {
            p: I::point(p),
            q,
            r,
        }
    }
    fn at(self, u: I) -> I {
        (self.p - I::point(self.q) * u) / I::point(self.r)
    }
    fn root(self, b: Self) -> I {
        // All q and r are integers of magnitude <=15. Their cross
        // products and difference are exactly representable.
        let d = I::point(self.q * b.r - b.q * self.r);
        (self.p * I::point(b.r) - b.p * I::point(self.r)) / d
    }
}
struct Peer([Line; 6]);
impl Peer {
    fn new(
        i: usize,
        j: usize,
        simple: &[Vec<f64>],
        weighted: &[Vec<f64>],
        steep: &[Vec<f64>],
    ) -> Self {
        Self([
            Line::new(0., 0., 1.),
            Line::new(simple[i][j], 1., 1.),
            Line::new(weighted[i][j], 3., 1.),
            Line::new(weighted[j][i], 1., 3.),
            Line::new(steep[i][j], 15., 1.),
            Line::new(steep[j][i], 1., 15.),
        ])
    }
    fn knots(&self, out: &mut Vec<I>) -> Option<()> {
        for (i, &a) in self.0.iter().enumerate() {
            for &b in &self.0[..i] {
                let u = a.root(b);
                if !u.is_valid() {
                    return None;
                }
                if u.upper() <= 0. {
                    continue;
                }
                let h = a.at(u).upper().min(b.at(u).upper());
                if !self.0.iter().any(|z| z.at(u).lower() > h) {
                    out.push(I::new(u.lower().max(0.), u.upper()));
                }
            }
        }
        Some(())
    }
    fn lower(&self, u: I) -> Option<f64> {
        let mut h = 0_f64;
        for line in self.0 {
            let z = line.at(u);
            if !z.is_valid() {
                return None;
            }
            h = h.max(z.lower());
        }
        Some(h)
    }
}

pub(super) struct Pivots(Vec<Vec<f64>>);
impl Pivots {
    pub fn new(simple: &[Vec<f64>], weighted: &[Vec<f64>], steep: &[Vec<f64>]) -> Option<Self> {
        let n = simple.len();
        if !(2..=64).contains(&n) || steep.len() != n {
            return None;
        }
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let peers = (0..n)
                .map(|j| Peer::new(i, j, simple, weighted, steep))
                .collect::<Vec<_>>();
            let mut list = vec![I::ZERO];
            for (j, p) in peers.iter().enumerate() {
                if j != i {
                    p.knots(&mut list)?;
                }
            }
            list.sort_by(|x, y| x.lower().total_cmp(&y.lower()));
            let mut knots = Vec::<I>::new();
            for u in list {
                // Each coefficient is evaluated on the whole union
                // of touching root enclosures. No tie can disappear.
                if let Some(v) = knots.last_mut().filter(|v| v.upper() >= u.lower()) {
                    *v = v.hull(u);
                } else {
                    knots.push(u);
                }
            }
            // Optional memory guard. A missed strengthening cannot
            // remove any feasible point.
            if knots.len() > 5 * n {
                return None;
            }
            let mut row = Vec::with_capacity((knots.len() + 1) * n);
            row.resize(n, 1.);
            row[i] = 0.;
            for u in knots {
                for (j, p) in peers.iter().enumerate() {
                    let lo = if i == j { u.lower() } else { p.lower(u)? };
                    let e = I::point(-lo.min(700.)).fast_exp();
                    if !e.is_valid() || e.upper() <= 0. {
                        return None;
                    }
                    row.push(e.upper().min(1.));
                }
            }
            rows.push(row);
        }
        Some(Self(rows))
    }
    pub fn improve(&self, v: &[f64], mut best: f64, proposal: Option<&mut [f64]>) -> f64 {
        let mut top = [usize::MAX; 3];
        for (i, &w) in v.iter().enumerate() {
            if let Some(place) = top.iter().position(|&j| j == usize::MAX || w > v[j]) {
                top[place..].rotate_right(1);
                top[place] = i;
            }
        }
        let mut winner = None;
        'pivot: for &i in top.iter().take_while(|&&i| i != usize::MAX) {
            let mut cap = 0.;
            let mut chosen = None;
            for row in self.0[i].chunks_exact(v.len()) {
                let mut sum = 0.;
                for (&x, &z) in v.iter().zip(row) {
                    sum = (sum + (x * z).next_up()).next_up();
                }
                if sum >= best {
                    continue 'pivot;
                }
                if sum > cap {
                    cap = sum;
                    chosen = Some(row);
                }
            }
            if cap < best {
                best = cap;
                winner = chosen;
            }
        }
        if let (Some(h), Some(row)) = (proposal, winner) {
            h.copy_from_slice(row);
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unrestricted_switches_cover_near_ties_zero_limits_and_unequal_ratios() {
        let pairs = |x: f64, y: f64| vec![vec![0., x], vec![y, 0.]];
        for a in [0_f64, 1e-310, 1., 35., 690.] {
            for t in [a, a.next_up(), (1.5 * a).next_down().max(0.), 4., 700.] {
                let b = 1.5 * a;
                let c = t;
                let d = 1.875 * a;
                let e = t.min(700.);
                let p = Pivots::new(&pairs(a, a), &pairs(b, c), &pairs(d, e)).unwrap();
                for w in [[1., 1.], [1e-10, 1.], [2., 0.01]] {
                    let cap = p.improve(&w, f64::INFINITY, None);
                    let endpoint = w[1].max(w[0]);
                    assert!(cap >= endpoint);
                    for i in 0..=640 {
                        let x = i as f64 / 8.;
                        let y = (a - x)
                            .max(b - 3. * x)
                            .max((c - x) / 3.)
                            .max(d - 15. * x)
                            .max((e - x) / 15.)
                            .max(0.);
                        let exact = w[0] * (-x).exp() + w[1] * (-y).exp();
                        assert!(cap + 2e-14 >= exact, "{a} {t} {x} {y} {cap} {exact}");
                    }
                }
            }
        }
    }

    #[test]
    fn unrestricted_pivots_cover_exact_equalities_missing_subjects_and_steep_pairs() {
        let mut seed = 0x5ca1a_u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 57) as f64 / 8.
        };
        for n in [2, 3, 7, 16] {
            let losses = (0..17)
                .map(|_| (0..n).map(|_| draw()).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            let table = |w: f64| {
                (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| {
                                if i == j {
                                    0.
                                } else {
                                    losses
                                        .iter()
                                        .map(|x| w * x[i] + x[j])
                                        .fold(f64::INFINITY, f64::min)
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            };
            let pivots = Pivots::new(&table(1.), &table(3.), &table(15.)).unwrap();
            for k in 0..128 {
                let v = (0..n)
                    .map(|i| if i == k % n { 0. } else { draw() })
                    .collect::<Vec<_>>();
                let mut h = vec![0.; n];
                let price = pivots.improve(&v, f64::INFINITY, Some(&mut h));
                let dot = v.iter().zip(&h).map(|(x, y)| x * y).sum::<f64>();
                assert!(dot <= price + 1e-12 && dot + 1e-11 >= price);
                for x in &losses {
                    let exact = x.iter().zip(&v).map(|(&z, v)| v * (-z).exp()).sum::<f64>();
                    assert!(price >= exact, "{price} {exact}");
                }
            }
        }
    }
}
