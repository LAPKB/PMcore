//! Optimize the price of an already simulated shape over two positive
//! response multipliers. Computations here are numerical search only.
//! A trial must still earn entry into the full physical dictionary.
use super::{log_sum, Population, Search, Span, Theta};
use anyhow::Result;
use pharmsol::regions::{OdeResponsePair, OdeTrialReading};
use rayon::prelude::*;

#[derive(Default)]
struct Row {
    constant: f64,
    norm: [f64; 2],
    projection: [f64; 2],
    curvature: [f64; 2],
}
impl Row {
    // One-column QR per response. Compress -||Y-sX||²/2 as the sum
    // of an orthogonal cost and -(projection-s*norm)²/2. Expanding
    // the square can erase the entire residual for precise assays.
    fn measured(&mut self, j: usize, x: f64, y: f64, normalization: f64) {
        let a = self.norm[j];
        let b = self.projection[j];
        let orthogonal = if x == 0. {
            y
        } else if a == 0. {
            // The common one-reading case needs no rotation.
            self.norm[j] = x.abs();
            self.projection[j] = if x > 0. { y } else { -y };
            0.
        } else {
            let h = a.hypot(x);
            let (cos, sin) = (a / h, x / h);
            self.norm[j] = h;
            self.projection[j] = sin.mul_add(y, cos * b);
            cos.mul_add(y, -sin * b)
        };
        self.constant += normalization - 0.5 * orthogonal * orthogonal;
    }
    fn residual(&self, j: usize, s: f64) -> f64 {
        (-self.norm[j]).mul_add(s, self.projection[j])
    }
}
type Tail = (usize, usize, OdeTrialReading);
type Range = [(f64, f64); 2];
type Trial = (f64, [f64; 2]);
struct Shape {
    x: Vec<f64>,
    limits: Range,
    rows: Vec<Row>,
    tails: Vec<Tail>,
}
pub(super) struct Bank {
    map: OdeResponsePair,
    shapes: Vec<Shape>,
    remaining: usize,
}
impl Bank {
    pub fn new(map: OdeResponsePair) -> Self {
        Self {
            map,
            shapes: vec![],
            remaining: 64 << 20,
        }
    }
    pub fn has_room(&self) -> bool {
        self.remaining > 0
    }
    pub fn offer(&mut self, span: &Span, x: &[f64], data: Vec<Vec<OdeTrialReading>>) {
        if let Some(s) = Shape::new(&self.map, span, x, data) {
            self.remaining = s.retain(&mut self.shapes, self.remaining).unwrap_or(0);
        }
    }
}

impl Shape {
    // Count retained storage, including spare capacity in all four Vecs.
    // Temporary simulation data, allocator overhead and the map are separate.
    fn payload(&self) -> usize {
        use std::mem::size_of;
        (self.rows.capacity() * size_of::<Row>())
            .saturating_add(self.tails.capacity() * size_of::<Tail>())
            .saturating_add(self.x.capacity() * size_of::<f64>())
    }
    fn retain(self, bank: &mut Vec<Shape>, remaining: usize) -> Option<usize> {
        let slot = std::mem::size_of::<Self>();
        let cost = self.payload();
        let mut free = remaining.checked_sub(cost)?;
        if bank.len() == bank.capacity() {
            // Amortized geometric growth. Bound the last allocation by
            // the number of comparable shapes that would still fit.
            let extra = (remaining / cost.checked_add(slot)?).min(bank.len().max(4));
            if extra == 0 {
                return None;
            }
            let mut larger = Vec::new();
            larger.try_reserve_exact(bank.len() + extra).ok()?;
            free = free.checked_sub((larger.capacity() - bank.len()) * slot)?;
            larger.append(bank);
            *bank = larger;
        }
        bank.push(self);
        Some(free)
    }
    fn new(
        map: &OdeResponsePair,
        span: &Span,
        x: &[f64],
        data: Vec<Vec<OdeTrialReading>>,
    ) -> Option<Self> {
        if data.len() != map.second().len() || data.is_empty() {
            return None;
        }
        let mut limits = [(0f64, f64::INFINITY); 2];
        for ((lo, hi), w) in limits.iter_mut().zip(map.powers()) {
            for ((&p, &u), &(a, b)) in w.iter().zip(x).zip(&span.bounds) {
                if p == 0 {
                    continue;
                }
                let (l, h) = if p == 1 {
                    (u / b, u / a)
                } else {
                    (a / u, b / u)
                };
                *lo = lo.max(l);
                *hi = hi.min(h);
            }
            if *lo <= 0. || *lo > 1. || *hi < 1. || !hi.is_finite() {
                return None;
            }
        }
        let mut rows = Vec::with_capacity(data.len());
        let mut tails = vec![];
        for (i, (readings, flags)) in data.into_iter().zip(map.second()).enumerate() {
            if readings.len() != flags.len() {
                return None;
            }
            let mut r = Row::default();
            for (a, &second) in readings.into_iter().zip(flags) {
                let j = usize::from(second);
                let (y, u) = (a.observed, a.predicted);
                r.curvature[j] += u * u;
                if let Some(c) = a.gaussian {
                    r.measured(j, u, y, c);
                } else {
                    tails.push((i, j, a));
                }
            }
            if !r.constant.is_finite()
                || r.projection
                    .into_iter()
                    .chain(r.norm)
                    .chain(r.curvature)
                    .any(|x| !x.is_finite())
            {
                return None;
            }
            rows.push(r);
        }
        Some(Self {
            x: x.to_vec(),
            limits,
            rows,
            tails,
        })
    }

    fn location(&self, span: &Span, map: &OdeResponsePair, s: [f64; 2]) -> Vec<f64> {
        let mut x = self.x.clone();
        for (weights, r) in map.powers().into_iter().zip(s) {
            for ((u, &w), &(l, h)) in x.iter_mut().zip(weights).zip(&span.bounds) {
                if w != 0 {
                    *u = if w == 1 { *u / r } else { *u * r }.clamp(l, h);
                }
            }
        }
        x
    }

    // For normalized patient price shares alpha_i at s, Jensen gives
    // log(P(t)/P(s)) >= sum alpha_i (ell_i(t)-ell_i(s)). Across both
    // scales each patient Hessian is bounded below by -diag(sum X²)
    // even for Gaussian tails. Maximizing the resulting minorizer
    // amounts to two clipped steps. A stationary point can be local.
    fn evaluate(&self, q: &[f64], s: [f64; 2], buffer: &mut [f64], calls: &mut usize) -> f64 {
        *calls += 1;
        for ((v, r), &z) in buffer.iter_mut().zip(&self.rows).zip(q) {
            let a = r.residual(0, s[0]);
            let b = r.residual(1, s[1]);
            *v = r.constant - z - 0.5 * a * a - 0.5 * b * b;
        }
        for &(i, j, a) in &self.tails {
            buffer[i] += a.scaled(s[j]).0;
        }
        log_sum(buffer.iter().copied())
    }
    fn update(&self, s: [f64; 2], total: f64, buffer: &mut [f64]) -> [f64; 2] {
        let mut slope = [0.; 2];
        let mut bound = [0.; 2];
        for (x, r) in buffer.iter_mut().zip(&self.rows) {
            *x = (*x - total).exp();
            for j in 0..2 {
                slope[j] += *x * r.norm[j] * r.residual(j, s[j]);
                bound[j] += *x * r.curvature[j];
            }
        }
        for &(i, j, a) in &self.tails {
            slope[j] += buffer[i] * a.scaled(s[j]).1;
        }
        let mut u = s;
        for j in 0..2 {
            let (l, h) = self.limits[j];
            if bound[j] > 0. {
                let t = s[j] + slope[j] / bound[j];
                if t.is_finite() {
                    u[j] = t.clamp(l, h);
                }
            }
        }
        u
    }
    fn best(&self, q: &[f64], calls: &mut usize) -> Option<Trial> {
        if self.rows.len() != q.len() {
            return None;
        }
        let mut logs = vec![0.; q.len()];
        let mut starts = Vec::new();
        let mut probe = |s: [f64; 2]| {
            let p = self.evaluate(q, s, &mut logs, calls);
            if p.is_finite() {
                starts.push((p, s));
            }
        };
        probe([1., 1.]);
        let [(a, b), (c, d)] = self.limits;
        for s in [a, b] {
            for t in [c, d] {
                probe([s, t]);
            }
        }
        for r in &self.rows {
            let mut s = [1.; 2];
            for (j, m) in s.iter_mut().enumerate() {
                if r.norm[j] > 0. {
                    *m = (r.projection[j] / r.norm[j]).clamp(self.limits[j].0, self.limits[j].1);
                }
            }
            probe(s);
        }
        starts.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut best = *starts.first()?;
        let mut used = Vec::<[f64; 2]>::new();
        for (_, mut s) in starts {
            if used.iter().any(|u| {
                s.iter()
                    .zip(u)
                    .all(|(&x, &y)| (x - y).abs() <= 0.05 * x.max(y))
            }) {
                continue;
            }
            used.push(s);
            let mut old = f64::NEG_INFINITY;
            for _ in 0..24 {
                let p = self.evaluate(q, s, &mut logs, calls);
                if !p.is_finite() || p <= old + 1e-10 {
                    break;
                }
                if p > best.0 {
                    best = (p, s);
                }
                old = p;
                let next = self.update(s, p, &mut logs);
                if next == s {
                    break;
                }
                s = next;
            }
            if used.len() >= 4 {
                break;
            }
        }
        Some(best)
    }
}

impl Search<'_> {
    // Complement earlier axis and pair starts with a cheap mixture of
    // retained coordinates, joint faces and logarithmic interior points.
    fn enrich_shapes(&mut self, pop: &Population, spare: usize) -> Result<()> {
        let d = self.span.widths.len();
        let k = pop.atoms.len();
        let count = (spare / 5).min(16 * d + 4 * k).min(384);
        if count == 0 || k == 0 || d > sobol_burley::NUM_DIMENSIONS as usize {
            return Ok(());
        }
        let seed = 0xBB24 + self.work.response_rounds;
        let grid = Theta::sobol_with_seed(pop.theta.parameters(), count, seed)?;
        for (i, row) in grid.matrix().row_iter().enumerate() {
            let src = &pop.atoms[i % k].point;
            let mut x = src.clone();
            for (j, &(l, h)) in self.span.bounds.iter().enumerate() {
                let u = ((row[j] - l) / (h - l)).clamp(0., 1.);
                let keep = match i / k % 3 {
                    0 => 0.,
                    1 => 0.4,
                    _ => 0.75,
                };
                if u < keep {
                    continue;
                }
                let v = (u - keep) / (1. - keep);
                let a = if v < 0.125 {
                    l
                } else if v >= 0.875 {
                    h
                } else {
                    let z = (v - 0.125) / 0.75;
                    if i % 2 == 0 {
                        l + z * (h - l)
                    } else if l > 0. && h / l > 4. {
                        (l.ln() + z * (h.ln() - l.ln())).exp()
                    } else if l == 0. {
                        h * 2f64.powf(-12. * (1. - z))
                    } else {
                        l + z * (h - l)
                    }
                };
                x[j] = a.clamp(l, h);
            }
            if x.iter().all(|v| v.is_finite()) {
                self.ensure_site(&x, false, false);
            }
        }
        Ok(())
    }

    pub(super) fn response_starts(&mut self, pop: &mut Population) -> Result<bool> {
        let spare = self.cfg.max_new_sites.saturating_sub(self.work.new_sites);
        if self.responses.is_none() || self.work.response_rounds >= 2 || spare < 8 {
            return Ok(false);
        }
        self.work.response_rounds += 1;
        self.enrich_shapes(pop, spare)?;
        let bank = self.responses.as_ref().unwrap();
        let span = &self.span;
        let sample = |s: &Shape| {
            let mut calls = 0;
            let answer = s
                .best(&pop.q, &mut calls)
                .map(|(p, t)| (p, s.location(span, &bank.map, t)));
            (answer, calls)
        };
        let proposals: Vec<_> = if rayon::current_num_threads() == 1 {
            bank.shapes.iter().map(sample).collect()
        } else {
            bank.shapes.par_iter().map(sample).collect()
        };
        self.work.response_shapes += proposals.len();
        let mut ranked = Vec::new();
        for (x, n) in proposals {
            self.work.response_prices += n;
            if let Some(y) = x {
                ranked.push(y);
            }
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let near = |x: &[f64], y: &[f64], tol: f64| {
            x.iter()
                .zip(y)
                .zip(&span.widths)
                .all(|((&u, &v), &w)| (u - v).abs() <= tol * w)
        };
        let mut selected = Vec::<Vec<f64>>::new();
        let budget = (spare / 3).clamp(2, 384);
        let count = (budget / 12).clamp(1, 24);
        for (p, x) in ranked {
            // A positive price can justify a small correction even very
            // near an existing atom. Reserve diversity for speculative starts.
            let tolerance = if p > (pop.q.len() as f64).ln() + 1e-8 {
                1e-10
            } else {
                0.015
            };
            if pop.atoms.iter().any(|a| near(&a.point, &x, tolerance))
                || selected.iter().any(|p| near(p, &x, 0.08))
            {
                continue;
            }
            selected.push(x);
            if selected.len() >= count {
                break;
            }
        }
        let mut sites = pop.atoms.clone();
        let end = (self.work.new_sites + budget).min(self.cfg.max_new_sites);
        let mut n = selected.len();
        for x in selected {
            if self.work.new_sites >= end {
                break;
            }
            let limit = self.work.new_sites + (end - self.work.new_sites).div_ceil(n);
            n -= 1;
            self.work.response_launches += 1;
            if !self.ensure_site(&x, false, false) {
                continue;
            }
            if let Some(col) = self.maximize_price_to(x, &pop.q, &[], limit) {
                if col.price(&pop.q) > 1e-10 && !sites.iter().any(|a| a.point == col.point) {
                    sites.push(col);
                }
            }
        }
        if sites.len() > pop.atoms.len() {
            let trial = self.correct(pop, sites)?;
            if self.score(&trial)?.0 > self.score(pop)?.1 {
                *pop = trial;
                self.work.response_batches += 1;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn response_cache_preserves_small_residuals_at_large_standardized_values() {
        let mut row = Row::default();
        row.measured(0, 999_999_999., 1e9, -1.);
        row.measured(1, 0., 0.5, -1.);
        let shape = Shape {
            x: vec![],
            limits: [(0.5, 1.5); 2],
            rows: vec![row],
            tails: vec![],
        };
        let mut work = 0;
        let mut log = [0.];
        let true_price = shape.evaluate(&[0.], [1e9 / 999_999_999., 1.], &mut log, &mut work);
        let missed = shape.evaluate(&[0.], [1., 1.], &mut log, &mut work);
        assert!((true_price + 2.125).abs() < 1e-12 && (missed + 2.625).abs() < 1e-12);
    }
    #[test]
    fn response_cache_signed_rotations_match_direct_gaussian_scores() {
        let mut r = Row::default();
        let pairs = [
            (0, -1e9, -1e9 + 1.),
            (0, 2e9, 2e9 - 2.),
            (1, 0., 0.25),
            (1, -7., -4.),
            (1, 5., 9.),
            (0, 1e9, 1e9 + 1.),
        ];
        for (j, x, y) in pairs {
            r.measured(j, x, y, -0.5);
        }
        for s in [[1., 1.], [1. + 1e-9, 0.5], [1. - 2e-9, 1.5]] {
            let expected = pairs
                .iter()
                .map(|&(j, x, y)| {
                    let z = (-x).mul_add(s[j], y);
                    -0.5 - 0.5 * z * z
                })
                .sum::<f64>();
            let value =
                r.constant - 0.5 * r.residual(0, s[0]).powi(2) - 0.5 * r.residual(1, s[1]).powi(2);
            assert!((value - expected).abs() < 1e-5, "{value} {expected}");
        }
    }

    #[test]
    fn response_cache_never_exceeds_payload_limit() {
        let sample = || Shape {
            x: vec![0.; 3],
            limits: [(1., 1.); 2],
            rows: Vec::with_capacity(2),
            tails: Vec::with_capacity(9),
        };
        let bytes = sample().payload() + std::mem::size_of::<Shape>();
        let mut bank = Vec::new();
        assert_eq!(sample().retain(&mut bank, bytes - 1), None);
        assert!(bank.is_empty() && bank.capacity() == 0);
        let budget = 13 * bytes;
        let mut free = budget;
        for i in 1..=13 {
            free = sample().retain(&mut bank, free).unwrap();
            let storage = bank.capacity() * std::mem::size_of::<Shape>()
                + bank.iter().map(Shape::payload).sum::<usize>();
            assert_eq!(storage + free, budget);
            assert_eq!(bank.len(), i);
        }
        assert_eq!(free, 0);
        assert_eq!(sample().retain(&mut bank, free), None);
        assert_eq!(bank.len(), 13);
    }

    #[test]
    fn jensen_step_never_decreases_mixed_tail_price() {
        let mut evaluated = 0;
        for sd in [0.125, 0.5, 1.5, 6.] {
            for sign in [-1., 1.] {
                let mut shape = Shape {
                    x: vec![],
                    limits: [(0.1, 8.), (0.25, 4.)],
                    rows: vec![],
                    tails: vec![],
                };
                for i in 0..5 {
                    let u = (1. + i as f64) / sd;
                    let j = i % 2;
                    let mut r = Row {
                        constant: 0.,
                        norm: [u, u * std::f64::consts::FRAC_1_SQRT_2],
                        projection: [1. / sd, 2. * std::f64::consts::SQRT_2 / sd],
                        curvature: [u * u, 0.5 * u * u],
                    };
                    shape.tails.push((
                        i,
                        j,
                        OdeTrialReading {
                            observed: sign * 3. / sd,
                            predicted: sign * u,
                            gaussian: None,
                        },
                    ));
                    r.curvature[j] += u * u;
                    shape.rows.push(r);
                }
                let q = [-3., -4., -1., -10., -5.];
                let mut buf = [0.; 5];
                for v in [0.1, 0.4, 1., 2., 8.] {
                    for t in [0.25, 0.7, 1., 1.5, 4.] {
                        let p = shape.evaluate(&q, [v, t], &mut buf, &mut evaluated);
                        let z = shape.update([v, t], p, &mut buf);
                        let h = shape.evaluate(&q, z, &mut buf, &mut evaluated);
                        assert!(h + 1e-9 >= p, "{p} -> {h}");
                    }
                }
            }
        }
        assert_eq!(evaluated, 400);
    }
}
