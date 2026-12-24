//! Solve a damped linearized observation model in normalized
//! coordinates. Only trial sites are returned. The current population
//! and its verification remain in the original coordinates.
use super::Span;
use pmcore::experimental::support::OdeMetric;

pub(super) struct Quadratic {
    d: usize,
    g: Vec<f64>,
    h: Vec<f64>,
    scale: Vec<f64>,
    bounds: Vec<(f64, f64)>,
}

struct BoxStep {
    x: Vec<f64>,
    pinned: Vec<i8>, // 0 free, -1 lower, +1 upper, 2 forced
    rhs: Vec<f64>,
    free: Vec<usize>,
    factor: Vec<f64>,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

impl Quadratic {
    pub(super) fn new(span: &Span, x: &[f64], trial: &OdeMetric) -> Option<Self> {
        let d = x.len();
        if !(1..=64).contains(&d)
            || trial.metric.len() != d * (d + 1) / 2
            || trial.gradient.len() != d
        {
            return None;
        }
        let (mut h, mut k) = (vec![0.; d * d], 0);
        let mut scale = Vec::with_capacity(d);
        let widths = &span.widths;
        for i in 0..d {
            for j in i..d {
                let value = widths[i] * trial.metric[k] * widths[j];
                if !value.is_finite() {
                    return None;
                }
                h[i * d + j] = value;
                h[j * d + i] = value;
                k += 1;
            }
            scale.push(h[i * d + i].max(1.).sqrt());
        }
        let mut g = Vec::with_capacity(d);
        let mut bounds = Vec::with_capacity(d);
        for (i, u) in span.unit(x).into_iter().enumerate() {
            let v = trial.gradient[i] * widths[i] / scale[i];
            if !v.is_finite() {
                return None;
            }
            g.push(v);
            bounds.push((-u * scale[i], (1. - u) * scale[i]));
            for j in 0..d {
                h[i * d + j] = h[i * d + j] / scale[i] / scale[j];
            }
        }
        Some(Self {
            d,
            g,
            h,
            scale,
            bounds,
        })
    }

    fn predicted(&self, s: &[f64]) -> f64 {
        s.iter()
            .enumerate()
            .map(|(i, &z)| z * (self.g[i] - 0.5 * dot(&self.h[i * self.d..(i + 1) * self.d], s)))
            .sum()
    }
    pub(super) fn step(&self, lambda: f64, hold: Option<usize>) -> Option<MetricStep> {
        if !(lambda.is_finite() && lambda > 0.) {
            return None;
        }
        let d = self.d;
        let mut v = BoxStep {
            x: vec![0.; d],
            pinned: vec![0; d],
            rhs: vec![0.; d],
            free: Vec::with_capacity(d),
            factor: vec![0.; d * d],
        };
        if let Some(i) = hold {
            v.pinned[i] = 2;
        }
        for _ in 0..(4 * d + 8) {
            v.reduced(self, lambda)?;
            if v.bind(self) {
                continue;
            }
            if v.release(self, lambda) {
                continue;
            }
            let gain = self.predicted(&v.x);
            if !gain.is_finite() || gain <= 0. {
                return None;
            }
            for (j, (s, &a)) in v.x.iter_mut().zip(&self.scale).enumerate() {
                // A free solution may hit a face exactly without triggering
                // bind(). Preserve that face before undoing the scaling.
                if v.pinned[j] == 0 && *s != 0. {
                    let (lo, hi) = self.bounds[j];
                    if *s == lo {
                        v.pinned[j] = -1;
                    } else if *s == hi {
                        v.pinned[j] = 1;
                    }
                }
                *s /= a;
            }
            return Some(MetricStep {
                delta: v.x,
                gain,
                pinned: v.pinned,
            });
        }
        None
    }
}

/// The box optimizer knows which physical endpoint it selected. A
/// normalized displacement alone cannot encode this information exactly.
pub(super) struct MetricStep {
    pub(super) delta: Vec<f64>,
    pub(super) gain: f64,
    pinned: Vec<i8>,
}
impl MetricStep {
    pub(super) fn restore(&self, span: &Span, x: &[f64], y: &mut [f64]) {
        for (j, a) in y.iter_mut().enumerate() {
            *a = match self.pinned[j] {
                -1 => span.bounds[j].0,
                1 => span.bounds[j].1,
                2 => x[j],
                _ if self.delta[j] == 0. => x[j],
                _ => *a,
            };
        }
    }
}

impl BoxStep {
    // Solve the positive definite free block by Cholesky. No inverse.
    fn reduced(&mut self, q: &Quadratic, lambda: f64) -> Option<()> {
        let d = q.d;
        self.free.clear();
        self.free.extend((0..d).filter(|&j| self.pinned[j] == 0));
        for (a, &i) in self.free.iter().enumerate() {
            let mut r = q.g[i];
            for j in 0..d {
                if self.pinned[j] != 0 {
                    r -= q.h[i * d + j] * self.x[j];
                }
            }
            for (b, &j) in self.free[..=a].iter().enumerate() {
                let u = q.h[i * d + j]
                    - dot(
                        &self.factor[a * d..a * d + b],
                        &self.factor[b * d..b * d + b],
                    );
                if b == a {
                    let z = (u + lambda).sqrt();
                    if !z.is_normal() {
                        return None;
                    }
                    self.factor[a * d + b] = z;
                    self.rhs[i] = r / z;
                } else {
                    let z = u / self.factor[b * d + b];
                    self.factor[a * d + b] = z;
                    r -= z * self.rhs[j];
                }
            }
        }
        for a in (0..self.free.len()).rev() {
            let i = self.free[a];
            let mut r = self.rhs[i];
            for b in a + 1..self.free.len() {
                r -= self.factor[b * d + a] * self.rhs[self.free[b]];
            }
            self.rhs[i] = r / self.factor[a * d + a];
            if !self.rhs[i].is_finite() {
                return None;
            }
        }
        Some(())
    }
    // Move until the first contact rather than clipping independent
    // coordinates of the unconstrained optimum.
    fn bind(&mut self, q: &Quadratic) -> bool {
        let mut rate = 1.;
        let mut hit = None;
        for &i in &self.free {
            let (lo, hi) = q.bounds[i];
            let (face, value) = if self.rhs[i] < lo {
                (-1, lo)
            } else if self.rhs[i] > hi {
                (1, hi)
            } else {
                continue;
            };
            let t = ((value - self.x[i]) / (self.rhs[i] - self.x[i])).clamp(0., 1.);
            if t < rate || hit.is_none() {
                rate = t;
                hit = Some((i, face, value));
            }
        }
        for &i in &self.free {
            let (l, h) = q.bounds[i];
            self.x[i] = if hit.is_none() {
                self.rhs[i]
            } else {
                (self.x[i] + rate * (self.rhs[i] - self.x[i])).clamp(l, h)
            };
        }
        if let Some((i, face, value)) = hit {
            self.x[i] = value;
            self.pinned[i] = face;
            true
        } else {
            false
        }
    }

    fn release(&mut self, q: &Quadratic, lambda: f64) -> bool {
        let mut threshold = 1e-12;
        let mut free = None;
        for (i, &face) in self.pinned.iter().enumerate() {
            if face.abs() != 1 {
                continue;
            }
            let grad = q.g[i] - lambda * self.x[i] - dot(&q.h[i * q.d..(i + 1) * q.d], &self.x);
            let improved = -(face as f64) * grad;
            if improved > threshold {
                threshold = improved;
                free = Some(i);
            }
        }
        if let Some(i) = free {
            self.pinned[i] = 0;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_face_solve_can_move_a_correlated_axis_back_inside() {
        // The clipped unconstrained solution (1,0) fails stationarity
        // on the available second axis. Conditioning on x=1 gives y=.3.
        let q = Quadratic {
            d: 2,
            g: vec![2., 1.1],
            h: vec![1., 0.8, 0.8, 1.],
            scale: vec![1.; 2],
            bounds: vec![(0., 1.); 2],
        };
        let MetricStep { delta: y, gain, .. } = q.step(1e-10, None).unwrap();
        assert_eq!(y[0], 1.);
        assert!((y[1] - 0.3).abs() < 1e-9 && gain > q.predicted(&[1., 0.]));
        let y = q.step(0.1, Some(0)).unwrap().delta;
        assert_eq!(y[0], 0.);
        assert!((y[1] - 1.).abs() < 1e-12);
    }

    #[test]
    fn returns_physical_endpoints_even_when_normalization_would_round_inside() {
        let span = Span {
            bounds: vec![(0., 3.), (0.5, 10.), (-0.3, 1.7), (-1., 1.)],
            widths: vec![3., 9.5, 2., 2.],
            breaks: vec![],
        };
        let chart = super::super::scaled::Chart::new(&span);
        let x = [0.9, 1.1, 0.12, -0.0];
        let z = chart.forward(&x);
        let trial = OdeMetric {
            log: -2.,
            gradient: vec![-10., -10., 10., 10.],
            metric: vec![0.; 10],
            attempts: 1,
        };
        let q = Quadratic::new(&chart.span, &z, &trial).unwrap();
        let step = q.step(1., Some(3)).unwrap();
        assert_eq!(step.pinned, [-1, -1, 1, 2]);
        let mut y = chart.moved(&span, &x, &z, &step.delta);
        assert!(y[0] > 0.);
        step.restore(&span, &x, &mut y);
        assert_eq!(y, [0., 0.5, 1.7, -0.0]);
        assert_eq!(y[3].to_bits(), x[3].to_bits());
    }

    #[test]
    fn rank_deficient_and_full_metrics_obey_box_optimality() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut sample = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64) * (1. / 4503599627370496.) - 1.
        };
        let mut checked = 0;
        for d in 2..12 {
            for c in 0..96 {
                let rank = 1 + c % d;
                let b = (0..d * rank).map(|_| sample()).collect::<Vec<_>>();
                let mut h = vec![0.; d * d];
                for i in 0..d {
                    for j in 0..d {
                        h[i * d + j] =
                            dot(&b[i * rank..(i + 1) * rank], &b[j * rank..(j + 1) * rank]);
                    }
                }
                let g = (0..d).map(|_| sample() * 3.).collect::<Vec<_>>();
                let bounds = (0..d)
                    .map(|_| {
                        let x = sample().abs();
                        (-x, 1. - x)
                    })
                    .collect();
                let q = Quadratic {
                    d,
                    g,
                    h,
                    scale: vec![1.; d],
                    bounds,
                };
                let lambda = [1e-8, 0.001, 0.5, 10.][c % 4];
                let hold = (c % 3 == 0).then_some((c / 3) % d);
                let MetricStep { delta: s, gain, .. } = q.step(lambda, hold).unwrap();
                assert!(gain > 0.);
                for (i, &x) in s.iter().enumerate() {
                    let (l, h) = q.bounds[i];
                    assert!(x >= l && x <= h);
                    if hold == Some(i) {
                        assert_eq!(x, 0.);
                        continue;
                    }
                    let r = q.g[i] - dot(&q.h[i * d..(i + 1) * d], &s) - lambda * x;
                    assert!(x == l || r >= -1e-7, "{d} {c} {i} {x} {r}");
                    assert!(x == h || r <= 1e-7, "{d} {c} {i} {x} {r}");
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 5920);
    }
}
