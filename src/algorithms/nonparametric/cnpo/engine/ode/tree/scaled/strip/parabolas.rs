//! At a fixed scale a, drop only the last square of
//!   -0.5 (y - a X)^2
//!   = -y²/2 + a y X + a² (u²/2 - u X) - a² (X-u)²/2.
//! Here X is the response normalized at scale one, u is arbitrary.
//! Aggregate the signed shape coefficients before taking a maximum.
use super::{gaussian, price, rounding_supported, Line, Link, Restriction, Strip, I};

#[derive(Clone, Copy)]
struct Pair {
    linear: I,
    square: I,
}
impl Pair {
    const ZERO: Self = Self {
        linear: I::ZERO,
        square: I::ZERO,
    };
    fn add(&mut self, a: I, b: I) {
        self.linear = self.linear + a;
        self.square = self.square + b;
    }
    fn valid(self) -> bool {
        self.linear.is_valid() && self.square.is_valid()
    }
    fn value(self, x: I) -> I {
        (self.linear + self.square * x) * x
    }
    fn range(self, x: I) -> Option<I> {
        let lo = Self {
            linear: -self.linear,
            square: -self.square,
        }
        .max(x);
        let hi = self.max(x);
        if !lo.is_valid() || !hi.is_valid() {
            return None;
        }
        Some(I::new(-lo.upper(), hi.upper()))
    }
    // x >= 0. Upper both coefficients once. For a concave parabola
    // use a tangent at any trial vertex, without dividing by an
    // interval which could touch zero.
    fn max(self, x: I) -> I {
        let a = I::point(self.linear.upper());
        let b = I::point(self.square.upper());
        if b.upper() < 0. {
            let u = I::point((-0.5 * a.upper() / b.upper()).clamp(x.lower(), x.upper()));
            let g = a + I::point(2.) * u * b;
            g * x - u.square() * b
        } else {
            let at = |u| {
                let v = I::point(u);
                v * (a + b * v)
            };
            at(x.lower()).hull(at(x.upper()))
        }
    }
}

impl Line {
    // For fixed admissible errors the coefficient of the outer
    // multiplier is affine in the scale. Interpolate two outward
    // endpoint upper bounds, then multiply by the actual scale.
    fn projected(&self, scale: I, out: &mut [Pair], v: &[I]) -> Option<(I, I)> {
        let (l, h) = (I::point(scale.lower()), I::point(scale.upper()));
        let mut left = I::ZERO;
        let mut right = I::ZERO;
        for &(y, u, e) in &self.errors {
            left = left + (y - l * u) * e;
            right = right + (y - h * u) * e;
        }
        if !left.is_valid() || !right.is_valid() {
            return None;
        }
        let slope = if l == h {
            I::ZERO
        } else {
            (I::point(right.upper()) - I::point(left.upper())) / (h - l)
        };
        let (intercept, slope) = if slope.is_valid() {
            (I::point(left.upper()) - l * slope, slope)
        } else {
            (I::point(left.upper().max(right.upper())), I::ZERO)
        };
        for ((z, &a), &b) in out.iter_mut().zip(&self.alpha).zip(&self.beta) {
            *z = Pair {
                linear: a,
                square: -b,
            };
        }
        out[0].add(intercept, self.energy + slope);
        if out.iter().any(|z| !z.valid()) {
            return None;
        }
        // The extra shape term is bounded jointly in the two powers
        // of a single scale. Avoid subtracting independent large terms.
        let m = I::point(scale.midpoint());
        let mut at = self.c + out[0].value(m);
        let low = self.c + out[0].range(scale)?;
        for (&p, &z) in out[1..].iter().zip(v) {
            if z == I::ZERO {
                continue;
            }
            at = at + p.value(m) * I::point(z.midpoint());
        }
        (low.is_valid() && at.is_valid()).then_some((low, at))
    }
}
#[derive(Clone)]
struct Sum {
    constant: I,
    a: Vec<Pair>,
    b: Vec<Pair>,
    offset: Vec<I>,
}
impl Sum {
    fn new(d: usize) -> Self {
        Self {
            constant: I::ZERO,
            a: vec![Pair::ZERO; d + 1],
            b: vec![Pair::ZERO; d + 1],
            offset: vec![I::ZERO; d],
        }
    }
    fn add(&mut self, alpha: I, base: I, a: &[Pair], b: &[Pair]) {
        self.constant = self.constant + base;
        for (u, p) in self.a.iter_mut().zip(a).chain(self.b.iter_mut().zip(b)) {
            u.add(alpha * p.linear, alpha * p.square);
        }
    }
    fn value(&self, s: I, t: I, x: &[I]) -> Option<f64> {
        if self.a.iter().chain(&self.b).any(|p| !p.valid())
            || !self.constant.is_valid()
            || self.offset.iter().any(|o| !o.is_valid())
        {
            return None;
        }
        let mut fixed = (self.constant, self.a[0], self.b[0]);
        let mut terms = Vec::new();
        let compose = |mut left: (I, Pair, Pair), right: (I, Pair, Pair)| {
            left.0 = left.0 + right.0;
            left.1.add(right.1.linear, right.1.square);
            left.2.add(right.2.linear, right.2.square);
            left
        };
        for (j, &z) in x.iter().enumerate() {
            if z == I::ZERO {
                continue;
            }
            let shift = |w: I| {
                let p = |v: Pair| Pair {
                    linear: v.linear * w,
                    square: v.square * w,
                };
                (w * self.offset[j], p(self.a[j + 1]), p(self.b[j + 1]))
            };
            // A sign fixed over both scale intervals leaves one face.
            let slope = self.offset[j] + self.a[j + 1].value(s) + self.b[j + 1].value(t);
            if slope.is_valid() && (slope.upper() <= 0. || slope.lower() >= 0.) {
                let at = if slope.upper() <= 0. {
                    z.lower()
                } else {
                    z.upper()
                };
                fixed = compose(fixed, shift(I::point(at)));
            } else if terms.len() < 6 {
                terms.push([shift(I::point(z.lower())), shift(I::point(z.upper()))]);
            } else {
                fixed = compose(fixed, shift(z));
            }
        }
        let mut top = f64::NEG_INFINITY;
        for k in 0..(1usize << terms.len()) {
            let (c, u, w) = terms
                .iter()
                .enumerate()
                .fold(fixed, |r, (j, v)| compose(r, v[(k >> j) & 1]));
            if !u.valid() || !w.valid() || !c.is_valid() {
                return None;
            }
            let high = c + u.max(s) + w.max(t);
            if !high.is_valid() {
                return None;
            }
            top = top.max(high.upper());
        }
        gaussian::log_upper(top)
    }

    fn constrained(&self, shape: &Strip, s: I, t: I) -> Option<f64> {
        let mut helper = self.clone();
        let trial = |p: Pair, m: I| {
            let a = p.linear.midpoint();
            let b = p.square.midpoint();
            if b < 0. {
                (-0.5 * a / b).clamp(m.lower(), m.upper())
            } else {
                m.midpoint()
            }
        };
        let xs = I::point(trial(self.a[0], s));
        let xt = I::point(trial(self.b[0], t));
        let mut changed = false;
        for &link in &shape.links {
            changed |= helper.apply(link, shape, xs, xt);
        }
        for c in &shape.constraints {
            let (j, limits) = match *c {
                Restriction::Direct(j, r)
                | Restriction::Product(j, r)
                | Restriction::Gain(j, r) => (j, r),
            };
            let g = (helper.offset[j] + helper.a[j + 1].value(xs) + helper.b[j + 1].value(xt))
                .midpoint();
            let lambda = match c {
                Restriction::Direct(..) => g,
                _ => g / xs.midpoint(),
            };
            if !lambda.is_finite() || lambda == 0. {
                continue;
            }
            let l = I::point(lambda);
            let u = I::point(if lambda > 0. {
                limits.upper()
            } else {
                limits.lower()
            });
            let x0 = I::point(shape.center[j]);
            let fee = match c {
                Restriction::Direct(..) => l * (u * xs - x0),
                Restriction::Product(..) => l * (u - xs * x0),
                Restriction::Gain(..) => l * (u * xt - xs * x0),
            };
            if fee.midpoint() > g.abs() * shape.v[j].magnitude() {
                continue;
            }
            changed = true;
            match c {
                Restriction::Direct(..) => {
                    helper.constant = helper.constant - l * x0;
                    helper.offset[j] = helper.offset[j] - l;
                    helper.a[0].linear = helper.a[0].linear + l * u;
                }
                Restriction::Product(..) | Restriction::Gain(..) => {
                    if let Restriction::Gain(..) = c {
                        helper.b[0].linear = helper.b[0].linear + l * u;
                    } else {
                        helper.constant = helper.constant + l * u;
                    }
                    helper.a[0].linear = helper.a[0].linear - l * x0;
                    helper.a[j + 1].linear = helper.a[j + 1].linear - l;
                }
            }
        }
        if changed {
            helper.value(s, t, &shape.v)
        } else {
            None
        }
    }
    // A nonnegative multiple of a slack valid on physical points.
    // For fixed scales, optimize this one multiplier by trying the
    // crossings of either of the two shape slopes through zero.
    fn apply(&mut self, c: Link, shape: &Strip, xs: I, xt: I) -> bool {
        let (j, k, lim) = match c {
            Link::Mixed(j, k, r, _) | Link::Sum(j, k, r) => (j, k, r),
        };
        let slope = |i: usize| {
            (self.offset[i] + self.a[i + 1].value(xs) + self.b[i + 1].value(xt)).midpoint()
        };
        let (g, h) = (slope(j), slope(k));
        let (m, n) = (shape.center[j], shape.center[k]);
        let s = xs.midpoint();
        let gain = |i: usize, r: f64| {
            if r >= 0. {
                r * shape.v[i].upper()
            } else {
                r * shape.v[i].lower()
            }
        };
        let allowed = shape.constraints.iter().find_map(|r| match *r {
            Restriction::Gain(i, range) if i == k => Some(range),
            _ => None,
        });
        let after = |r: f64| {
            let mut value = gain(k, r);
            if let Some(bounds) = allowed {
                let b = if r > 0. {
                    bounds.upper()
                } else {
                    bounds.lower()
                };
                value = value.min(r * (b * xt.midpoint() / s - n));
            }
            value
        };
        let mut best = gain(j, g) + after(h);
        let mut opt = None;
        for up in [false, true] {
            let u = if up { lim.upper() } else { lim.lower() };
            let (a, b, d) = match c {
                Link::Mixed(_, _, _, true) => (-1., 1. - u * s, u * s),
                Link::Mixed(_, _, _, false) => (-s, s - u, u),
                Link::Sum(..) => (-1., -1., u),
            };
            for l in [-g / a, -h / b] {
                if !l.is_finite() || (l > 0.) != up || l == 0. {
                    continue;
                }
                let fee = l * (a * m + b * n + d) + gain(j, g + l * a) + after(h + l * b);
                if fee < best {
                    best = fee;
                    opt = Some((I::point(l), I::point(u)));
                }
            }
        }
        let Some((l, u)) = opt else {
            return false;
        };
        let m = I::point(m);
        let n = I::point(n);
        match c {
            Link::Mixed(_, _, _, true) => {
                // l * (F - rho + (1-F) u s)
                self.constant = self.constant + l * (n - m);
                self.offset[j] = self.offset[j] - l;
                self.offset[k] = self.offset[k] + l;
                self.a[0].linear = self.a[0].linear + l * u * (I::ONE - n);
                self.a[k + 1].linear = self.a[k + 1].linear - l * u;
            }
            Link::Mixed(_, _, _, false) => {
                // l * ((F - rho) s + (1-F) u)
                self.constant = self.constant + l * u * (I::ONE - n);
                self.offset[k] = self.offset[k] - l * u;
                self.a[0].linear = self.a[0].linear + l * (n - m);
                self.a[k + 1].linear = self.a[k + 1].linear + l;
                self.a[j + 1].linear = self.a[j + 1].linear - l;
            }
            Link::Sum(..) => {
                self.constant = self.constant + l * (u - m - n);
                self.offset[j] = self.offset[j] - l;
                self.offset[k] = self.offset[k] - l;
            }
        }
        true
    }
}
impl Strip {
    fn quadratic(&self, s: I, t: I, cap: &[f64]) -> Option<f64> {
        if self.patients.len() != cap.len()
            || !rounding_supported()
            || !s.is_valid()
            || !t.is_valid()
            || s.lower() <= 0.
            || t.lower() < 0.
        {
            return None;
        }
        let d = self.v.len();
        let mut acc = Sum::new(d);
        let mut a = vec![Pair::ZERO; d + 1];
        let mut b = a.clone();
        for ([x, y], &c) in self.patients.iter().zip(cap) {
            if !c.is_finite() || c < 0. {
                return None;
            }
            if c < 1e-14 {
                acc.constant = acc.constant + I::point(c);
                continue;
            }
            let (lo, m) = x.projected(s, &mut a, &self.v)?;
            let (lt, n) = y.projected(t, &mut b, &self.v)?;
            // A common displacement can cancel slopes across both
            // measurement groups, even for one patient. Its range
            // also bounds the high endpoint of the exponential chord.
            let mut extent = lo + lt;
            for ((p, q), &shift) in a[1..].iter().zip(&b[1..]).zip(&self.v) {
                if shift != I::ZERO {
                    extent = extent + (p.value(s) + q.value(t)) * shift;
                }
            }
            if !extent.is_valid() {
                return None;
            }
            let ceiling = I::point(gaussian::log_upper(c)?.min(extent.upper()));
            let top = ceiling.fast_exp();
            if !top.is_valid() {
                return None;
            }
            if extent.lower() >= ceiling.upper() || (m + n).lower() >= ceiling.upper() {
                acc.constant = acc.constant + I::point(c.min(top.upper()));
                continue;
            }
            let beta = price::slope(I::point(extent.lower()), ceiling, top);
            let intercept = top + beta * (x.c + y.c - ceiling);
            acc.add(beta, intercept, &a, &b);
        }
        let best = acc.value(s, t, &self.v);
        best.into_iter()
            .chain(acc.constrained(self, s, t))
            .reduce(f64::min)
    }
    pub(in super::super) fn upper(&self, s: I, t: I, cap: &[f64]) -> Option<f64> {
        self.quadratic(s, t, cap).or_else(|| self.planes(s, t, cap))
    }
}
