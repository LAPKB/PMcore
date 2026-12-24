//! Untrusted joint Newton proposals in unit-box coordinates. All
//! acceptance decisions are made separately on feasible populations.
use super::LogMarginal;
use super::{Point, Population, Span};

const MAX_DENSE: usize = 384;

/// Dense negative Hessian for small systems. The diagonal fallback is
/// needed only if a single site's dimension also exceeds MAX_DENSE.
pub(super) struct System {
    g: Vec<f64>,
    neg: Vec<f64>,
    n: usize,
    dense: bool,
}
impl System {
    fn new(n: usize) -> Self {
        let dense = n <= MAX_DENSE;
        Self {
            g: vec![0.; n],
            neg: vec![0.; if dense { n * n } else { n }],
            n,
            dense,
        }
    }
    fn add(&mut self, i: usize, j: usize, value: f64) {
        if i == j || self.dense {
            let at = if self.dense { i * self.n + j } else { i };
            self.neg[at] += value;
        }
    }
    fn outer(&mut self, x: &[f64]) {
        for i in 0..self.n {
            for j in (if self.dense { 0 } else { i })..=i {
                self.add(i, j, x[i] * x[j]);
            }
        }
    }
    /// A box trust region in standardized score units. Optimizing each
    /// coordinate exactly for the local (possibly indefinite) quadratic
    /// avoids damping *all* atoms because of curvature at just one.
    fn bounded(&self, position: &[f64], radius: f64) -> Option<Vec<f64>> {
        let d = position.len();
        if !self.dense
            || self.g.iter().chain(&self.neg).any(|s| !s.is_finite())
            || !(radius > 0. && radius.is_finite())
        {
            return None;
        }
        let n = self.n;
        let element = |i: usize, j: usize| self.neg[i.max(j) * n + i.min(j)];
        let mut delta = vec![0.; n];
        let mut gradient = self.g.clone();
        let limit = (0..n)
            .map(|i| {
                let scale = element(i, i).abs().max(1.).sqrt();
                if i >= d {
                    let step = (radius / scale).min(1.);
                    (-step, step)
                } else {
                    let v = position[i];
                    let step = (radius / scale).min(0.35);
                    ((-v).max(-step), (1. - v).min(step))
                }
            })
            .collect::<Vec<_>>();
        let mut best = 0.;
        let mut answer = None;
        for sweep in 0..32 {
            let mut change = 0_f64;
            for k in 0..n {
                let i = if sweep % 2 == 0 { k } else { n - 1 - k };
                let a = element(i, i);
                let b = gradient[i] + a * delta[i];
                let (l, h) = limit[i];
                let next = if a > 0. {
                    (b / a).clamp(l, h)
                } else if b > 0.5 * a * (h + l) {
                    h
                } else if b < 0.5 * a * (h + l) {
                    l
                } else if a < 0. {
                    h
                } else {
                    0.
                };
                let step = next - delta[i];
                if step != 0. {
                    for (j, p) in gradient.iter_mut().enumerate() {
                        *p -= element(j, i) * step;
                    }
                    delta[i] = next;
                    change = change.max(step.abs());
                }
            }
            // A joint quadratic improvement can be supplied solely by
            // logit movement. The location move must ascend on its own.
            let slope = delta[..d]
                .iter()
                .zip(&self.g)
                .map(|(x, g)| x * g)
                .sum::<f64>();
            let value = delta
                .iter()
                .zip(&self.g)
                .zip(&gradient)
                .map(|((&x, &p), &q)| x * (p + q))
                .sum::<f64>();
            if slope > 0. && slope.is_finite() && value > best && value.is_finite() {
                answer = Some(delta[..d].to_vec());
                best = value;
            }
            if change < 1e-10 {
                break;
            }
        }
        answer
    }

    fn direction(self, position: &[f64]) -> Option<Vec<f64>> {
        let p = position.len();
        if self.g.iter().chain(&self.neg).any(|x| !x.is_finite()) {
            return None;
        }
        let fixed = (0..self.n)
            .map(|i| {
                i < p
                    && ((position[i] <= 0. && self.g[i] < 0.)
                        || (position[i] >= 1. && self.g[i] > 0.))
            })
            .collect::<Vec<_>>();
        let mut damping = 0.;
        let diagonal = |i: usize| self.neg[if self.dense { i * self.n + i } else { i }];
        let diagonal_step = || {
            self.g
                .iter()
                .enumerate()
                .map(|(i, &s)| {
                    if fixed[i] {
                        0.
                    } else {
                        s / diagonal(i).abs().max(1.)
                    }
                })
                .collect::<Vec<_>>()
        };
        let mut solution = diagonal_step();
        if self.dense {
            let n = self.n;
            for _ in 0..16 {
                let mut m = self.neg.clone();
                let mut rhs = self.g.clone();
                for i in 0..n {
                    if fixed[i] {
                        for j in 0..n {
                            m[i * n + j] = 0.;
                            m[j * n + i] = 0.;
                        }
                        m[i * n + i] = 1.;
                        rhs[i] = 0.;
                    } else {
                        m[i * n + i] += damping * diagonal(i).abs().max(1.);
                    }
                }
                if let Some(y) = cholesky(m, rhs) {
                    let ascent = self
                        .g
                        .iter()
                        .zip(&y)
                        .take(p)
                        .map(|(&g, &t)| g * t)
                        .sum::<f64>();
                    if ascent > 0. && ascent.is_finite() {
                        solution = y;
                        break;
                    }
                }
                damping = if damping == 0. { 1e-6 } else { 10. * damping };
            }
        }
        // A Newton direction can cease to ascend after clipping at
        // a bound. Project the trust step before checking ascent, and
        // backtrack on the resulting feasible segment. A projected
        // diagonal gradient step is available even for a singular solve.
        let feasible = |mut step: Vec<f64>| {
            step.truncate(p);
            let width = step.iter().map(|x| x.abs()).fold(0., f64::max);
            if !width.is_finite() || width < 1e-12 {
                return None;
            }
            let rate = (0.35 / width).min(1.);
            let mut ascent = 0.;
            for ((x, &at), &g) in step.iter_mut().zip(position).zip(&self.g) {
                *x = (*x * rate).clamp(-at, 1. - at);
                ascent += g * *x;
            }
            (ascent > 0. && ascent.is_finite()).then_some(step)
        };
        feasible(solution).or_else(|| feasible(diagonal_step()))
    }
}
fn cholesky(mut a: Vec<f64>, mut y: Vec<f64>) -> Option<Vec<f64>> {
    let n = y.len();
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !s.is_finite() || s <= 1e-14 {
                    return None;
                }
                a[i * n + i] = s.sqrt();
            } else {
                a[i * n + j] = s / a[j * n + j];
            }
        }
        for j in 0..i {
            y[i] -= a[i * n + j] * y[j];
        }
        y[i] /= a[i * n + i];
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            y[i] -= a[j * n + i] * y[j];
        }
        y[i] /= a[i * n + i];
    }
    y.iter().all(|z| z.is_finite()).then_some(y)
}

// Holding the other sites and all weights fixed, r is the posterior
// probability of this site for patient i. The site's exact diagonal
// block of the log likelihood Hessian is Σ r (H + (1-r) g gᵀ).
// Preserve the coupling between its d axes even for large populations.
// Each block gives an ascent direction or zero. The full reweighted
// population still decides whether to accept the simultaneous move.
fn block(span: &Span, point: &Point, q: &[LogMarginal], w: f64) -> Option<Vec<f64>> {
    let d = span.widths.len();
    let mut system = System::new(d);
    for ((&l, &v), ad) in point.atom.ll.iter().zip(q).zip(point.ad.as_ref()?.iter()) {
        let r = v.responsibility(l, w.ln());
        let g = &ad.gradient;
        let mut k = 0;
        for i in 0..d {
            system.g[i] += r * g[i];
            for j in i..d {
                system.add(j, i, -r * (ad.hessian[k] + (1. - r) * g[i] * g[j]));
                k += 1;
            }
        }
    }
    system.direction(&span.unit(&point.atom.point))
}

pub(super) fn relocate(
    span: &Span,
    points: &[&Point],
    pop: &Population,
    radius: Option<f64>,
) -> Option<Vec<f64>> {
    let (d, k) = (span.bounds.len(), points.len());
    // Logit of the last mass is fixed for identifiability. The solved
    // mass displacement is discarded after profiling the position step.
    let m = k * d;
    if m + k - 1 > MAX_DENSE || points.iter().any(|pt| pt.ad.is_none()) {
        let mut direction = vec![0.; m];
        let mut moved = false;
        for ((step, pt), w) in direction
            .chunks_exact_mut(d)
            .zip(points)
            .zip(pop.weights.iter())
        {
            if let Some(delta) = block(span, pt, &pop.q, w) {
                step.copy_from_slice(&delta);
                moved = true;
            }
        }
        return moved.then_some(direction);
    }
    let mut system = System::new(m + k - 1);
    let mut u = vec![0.; system.n];
    let w = &pop.weights;
    let n = pop.q.len() as f64;
    for (i, &q) in pop.q.iter().enumerate() {
        u.fill(0.);
        for (j, p) in points.iter().enumerate() {
            let r = q.responsibility(p.atom.ll[i], w[j].ln());
            let derivatives = &p.ad.as_ref()?[i];
            let g = &derivatives.gradient;
            let mut idx = 0;
            for a in 0..d {
                u[j * d + a] = r * g[a];
                for b in a..d {
                    system.add(
                        j * d + b,
                        j * d + a,
                        -r * (derivatives.hessian[idx] + g[a] * g[b]),
                    );
                    idx += 1;
                }
            }
            if j < k - 1 {
                u[m + j] = r;
                for (a, &s) in g.iter().enumerate() {
                    system.add(m + j, j * d + a, -r * s);
                }
                system.add(m + j, m + j, -r);
            }
        }
        for (z, &v) in system.g.iter_mut().zip(&u) {
            *z += v;
        }
        system.outer(&u);
    }
    for i in 0..k - 1 {
        system.g[m + i] -= n * w[i];
        system.add(m + i, m + i, n * w[i]);
        for j in 0..=i {
            system.add(m + i, m + j, -n * w[i] * w[j]);
        }
    }
    let position = points
        .iter()
        .flat_map(|x| span.unit(&x.atom.point))
        .collect::<Vec<_>>();
    radius
        .and_then(|r| system.bounded(&position, r))
        .or_else(|| system.direction(&position))
}

// If an entire relocation would exceed the remaining full-column budget,
// move the sites with the largest positive first-order contributions.
// Otherwise the prefix of a batch could spend the last calls without
// ever evaluating a complete law.
pub(super) fn restrict(direction: &mut [f64], points: &[&Point], pop: &Population, spare: usize) {
    let d = direction.len() / points.len();
    if spare >= points.len()
        || direction
            .chunks_exact(d)
            .filter(|v| v.iter().any(|&a| a != 0.))
            .count()
            <= spare
    {
        return;
    }
    let mut ranked = vec![];
    for (j, ((pt, v), w)) in points
        .iter()
        .zip(direction.chunks_exact(d))
        .zip(pop.weights.iter())
        .enumerate()
    {
        let Some(ad) = &pt.ad else {
            continue;
        };
        let gain = ad
            .iter()
            .zip(&pt.atom.ll)
            .zip(&pop.q)
            .map(|((row, &l), &q)| {
                let slope = row.gradient.iter().zip(v).map(|(g, t)| g * t).sum::<f64>();
                q.responsibility(l, w.ln()) * slope
            })
            .sum::<f64>();
        if gain > 0. && gain.is_finite() {
            ranked.push((gain, j));
        }
    }
    ranked.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut keep = vec![false; points.len()];
    for (_, j) in ranked.into_iter().take(spare) {
        keep[j] = true;
    }
    for (step, used) in direction.chunks_exact_mut(d).zip(keep) {
        if !used {
            step.fill(0.);
        }
    }
}

pub(super) fn patient(
    span: &Span,
    x: &[f64],
    gradient: &[f64],
    hessian: &[f64],
) -> Option<Vec<f64>> {
    let d = x.len();
    if gradient.len() != d || hessian.len() != d * (d + 1) / 2 {
        return None;
    }
    let mut system = System::new(d);
    let mut k = 0;
    for (i, &derivative) in gradient.iter().enumerate() {
        system.g[i] = derivative * span.widths[i];
        for j in i..d {
            system.add(j, i, -hessian[k] * span.widths[i] * span.widths[j]);
            k += 1;
        }
    }
    system.direction(&span.unit(x))
}

/// Gradient and packed Hessian already in normalized coordinates.
pub(super) fn normalized(at: &[f64], g: &[f64], h: &[f64]) -> Option<Vec<f64>> {
    let n = at.len();
    if n == 0 || g.len() != n || h.len() != n * (n + 1) / 2 {
        return None;
    }
    let mut system = System::new(n);
    system.g.copy_from_slice(g);
    let mut k = 0;
    for i in 0..n {
        for j in i..n {
            system.add(j, i, -h[k]);
            k += 1;
        }
    }
    system.direction(at)
}

fn price_system(span: &Span, p: &Point, q: &[LogMarginal], log_sum: f64) -> Option<System> {
    let d = span.bounds.len();
    let mut system = System::new(d);
    for ((&l, &s), ad) in p.atom.ll.iter().zip(q).zip(p.ad.as_ref()?.iter()) {
        let w = (s.ratio(l) - log_sum).exp();
        let mut k = 0;
        for i in 0..d {
            system.g[i] += w * ad.gradient[i];
            for j in i..d {
                system.add(j, i, -w * (ad.hessian[k] + ad.gradient[i] * ad.gradient[j]));
                k += 1;
            }
        }
    }
    system.outer(&system.g.clone());
    Some(system)
}

/// Lower triangle of the negative log-price Hessian in unit-box coordinates.
/// A diagonal fallback cannot supply correlated restart directions.
pub(super) fn ridge_curvature(span: &Span, p: &Point, q: &[LogMarginal]) -> Option<Vec<f64>> {
    let l = p.atom.log_ratio_sum(q);
    let system = price_system(span, p, q, l)?;
    (system.dense && system.neg.iter().all(|v| v.is_finite())).then_some(system.neg)
}

fn fix(system: &mut System, axis: usize, step: f64) {
    let n = system.n;
    if system.dense {
        for j in 0..n {
            let at = j.max(axis) * n + j.min(axis);
            system.g[j] -= system.neg[at] * step;
            system.neg[at] = 0.;
        }
        system.neg[axis * n + axis] = 1.;
    } else {
        system.neg[axis] = 1.;
    }
    system.g[axis] = 0.;
}
pub(super) fn pricing(
    span: &Span,
    p: &Point,
    q: &[LogMarginal],
    log_sum: f64,
    face: &[usize],
) -> Option<Vec<f64>> {
    let mut system = price_system(span, p, q, log_sum)?;
    for &axis in face {
        fix(&mut system, axis, 0.);
    }
    system.direction(&span.unit(&p.atom.point))
}

/// Predict the correlated change in the other coordinates when a
/// parameter is moved onto a bound or a change in event ordering.
pub(super) fn face_start(
    span: &Span,
    p: &Point,
    q: &[LogMarginal],
    l: f64,
    j: usize,
    c: f64,
) -> Option<Vec<f64>> {
    let mut m = price_system(span, p, q, l)?;
    let delta = (c - p.atom.point[j]) / span.widths[j];
    fix(&mut m, j, delta);
    let direction = m.direction(&span.unit(&p.atom.point))?;
    let mut x = span.moved(&p.atom.point, &direction, 1.);
    x[j] = c;
    Some(x)
}

/// At a fixed-support stationary point the first derivative can vanish
/// even if splitting an atom into two nearby atoms would improve LL.
/// Restrict the log-price Hessian to the current face. Scale symmetrically
/// to avoid choosing a single stiff physical coordinate on every split.
pub(super) fn split(span: &Span, p: &Point, q: &[LogMarginal], log_sum: f64) -> Option<Vec<f64>> {
    use faer::{Mat, Side};
    let system = price_system(span, p, q, log_sum)?;
    let d = system.n;
    if !system.dense || system.neg.iter().any(|a| !a.is_finite()) {
        return None;
    }
    let x = span.unit(&p.atom.point);
    let scale = (0..d)
        .map(|i| {
            if x[i] <= 0. || x[i] >= 1. {
                0.
            } else {
                1. / system.neg[i * d + i].abs().max(1.).sqrt()
            }
        })
        .collect::<Vec<_>>();
    let m = Mat::from_fn(d, d, |i, j| {
        system.neg[i.max(j) * d + i.min(j)] * scale[i] * scale[j]
    });
    let e = m.self_adjoint_eigen(Side::Lower).ok()?;
    let j = (0..d).min_by(|&i, &j| e.S()[i].total_cmp(&e.S()[j]))?;
    if e.S()[j] >= -1e-6 {
        return None;
    }
    let u = (0..d).map(|i| e.U()[(i, j)] * scale[i]).collect::<Vec<_>>();
    let length = u.iter().map(|s| s.abs()).fold(0., f64::max);
    if length <= 1e-14 || !length.is_finite() {
        return None;
    }
    Some(u.into_iter().map(|s| s / length).collect())
}

/// Restrict the packed Hessian to a face. An event corner has no
/// two-sided curvature (0). A temporary lock uses a unit penalty (-1).
pub(super) fn freeze(g: &mut [f64], h: &mut [f64], axis: usize, diagonal: f64) {
    g[axis] = 0.;
    let mut k = 0;
    for a in 0..g.len() {
        for b in a..g.len() {
            if a == axis || b == axis {
                h[k] = if a == b { diagonal } else { 0. };
            }
            k += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn frozen_coordinate_keeps_other_curvature_entries() {
        for diagonal in [0., -1.] {
            let mut g = [1., 2., 3.];
            let mut h = [1., 2., 3., 4., 5., 6.];
            super::freeze(&mut g, &mut h, 1, diagonal);
            assert_eq!(g, [1., 0., 3.]);
            assert_eq!(h, [1., 0., 3., diagonal, 0., 6.]);
        }
    }

    #[test]
    fn clipping_an_ascent_direction_can_turn_it_downhill() {
        // Unconstrained optimum step (-2,1) becomes (-1e-5,0.175)
        // under the trust limit and clipping. The latter is downhill.
        let mut m = super::System::new(2);
        m.g = vec![-3., -1.];
        m.neg = vec![2., 0., 1., 1.];
        let x = [1e-5, 0.5];
        let step = m.direction(&x).unwrap();
        assert!(step[0] >= -x[0] && step[1] >= -x[1]);
        assert!(-3. * step[0] - step[1] > 0.);
    }
}
