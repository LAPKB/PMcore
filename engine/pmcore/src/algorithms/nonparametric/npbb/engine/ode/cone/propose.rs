//! Numerical projection onto a sampled nonnegative response cone.
//! Returns residuals for choosing slopes only. The sampled rates, floating
//! point objective and first-order conditions cannot certify a lower bound.

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

struct Model {
    // Linear case: normalized columns and observations. Log case: log
    // columns relative to the observations, up to a per-column constant.
    basis: Vec<Vec<f64>>,
    target: Vec<f64>,
    w: Vec<f64>,
    log: bool,
    scale: f64,
}

struct State {
    fitted: Vec<f64>,
    residual: Vec<f64>,
    weighted: Vec<f64>,
    loss: f64,
}

#[derive(Clone, Copy)]
struct Site {
    k: usize,
    // Coefficient in linear or log units, respectively.
    c: f64,
}

impl Model {
    fn new(data: &[Vec<f64>], rows: &[(f64, f64)], log: bool) -> Option<Self> {
        if data.is_empty()
            || rows.is_empty()
            || rows
                .iter()
                .any(|&(y, w)| !y.is_finite() || !(w.is_finite() && w > 0.))
        {
            return None;
        }
        let max_w = rows.iter().map(|r| r.1).fold(0., f64::max);
        let w = rows.iter().map(|r| r.1 / max_w).collect::<Vec<_>>();
        if w.contains(&0.) {
            return None;
        }
        let mut scale = rows.iter().map(|r| r.0.abs()).fold(0., f64::max);
        if log || scale == 0. {
            scale = 1.;
        }
        let target = rows
            .iter()
            .map(|r| if log { r.0 - rows[0].0 } else { r.0 / scale })
            .collect::<Vec<_>>();
        if !target.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut basis = Vec::with_capacity(data.len());
        for v in data {
            if v.len() != rows.len() || v.iter().any(|x| !x.is_finite() || *x < 0.) {
                return None;
            }
            let peak = v.iter().copied().fold(0., f64::max);
            if peak == 0. {
                continue;
            }
            if log {
                let mut b = v
                    .iter()
                    .zip(&target)
                    .map(|(&x, &y)| x.ln() - y)
                    .collect::<Vec<_>>();
                let c = b.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if !c.is_finite() {
                    return None;
                }
                for x in &mut b {
                    *x -= c;
                }
                basis.push(b);
            } else {
                basis.push(v.iter().map(|x| x / peak).collect());
            }
        }
        Some(Self {
            basis,
            target,
            w,
            log,
            scale,
        })
    }

    fn evaluate(&self, sites: &[Site]) -> Option<State> {
        let n = self.w.len();
        let mut fitted = vec![if self.log { f64::NEG_INFINITY } else { 0. }; n];
        for &Site { k, c } in sites {
            for (p, &x) in fitted.iter_mut().zip(&self.basis[k]) {
                if self.log {
                    let z = x + c;
                    if *p == f64::NEG_INFINITY {
                        *p = z;
                    } else if z.is_finite() {
                        *p = p.max(z) + (-(z - *p).abs()).exp().ln_1p();
                    }
                } else {
                    *p += x * c;
                }
            }
        }
        let residual = if self.log {
            // Profile the common log amplitude analytically. Every reading
            // needs positive response, but no individual column has to.
            let mean = fitted
                .iter()
                .zip(&self.w)
                .map(|(x, w)| x * w * w)
                .sum::<f64>()
                / dot(&self.w, &self.w);
            fitted.iter().map(|x| x - mean).collect::<Vec<_>>()
        } else {
            fitted
                .iter()
                .zip(&self.target)
                .map(|(x, y)| x - y)
                .collect()
        };
        let weighted = residual
            .iter()
            .zip(&self.w)
            .map(|(x, w)| x * w)
            .collect::<Vec<_>>();
        let loss = 0.5 * dot(&weighted, &weighted);
        loss.is_finite().then_some(State {
            fitted,
            residual,
            weighted,
            loss,
        })
    }

    fn start(&self) -> Option<(Vec<Site>, State)> {
        if !self.log {
            return Some((vec![], self.evaluate(&[])?));
        }
        let mut best: Option<(Vec<Site>, State)> = None;
        for k in 0..self.basis.len() {
            let one = [Site { k, c: 0. }];
            if let Some(trial) = self.evaluate(&one) {
                if best.as_ref().is_none_or(|(_, b)| trial.loss < b.loss) {
                    best = Some((one.to_vec(), trial));
                }
            }
        }
        // Sparse fallback when a high rate underflows on late readings.
        let mut cover: Vec<Site> = Vec::new();
        for j in 0..self.w.len() {
            let k = (0..self.basis.len())
                .max_by(|&k, &l| self.basis[k][j].total_cmp(&self.basis[l][j]))?;
            if !self.basis[k][j].is_finite() {
                return None;
            }
            if !cover.iter().any(|s| s.k == k) {
                cover.push(Site { k, c: 0. });
            }
        }
        if let Some(trial) = self.evaluate(&cover) {
            if best.as_ref().is_none_or(|(_, b)| trial.loss < b.loss) {
                best = Some((cover, trial));
            }
        }
        best
    }
}

// Unit length Jacobian with respect to a *linear* coefficient. On a
// profiled log fit the active span includes the common amplitude, so
// projecting onto this span already accounts for centering the residuals.
struct Column {
    jac: Vec<f64>,
    scale: f64,
    mass: f64,
    slope: f64,
    k: usize,
}

impl Model {
    fn column(&self, site: Site, at: &State, offset: &[f64]) -> Option<Column> {
        let Site { k, c } = site;
        let mut jac = self.basis[k].clone();
        let base = if self.log {
            for (x, shift) in jac.iter_mut().zip(offset) {
                *x += shift;
            }
            let peak = jac.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for x in &mut jac {
                *x = (*x - peak).exp();
            }
            peak
        } else {
            for (x, w) in jac.iter_mut().zip(&self.w) {
                *x *= w;
            }
            0.
        };
        let norm = dot(&jac, &jac).sqrt();
        if !(norm.is_finite() && norm > 0.) {
            return None;
        }
        for x in &mut jac {
            *x /= norm;
        }
        let slope = -dot(&jac, &at.weighted);
        let (scale, mass) = if self.log {
            let scale = base + norm.ln();
            (scale, (c + scale).exp())
        } else {
            (norm, c * norm)
        };
        (scale.is_finite() && mass.is_finite() && slope.is_finite()).then_some(Column {
            jac,
            scale,
            mass,
            slope,
            k,
        })
    }

    fn step(&self, cols: &[Column], d: &[f64], at: &State) -> Option<(Vec<Site>, State)> {
        let mut alpha = 1.;
        let mut boundary = None;
        let mut gain = 0.;
        for (col, &v) in cols.iter().zip(d) {
            gain += v * col.slope;
            if v < 0. && -col.mass / v <= alpha {
                alpha = -col.mass / v;
                boundary = Some(col.k);
            }
        }
        if !(gain > 0. && alpha > 0.) {
            return None;
        }
        for _ in 0..28 {
            let mut next = Vec::with_capacity(cols.len());
            for (col, &v) in cols.iter().zip(d) {
                let w = v.mul_add(alpha, col.mass);
                if w > 0. && Some(col.k) != boundary {
                    let c = if self.log {
                        w.ln() - col.scale
                    } else {
                        w / col.scale
                    };
                    if !c.is_finite() {
                        return None;
                    }
                    next.push(Site { k: col.k, c });
                }
            }
            if let Some(trial) = self.evaluate(&next) {
                if trial.loss < at.loss && at.loss - trial.loss >= 1e-4 * alpha * gain {
                    return Some((next, trial));
                }
            }
            alpha *= 0.5;
            boundary = None;
        }
        None
    }

    fn solve(&self) -> Option<Vec<f64>> {
        let (mut sites, mut state) = self.start()?;
        // Cache ordinary-scale values only for ranking inactive rates.
        // Active solves and line searches retain the original log values.
        let raw: Vec<Vec<f64>> = if self.log {
            self.basis
                .iter()
                .map(|b| b.iter().map(|z| z.exp()).collect())
                .collect()
        } else {
            Vec::new()
        };
        let mut force_scan = false;
        for iteration in 0..96 {
            let offset = if self.log {
                self.w
                    .iter()
                    .zip(&state.fitted)
                    .map(|(w, z)| w.ln() - z)
                    .collect::<Vec<_>>()
            } else {
                vec![]
            };
            let mut face = sites
                .iter()
                .map(|&s| self.column(s, &state, &offset))
                .collect::<Option<Vec<_>>>()?;
            let active = face.iter().map(|col| col.slope.abs()).fold(0., f64::max);
            let eps = 2e-13 * (1. + state.loss.sqrt());
            // Optimize the current face before a full price scan. Do not
            // let nonlinear backtracking indefinitely delay another scan.
            let scan =
                force_scan || active <= 2e-8 * (1. + state.loss.sqrt()) || iteration % 4 == 0;
            if scan {
                let mut best = active.max(eps);
                let mut extra = None;
                let gain = if self.log {
                    offset.iter().map(|v| v.exp()).collect::<Vec<_>>()
                } else {
                    self.w.clone()
                };
                let table = if self.log { &raw } else { &self.basis };
                let c = if self.log { f64::NEG_INFINITY } else { 0. };
                let ordinary = !self.log || gain.iter().all(|v| (1e-126..1e126).contains(v));
                for (k, b) in table.iter().enumerate() {
                    if sites.iter().any(|s| s.k == k) {
                        continue;
                    }
                    let mut score = 0.;
                    let mut length = 0.;
                    for ((b, g), r) in b.iter().zip(&gain).zip(&state.weighted) {
                        let j = b * g;
                        score -= j * r;
                        length += j * j;
                    }
                    let slope = if ordinary && length.is_normal() && score.is_finite() {
                        score / length.sqrt()
                    } else if let Some(col) = self.column(Site { k, c }, &state, &offset) {
                        col.slope
                    } else {
                        continue;
                    };
                    if slope > best {
                        best = slope;
                        extra = Some(k);
                    }
                }
                if let Some(k) = extra {
                    face.push(self.column(Site { k, c }, &state, &offset)?);
                } else if active <= eps {
                    break;
                }
            }
            let next = direction(&face)
                .and_then(|d| self.step(&face, &d, &state))
                .or_else(|| {
                    // In particular a fresh atom can get a negative component
                    // in the unconstrained solve. Try a feasible coordinate.
                    let i = (0..face.len())
                        .max_by(|&i, &j| face[i].slope.abs().total_cmp(&face[j].slope.abs()))?;
                    let mut d = vec![0.; face.len()];
                    d[i] = face[i].slope;
                    self.step(&face, &d, &state)
                });
            let Some((new_sites, new_state)) = next else {
                if scan {
                    break;
                }
                force_scan = true;
                continue;
            };
            force_scan = false;
            sites = new_sites;
            state = new_state;
        }
        state
            .residual
            .into_iter()
            .map(|x| {
                let y = x * self.scale;
                y.is_finite().then_some(y)
            })
            .collect()
    }
}

// Damped Gauss–Newton on a small face. A positive diagonal shift protects
// the solve when two rates have nearly indistinguishable responses.
fn direction(cols: &[Column]) -> Option<Vec<f64>> {
    let n = cols.len();
    let mut l = vec![0.; n.checked_mul(n)?];
    let mut x = cols.iter().map(|s| s.slope).collect::<Vec<_>>();
    for i in 0..n {
        for j in 0..i {
            let v =
                dot(&cols[i].jac, &cols[j].jac) - dot(&l[n * i..n * i + j], &l[n * j..n * j + j]);
            l[n * i + j] = v / l[n * j + j];
            x[i] -= l[n * i + j] * x[j];
        }
        let row = &l[n * i..n * i + i];
        let d = (1. + 1e-12 - dot(row, row)).sqrt();
        if !(d.is_finite() && d > 0.) {
            return None;
        }
        l[n * i + i] = d;
        x[i] /= d;
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            x[i] -= l[n * j + i] * x[j];
        }
        x[i] /= l[n * i + i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Approximate reported-scale residuals, prediction minus observation.
/// Rates are rows of `basis`, observation designs are columns, and
/// `rows[j]` is (observed, inverse SD). A missing or poorly scaled solve
/// can be discarded. Even a converged sampled projection is only a guide.
pub(super) fn project(basis: &[Vec<f64>], rows: &[(f64, f64)], log: bool) -> Option<Vec<f64>> {
    Model::new(basis, rows, log)?.solve()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_and_log_with_known_weighted_residual() {
        let x = vec![vec![1., 1.], vec![1., 1.], vec![0., 0.]];
        for log in [false, true] {
            let r = project(&x, &[(1., 1.), (3., 2.)], log).unwrap();
            assert!(
                (r[0] - 1.6).abs() < 1e-10 && (r[1] + 0.4).abs() < 1e-10,
                "{r:?}"
            );
        }
        let r = project(&x, &[(-1., 3.), (-2., 1.)], false).unwrap();
        assert_eq!(r, [1., 2.]);
    }

    #[test]
    fn disjoint_profiles_and_small_values() {
        let x = vec![vec![1., 0.], vec![0., f64::from_bits(1)]];
        for log in [true, false] {
            let r = project(&x, &[(3., 1.), (5., 2.)], log).unwrap();
            assert!(r.iter().all(|v| v.abs() < 1e-8), "{r:?}");
        }
        assert!(project(&x[..1], &[(1., 1.), (2., 1.)], true).is_none());
        assert!(project(&x, &[(1., 0.), (2., 1.)], true).is_none());
    }

    #[test]
    fn noisy_frontier_is_insensitive_to_positive_column_scaling() {
        let x = (1..=128)
            .map(|k| {
                (0..20)
                    .map(|j| (-0.003 * k as f64 * j as f64).exp())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut scaled = x.clone();
        for (i, col) in scaled.iter_mut().enumerate() {
            let factor = if i % 2 == 0 { 1e-120 } else { 1e120 };
            for v in col {
                *v *= factor;
            }
        }
        for log in [false, true] {
            let rows = (0..20)
                .map(|j| {
                    let v = 2. * x[8][j] + 3. * x[117][j];
                    let noise = 0.02 * (j as f64).sin();
                    ((if log { v.ln() } else { v }) + noise, 1. + (j % 4) as f64)
                })
                .collect::<Vec<_>>();
            let a = project(&x, &rows, log).unwrap();
            let b = project(&scaled, &rows, log).unwrap();
            assert!(a.iter().zip(&b).all(|(z, w)| (z - w).abs() < 1e-6));
            // No sampled rate has a substantial downhill entrance slope.
            for col in &x {
                let slope = col
                    .iter()
                    .zip(&a)
                    .zip(&rows)
                    .map(|((&h, &r), &(y, w))| h * r * w * w / if log { (r + y).exp() } else { 1. })
                    .sum::<f64>();
                assert!(slope > -1e-5, "{slope}");
            }
        }
    }

    #[test]
    fn known_double_exponential_on_a_dense_grid() {
        let x = (1..=256)
            .map(|i| {
                (0..40)
                    .map(|j| (-0.001 * i as f64 * j as f64).exp())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for log in [false, true] {
            let rows = (0..40)
                .map(|j| {
                    let v = 2. * x[8][j] + 3. * x[173][j];
                    (if log { v.ln() } else { v }, 1. + (j % 4) as f64)
                })
                .collect::<Vec<_>>();
            let r = project(&x, &rows, log).unwrap();
            assert!(dot(&r, &r) < 1e-9, "log={log}, SSE={}", dot(&r, &r));
        }
    }
}
