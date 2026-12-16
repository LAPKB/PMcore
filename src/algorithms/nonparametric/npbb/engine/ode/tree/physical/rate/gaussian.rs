//! Upper supports for a whole trajectory. Keep the two common coordinates
//! until all patient contributions have been summed.
use super::{p, valid, Line, Patient, Prediction, Rect, I};
use pharmsol::regions::ResponseRow;

fn tangent(rows: &[Line], u: [f64; 2]) -> Option<Line> {
    let mut t = Line::constant(I::ZERO);
    for r in rows {
        // Any real tangent point works. Pick the closest residual
        // inside the uncertainty interval at a proposed displacement.
        let z = r.k + r.g[0] * p(u[0]) + r.g[1] * p(u[1]);
        valid(z)?;
        let a = p(0_f64.clamp(z.lower(), z.upper()));
        t = t.add(r.mul(a)).add(Line::constant(-p(0.5) * a.square()));
    }
    t.checked()
}

fn minimum(rows: &[Line]) -> [f64; 2] {
    let mut u = [0.; 2];
    let mut diag = [0.; 2];
    for r in rows {
        for (v, s) in diag.iter_mut().zip(r.g) {
            *v += s.midpoint().powi(2);
        }
    }
    for _ in 0..5 {
        for j in 0..2 {
            if diag[j] <= 0. {
                continue;
            }
            let mut d = 0.;
            for r in rows {
                let b = r.g.map(I::midpoint);
                let v = u[0] * b[0] + u[1] * b[1];
                d += b[j] * ((v + r.k.lower()).max(0.) + (v + r.k.upper()).min(0.));
            }
            u[j] = (u[j] - d / diag[j]).clamp(-1., 1.);
            if !u[j].is_finite() {
                return [0., 0.];
            }
        }
    }
    u
}

pub(super) fn patient(
    obs: &[ResponseRow],
    pred: &[Prediction],
    rows: &mut Vec<Line>,
) -> Option<Patient> {
    let mut peak = I::ZERO;
    let mut loss = I::ZERO;
    rows.clear();
    rows.reserve(obs.len());
    for o in obs {
        let x = &pred[o.design];
        let z = valid((p(o.observed) - x.range) * o.inv_sd)?;
        peak = peak + o.log_peak;
        loss = loss + p(0.5) * z.square();
        rows.push(
            Line::constant(p(o.observed))
                .add(x.line.mul(-I::ONE))
                .mul(o.inv_sd)
                .checked()?,
        );
    }
    let lower = tangent(rows, [0., 0.])?;
    let best = tangent(rows, minimum(rows))?.range().lower();
    let range = lower.range();
    let floor = |v| Some(p(valid(v)?.lower().max(0.).max(best).max(range.lower())));
    let l = floor(loss)?;
    // exp(l-E) <= min(1,1-d(T-l)) for T<=E, d no larger than
    // (1-exp(-w))/w and T-l <= w. The tangent range suffices.
    let w = p(valid(range - l)?.upper().max(0.));
    let t = p(0.5) * w;
    let slope = valid((I::ONE + t) / (I::ONE + w + w * t))?
        .lower()
        .clamp(0., 1.);
    let aff = Line::constant(I::ONE + p(slope) * l)
        .add(lower.mul(-p(slope)))
        .checked()?;
    // Interpolation is optional. Its failure leaves exp(l-E) <= 1
    // and the independent tangent estimate intact.
    let (curvature, vertex) =
        corners(obs, pred, rows, l, floor).unwrap_or(([I::ZERO; 2], [I::ONE; 4]));
    Some(Patient {
        peak: valid(peak - l)?.upper(),
        floor: valid(peak - loss)?.lower(),
        aff,
        curvature,
        vertex,
    })
}

fn corners(
    obs: &[ResponseRow],
    pred: &[Prediction],
    rows: &[Line],
    l: I,
    floor: impl Fn(I) -> Option<I>,
) -> Option<(Rect, [I; 4])> {
    let mut curvature = [I::ZERO; 2];
    let mut e = [I::ZERO; 4];
    if obs.iter().all(|o| pred[o.design].shape.is_some()) {
        // On a scalar chart the entire square represents c*b(k).
        // Differentiate the trajectory directly rather than enclosing
        // every affine extension separately. E >= l on this whole chart.
        let mut grad = [I::ZERO; 2];
        let mut diag = [I::ZERO; 2];
        for o in obs {
            let x = &pred[o.design];
            let h = x.shape.as_ref()?;
            let z = (x.range - p(o.observed)) * o.inv_sd;
            for j in 0..2 {
                let v = h.first[j] * o.inv_sd;
                grad[j] = grad[j] + z * v;
                diag[j] = diag[j] + v.square() + z * h.second[j] * o.inv_sd;
            }
            for (cost, y) in e.iter_mut().zip(h.corners) {
                *cost = *cost + p(0.5) * ((y - p(o.observed)) * o.inv_sd).square();
            }
        }
        // -d_jj exp(l-E) = exp(l-E) * (d_jj E - (d_j E)^2).
        for j in 0..2 {
            curvature[j] = p(0.5) * p(valid(diag[j] - grad[j].square())?.upper().max(0.));
        }
    } else {
        // For each admissible set of linear coefficients z=a+B u,
        // -d_jj exp(l-E) <= ||B_j||² provided E>=l throughout.
        // For each real displacement freeze the interval coefficients
        // attaining it, extend that affine function over the entire
        // square and use the full range, including the part lost to
        // clipping. The tangent bounds hold for every such extension.
        let mut broad = I::ZERO;
        for r in rows {
            broad = broad + p(0.5) * r.range().square();
            for (v, s) in curvature.iter_mut().zip(r.g) {
                *v = *v + p(0.5) * s.square();
            }
            for (j, h) in e.iter_mut().enumerate() {
                let a = if j & 1 == 0 { -r.g[0] } else { r.g[0] };
                let b = if j & 2 == 0 { -r.g[1] } else { r.g[1] };
                *h = *h + p(0.5) * (r.k + a + b).square();
            }
        }
        let factor = valid((l - floor(broad)?).exp())?;
        for c in &mut curvature {
            *c = valid(*c * factor)?;
        }
    }
    for cost in &mut e {
        *cost = p(valid((l - *cost).exp())?.upper());
    }
    Some((curvature, e))
}

// Optimize the mixture of each trajectory's affine upper and its cap.
// The floating-point coordinate sweeps choose coefficients only.
// Every trial is checked with interval arithmetic afterwards.
pub(super) fn clipped(data: &[Patient], weights: &[I]) -> Option<f64> {
    let mut total = [0., 0.];
    let mut lambdas = vec![0.; data.len()];
    for it in 0..4 {
        for id in 0..data.len() {
            let i = if it % 2 == 0 { id } else { data.len() - 1 - id };
            let a = data[i].aff;
            let h = weights[i].midpoint();
            let b = a.g.map(|v| v.midpoint() * h);
            let d = (a.k.upper() - 1.) * h;
            let prev = lambdas[i];
            let base = [total[0] - prev * b[0], total[1] - prev * b[1]];
            let value = |t: f64| d * t + (base[0] + t * b[0]).abs() + (base[1] + t * b[1]).abs();
            let mut pick = if value(0.) < value(1.) { 0. } else { 1. };
            for j in 0..2 {
                if b[j] != 0. {
                    let u = -base[j] / b[j];
                    if (0.0..=1.).contains(&u) && value(u) < value(pick) {
                        pick = u;
                    }
                }
            }
            lambdas[i] = pick;
            total = [base[0] + pick * b[0], base[1] + pick * b[1]];
        }
    }
    let mut sum = Line::constant(I::ZERO);
    for ((r, &h), t) in data.iter().zip(weights).zip(lambdas) {
        if !(0.0..=1.).contains(&t) {
            return None;
        }
        sum = sum.add(r.aff.mul(p(t)).add(Line::constant(I::ONE - p(t))).mul(h));
    }
    valid(sum.range()).map(I::upper)
}

// A bilinear interpolant plus c_j(1-u_j²) bounds the sum.
// A tangent majorizes each concave term. The remaining bilinear
// function achieves its maximum at a vertex of the common square.
pub(super) fn interpolated(data: &[Patient], weights: &[I]) -> Option<f64> {
    let mut values = [I::ZERO; 4];
    let mut amount: Rect = [I::ZERO; 2];
    for (r, &h) in data.iter().zip(weights) {
        for (v, s) in values.iter_mut().zip(r.vertex) {
            *v = *v + h * s;
        }
        for (v, s) in amount.iter_mut().zip(r.curvature) {
            *v = *v + h * s;
        }
    }
    if let Some(best) = quadratic_max(values, amount) {
        return Some(best);
    }
    let [a, b, c, d] = values.map(I::midpoint);
    let g = [(b - a + d - c) * 0.25, (c - a + d - b) * 0.25];
    let mut best = f64::INFINITY;
    for factor in [0., 0.5, 1.] {
        let mut v = values;
        for j in 0..2 {
            let u = p(factor * (g[j] / (2. * amount[j].upper()).max(1e-100)).clamp(-1., 1.));
            for (i, x) in v.iter_mut().enumerate() {
                let side = if i & (1 << j) == 0 { -I::ONE } else { I::ONE };
                *x = valid(*x + amount[j] * (u - side).square())?;
            }
        }
        best = best.min(v.iter().map(|x| x.upper()).reduce(f64::max)?);
    }
    Some(best)
}

// Maximize the upper quadratic itself. Replacing the four heights and
// two curvature constants by their upper endpoints is monotone on the
// square. For an indefinite or singular Hessian an edge attains a max.
// Use the tangent fallback if the determinant sign is unresolved.
fn quadratic_max(values: [I; 4], amount: Rect) -> Option<f64> {
    let [ll, hl, lh, hh] = values.map(|x| p(x.upper()));
    let [u, v] = amount.map(|x| p(x.upper()));
    let a = (ll + hl + lh + hh) * p(0.25);
    let b = (hl - ll + hh - lh) * p(0.25);
    let c = (lh - ll + hh - hl) * p(0.25);
    let d = (hh - hl - lh + ll) * p(0.25);
    let det = valid(p(4.) * u * v - d.square())?;
    let edge = |lo: I, hi: I, h: I| {
        let g = (hi - lo) * p(0.5);
        let t = p((g.midpoint() / (2. * h.upper()).max(1e-100)).clamp(-1., 1.));
        let slope = valid(g - p(2.) * t * h)?;
        valid((lo + hi) * p(0.5) + h * (I::ONE + t.square()) + p(slope.magnitude())).map(I::upper)
    };
    let mut best = edge(ll, hl, u)?
        .max(edge(lh, hh, u)?)
        .max(edge(ll, lh, v)?)
        .max(edge(hl, hh, v)?);
    if det.upper() > 0. {
        if det.lower() <= 0. {
            return None;
        }
        let x = valid((p(2.) * v * b + d * c) / det)?;
        let y = valid((p(2.) * u * c + d * b) / det)?;
        if [x, y].iter().all(|z| z.lower() <= 1. && z.upper() >= -1.) {
            best = best.max(valid(a + u + v + (b * x + c * y) * p(0.5))?.upper());
        }
    }
    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_corners_keep_the_affine_cap_but_invalid_loss_fails() {
        let obs = [ResponseRow {
            design: 0,
            observed: 0.,
            inv_sd: I::ONE,
            log_peak: I::ZERO,
        }];
        let mut pred = [Prediction {
            shape: Some(super::super::Shape {
                corners: [p(f64::MAX); 4],
                first: [I::ONE; 2],
                second: [I::ZERO; 2],
            }),
            range: I::ZERO,
            line: Line::constant(I::ZERO),
        }];
        let mut scratch = vec![Line::constant(p(f64::MAX)); 2];
        let bound = patient(&obs, &pred, &mut scratch).unwrap();
        assert_eq!(bound.curvature, [I::ZERO; 2]);
        assert_eq!(bound.vertex, [I::ONE; 4]);
        assert!(bound.aff.range().contains(1.));
        pred[0].range = p(f64::MAX);
        assert!(patient(&obs, &pred, &mut scratch).is_none());
    }

    #[test]
    fn quadratic_encloses_interior_face_saddle_and_degenerate_cases() {
        for (height, curve, exact) in [
            ([1., 1., 1., 1.], [2., 1.], 4.),
            ([1., 3., 1., 3.], [0.125, 1.], 4.),
            ([4., 0., 0., 4.], [0.01, 0.01], 4.),
            ([4., 0., 0., 4.], [1., 1.], 4.),
            ([2., 4., 2., 4.], [1., 1.], 5.25),
        ] {
            // An indeterminate determinant selects the ordinary tangent bound.
            if let Some(v) = quadratic_max(height.map(p), curve.map(p)) {
                assert!(v >= exact && v < exact + 1e-10);
            } else {
                assert_eq!(curve, [1., 1.]);
                assert_eq!(height, [4., 0., 0., 4.]);
            }
        }
    }
}
