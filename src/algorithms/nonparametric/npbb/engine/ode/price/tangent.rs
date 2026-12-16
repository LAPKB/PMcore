//! A common displacement can balance opposing patient residuals even in a
//! cell where an expansion of each squared residual is too uncertain.
//! Fit an untrusted displacement, then price the whole cell outward.
use super::{change, oblique, pairs, slope, upper, Majorant, OdeScore, Slab, I};
use pharmsol::regions::OdePatch;

mod radial;
#[cfg(test)]
mod tests;

// At the midpoint estimate the normalized contribution of each subject.
// Use it to propose one joint displacement by six coordinate sweeps over
// the weighted sum of log quadratics. Neither the weights nor the point
// returned need be accurate. No improvement or feasibility is assumed.
fn trial(scores: &[OdeScore], q: &[I], v: &[I]) -> Option<Vec<f64>> {
    let n = v.len();
    let mut x = v.iter().map(|s| s.midpoint()).collect::<Vec<_>>();
    let logs = scores
        .iter()
        .zip(q)
        .map(|(s, q)| {
            let z = &s.log;
            let mut l = z.value.midpoint() - q.lower();
            for (&b, &u) in z.gradient.iter().zip(&x) {
                l += b.midpoint() * u;
            }
            for ((i, j), &a) in pairs(n).zip(&z.curvature) {
                l += a.midpoint() * x[i] * x[j] * if i == j { 1. } else { 2. };
            }
            l.min(s.bound.upper() - q.lower())
        })
        .collect::<Vec<_>>();
    let peak = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut g = vec![0.; n];
    let mut c = vec![0.; n * n];
    for (s, l) in scores.iter().zip(logs) {
        let w = (l - peak).exp();
        if w < 1e-10 {
            continue;
        }
        for (p, &b) in g.iter_mut().zip(&s.log.gradient) {
            *p += w * b.midpoint();
        }
        for ((i, j), &a) in pairs(n).zip(&s.log.curvature) {
            c[i * n + j] += 2. * w * a.midpoint();
            c[j * n + i] = c[i * n + j];
        }
    }
    for _ in 0..6 {
        for i in 0..n {
            let mut h = g[i];
            for j in 0..n {
                if i != j {
                    h += c[i * n + j] * x[j];
                }
            }
            let a = c[i * n + i];
            x[i] = if a < 0. {
                (-h / a).clamp(v[i].lower(), v[i].upper())
            } else if h + a * v[i].midpoint() > 0. {
                v[i].upper()
            } else {
                v[i].lower()
            };
        }
    }
    x.iter().all(|t| t.is_finite()).then_some(x)
}

// log(x) >= y + 1 - exp(y)/x for any y. Only the lower endpoint of the
// directed expression is used. A subnormal reciprocal may need MPFR.
fn lower_log(x: f64) -> Option<f64> {
    if !x.is_finite() || x <= 0. {
        return None;
    }
    let y = I::point(x.ln());
    let a = I::point(x);
    let h = y + I::ONE - y.fast_exp() / a;
    let r = if h.is_valid() { h } else { a.ln() };
    r.is_valid().then_some(r.lower())
}

// For h_i an upper log and H_i >= exp(h_i), the budget B covers
// sum H_i - target. At any site with sum f_i > target, positivity of
// the deficits implies f_i > H_i - B. If T_i majorizes log f_i,
// its lower endpoint can be raised to log(H_i - B) on that set.
fn restricted_lower(lo: f64, top: I, budget: I) -> f64 {
    let x = I::point(top.upper()) - budget;
    if x.is_valid() {
        lower_log(x.lower()).map_or(lo, |t| lo.max(t))
    } else {
        lo
    }
}

pub(in super::super) fn tangent_cap(
    patch: &OdePatch,
    scores: &[OdeScore],
    q: &[I],
    v: &[I],
    goal: f64,
    slabs: &[Slab<'_>],
) -> Option<f64> {
    let n = v.len();
    if !goal.is_normal()
        || goal <= 0.
        || !(3..=10).contains(&n)
        || q.len() != scores.len()
        || v.iter().chain(q).any(|x| !x.is_valid())
    {
        return None;
    }
    let x = trial(scores, q, v)?;
    let tangents = patch.log_contacts(&x)?;
    if tangents.len() != scores.len() {
        return None;
    }
    let mut form = Majorant::new(n, n * (n + 1) / 2);
    let mut d = vec![I::ZERO; n];
    let mut direct = Vec::with_capacity(scores.len());
    let mut terms = Vec::with_capacity(scores.len());
    for ((profile, s), q) in tangents.iter().zip(scores).zip(q) {
        let z = &profile.tangent;
        let a = z.value - I::point(q.lower());
        let range = change(z, v, &mut d)? + a;
        let h = I::point(upper(range)?.min(upper(s.bound - I::point(q.lower()))?));
        let p = h.fast_exp();
        upper(p)?;
        direct.push(p);
        terms.push((z, a, range, h, p));
    }
    let sum = super::super::super::verify::sum(direct);
    let mut best = upper(sum)?;
    // Leave room for outward conversion back to a log price.
    let target = goal * (1. - 1e-12);
    if best <= target {
        return Some(best);
    }
    let budget = I::point(best) - I::point(target);
    let mut floor: f64 = 0.;
    for &(z, a, range, h, p) in &terms {
        let l = restricted_lower(range.lower(), p, budget);
        if l > range.lower() {
            floor = target;
        }
        // On [l,h], the chord majorizes exp(T). Above h its nonnegative
        // slope leaves it above the independent cap. If the range lies
        // wholly beyond the cap, just use that constant.
        let b = if l < h.lower() {
            slope(I::point(l), h, p)
        } else {
            I::ZERO
        };
        form.add(z, p + b * (a - h), b, None);
    }
    if !slabs.is_empty() {
        if let Some(h) = oblique::cap(&form, v, slabs, goal) {
            if h > 0. {
                best = best.min(h);
            }
        }
    }
    if best > goal {
        if let Some(h) = form.cap(v, None) {
            if h > 0. {
                best = best.min(h);
            }
        }
    }
    if best > goal {
        let mut radial = Majorant::new(n, n * (n + 1) / 2);
        let mut changed = false;
        for (i, (z, a, range, h, p)) in terms.into_iter().enumerate() {
            let l = restricted_lower(range.lower(), p, budget);
            let beta = if l < h.lower() {
                slope(I::point(l), h, p)
            } else {
                I::ZERO
            };
            let reference = I::point(q[i].lower());
            if p.upper() > target * 1e-9 {
                let peak = tangents[i].log_peak - reference;
                let norm = tangents[i].contact_squared;
                // The lower on a supporting log plane need not be a
                // lower on the true log price. Restrict each separately.
                let low = restricted_lower((scores[i].bound - reference).lower(), p, budget);
                if let Some((base, b)) = radial::line(peak, norm, h, low, l) {
                    // Numerically choose one complete upper line.
                    let at = (peak.midpoint() - 0.5 * norm.midpoint())
                        .clamp(l.min(h.upper()), h.upper());
                    let value = base + b * a;
                    if value.is_valid()
                        && base.upper() + b.midpoint() * at
                            < p.upper() + beta.midpoint() * (at - h.lower())
                    {
                        radial.add(z, value, b, None);
                        changed = true;
                        continue;
                    }
                }
            }
            radial.add(z, p + beta * (a - h), beta, None);
        }
        if changed {
            // The radial construction may use an improved lower for
            // the price even when no tangent lower was improved.
            let mut candidate = f64::INFINITY;
            if !slabs.is_empty() {
                if let Some(h) = oblique::cap(&radial, v, slabs, target) {
                    if h > 0. {
                        candidate = h;
                    }
                }
            }
            if candidate > target {
                if let Some(h) = radial.cap(v, None) {
                    if h > 0. {
                        candidate = candidate.min(h);
                    }
                }
            }
            best = best.min(candidate.max(target));
        }
    }
    // Sites with sum f_i <= target did not need to obey the restricted
    // lower. They must be restored before this is a global upper.
    Some(best.max(floor))
}
