//! Upper support of gᵀv + vᵀCv on a box. Curvature is the packed upper
//! triangle, with off-diagonal entries appearing twice in the polynomial.
use crate::Interval as I;
mod four;
mod higher;
mod triple;

pub fn pairs(d: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..d).flat_map(move |i| (i..d).map(move |j| (i, j)))
}

pub fn upper(x: I) -> Option<f64> {
    x.is_valid().then_some(x.upper())
}

fn signed(x: I, negate: bool) -> I {
    if negate {
        -x
    } else {
        x
    }
}

fn orthants(x: I) -> impl Iterator<Item = (bool, I)> {
    [false, true].into_iter().filter_map(move |negative| {
        let y = signed(x, negative);
        (y.upper() > 0. || !negative && y.upper() == 0.)
            .then(|| (negative, I::new(y.lower().max(0.), y.upper())))
    })
}

// For a concave parabola *any* tangent is an upper bound. Only the choice
// of contact point uses ordinary floating point, even at a nearly flat peak.
fn line(g: f64, a: f64, x: I) -> Option<f64> {
    let (b, c) = (I::point(g), I::point(a));
    if a >= 0. {
        let at = |s: I| upper(s * (b + c * s));
        return Some(at(I::point(x.lower()))?.max(at(I::point(x.upper()))?));
    }
    let u = I::point((-0.5 * g / a).clamp(x.lower(), x.upper()));
    upper((b + I::point(2.) * c * u) * x - c * u.square())
}

fn rectangle([g, h]: [f64; 2], [a, b, c]: [f64; 3], x: I, y: I) -> Option<f64> {
    let p = I::point;
    let mut best = f64::NEG_INFINITY;
    // Each edge includes its two corners. Taking the upper slope is
    // valid because both coordinates are nonnegative in this orthant.
    for (s, t, u, w, r, z) in [(g, h, a, c, x, y), (h, g, c, a, y, x)] {
        for end in [z.lower(), z.upper()] {
            let e = p(end);
            let slope = upper(p(s) + p(2.) * p(b) * e)?;
            let l = p(line(slope, u, r)?);
            best = best.max(upper(e * (p(t) + p(w) * e) + l)?);
        }
    }

    // A flat stationary ridge reaches an edge. A strict interior maximum
    // requires D=2(ac−b²)>0 and Dx=bh−cg, Dy=bg−ah. Test these inclusions
    // without dividing by the possibly tiny or ambiguous determinant.
    if a < 0. && c < 0. {
        let den = p(2.) * (p(a) * p(c) - p(b).square());
        let nx = p(b) * p(h) - p(c) * p(g);
        let ny = p(b) * p(g) - p(a) * p(h);
        let overlaps = |s: I, t: I| -> Option<bool> {
            let top = upper(s)?.min(upper(t)?);
            Some(s.lower().max(t.lower()) <= top)
        };
        if upper(den)? > 0. && overlaps(den * x, nx)? && overlaps(den * y, ny)? {
            // Near a singularity Cramer's numerators can both contain
            // zero even when the entire stationary line misses the box.
            if den.lower() <= 0. {
                let gx = p(g) + p(2.) * (p(a) * x + p(b) * y);
                let gy = p(h) + p(2.) * (p(b) * x + p(c) * y);
                if !overlaps(gx, I::ZERO)? || !overlaps(gy, I::ZERO)? {
                    return Some(best);
                }
            }
            // Completing the square in x gives the upper parabola
            // (g²/4 + (bg−ah)y − Dy²/2)/(−a). Use the larger pivot.
            let (s, u, r, z) = if a <= c { (g, a, ny, y) } else { (h, c, nx, x) };
            let q = line(upper(r)?, upper(-p(0.5) * den)?, z)?;
            let bound = (p(0.25) * p(s).square() + p(q)) / p(-u);
            best = best.max(upper(bound)?);
        }
    }
    Some(best)
}

fn small(g: &[I], c: &[I], v: &[I], negate: bool) -> Option<f64> {
    let mut best = f64::NEG_INFINITY;
    let a = signed(c[0], negate).upper();
    for (sx, x) in orthants(v[0]) {
        let gx = signed(g[0], sx ^ negate).upper();
        if v.len() == 1 {
            best = best.max(line(gx, a, x)?);
            continue;
        }
        for (sy, y) in orthants(v[1]) {
            let gy = signed(g[1], sy ^ negate).upper();
            let b = signed(c[1], sx ^ sy ^ negate).upper();
            let cy = signed(c[2], negate).upper();
            best = best.max(rectangle([gx, gy], [a, b, cy], x, y)?);
        }
    }
    best.is_finite().then_some(best)
}

// A dimension-independent O(d²) alternative. Set v=m+diag(r)z, |z_i|≤1.
// Each mixed term satisfies 2 B_ij z_i z_j ≤ |B_ij|(z_i²+z_j²). Keep the
// signed diagonal and maximize each remaining parabola, preserving concavity
// where it dominates the interactions. No assumption about eigenvalues.
fn centered(g: &[I], c: &[I], v: &[I], negate: bool) -> Option<f64> {
    let p = I::point;
    let mut base = I::ZERO;
    let mut terms = Vec::with_capacity(g.len());
    for (&x, &b) in v.iter().zip(g) {
        let m = p(x.midpoint());
        let r = p((x - m).magnitude());
        let linear = signed(b, negate);
        base = base + linear * m;
        terms.push((m, r, linear, I::ZERO));
    }
    for ((i, j), &q) in pairs(g.len()).zip(c) {
        let (mi, ri, _, _) = terms[i];
        let (mj, rj, _, _) = terms[j];
        let a = signed(q, negate);
        let b = ri * rj * a;
        let h = p(2.) * a;
        terms[i].2 = terms[i].2 + h * mj;
        if i == j {
            base = base + a * mi.square();
            terms[i].3 = terms[i].3 + b;
        } else {
            base = base + h * mi * mj;
            terms[j].2 = terms[j].2 + h * mi;
            let w = p(b.magnitude());
            terms[i].3 = terms[i].3 + w;
            terms[j].3 = terms[j].3 + w;
        }
    }
    for (_, r, b, a) in terms {
        let slope = (r * b).magnitude();
        base = base + p(line(slope, upper(a)?, I::new(0., 1.))?);
    }
    upper(base)
}

pub fn maximum(g: &[I], c: &[I], v: &[I], negate: bool) -> Option<f64> {
    if g.iter().chain(c).any(|x| !x.is_valid()) {
        return None;
    }
    if matches!(v.len(), 1 | 2) {
        if let Some(h) = small(g, c, v, negate) {
            return Some(h);
        }
    }
    centered(g, c, v, negate)
}

// Keep signed correlations through the first d−2 eliminations. For any
// t>0 and b=g_i/2+Σ_{j>i} C_ij v_j, completing the square gives
//   a x² + 2 b x ≤ (a+t) x² + b²/t.
// The first term disappears at a negative pivot. For other pivots
// any finite positive trial is valid. The final rectangle is still
// optimized over the common displacement.
fn eliminate(g: &[I], c: &[I], v: &[I]) -> Option<f64> {
    let p = I::point;
    let last = v.len() - 2;
    let mut base = I::ZERO;
    let mut linear = g.to_vec();
    let mut entries = c.to_vec();
    let mut tail = entries.as_mut_slice();
    for i in 0..last {
        let (row, next) = tail.split_at_mut(v.len() - i);
        tail = next;
        let (diag, cross) = row.split_first()?;
        let a = upper(*diag)?;
        let k = p(0.5) * linear[i];
        let t = if a < 0. {
            -a
        } else {
            let b = cross
                .iter()
                .zip(&v[i + 1..])
                .fold(k, |s, (&q, &y)| s + q * y);
            if b == I::ZERO || v[i] == I::ZERO {
                base = base + p(a) * v[i].square();
                continue;
            }
            b.magnitude() / v[i].magnitude()
        };
        if !t.is_finite() || t <= 0. {
            return None;
        }
        let inv = p(t).reciprocal();
        base = base + (p(a) + p(t)) * v[i].square() + k.square() * inv;
        let mut rest = tail.iter_mut();
        for (j, &q) in cross.iter().enumerate() {
            let ratio = q * inv;
            linear[i + 1 + j] = linear[i + 1 + j] + linear[i] * ratio;
            for &r in &cross[j..] {
                let entry = rest.next()?;
                *entry = *entry + r * ratio;
            }
        }
    }
    upper(base + p(maximum(&linear[last..], tail, &v[last..], false)?))
}

pub fn joint(g: &[I], c: &[I], v: &[I]) -> Option<f64> {
    let extra = if v.len() >= 5 {
        higher::bound(g, c, v)
    } else {
        None
    };
    if let Some((h, true)) = extra {
        return Some(h);
    }
    let mut cheap = match (maximum(g, c, v, false), extra) {
        (Some(a), Some((b, _))) => a.min(b),
        (Some(a), None) => a,
        (None, other) => return other.map(|s| s.0),
    };
    if v.len() == 3 && cheap > 0. {
        if let Some(h) = triple::maximum(g, c, v) {
            cheap = cheap.min(h);
        }
    }
    if v.len() == 4 && cheap > 0. {
        if let Some(h) = four::maximum(g, c, v) {
            cheap = cheap.min(h);
        }
    }
    // The cubic trial is only for the two aggregate quadratics and
    // only in moderate dimension. Larger problems retain the O(d²) cap.
    if (3..=16).contains(&v.len()) {
        if let Some(h) = eliminate(g, c, v) {
            return Some(cheap.min(h));
        }
    }
    Some(cheap)
}
