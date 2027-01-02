//! Necessary conditions for a maximizer of the price over the common
//! outer family. No point of the original problem is assumed stationary
//! over a larger set. Instead, bound the maximum of the larger set.
use super::{
    chart::{Chart, Domain, State},
    *,
};

// Apply a strictly ascending coordinate move to a box constraint.
// Endpoints always refer to the global domain, never to a subdivision.
fn sign(v: I) -> i32 {
    if !v.is_valid() {
        return 0;
    }
    if v.lower() > 0. {
        1
    } else if v.upper() < 0. {
        -1
    } else {
        0
    }
}
fn restrict(x: &mut I, limits: I, slope: I) -> bool {
    let side = sign(slope);
    if side == 0 {
        return true;
    }
    let c = if side > 0 {
        limits.upper()
    } else {
        limits.lower()
    };
    if x.contains(c) {
        *x = p(c);
        true
    } else {
        false
    }
}
/// Rate moves in a signed subset direction. If none of the global
/// inequalities that block this motion can be active, this box cannot
/// contain a maximizing point. A unique blocker must be tight.
pub(super) fn candidates(chart: &Chart, d: &Domain, val: [I; 3], der: [I; 3]) -> Option<State> {
    let mut x = d.state;
    let group = mix(d.alpha, val[0], val[1]);
    let slopes = [val[0] - val[1], val[2] - group, mix(d.beta, val[2], group)];
    for (i, slope) in slopes.into_iter().enumerate() {
        if !restrict(&mut x[7 + i], chart.root[7 + i], slope) {
            return None;
        }
    }
    let a = x[7];
    let b = x[8];
    // Omit the common positive scale. The coefficient intervals must
    // retain zero whenever a component could have zero mass.
    let g = [
        (I::ONE - b) * a * der[0],
        (I::ONE - b) * (I::ONE - a) * der[1],
        b * der[2],
    ];
    for mask in 1..8 {
        let dir = [0, 1, 2].map(|i| (mask >> i) & 1);
        let mut slope = I::ZERO;
        for i in 0..3 {
            if dir[i] != 0 {
                slope = slope + g[i];
            }
        }
        let s = sign(slope);
        if s == 0 {
            continue;
        }
        let [v, w, u] = dir;
        let sides = [
            (3, v),
            (4, w),
            (5, u),
            (10, w - v),
            (11, u - w),
            (12, u - v),
        ];
        let mut blockers = 0;
        let mut hit = (0, I::ZERO);
        for (i, delta) in sides {
            if delta == 0 {
                continue;
            }
            let edge = if delta * s > 0 {
                chart.root[i].upper()
            } else {
                chart.root[i].lower()
            };
            if x[i].contains(edge) {
                hit = (i, p(edge));
                blockers += 1;
            }
        }
        if blockers == 0 {
            return None;
        }
        if blockers == 1 {
            x[hit.0] = hit.1;
        }
    }
    Some(x)
}

// Gradients share three large unknown components, one for each
// response anchor. A free direction is an exact homogeneous equality
// on (e,l,gamma,1) with outward-enclosed coefficients.
type Eqn = [I; 4];
fn combine(a: I, x: Eqn, b: I, y: Eqn) -> Eqn {
    std::array::from_fn(|i| a * x[i] + b * y[i])
}
fn interior(x: &State, root: &State, i: usize) -> bool {
    root[i].lower() < x[i].lower() && x[i].upper() < root[i].upper()
}

fn enforce(x: &mut I, condition: I) -> bool {
    clip(x, condition).unwrap_or(true)
}

type Line = [I; 2];
fn reduce(v: Eqn, u: Line, w: Line) -> Line {
    [
        v[2] + v[0] * u[0] + v[1] * w[0],
        v[3] + v[0] * u[1] + v[1] * w[1],
    ]
}

fn pivot(a: Eqn, b: Eqn) -> Option<(Line, Line)> {
    let det = valid(a[0] * b[1] - a[1] * b[0])?;
    if det.contains(0.) {
        return None;
    }
    Some((
        [2, 3].map(|i| (a[1] * b[i] - b[1] * a[i]) / det),
        [2, 3].map(|i| (a[i] * b[0] - b[i] * a[0]) / det),
    ))
}

// Cancel the first two common columns. Their dependence on the
// third is retained until after the remaining equations are formed.
fn solve(rows: &[Eqn], mut g: [I; 3]) -> Option<[I; 3]> {
    let mut count = 0;
    for (i, &a) in rows.iter().enumerate() {
        if count >= 3 {
            break;
        }
        for &b in &rows[..i] {
            let Some((u, w)) = pivot(a, b) else { continue };
            for &eq in rows {
                let [m, v] = reduce(eq, u, w);
                if !m.contains(0.) && !enforce(&mut g[2], -v / m) {
                    return None;
                }
            }
            let z = g[2];
            if !enforce(&mut g[0], u[1] + u[0] * z) || !enforce(&mut g[1], w[1] + w[0] * z) {
                return None;
            }
            count += 1;
            if count >= 3 {
                break;
            }
        }
    }
    let [mut x, mut y, mut z] = g;
    for &[a, b, c, h] in rows {
        if !a.contains(0.) && !enforce(&mut x, -(b * y + c * z + h) / a) {
            return None;
        }
        if !b.contains(0.) && !enforce(&mut y, -(a * x + c * z + h) / b) {
            return None;
        }
        if !c.contains(0.) && !enforce(&mut z, -(a * x + b * y + h) / c) {
            return None;
        }
    }
    Some([x, y, z])
}

pub(super) fn project(
    chart: &Chart,
    d: &Domain,
    common: [I; 3],
    res: [I; 3],
    slope: [I; 3],
) -> Option<State> {
    let x = &d.state;
    let on = |i| interior(x, &chart.root, i);
    let scaled = on(9);
    let alpha = on(7);
    let beta = on(8);
    let pair = scaled && beta;
    let all = pair && alpha;
    let s = d.share;
    let mut norm = [[I::ZERO; 4]; 3];
    let mut diff = norm;
    let mut forms = norm;
    let mut der = norm;
    let mut eq = Vec::with_capacity(12);
    let one = I::ONE;
    let zero = I::ZERO;
    for j in 0..3 {
        let r = &d.at[j];
        let u = if j == 2 { r.e } else { r.l };
        let shape = r.residual[d.third];
        let j0 = usize::from(j == 2);
        let mut a = [one, one, shape.val, res[j]];
        a[j0] = r.h.val;
        let mut b = [zero, zero, shape.slope, slope[j]];
        b[j0] = r.h.slope;
        norm[j] = a;
        diff[j] = b;
        forms[j] = [r.e.val, r.l.val, u.val * shape.val, u.val * res[j]];
        der[j] = [
            r.e.slope,
            r.l.slope,
            u.slope * shape.val + u.val * shape.slope,
            u.slope * res[j] + u.val * slope[j],
        ];
    }
    let group = combine(d.alpha, forms[0], one - d.alpha, forms[1]);
    if pair {
        eq.push([
            d.h,
            one,
            mix(s, norm[0][2], norm[1][2]),
            mix(s, res[0], res[1]),
        ]);
        eq.push(norm[2]);
    }
    if all {
        eq.push(norm[0]);
        eq.push(norm[1]);
    }
    if scaled {
        eq.push([
            d.a,
            d.b,
            d.b * d.state[2],
            d.w * mix(s, res[0], res[1]) + d.z * res[2],
        ]);
    }
    if !all && alpha {
        eq.push(combine(one, forms[0], -one, forms[1]));
    }
    if !pair && beta {
        eq.push(combine(one, forms[2], -one, group));
    }
    // An individually free rate with a vanishing component gradient
    // also has zero normalized derivative. Use this better scaled row.
    let a = d.alpha;
    let b = d.beta;
    let c = [(one - b) * a, (one - b) * (one - a), b];
    let mut free = [false; 3];
    for mask in [1_usize, 2, 4, 3, 5, 6, 7] {
        let moved = [0, 1, 2].map(|i| mask & (1 << i) != 0);
        if (0..3).any(|j| moved[j] && !on(j + 3))
            || [(0, 1, 10), (1, 2, 11), (0, 2, 12)]
                .iter()
                .any(|&(i, j, s)| moved[i] != moved[j] && !on(s))
        {
            continue;
        }
        if mask.count_ones() == 1 {
            let j = mask.trailing_zeros() as usize;
            if c[j].lower() > 0. {
                eq.push(if all || pair && j == 2 {
                    diff[j]
                } else {
                    der[j]
                });
                free[j] = true;
            }
        } else if (0..3).any(|j| moved[j] && !free[j]) {
            let mut line = [zero; 4];
            for j in 0..3 {
                if moved[j] {
                    line = combine(one, line, c[j], der[j]);
                }
            }
            eq.push(line);
        }
    }
    let [e, l, t] = solve(&eq, common)?;
    let eval = |[a, b, c, h]: Eqn| a * e + b * l + c * t + h;
    let mut val = forms.map(eval);
    let mut grad = der.map(eval);
    if pair {
        let contrast = eval(combine(one, norm[0], -one, norm[1]));
        for i in 0..3 {
            let r = &d.at[i];
            let u = if i == 2 { r.e } else { r.l };
            let y = if i == 2 || alpha {
                zero
            } else if i == 0 {
                (one - s) * contrast
            } else {
                -s * contrast
            };
            if !enforce(&mut val[i], u.val * y)
                || !enforce(&mut grad[i], u.slope * y + u.val * eval(diff[i]))
            {
                return None;
            }
        }
    }
    for i in 0..3 {
        if free[i] && !enforce(&mut grad[i], zero) {
            return None;
        }
    }
    candidates(chart, d, val, grad)
}
