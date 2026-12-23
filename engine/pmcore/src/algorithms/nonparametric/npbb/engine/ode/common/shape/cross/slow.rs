//! A local restriction on the terminal decline when k<=B.
//!
//! Put V=−X', p=a+g', W=V'+pV and D=(B−k)U. Between a local maximum
//! of V and the next minimum, W''+BW'=abV'−k²D<=0. At the minimum,
//! W'>=−g'' V²>=0. Hence W is increasing concave on the interval.
//! With q=sqrt(p_end/p_start) and r=V_start/V_end>1, integrating W'
//! and using concavity of 1/sqrt(p) as a function of X gives
//!   r(1−r/q²) >= 2(q−1).
//! This requires X_start/X_end >= q >= 4+2sqrt(2). We use 6.75.
//! Four disjoint terminal secants that imply this maximum/minimum
//! must therefore span the same concentration ratio or larger.
use super::{blend, numeric, ordered, Row, Site, I};

pub(super) fn declining(
    r: &[(usize, f64)],
    v: usize,
    p: usize,
    site: &Site,
    mut priority: f64,
) -> Option<Vec<Row>> {
    if p <= v || p + 5 >= r.len() {
        return None;
    }
    // A strict rise followed by a nonpositive secant certifies that
    // decline has begun by t[p+1]. Keep failure of the strict rise
    // as a separate branch, including ties.
    let mut rise = None;
    let mut hi = priority;
    for pair in r[v..=p].windows(2) {
        let t = ordered(1., pair[0].0, pair[1].0);
        let (h, u) = numeric(&t, site);
        let x = -h / u;
        if x > hi {
            hi = x;
            rise = Some(t)
        }
    }
    let rise = rise?;
    let mut slopes = vec![];
    for pair in r[p + 1..].windows(2) {
        let [(a, u), (b, v)] = *pair else {
            unreachable!()
        };
        let inv = (I::point(v) - I::point(u)).reciprocal();
        if !inv.is_valid() {
            continue;
        }
        let row = Row(vec![(a, -inv), (b, inv)]);
        let (x, s) = numeric(&row, site);
        slopes.push((x, s, row, a, b));
    }
    let mut best = None;
    for k in 3..slopes.len() {
        let z = &slopes[k];
        for j in 2..k {
            let y = &slopes[j];
            let u = hi.min((y.0 - z.0) / (y.1 + z.1));
            if u <= priority {
                continue;
            }
            for i in 1..j {
                let x = &slopes[i];
                let w = u.min((y.0 - x.0) / (y.1 + x.1));
                if w <= priority {
                    continue;
                }
                for h in &slopes[..i] {
                    let t = w.min((h.0 - x.0) / (h.1 + x.1));
                    if t <= priority {
                        continue;
                    }
                    let range = Row(vec![(h.3, I::ONE), (z.4, I::point(-6.75))]);
                    let (f, sd) = numeric(&range, site);
                    let q = t.min(-f / sd);
                    if q > priority {
                        priority = q;
                        best = Some((h, x, y, z, range));
                    }
                }
            }
        }
    }
    let (h, x, y, z, range) = best?;
    Some(vec![
        rise,
        range,
        blend(&[(I::ONE, &x.2), (-I::ONE, &h.2)])?,
        blend(&[(I::ONE, &x.2), (-I::ONE, &y.2)])?,
        blend(&[(I::ONE, &z.2), (-I::ONE, &y.2)])?,
    ])
}
