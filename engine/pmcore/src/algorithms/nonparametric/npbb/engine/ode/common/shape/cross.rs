//! Certified floors from comparing the two portions of one pulse response.
//! Only enabled on the existing, symbolically recognized pulse class.
//!
//! Write B=b+d for return plus sink and U'=−kU after redosing. With
//! D(t)=X(t)−X(t−s) (post minus pre), Z=b(Y(t)−Y(t−s))+U(t), one has
//!   D'=−(a+c)D+Z,  Z'=abD−BZ+(B−k)U,
//! c being a divided difference of g. Set W=D if k>=B, −D otherwise.
//! Once W crosses downward through zero the cooperative comparison
//! prevents it from becoming positive again. While W>=0,
//!   W''+(a+B+g'(Xpost)) W' <= 0
//! by monotone concave removal and Xpre'<=0. Thus between positive
//! endpoints W is at least the smaller of the right endpoint and the
//! chord. Unknown k versus B is an exhaustive union, fixed for the
//! entire trajectory and every offset. No ODE coefficient is fitted here.

mod quadratic;
mod slow;
use super::{constraints, ordered, shift, OdePulseShape, Row, Site, I};

const MAX_OFFSETS: usize = 256;
const MAX_SPLITS: usize = 64;

struct Window {
    time: f64,
    minus: Row,     // − lower bound on D
    plus: Vec<Row>, // upper bounds on D
}
struct Offset {
    windows: Vec<Window>,
    // At the time of redose, pre >= post for this offset.
    anchored: bool,
}

fn difference(t: f64, s: f64) -> I {
    // Exact subtraction inside this integer range. Otherwise enclose the
    // real time even if a rounded subtraction happens to equal a sample.
    if t.abs() <= 4e15 && s.abs() <= 4e15 && t.fract() == 0. && s.fract() == 0. {
        I::point(t - s)
    } else {
        I::point(t) - I::point(s)
    }
}

fn window(pre: &[(usize, f64)], post: usize, time: f64, s: f64) -> Option<Window> {
    let at = difference(time, s);
    if !at.is_valid() {
        return None;
    }
    if let Some(&(j, _)) = pre.iter().find(|z| at == I::point(z.1)) {
        return (post != j).then(|| Window {
            time,
            minus: ordered(-1., post, j),
            plus: vec![ordered(1., post, j)],
        });
    }
    let left = pre.iter().rposition(|z| z.1 <= at.lower())?;
    let right = pre.iter().position(|z| z.1 >= at.upper())?;
    let secant = |p: usize, q: usize, sign: f64| -> Option<Row> {
        let (i, a) = pre[p];
        let (j, b) = pre[q];
        if a >= b || post == i || post == j {
            return None;
        }
        let inv = I::point(sign) / (I::point(b) - I::point(a));
        let x = inv * (I::point(b) - at);
        let y = inv * (at - I::point(a));
        (x.is_valid() && y.is_valid()).then_some(Row(vec![(i, x), (j, y), (post, I::point(-sign))]))
    };
    // Chord interpolation is an upper bound on the convex decay.
    // Extrapolation on either side and the next sample are lower bounds.
    // Use normalized coefficients. The three secant widths can differ.
    let minus = secant(left, right, 1.)?;
    let mut plus = vec![ordered(1., post, pre[right].0)];
    if left > 0 {
        plus.extend(secant(left - 1, left, -1.));
    }
    if right + 1 < pre.len() {
        plus.extend(secant(right, right + 1, -1.));
    }
    Some(Window { time, minus, plus })
}

fn offsets(shape: &OdePulseShape) -> Vec<Offset> {
    let pre = &shape.decay;
    let post = &shape.redose;
    let mut keys = vec![];
    for &(_, t) in post {
        for &(_, s) in pre {
            if (t - s).is_finite() {
                keys.push(t - s);
            }
        }
    }
    keys.sort_by(f64::total_cmp);
    keys.dedup();
    let mut out = vec![];
    let mut add = |s: f64| {
        if !s.is_finite() || out.len() >= MAX_OFFSETS {
            return;
        }
        let windows = post
            .iter()
            .filter_map(|&(j, t)| window(pre, j, t, s))
            .collect::<Vec<_>>();
        let x = difference(post[0].1, s);
        let last = pre[pre.len() - 1].1;
        let anchored =
            last == post[0].1 && x.is_valid() && x.lower() >= pre[0].1 && x.upper() <= last;
        if windows.len() >= 2 {
            out.push(Offset { windows, anchored });
        }
    };
    // Every offset is independently valid. A small subset suffices.
    for &s in &keys {
        add(s);
    }
    for n in [2, 4, 8] {
        for j in (1..n).step_by(2) {
            for pair in keys.windows(2) {
                add(pair[0] + (pair[1] - pair[0]) * (j as f64 / n as f64));
            }
        }
    }
    out
}

fn blend(terms: &[(I, &Row)]) -> Option<Row> {
    let mut row: Vec<(usize, I)> = vec![];
    for &(z, part) in terms {
        for &(i, c) in &part.0 {
            if let Some((_, x)) = row.iter_mut().find(|f| f.0 == i) {
                *x = *x + z * c;
            } else {
                row.push((i, z * c));
            }
        }
    }
    row.retain(|a| a.1 != I::ZERO);
    (row.iter().all(|z| z.1.is_valid()) && !row.is_empty()).then_some(Row(row))
}

// Floating-point estimates only rank valid disjunctions. Every selected
// alternative is kept and its transfer verified afresh by shift().
fn numeric(row: &Row, site: &Site) -> (f64, f64) {
    let (mut h, mut v) = (0., 0.);
    for &(k, c) in &row.0 {
        let f = c.midpoint();
        h += site.target[k].y.midpoint() * f;
        v += site.target[k].variance.midpoint() * f * f;
    }
    (h, v.sqrt())
}

struct Estimate<'a> {
    time: f64,
    minus: &'a Row,
    plus: &'a Row,
    low: f64,
    high: f64,
    ls: f64,
    us: f64,
}
impl Window {
    fn estimate(&self, site: &Site, fast: bool) -> Estimate<'_> {
        let mut plus = &self.plus[0];
        let mut upper = numeric(plus, site);
        for row in &self.plus[1..] {
            let z = numeric(row, site);
            if z.0 < upper.0 {
                plus = row;
                upper = z;
            }
        }
        let lower = numeric(&self.minus, site);
        let (minus, plus, a, b) = if fast {
            (&self.minus, plus, lower, upper)
        } else {
            (plus, &self.minus, upper, lower)
        };
        Estimate {
            time: self.time,
            minus,
            plus,
            low: -a.0,
            high: b.0,
            ls: a.1,
            us: b.1,
        }
    }
}

fn chord(ofs: &[Offset], site: &Site, fast: bool, mut priority: f64) -> Option<Vec<Row>> {
    let mut points = vec![];
    let mut best = None;
    for offset in ofs {
        // In the slow regime, if the offset spans the dose then
        // W>=0 initially. A later positive W implies W>=0 throughout.
        let anchored = offset.anchored && !fast;
        points.clear();
        points.extend(offset.windows.iter().map(|w| w.estimate(site, fast)));
        for k in 1..points.len() {
            let z = &points[k];
            if z.low <= priority * z.ls {
                continue;
            }
            for j in 0..k {
                let y = &points[j];
                if y.time >= z.time {
                    continue;
                }
                let edge = z.low / z.ls;
                if anchored {
                    let profit = edge.min(-y.high / y.us);
                    if profit > priority {
                        priority = profit;
                        best = Some(vec![y.plus.clone(), z.minus.clone()]);
                    }
                }
                let price = edge.min((z.low - y.high) / (z.ls + y.us));
                if price <= priority {
                    continue;
                }
                for x in &points[..j] {
                    if y.time <= x.time || (!anchored && x.low <= priority * x.ls) {
                        continue;
                    }
                    let l = z.time - y.time;
                    let h = y.time - x.time;
                    let den = l * x.ls + h * z.ls + (l + h) * y.us;
                    let mut score = price.min((l * (x.low - y.high) + h * (z.low - y.high)) / den);
                    if !anchored {
                        score = score.min(x.low / x.ls);
                    }
                    if score > priority {
                        // W_k<=0 or (if unanchored) W_i<=0 or W_j>=W_k
                        // or W_j above the chord. Interpolation widens
                        // every alternative in the favorable direction.
                        let l = I::point(z.time) - I::point(y.time);
                        let h = I::point(y.time) - I::point(x.time);
                        let mut rows = vec![
                            z.minus.clone(),
                            blend(&[(I::ONE, y.plus), (I::ONE, z.minus)])?,
                            blend(&[(l, x.minus), (l + h, y.plus), (h, z.minus)])?,
                        ];
                        if !anchored {
                            rows.push(x.minus.clone());
                        }
                        priority = score;
                        best = Some(rows);
                    }
                }
            }
        }
    }
    best
}

// If k>=B then z=X' cannot turn from negative to positive. While
// z>=0 it is nonincreasing. While z<=0, z''+p z'>=0, so z' can change
// from negative to positive only. The mean value theorem transfers the
// resulting single trough in z to the ordered nonpositive secants.
fn trough(post: &[(usize, f64)], peak: usize, site: &Site, mut priority: f64) -> Option<Vec<Row>> {
    let mut slopes = vec![];
    for pair in post[peak..].windows(2) {
        let [(a, u), (b, v)] = *pair else {
            unreachable!()
        };
        let inv = (I::point(v) - I::point(u)).reciprocal();
        if !inv.is_valid() {
            continue;
        }
        let row = Row(vec![(a, -inv), (b, inv)]);
        let (x, s) = numeric(&row, site);
        slopes.push((x, s, row));
    }
    let mut best = None;
    for k in 2..slopes.len() {
        let z = &slopes[k];
        for j in 1..k {
            let y = &slopes[j];
            let p = (y.0 - z.0) / (y.1 + z.1);
            if p <= priority {
                continue;
            }
            for x in &slopes[..j] {
                let q = p.min((y.0 - x.0) / (y.1 + x.1));
                if q > priority {
                    priority = q;
                    best = Some((x, y, z));
                }
            }
        }
    }
    let (x, y, z) = best?;
    Some(vec![
        blend(&[(I::ONE, &x.2), (-I::ONE, &y.2)])?,
        blend(&[(I::ONE, &z.2), (-I::ONE, &y.2)])?,
    ])
}

fn stage(shape: &OdePulseShape, valley: usize, peak: usize, fast: bool) -> Option<Vec<Row>> {
    let mut fixed = constraints(shape)?;
    let post = &shape.redose;
    for (i, pair) in post.windows(2).enumerate() {
        let sign = if (valley..peak).contains(&i) { -1. } else { 1. };
        fixed.push(ordered(sign, pair[0].0, pair[1].0));
    }
    if fast {
        // Nonnegative secants can only decrease.
        for trio in post[..=peak].windows(3) {
            let [(i, a), (j, b), (k, c)] = *trio else {
                unreachable!()
            };
            let u = I::point(b) - I::point(a);
            let v = I::point(c) - I::point(b);
            let w = u + v;
            if w.is_valid() {
                fixed.push(Row(vec![(i, -v), (j, w), (k, -u)]));
            }
        }
    }
    Some(fixed)
}

struct Search<'a> {
    shape: &'a OdePulseShape,
    offsets: Vec<Offset>,
    cases: &'a [Vec<Site>],
    advanced: bool,
}

impl Search<'_> {
    fn price(&self, raw: &Site, idx: usize, fast: bool) -> Option<f64> {
        let post = &self.shape.redose;
        let mut squares = if self.advanced {
            quadratic::required(self.shape)
        } else {
            vec![]
        };
        let mut initial = vec![];
        let mut cases = self.cases.iter();
        // Keep exactly the indexing of shape::cases. A collapsed
        // schedule or unsupported size disables only this tightening.
        for v in 0..post.len() {
            for p in v..post.len() {
                if v > 0 && v == p {
                    continue;
                }
                let center = cases.next()?.get(idx)?;
                if !fast || v == 0 {
                    initial.push((center, v, p));
                }
            }
        }
        if cases.next().is_some() {
            return None;
        }
        initial.sort_by(|x, y| x.0.baseline.total_cmp(&y.0.baseline));
        let mut best = f64::INFINITY;
        for (site, v, p) in initial {
            if site.baseline >= best {
                break;
            }
            let mut rows = stage(self.shape, v, p, fast)?;
            let postrows = if fast && self.advanced {
                quadratic::post(self.shape, p)
            } else {
                vec![]
            };
            let center = if fast || self.advanced {
                quadratic::balance(raw, &rows, &squares).or_else(|| shift(raw, &rows))?
            } else {
                site.clone()
            };
            let mut todo = vec![(
                site.baseline.max(center.baseline),
                center,
                Vec::<(Row, bool)>::new(),
            )];
            let mut used = 0usize;
            while !todo.is_empty() {
                let i = todo
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1 .0.total_cmp(&b.1 .0))?
                    .0;
                let (value, at, path) = todo.swap_remove(i);
                if value >= best {
                    break;
                }
                if used >= MAX_SPLITS {
                    best = value;
                    break;
                }
                let slopes = if fast {
                    trough(post, p, &at, 1e-4)
                } else if self.advanced {
                    slow::declining(post, v, p, &at, 1e-4)
                } else {
                    None
                };
                let priority = slopes.as_ref().map_or(1e-4, |c| {
                    c.iter()
                        .map(|r| {
                            let (z, q) = numeric(r, &at);
                            -0.8 * z / q
                        })
                        .fold(f64::INFINITY, f64::min)
                });
                let linear = chord(&self.offsets, &at, fast, priority).or(slopes);
                let priority = linear.as_ref().map_or(1e-4, |c| {
                    c.iter()
                        .map(|r| {
                            let (z, q) = numeric(r, &at);
                            -0.8 * z / q
                        })
                        .fold(f64::INFINITY, f64::min)
                });
                let quad = quadratic::increasing(&postrows, &at, priority);
                let quadratic = quad.is_some();
                let Some(split) = quad.or(linear) else {
                    best = value;
                    break;
                };
                if split
                    .iter()
                    .any(|a| path.iter().any(|(b, q)| *q == quadratic && a == b))
                {
                    best = value;
                    break;
                }
                used += 1;
                let anchor = rows.len();
                let fixed = squares.len();
                for (r, q) in &path {
                    if *q {
                        squares.push(r.clone())
                    } else {
                        rows.push(r.clone())
                    }
                }
                for c in split {
                    if quadratic {
                        squares.push(c.clone());
                    } else {
                        rows.push(c.clone());
                    }
                    let next =
                        quadratic::balance(raw, &rows, &squares).or_else(|| shift(raw, &rows))?;
                    if quadratic {
                        squares.pop();
                    } else {
                        rows.pop();
                    }
                    let mut history = path.clone();
                    history.push((c, quadratic));
                    todo.push((value.max(next.baseline), next, history));
                }
                squares.truncate(fixed);
                rows.truncate(anchor);
            }
        }
        best.is_finite().then_some(best)
    }
}

// Return floors usable by the nearest-patient price. An invalid
// quadratic shift may fall back to the linear shift at that leaf.
// A failed linear fallback aborts this pass, never omitting a branch.
pub(in super::super) fn floors(
    raw: &[Site],
    shape: &OdePulseShape,
    cases: &[Vec<Site>],
) -> Option<Vec<f64>> {
    search(raw, shape, cases, false)
}
pub(in super::super) fn higher(
    raw: &[Site],
    shape: &OdePulseShape,
    cases: &[Vec<Site>],
) -> Option<Vec<f64>> {
    search(raw, shape, cases, true)
}
fn search(
    raw: &[Site],
    shape: &OdePulseShape,
    cases: &[Vec<Site>],
    advanced: bool,
) -> Option<Vec<f64>> {
    if !(2..=24).contains(&shape.decay.len())
        || !(3..=20).contains(&shape.redose.len())
        || raw.first()?.target.len() > 64
    {
        return None;
    }
    for list in [&shape.decay, &shape.redose] {
        if !list.windows(2).all(|p| p[0].1 < p[1].1) {
            return None;
        }
    }
    let search = Search {
        shape,
        offsets: offsets(shape),
        advanced,
        cases,
    };
    raw.iter()
        .enumerate()
        .map(|(i, r)| Some(search.price(r, i, true)?.min(search.price(r, i, false)?)))
        .collect()
}
#[cfg(test)]
mod tests;
