//! Continuous scalar tables. A knot interval carries an order-eight
//! Taylor remainder, not a discrete set of possible rates.
use super::*;
type Series = [I; 9];
const BINS: usize = 512;

fn div(a: Series, b: Series) -> Option<Series> {
    if b[0].lower() <= 0. {
        return None;
    }
    let mut dst = [I::ZERO; 9];
    for j in 0..=8 {
        let mut r = a[j];
        for i in 1..=j {
            r = r - b[i] * dst[j - i];
        }
        dst[j] = valid(r / b[0])?;
    }
    Some(dst)
}

// Each output is compared with the closer of the two anchor shapes.
// Subtract before dividing, so similar curves cancel on the same axis.
fn rows(
    r: &Responses,
    anchors: [usize; 2],
    late: &[bool],
    k: I,
    reverse: bool,
) -> Option<Vec<Series>> {
    let v = (0..r.designs())
        .map(|i| {
            let mut s = r.basis_taylor(i, if reverse { -k } else { k })?;
            if reverse {
                // For b(-k), only odd Taylor coefficients change sign.
                for v in s.iter_mut().skip(1).step_by(2) {
                    *v = -*v;
                }
            }
            Some(s)
        })
        .collect::<Option<Vec<_>>>()?;
    let [a, b] = anchors.map(|i| v[i]);
    let mut dst = vec![a, b, div(a, b)?, div(b, a)?];
    for (i, &y) in v.iter().enumerate() {
        let u = if late[i] { b } else { a };
        if i == anchors[usize::from(late[i])] {
            let mut one = [I::ZERO; 9];
            one[0] = I::ONE;
            dst.extend([one, [I::ZERO; 9], [I::ZERO; 9]]);
            continue;
        }
        let residual = std::array::from_fn(|j| y[j] - u[j]);
        dst.push(div(y, u)?);
        dst.push(div(residual, b)?);
        dst.push(div(residual, a)?);
    }
    Some(dst)
}
#[derive(Clone, Copy, Debug)]
struct Span {
    val: I,
    slope: I,
    second: I,
}
impl Span {
    fn join(self, other: Self) -> Self {
        Self {
            val: self.val.hull(other.val),
            slope: self.slope.hull(other.slope),
            second: self.second.hull(other.second),
        }
    }
}

fn evaluate(t: &Series, x: I) -> Span {
    // Coupled Horner schemes for p, p' and p'' on a single segment.
    // The highest coefficient encloses the appropriate derivative at
    // every intermediate point, separately for each Taylor identity.
    let mut a = t[8];
    let mut b = I::ZERO;
    let mut c = I::ZERO;
    for &v in t[..8].iter().rev() {
        c = c * x + b;
        b = b * x + a;
        a = a * x + v;
    }
    Span {
        val: a,
        slope: b,
        second: p(2.) * c,
    }
}

struct Segment {
    mid: f64,
    coeff: Vec<Series>,
    full: Vec<Span>,
}
pub(super) struct Tables {
    knots: Vec<f64>,
    segments: Vec<Segment>,
    pub late: Vec<bool>,
    pub anchors: [usize; 2],
    pub eta: f64,
    pub raw_range: Vec<I>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Band {
    pub mid: I,
    pub first: I,
    pub val: I,
    pub slope: I,
    pub second: I,
}
impl Band {
    pub const ZERO: Self = Self {
        mid: I::ZERO,
        first: I::ZERO,
        val: I::ZERO,
        slope: I::ZERO,
        second: I::ZERO,
    };
    pub fn inverse(self) -> Option<Self> {
        let v = I::ONE / self.val;
        let m = I::ONE / self.mid;
        Self {
            val: v,
            mid: m,
            first: -self.first * m.square(),
            slope: -self.slope * v.square(),
            second: (p(2.) * v * self.slope.square() - self.second) * v.square(),
        }
        .checked()
    }
    pub fn checked(self) -> Option<Self> {
        valid(self.val)?;
        valid(self.mid)?;
        valid(self.first)?;
        valid(self.slope)?;
        valid(self.second)?;
        Some(self)
    }
    pub fn add_scaled(&mut self, a: I, b: Self) {
        self.mid = self.mid + a * b.mid;
        self.first = self.first + a * b.first;
        self.val = self.val + a * b.val;
        self.slope = self.slope + a * b.slope;
        self.second = self.second + a * b.second;
    }
    pub fn residual(mut self, a: I, h: Self, b: I) -> Self {
        self.add_scaled(-a, h);
        self.mid = self.mid - b;
        self.val = self.val - b;
        self
    }
    pub fn range(self, dx: I) -> Option<I> {
        let second = self.first * dx + p(0.5) * self.second * dx.square();
        let delta = both(second, self.slope * dx)?;
        both(self.val, self.mid + delta)
    }
}
pub(super) struct Curve {
    pub e: Band,
    pub l: Band,
    pub h: Band,
    pub residual: Vec<Band>,
    pub relative: Vec<I>,
}

fn choose(r: &Responses, k: &[f64], reverse: bool) -> Option<([usize; 2], Vec<bool>)> {
    let d = r.designs();
    if !(2..=1024).contains(&d) {
        return None;
    }
    let mut freq = vec![0usize; d];
    for row in r.patients().iter().flatten() {
        freq[row.design] += 1;
    }
    // Weighted two-medoid covering of log shapes. Quality affects
    // work only. Neither swappable anchor is based on assay values.
    let mut logshape = vec![vec![]; d];
    for &x in k.iter().step_by(BINS / 16) {
        for (i, v) in logshape.iter_mut().enumerate() {
            let y = r
                .basis(i, p(if reverse { -x } else { x }))?
                .value
                .midpoint();
            // The samples below only choose coordinates. An underflowed
            // design remains in the physical enclosure and in every score.
            v.push(y.max(f64::MIN_POSITIVE).ln());
        }
    }
    let spread = |a: usize, b: usize| {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (x, y) in logshape[a].iter().zip(&logshape[b]) {
            lo = lo.min(x - y);
            hi = hi.max(x - y);
        }
        hi - lo
    };
    // Do not divide by a representative that varies by more than the
    // reciprocal binary64 precision. The other designs remain in the bound.
    let eligible = logshape
        .iter()
        .map(|v| {
            let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            hi - lo <= -f64::EPSILON.ln() && lo > f64::MIN_POSITIVE.ln()
        })
        .collect::<Vec<_>>();
    let stable = |i: usize| eligible[i];
    let mut a = (0..d)
        .filter(|&i| stable(i))
        .max_by_key(|&i| (freq[i], std::cmp::Reverse(i)))?;
    let mut b = (0..d)
        .filter(|&i| stable(i))
        .max_by(|&i, &j| spread(a, i).total_cmp(&spread(a, j)))?;
    if spread(a, b) < 1e-10 {
        return None;
    }
    let partition = |a, b| {
        (0..d)
            .map(|i| spread(i, b) < spread(i, a))
            .collect::<Vec<_>>()
    };
    for _ in 0..4 {
        let labels = partition(a, b);
        let medoid = |late: bool| {
            let cost = |j| {
                (0..d)
                    .filter(|&i| labels[i] == late && stable(i))
                    .map(|i| freq[i] as f64 * spread(i, j).powi(2))
                    .sum::<f64>()
            };
            (0..d)
                .filter(|&i| labels[i] == late && stable(i))
                .min_by(|&i, &j| cost(i).total_cmp(&cost(j)))
        };
        (a, b) = (medoid(false)?, medoid(true)?);
    }
    let drop = |i: usize| logshape[i][0] - logshape[i][16];
    if drop(a) > drop(b) {
        std::mem::swap(&mut a, &mut b);
    }
    Some(([a, b], partition(a, b)))
}

impl Tables {
    pub fn build(r: &Responses, domain: I, reverse: bool) -> Option<Self> {
        valid(domain)?;
        if width(domain) <= 0. || !rounding_supported() {
            return None;
        }
        let (lo, hi) = (domain.lower(), domain.upper());
        let offset = width(domain) / 32.;
        let mut knots = vec![lo];
        for i in 1..BINS {
            let t = i as f64 / BINS as f64;
            let x = if lo > 0. {
                (lo + offset) * ((hi + offset) / (lo + offset)).powf(t) - offset
            } else {
                lo + width(domain) * t
            };
            if x <= knots[i - 1] || x >= hi || !x.is_finite() {
                return None;
            }
            knots.push(x);
        }
        knots.push(hi);
        let (anchors, late) = choose(r, &knots, reverse)?;
        let segments = (0..BINS)
            .into_par_iter()
            .map(|j| {
                if !rounding_supported() {
                    return None;
                }
                let x = I::new(knots[j], knots[j + 1]);
                let mid = x.midpoint();
                let mut center = rows(r, anchors, &late, p(mid), reverse)?;
                let enclosures = rows(r, anchors, &late, x, reverse)?;
                let mut full = vec![];
                for (i, v) in center.iter_mut().enumerate() {
                    v[8] = enclosures[i][8];
                    let s = evaluate(v, x - p(mid));
                    if !s.val.is_valid() || !s.slope.is_valid() || !s.second.is_valid() {
                        return None;
                    }
                    // Only the two anchors and their ratios are divisors.
                    // An individual late-response term can enclose zero.
                    if i < 4 && s.val.lower() <= 0. {
                        return None;
                    }
                    full.push(s);
                }
                Some(Segment {
                    mid,
                    coeff: center,
                    full,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let mut eta = f64::INFINITY;
        for s in &segments {
            let u = s.full[3]; // F=L/E
            eta = eta.min(valid(-u.slope / u.val)?.lower());
        }
        (eta > 0.).then_some(Self {
            knots,
            segments,
            late,
            anchors,
            eta,
            raw_range: Vec::new(),
        })
    }
    pub fn curve(&self, x: I, fast: bool, cache: &mut Cache) -> Option<Arc<Curve>> {
        let key = (fast, x.lower().to_bits(), x.upper().to_bits());
        if let Some(v) = cache.get(&key) {
            return Some(v.clone());
        }
        valid(x)?;
        if x.lower() < self.knots[0] || x.upper() > self.knots[BINS] {
            return None;
        }
        let left = self
            .knots
            .partition_point(|&v| v <= x.lower())
            .saturating_sub(1)
            .min(BINS - 1);
        let right = self
            .knots
            .partition_point(|&v| v < x.upper())
            .clamp(left + 1, BINS);
        let mid = x.midpoint();
        let idx = self
            .knots
            .partition_point(|&v| v <= mid)
            .saturating_sub(1)
            .clamp(left, right - 1);
        let knot = &self.segments[idx];
        let dx = x - p(mid);
        let get = |j: usize| -> Option<Band> {
            let c = evaluate(&knot.coeff[j], p(mid) - p(knot.mid));
            let seg = &self.segments[left];
            let mut z = if left + 1 == right {
                evaluate(&seg.coeff[j], x - p(seg.mid))
            } else {
                seg.full[j]
            };
            for a in &self.segments[left + 1..right] {
                z = z.join(a.full[j]);
            }
            let slope = both(z.slope, c.slope + z.second * dx)?;
            let mut s = Band {
                mid: c.val,
                first: c.slope,
                val: z.val,
                slope,
                second: z.second,
            };
            s.val = s.range(dx)?;
            s.checked()
        };
        let mut residual = vec![];
        let mut relative = vec![];
        for j in 0..self.late.len() {
            relative.push(get(4 + j * 3)?.val);
            residual.push(get(5 + j * 3 + usize::from(fast))?);
        }
        let v = Arc::new(Curve {
            e: get(0)?,
            l: get(1)?,
            h: get(2 + usize::from(fast))?,
            relative,
            residual,
        });
        // Bound each worker's memory as the number of schedules grows.
        if cache.len() >= (65_536 / self.late.len()).min(4096) {
            cache.clear();
        }
        cache.insert(key, v.clone());
        Some(v)
    }
}
