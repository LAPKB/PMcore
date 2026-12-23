//! Likelihood bounds from shared exact responses under repeated designs.
//! Fix one site. Pick the patient with least normalized loss in the class.
//! For every other patient, simultaneous fit is limited by the distance
//! between the two data vectors. The nearest index can change from site
//! to site. Integration over all sites preserves a linear price inequality.
use super::{verify, RegionalModel, I};
use anyhow::{ensure, Result};
#[cfg(test)]
mod controls;
mod shape;
use pharmsol::{
    regions::{rounding_supported, OdeDesignReading},
    Censor,
};

const LAMBDAS: [f64; 12] = [
    0.03125, 0.0625, 0.125, 0.25, 0.5, 1., 2., 4., 8., 16., 64., 256.,
];
const SIZE_LIMIT: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct RepeatedBound {
    /// Upper bound on total LL for any law on well-defined trajectories.
    pub upper: f64,
    pub assay_upper: f64,
    /// Lower bound on the loss from the assay ceiling.
    pub loss: f64,
    /// Number of groups containing at least two subjects.
    pub groups: usize,
    pub largest_group: usize,
    pub paired_subjects: usize,
    /// Number of chunks for which the order restrictions strengthened
    /// the unconditional upper. The raw comparison is always retained.
    pub shaped: usize,
    pub unresolved_chunks: usize,
    pub shape_cases: usize,
    pub raw_loss: f64,
    pub rows: usize,
}

#[derive(Clone, Copy)]
struct Target {
    y: I,
    variance: I,
    censor: Censor,
}
impl Target {
    fn new(r: &OdeDesignReading) -> Option<Self> {
        let variance = r.inv_sd.square().reciprocal();
        (variance.is_valid() && variance.lower() > 0. && r.observed.is_finite()).then_some(Self {
            y: I::point(r.observed),
            variance,
            censor: r.censor,
        })
    }
    // A censored observation contains the entire favorable half-line.
    fn gap(self, other: Self) -> Option<I> {
        let greater = |a: Self, b: Self| {
            if a.censor == Censor::BLOQ || b.censor == Censor::ALOQ {
                return Some(0.);
            }
            let d = a.y - b.y;
            d.is_valid().then_some(d.lower().max(0.))
        };
        Some(I::point(greater(self, other)?.max(greater(other, self)?)))
    }
}

#[derive(Clone)]
struct Site {
    baseline: f64,
    target: Vec<Target>,
}
impl Site {
    fn raw(r: &[OdeDesignReading]) -> Option<Self> {
        Some(Self {
            baseline: 0.,
            target: r.iter().map(Target::new).collect::<Option<_>>()?,
        })
    }
}

type Floors = [f64; LAMBDAS.len()];

fn joint(a: &Site, b: &Site) -> Option<Floors> {
    let mut bound = [I::ZERO; LAMBDAS.len()];
    for (x, y) in a.target.iter().zip(&b.target) {
        let gap = x.gap(*y)?;
        if gap == I::ZERO {
            continue;
        }
        let v = I::point(0.5) * gap.square();
        for (z, l) in bound.iter_mut().zip(LAMBDAS) {
            let t = I::point(l);
            *z = *z + t * v / (x.variance + t * y.variance);
        }
    }
    let mut result = [0.; LAMBDAS.len()];
    for ((value, x), l) in result.iter_mut().zip(bound).zip(LAMBDAS) {
        let cost = x + I::point(l) * I::point(a.baseline) + I::point(b.baseline);
        if !cost.is_valid() {
            return None;
        }
        *value = cost.lower().max(0.);
    }
    Some(result)
}

fn cap(loss: f64) -> f64 {
    if loss >= 36. {
        // e^-36 < 2^-50. Keep positive mass even for severe underflow.
        f64::from_bits((1023 - 50) << 52)
    } else if loss > 0. {
        I::point(-loss).exp().upper().min(1.)
    } else {
        1.
    }
}

// Joint case costs are independent of the chosen patient floors.
// Store the ordered pair table once per chunk (at most 6 MiB).
fn joint_costs(cases: &[Vec<Site>]) -> Option<Vec<Vec<Floors>>> {
    let n = cases.first()?.len();
    if n > SIZE_LIMIT || cases.iter().any(|r| r.len() != n) {
        return None;
    }
    let mut table = vec![vec![[f64::INFINITY; LAMBDAS.len()]; n]; n];
    for case in cases {
        for (i, row) in table.iter_mut().enumerate() {
            for (j, pair) in row.iter_mut().enumerate() {
                if i == j {
                    *pair = [0.; LAMBDAS.len()];
                    continue;
                }
                let bounds = joint(&case[i], &case[j])?;
                for (u, z) in pair.iter_mut().zip(bounds) {
                    *u = u.min(z);
                }
            }
        }
    }
    Some(table)
}

// Subtract both unconditional baselines once. Every site uses the
// SAME original shape case for the two members of a pair.
fn price_rows(table: &[Vec<Floors>], base: &[f64]) -> Option<Vec<Vec<f64>>> {
    let n = base.len();
    let mut rows = Vec::new();
    let last = (n as f64).ln().ceil() + 3.;
    for (i, stored) in table.iter().enumerate() {
        let mut floors = stored.clone();
        for (j, g) in floors.iter_mut().enumerate() {
            if i == j {
                continue;
            }
            for (v, l) in g.iter_mut().zip(LAMBDAS) {
                let shift = I::point(*v) - I::point(l) * I::point(base[i]) - I::point(base[j]);
                if !shift.is_valid() {
                    return None;
                }
                *v = shift.lower().max(0.);
            }
        }
        let mut lo = 0.;
        while lo < last {
            let hi = (lo + 0.125_f64).min(last);
            let mut row = Vec::with_capacity(n);
            for g in &floors {
                let mut lower = lo;
                for (&c, l) in g.iter().zip(LAMBDAS) {
                    let other = I::point(c) - I::point(l) * I::point(hi);
                    if !other.is_valid() {
                        return None;
                    }
                    lower = lower.max(other.lower());
                }
                row.push(cap(lower));
            }
            rows.push(row);
            lo = hi;
        }
    }
    rows.push(vec![cap(last); n]);
    Some(rows)
}

fn directed(rows: &[Vec<f64>], weights: &[f64]) -> Option<f64> {
    if weights.iter().any(|&x| !x.is_finite() || x <= 0.) {
        return None;
    }
    let n = I::point(weights.len() as f64);
    let mut peak = 0_f64;
    for row in rows {
        let value = verify::sum(
            row.iter()
                .zip(weights)
                .map(|(&x, &t)| I::point(x) * I::point(t))
                .collect(),
        );
        if !value.is_valid() {
            return None;
        }
        peak = peak.max(value.upper());
    }
    let change = verify::sum(weights.iter().map(|&x| I::point(x).ln()).collect())
        - n * (I::point(peak) / n).ln();
    change.is_valid().then_some(change.lower().max(0.))
}

// A short approximate weight correction suggests an improved positive
// price vector for less separated groups. Reverify against every row.
fn entropy(rows: &[Vec<f64>], n: usize) -> Option<f64> {
    let mut prices = vec![1.; n];
    let mut best = directed(rows, &prices)?;
    if (n as f64) * (n as f64).ln() - best < 1e-5 {
        return Some(best);
    }
    let mut mass = vec![1. / rows.len() as f64; rows.len()];
    for _ in 0..96 {
        prices.fill(0.);
        for (r, &w) in rows.iter().zip(&mass) {
            for (p, &x) in prices.iter_mut().zip(r) {
                *p += w * x;
            }
        }
        for p in &mut prices {
            *p = 1. / (*p * (n as f64));
        }
        let mut peak = 0_f64;
        for (w, r) in mass.iter_mut().zip(rows) {
            let factor = r.iter().zip(&prices).map(|(x, t)| x * t).sum::<f64>();
            peak = peak.max(factor);
            *w *= factor;
        }
        if peak <= 1. + 1e-9 {
            break;
        }
    }
    if let Some(alternative) = directed(rows, &prices) {
        best = best.max(alternative);
    }
    Some(best)
}

fn original_floors(cases: &[Vec<Site>]) -> Vec<f64> {
    (0..cases[0].len())
        .map(|i| {
            cases
                .iter()
                .map(|r| r[i].baseline)
                .fold(f64::INFINITY, f64::min)
        })
        .collect()
}
fn block(cases: &[Vec<Site>]) -> Option<(f64, usize)> {
    block_with(&joint_costs(cases)?, original_floors(cases))
}

// The baseline may be supplied by any independently proved method.
fn block_with(table: &[Vec<Floors>], base: Vec<f64>) -> Option<(f64, usize)> {
    let n = base.len();
    if n != table.len() || base.iter().any(|&v| v < 0. || !v.is_finite()) {
        return None;
    }
    let rows = price_rows(table, &base)?;
    let improvement = entropy(&rows, n)?;
    let total = verify::sum(base.into_iter().map(I::point).collect()) + I::point(improvement);
    total
        .is_valid()
        .then_some((total.lower().max(0.), rows.len()))
}

/// Use the fact that identical calendars imply identical predictions
/// at every common support point, allowing the law itself to vary freely.
/// Returns None if no exact repeated design is available.
pub fn bound_ode_repeated(model: &RegionalModel) -> Result<Option<RepeatedBound>> {
    repeated(model, None)
}

/// Intersect the unconditional comparison with shape restrictions
/// derived from the supplied model on the complete parameter box.
pub fn bound_ode_repeated_on(
    model: &RegionalModel,
    domain: &[(f64, f64)],
) -> Result<Option<RepeatedBound>> {
    ensure!(
        domain.len() == model.parameters().len()
            && domain
                .iter()
                .all(|&(a, b)| a.is_finite() && b.is_finite() && a <= b),
        "invalid repeated-design domain"
    );
    repeated(model, Some(domain))
}

fn repeated(model: &RegionalModel, domain: Option<&[(f64, f64)]>) -> Result<Option<RepeatedBound>> {
    ensure!(rounding_supported(), "unsupported arithmetic");
    let Some(data) = model.ode_repeated_design() else {
        return Ok(None);
    };
    let ceiling = verify::sum(data.rows.iter().flatten().map(|z| z.log_peak).collect());
    ensure!(ceiling.is_valid(), "invalid assay peak");
    let mut stats = RepeatedBound {
        upper: ceiling.upper(),
        assay_upper: ceiling.upper(),
        loss: 0.,
        groups: 0,
        largest_group: 0,
        paired_subjects: 0,
        rows: 0,
        shaped: 0,
        unresolved_chunks: 0,
        shape_cases: 0,
        raw_loss: 0.,
    };
    let mut loss = I::ZERO;
    let mut basic = I::ZERO;
    for group in &data.classes {
        if group.len() < 2 {
            continue;
        }
        stats.groups += 1;
        stats.largest_group = stats.largest_group.max(group.len());
        stats.paired_subjects += group.len();
        // Splitting a large group permits independent laws between chunks.
        for members in group.chunks(SIZE_LIMIT) {
            if members.len() < 2 {
                continue;
            }
            let n = data.rows[members[0]].len();
            let raw = members
                .iter()
                .map(|&i| {
                    let r = &data.rows[i];
                    (r.len() == n).then_some(())?;
                    Site::raw(r)
                })
                .collect::<Option<Vec<_>>>();
            // A numerically invalid chunk contributes the trivial assay
            // ceiling. Never drop an individual class member or price row.
            let Some((raw, (mut value, count))) = raw.and_then(|r| {
                let b = block(std::slice::from_ref(&r))?;
                Some((r, b))
            }) else {
                stats.unresolved_chunks += 1;
                continue;
            };
            stats.rows += count;
            basic = basic + I::point(value);
            if let Some(bounds) = domain {
                if let Some(schedule) = model.ode_pulse_shape(members[0], bounds)? {
                    if let Some(cases) = shape::cases(&raw, &schedule) {
                        stats.shape_cases += cases.len();
                        let original = value;
                        if let Some(table) = joint_costs(&cases) {
                            let mut price = |b| {
                                if let Some((stronger, _)) = block_with(&table, b) {
                                    value = value.max(stronger);
                                }
                            };
                            price(original_floors(&cases));
                            if let Some(b) = shape::cross::floors(&raw, &schedule, &cases) {
                                price(b);
                            }
                            if let Some(b) = shape::cross::higher(&raw, &schedule, &cases) {
                                price(b);
                            }
                        }
                        if value > original {
                            stats.shaped += 1;
                        }
                    }
                }
            }
            loss = loss + I::point(value);
        }
    }
    let upper = ceiling - loss;
    ensure!(
        upper.is_valid() && loss.is_valid(),
        "invalid total repeated-design bound"
    );
    stats.raw_loss = basic.lower().max(0.);
    stats.loss = loss.lower().max(0.);
    stats.upper = upper.upper().min(ceiling.upper());
    Ok(Some(stats))
}
