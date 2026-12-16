//! Bound a full-patient price. Derivatives are added over the entire
//! cohort before maximizing the common signed linear functional.
use super::*;
mod gaussian;
mod gradient;
mod linear;
mod readout;
use chart::Domain;
use elementary::{exp, ln};
use projected::{Affine, Upper};
use taylor::Band;

pub(super) struct Patient {
    pub log_scale: bool,
    pub log_factor: I,
    pub rows: Vec<Record>,
}
pub(super) struct Record {
    pub design: usize,
    pub observed: I,
    pub precision: I,
}
#[derive(Default, Debug, Clone, Copy)]
pub(super) struct Count {
    pub empty: usize,
    pub separate: usize,
    pub shared: usize,
    pub projected: usize,
    pub joined: usize,
    pub constrained: usize,
    pub physical: usize,
    pub nonstationary: usize,
    pub stationary_bound: usize,
    pub splits: [usize; 7],
}

#[derive(Clone, Copy)]
struct Readout {
    range: I,
    center: I,
    prediction: I,
    prediction0: I,
    grad: I,
    gradient_box: I,
    common: [I; 3],
    residual: [Band; 3],
    energy: f64,
    change: [f64; 6],
    share_change: f64,
    planar: Affine,
    second: I,
}

struct Cancel {
    lambda: I,
    mu: I,
    gamma: I,
    parts: [I; 3],
    leading: I,
    residual: [Band; 3],
}

#[derive(Clone, Copy)]
struct Term {
    value: I,
    raw: I,
    dual: I,
    radial: I,
    quadratic: Upper,
}
impl Term {
    const ZERO: Self = Self {
        value: I::ZERO,
        raw: I::ZERO,
        dual: I::ZERO,
        radial: I::ZERO,
        quadratic: Upper::ZERO,
    };
}
struct Linear {
    first: [I; 2],
    field: [Band; 3],
}
/// The first price bounds all points in the contracted cell. The
/// decision can additionally use conditions on global maximizers.
pub(super) struct Step {
    pub upper: f64,
    pub decision: Decision,
}

// Hot path: keep the child state on the stack, including in a
// depth-first visit which allocates no new packet per branch.
#[allow(clippy::large_enum_variant)]
pub(super) enum Decision {
    /// Record this cap, even if it is only valid at stationary points.
    Bounded(f64),
    /// No possible global maximizer.
    Excluded,
    Branch(usize, chart::State),
}
impl Step {
    fn bounded(upper: f64) -> Self {
        Self {
            upper,
            decision: Decision::Bounded(upper),
        }
    }
    fn excluded(upper: f64) -> Self {
        Self {
            upper,
            decision: Decision::Excluded,
        }
    }
}
impl Problem {
    fn candidates(&self, d: &Domain, rows: &[Readout]) -> Option<chart::State> {
        // Project the same unknown gradient onto the anchor basis
        // before taking interval ranges across the cohort.
        let mut common = [I::ZERO; 3];
        let mut r = [Band::ZERO; 3];
        for u in rows {
            for j in 0..3 {
                common[j] = common[j] + u.gradient_box * u.common[j];
                r[j].add_scaled(u.gradient_box, u.residual[j]);
            }
        }
        let mut v = [I::ZERO; 3];
        let mut g = [I::ZERO; 3];
        for j in 0..3 {
            let k = d.state[3 + j];
            let dx = k - p(k.midpoint());
            // If optional tightening is unavailable, use the direct
            // interval. Invalid arithmetic in a filter cannot prune.
            v[j] = r[j].range(dx).unwrap_or(r[j].val);
            g[j] = both(r[j].slope, r[j].first + r[j].second * dx).unwrap_or(r[j].slope);
        }
        stationary::project(&self.chart, d, common, v, g)
    }
    pub fn price(&self, d: &Domain, goal: f64, work: &mut Count) -> Option<Step> {
        let mut rows = d.readouts(&self.table, self.patients.first()?.log_scale)?;
        if rows.is_empty() {
            work.empty += 1;
            return Some(Step::bounded(0.));
        }
        let mut term = Term::ZERO;
        for person in &self.patients {
            person.add(&mut rows, &mut term)?;
        }
        let mut best = valid(term.raw)?.upper();
        if best <= goal {
            work.separate += 1;
            return Some(Step::bounded(best));
        }
        let linear = Linear::build(d, &self.table, &rows)?;
        let (price, ab, impact) = linear.response_support(d)?;
        let basic = valid(term.value + term.dual)?;
        let mut intercept = valid(basic + term.radial)?;
        best = best.min(valid(intercept + price)?.upper());
        if best <= goal {
            work.shared += 1;
            return Some(Step::bounded(best));
        }
        let mut prepared = None;
        if !term.quadratic.disabled {
            for a in &rows {
                term.quadratic.update(a.second, &a.planar);
            }
            if let Some(q) = term.quadratic.limit() {
                intercept = valid(basic + p(term.radial.upper().min(q.upper())))?;
                best = best.min(valid(intercept + price)?.upper());
                if best <= goal {
                    work.projected += 1;
                    return Some(Step::bounded(best));
                }
            }
            if let Some(joint) = linear.joined(d, term.quadratic) {
                if let Some(value) = joint.limit() {
                    best = best.min(valid(basic + value)?.upper());
                    if best <= goal {
                        work.joined += 1;
                        return Some(Step::bounded(best));
                    }
                }
                if let Some(cuts) = d.constraints(&d.state) {
                    prepared = Some((joint, cuts));
                }
                if let Some(value) = prepared
                    .as_ref()
                    .and_then(|(joint, cuts)| joint.constrained(cuts))
                {
                    best = best.min(valid(basic + value)?.upper());
                    if best <= goal {
                        work.constrained += 1;
                        return Some(Step::bounded(best));
                    }
                }
            }
        }
        for y in [[I::ZERO; 2], ab] {
            let v = linear.physical(d, [d.state[10], d.state[11]], y)?;
            best = best.min(valid(intercept + v)?.upper());
            if best <= goal {
                work.physical += 1;
                return Some(Step::bounded(best));
            }
        }
        let Some(mut next) = self.candidates(d, &rows) else {
            work.nonstationary += 1;
            return Some(Step::excluded(best));
        };
        let mut narrowed = next;
        if d.state[7..] != narrowed[7..] {
            if let Some((_, cuts)) = &mut prepared {
                if let Some(fresh) = d.constraints(&narrowed) {
                    *cuts = fresh;
                }
            }
        }
        let contact = prepared.map(|(joint, cuts)| (joint, cuts, basic, goal));
        match gradient::intersect(self, d, &rows, &linear, &term, &mut narrowed, contact) {
            Some(gradient::Contact::Excluded) => {
                work.nonstationary += 1;
                return Some(Step::excluded(best));
            }
            Some(gradient::Contact::Retain) => next = narrowed,
            Some(gradient::Contact::Bounded(cap)) => {
                work.stationary_bound += 1;
                return Some(Step {
                    upper: best,
                    decision: Decision::Bounded(cap),
                });
            }
            None => {}
        }
        let mut scores = [0.; 6];
        for row in &rows {
            for (g, b) in scores.iter_mut().zip(row.change) {
                *g += row.energy * b * b;
            }
        }
        let mut axis = None;
        let mut top = -1.;
        for j in 0..6 {
            let x = next[j];
            // The first two directions are affine in raw anchor
            // values. The quadratic already optimizes both jointly.
            // Discount them when choosing the next bisection.
            let priority = if j < 2 { 0.25 } else { 1. };
            let s = priority * (scores[j] * width(x).powi(2) + 4.0 * impact[j]);
            if x.midpoint() > x.lower() && x.midpoint() < x.upper() && s > top {
                axis = Some(j);
                top = s;
            }
        }
        let u = d.share;
        if u.lower() < u.midpoint()
            && u.midpoint() < u.upper()
            && (axis.is_none() || top <= 0. || width(d.state[2]) < 1e-8)
        {
            let sensitivity = rows
                .iter()
                .map(|r| r.energy * r.share_change * r.share_change)
                .sum::<f64>()
                * width(u).powi(2);
            if axis.is_none() || sensitivity > top {
                axis = Some(6);
            }
        }
        Some(Step {
            upper: best,
            decision: Decision::Branch(axis.unwrap_or(usize::MAX), next),
        })
    }
}
