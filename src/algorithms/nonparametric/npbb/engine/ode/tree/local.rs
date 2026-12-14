//! Enclosures for a fixed calendar in one system of coordinates.
//! The contracted polynomial represents finite displacements only.
//! Its interval constant cannot substitute for an anchor evaluation.
//! A subset solve must carry the other patients' inherited costs with it.
use super::{log_price, price, Cell, Chart, OdePatch, RegionalModel, I};
use pharmsol::regions::{OdeContractedPatch, RegionError};

pub(super) enum Local {
    Full(OdePatch),
    Contracted(OdeContractedPatch),
    Partial(OdePatch, Inherited),
}

pub(super) struct Inherited {
    /// A valid enclosure of each old patient log over this entire cell.
    logs: Vec<I>,
    /// Indices whose old enclosures will be replaced by new integrations.
    pub(super) live: Vec<usize>,
    /// Immutable log reference restricted to those indices.
    pub(super) q: Vec<I>,
    /// Upper bound on the SUM of the omitted price terms.
    charge: f64,
}

impl Inherited {
    pub(super) fn choose(logs: Vec<I>, q: &[I], eps: f64) -> Option<Self> {
        if logs.len() != q.len() || logs.is_empty() || logs.iter().any(|r| !r.is_valid()) {
            return None;
        }
        // Numerical cutoff only. The full omitted contribution is charged
        // outwards, irrespective of how close this heuristic is to its aim.
        let cutoff = (eps / (16. * q.len() as f64)).ln();
        let mut live = vec![];
        let mut cost = vec![];
        for (i, (&l, &r)) in logs.iter().zip(q).enumerate() {
            let upper = l - r;
            if upper.is_valid() && upper.upper() <= cutoff {
                cost.push(I::point(upper.upper().max(-700.)).fast_exp());
            } else {
                live.push(i);
            }
        }
        if live.is_empty() || cost.is_empty() {
            return None;
        }
        let total = super::verify::sum(cost);
        if !total.is_valid() || total.upper() <= 0. {
            return None;
        }
        let q = live.iter().map(|&i| q[i]).collect();
        Some(Self {
            logs,
            live,
            q,
            charge: total.upper(),
        })
    }
    fn join(&self, active: Vec<I>) -> Result<Vec<I>, RegionError> {
        if self.live.len() != active.len() {
            return Err(RegionError::Invalid(
                "inconsistent ODE patient subset".into(),
            ));
        }
        let mut logs = self.logs.clone();
        for (&idx, x) in self.live.iter().zip(active) {
            logs[idx] = x;
        }
        Ok(logs)
    }
    pub(super) fn active_goal(&self, goal: f64) -> f64 {
        let t = I::point(goal).fast_exp() - I::point(self.charge);
        if t.is_valid() && t.lower() > 0. {
            t.ln().lower()
        } else {
            goal
        }
    }
    pub(super) fn restore(&self, cap: f64) -> Option<f64> {
        let v = I::point(cap).fast_exp() + I::point(self.charge);
        let x = v.ln();
        (v.is_valid() && x.is_valid()).then_some(x.upper())
    }
}
impl Local {
    pub fn inherit(&self, cell: &Cell, q: &[I], eps: f64, goal: Option<f64>) -> Option<Inherited> {
        let logs = self.logs(cell).ok()?;
        // Near a fitted point, retain the original absolute cutoff.
        // Away from the supports, estimate how much room is left at the
        // midpoint before the price goal would be reached. This is only
        // a work estimate. Every reused upper is paid at its full value.
        let mut budget = eps;
        if let Some(target) = goal.map(f64::exp).filter(|v| v.is_finite()) {
            let center = cell
                .iter()
                .map(|&(l, h)| {
                    let m = l.midpoint(h);
                    (m, m)
                })
                .collect::<Cell>();
            if let Ok(mid) = self.logs(&center) {
                let price = mid
                    .iter()
                    .zip(q)
                    .map(|(r, s)| (r.upper() - s.midpoint()).exp())
                    .sum::<f64>();
                if price.is_finite() && price < target {
                    // choose() divides the budget by 16 before sharing it.
                    budget = budget.max((16. * 0.04) * (target - price));
                }
            }
        }
        Inherited::choose(logs, q, budget)
    }
    pub fn solve(
        model: &RegionalModel,
        cell: &Cell,
        anchor: &[f64],
        chart: Option<&Chart>,
        contracted: bool,
        inherited: Option<Inherited>,
    ) -> Result<Self, RegionError> {
        if let Some(r) = inherited {
            let p = match chart {
                Some(c) => model.ode_chart_subset(cell, anchor, &c.origin, &c.map, &r.live)?,
                None => model.ode_patch_subset(cell, anchor, &r.live)?,
            };
            return Ok(Self::Partial(p, r));
        }
        match (contracted, chart) {
            (true, Some(c)) => model
                .ode_contracted_chart_patch(cell, anchor, &c.origin, &c.map)
                .map(Self::Contracted),
            (true, None) => model
                .ode_contracted_patch(cell, anchor)
                .map(Self::Contracted),
            (false, Some(c)) => model
                .ode_chart_patch(cell, anchor, &c.origin, &c.map)
                .map(Self::Full),
            (false, None) => model.ode_patch(cell, anchor).map(Self::Full),
        }
    }

    pub fn attempts(&self) -> usize {
        match self {
            Self::Full(p) | Self::Partial(p, _) => p.attempts(),
            Self::Contracted(p) => p.attempts(),
        }
    }
    pub fn reused(&self) -> usize {
        match self {
            Self::Partial(_, r) => r.logs.len() - r.live.len(),
            _ => 0,
        }
    }
    pub fn anchor_logs(&self) -> Result<Vec<I>, RegionError> {
        match self {
            Self::Full(p) => p.anchor_logs(),
            Self::Contracted(p) => p.anchor_logs(),
            Self::Partial(p, r) => r.join(p.anchor_logs()?),
        }
    }

    pub fn logs(&self, cell: &[(f64, f64)]) -> Result<Vec<I>, RegionError> {
        let scores = match self {
            Self::Full(p) | Self::Partial(p, _) => p.scores(cell)?,
            Self::Contracted(p) => p.scores(cell)?,
        };
        let logs = scores.into_iter().map(|s| s.bound).collect();
        match self {
            Self::Partial(_, r) => r.join(logs),
            _ => Ok(logs),
        }
    }

    // A guide to the next split in an existing chart only. The cost
    // estimate is disposable. Each chosen child retains a closed cover.
    pub fn pressures(&self, cell: &Cell, q: &[I]) -> Option<Vec<f64>> {
        let (p, r) = match self {
            Self::Full(p) => (p, q),
            Self::Partial(p, a) => (p, a.q.as_slice()),
            Self::Contracted(_) => return None,
        };
        let scores = p.scores(cell).ok()?;
        let v = p.displacement(cell).ok()?;
        let radius = v
            .iter()
            .map(|x| x.upper() - x.midpoint())
            .collect::<Vec<_>>();
        let peak = scores
            .iter()
            .zip(r)
            .map(|(s, x)| s.bound.upper() - x.lower())
            .fold(f64::NEG_INFINITY, f64::max);
        let mut pressure = vec![0.; v.len()];
        for (s, x) in scores.iter().zip(r) {
            let w = (s.bound.upper() - x.lower() - peak).exp();
            if w <= 1e-8 {
                continue;
            }
            let mut k = 0;
            for i in 0..v.len() {
                let b = s.log.gradient[i];
                pressure[i] += w * radius[i] * (b.upper() - b.lower());
                for j in i..v.len() {
                    let a = s.log.curvature[k];
                    k += 1;
                    let width = w * (a.upper() - a.lower());
                    pressure[i] += width * radius[i] * v[j].magnitude();
                    if j != i {
                        pressure[j] += width * radius[j] * v[i].magnitude();
                    }
                }
            }
        }
        pressure.iter().all(|u| u.is_finite()).then_some(pressure)
    }
    pub fn chart(&self, q: &[I]) -> Option<(Chart, Cell)> {
        match self {
            Self::Full(p) => Chart::from_patch(p, q),
            _ => None,
        }
    }

    pub fn cap(&self, cell: &Cell, q: &[I], goal: f64, chart: Option<&Chart>) -> Option<f64> {
        let p = match self {
            Self::Contracted(p) => p,
            Self::Full(p) => return super::cap(p, cell, q, goal, chart),
            Self::Partial(p, r) => {
                // Never apply joint restrictions from the full patient
                // vector to the shortened one. Add the entire charge back.
                let v = super::cap(p, cell, &r.q, r.active_goal(goal), chart)?;
                return r.restore(v);
            }
        };
        let scores = p.scores(cell).ok()?;
        let v = p.displacement(cell).ok()?;
        let target = I::point(goal).fast_exp().lower();
        let slabs = chart
            .map(|c| {
                c.slabs(
                    &p.anchor().iter().map(|&x| I::point(x)).collect::<Vec<_>>(),
                    &v,
                )
            })
            .unwrap_or_default();
        let logs = scores.iter().map(|s| s.bound);
        price::bounded(&scores, q, &v, target, None, &slabs)
            .and_then(|u| {
                let l = I::point(u).ln();
                (u.is_normal() && l.is_valid()).then_some(l.upper())
            })
            .or_else(|| log_price(logs, q).map(I::upper))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn omitted_terms_survive_multiple_generations() {
        let q = vec![I::ZERO; 4];
        let first = vec![
            I::new(-2000., -1800.),
            I::ONE,
            I::new(-25., -20.),
            I::new(-50., 0.),
        ];
        let a = Inherited::choose(first.clone(), &q, 1e-3).unwrap();
        assert_eq!(a.live, vec![1, 3]);
        let next = a.join(vec![I::ONE, I::new(-45., -30.)]).unwrap();
        let b = Inherited::choose(next.clone(), &q, 1e-3).unwrap();
        assert_eq!(b.live, vec![1]);
        assert!(b.charge > a.charge);
        assert!(b.charge >= (-20f64).exp() + (-30f64).exp());
        assert_eq!(b.join(vec![I::ONE]).unwrap(), next);
        assert!(b.restore(1.).unwrap() >= (1f64.exp() + (-20f64).exp() + (-30f64).exp()).ln());
        assert!(b.join(vec![]).is_err());
        assert!(Inherited::choose(first, &q[1..], 1.).is_none());
    }
}
