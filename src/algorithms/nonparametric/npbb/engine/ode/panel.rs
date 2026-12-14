//! Directed replay of a single law in the original patient and support order.
use super::{
    verify, Atom, Law, OdeOptions, OdeStop, Population, RegionalModel, SiteReplay, Theta, Weights,
    I,
};
use anyhow::{ensure, Context, Result};
use pharmsol::regions::{rounding_supported, RegionError};
use rayon::prelude::*;
use std::collections::BTreeMap;

// Distinguish the raw cover stop from a law-specific certification decision.
pub(super) fn decision(
    upper: Option<f64>,
    lower: f64,
    tolerance: f64,
    reason: &OdeStop,
) -> Result<(Option<f64>, OdeStop)> {
    let gap = upper
        .map(|u| verify::gap(u, lower).context("inconsistent ODE upper and feasible lower"))
        .transpose()?;
    Ok((
        gap,
        if gap.is_some_and(|g| g <= tolerance) {
            OdeStop::Certified
        } else {
            reason.clone()
        },
    ))
}

pub(super) struct Batch {
    law: Law,
    pub(super) atoms: Vec<Atom>,
}

/// Preserve each positive entry and its original mass. Only numerical
/// evaluation of a location is shared. Insertion order is deterministic.
pub(super) fn index_law(
    t: &Theta,
    w: &Weights,
    points: &mut Vec<Vec<f64>>,
    keys: &mut BTreeMap<Vec<u64>, usize>,
) -> Result<Vec<(usize, f64)>> {
    ensure!(
        t.nspp() == w.len()
            && w.iter().all(|z| z.is_finite() && z >= 0.)
            && w.iter().any(|z| z > 0.),
        "invalid ODE weights"
    );
    let mut rows = vec![];
    for (row, mass) in t.matrix().row_iter().zip(w.iter()).filter(|(_, w)| *w > 0.) {
        let key = row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let j = *keys.entry(key).or_insert_with(|| {
            points.push(row.iter().copied().collect::<Vec<_>>());
            points.len() - 1
        });
        rows.push((j, mass));
    }
    Ok(rows)
}

pub(super) fn replay(model: &RegionalModel, t: &Theta, w: &Weights) -> Result<Batch> {
    let mut keys = BTreeMap::new();
    let mut points = Vec::new();
    let rows = index_law(t, w, &mut points, &mut keys)?;
    let evaluate = |x: &Vec<f64>| {
        if !rounding_supported() {
            return Err(RegionError::Invalid(
                "invalid arithmetic on ODE replay worker".into(),
            ));
        }
        model.ode_values(x)
    };
    let patient = if points.len() > 1 && rayon::current_num_threads() > 1 {
        points.par_iter().map(evaluate).collect::<Vec<_>>()
    } else {
        points.iter().map(evaluate).collect()
    };
    ensure!(
        patient.len() == points.len(),
        "missing ODE site evaluations"
    );
    // A hard error anywhere must survive an earlier unresolved site.
    // In particular a misconfigured Rayon worker must not be hidden
    // by falling back to an older law.
    let mut missing = None;
    let attempted = points.len();
    let mut atoms = Vec::with_capacity(points.len());
    let mut widths = Vec::with_capacity(points.len());
    let mut steps = 0usize;
    for (point, res) in points.into_iter().zip(patient) {
        let (values, n) = match res {
            Ok(pair) => pair,
            Err(e @ RegionError::Unresolved(_)) => {
                missing.get_or_insert(e);
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        ensure!(
            values.len() == model.subject_count(),
            "missing ODE patient evaluations"
        );
        steps = steps.checked_add(n).context("ODE step count overflow")?;
        let mut ll = Vec::with_capacity(values.len());
        let mut error = Vec::with_capacity(values.len());
        for &v in &values {
            let m = v.midpoint();
            ll.push(m);
            error.push((v - I::point(m)).magnitude());
        }
        widths.push(error);
        atoms.push(Atom { point, ll });
    }
    if let Some(e) = missing {
        return Err(e).context(SiteReplay { sites: attempted });
    }
    let columns = rows
        .iter()
        .map(|&(j, weight)| verify::Column {
            ll: &atoms[j].ll,
            error: &widths[j],
            weight,
        })
        .collect::<Vec<_>>();
    let marginal = verify::marginals(&columns).context("could not normalize ODE population")?;
    let marginals = marginal.iter().map(|x| x.midpoint()).collect();
    let total = verify::sum(marginal);
    ensure!(total.is_valid(), "invalid likelihood sum");
    Ok(Batch {
        law: Law {
            ll: (total.lower(), total.upper()),
            marginals,
            sites: atoms.len(),
            steps,
        },
        atoms,
    })
}

impl Batch {
    pub(super) fn reference(&self) -> &Law {
        &self.law
    }

    // A numerical weight correction can only propose an improved dual.
    // The verified likelihood uses the supplied sites and masses throughout.
    pub(super) fn select(&self, t: &Theta, options: OdeOptions) -> Vec<f64> {
        let q = self.reference().marginals.clone();
        if options.max_boxes == 0 {
            return q;
        }
        let merit = |q: &[f64]| {
            let n = q.len() as f64;
            q.iter().sum::<f64>()
                + n * self
                    .atoms
                    .iter()
                    .map(|a| {
                        super::super::kernel::log_sum(a.ll.iter().zip(q).map(|(&l, &s)| l - s))
                            - n.ln()
                    })
                    .fold(f64::NEG_INFINITY, f64::max)
        };
        if let Ok(p) = Population::empty(t.clone()).correct(self.atoms.clone()) {
            if merit(&p.q) < merit(&q) {
                return p.q;
            }
        }
        q
    }
}
