//! Directed replay of one fixed population. Integrate duplicate locations
//! once, preserving input order and masses in the marginal likelihood.
use super::{verify, Atom, Law, OdeOptions, OdeStop, RegionalModel, SiteReplay, Theta, Weights, I};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Combine a verified bound with a raw cover stop, never a previous law's
/// certification decision. A new success requires its own finite gap.
pub fn decision(
    upper: Option<f64>,
    lower: f64,
    tolerance: f64,
    reason: &OdeStop,
) -> Result<(Option<f64>, OdeStop)> {
    ensure!(
        *reason != OdeStop::Certified && tolerance > 0. && tolerance.is_finite(),
        "invalid ODE cover stop or tolerance"
    );
    let gap = upper
        .map(|u| verify::gap(u, lower).context("inconsistent ODE upper and feasible lower"))
        .transpose()?;
    Ok((gap, classify(gap, tolerance, reason)))
}

pub fn classify(gap: Option<f64>, tolerance: f64, reason: &OdeStop) -> OdeStop {
    if gap.is_some_and(|g| g <= tolerance) {
        OdeStop::Certified
    } else {
        reason.clone()
    }
}

pub struct Batch {
    law: Law,
    #[cfg(feature = "experimental")]
    pub(super) replay_key: [u8; 32],
    pub atoms: Vec<Atom>,
}

pub fn replay(model: &RegionalModel, t: &Theta, w: &Weights) -> Result<Batch> {
    Batch::integrate(model, t, w, None, None)
}

/// Preserve each positive entry and its original mass. Only numerical
/// evaluation of a location is shared. Insertion order is deterministic.
pub fn index_law(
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

// One fit, one preceding batch of original unrefined point enclosures.
// Recompute the weighted scores and all verification decisions.
type SavedPoint = (Vec<u64>, super::enclosed::Point);
#[derive(Default, Clone)]
pub struct LastReplay {
    problem: [u8; 32],
    rows: std::sync::Arc<[SavedPoint]>,
}

impl LastReplay {
    // Limit stored coordinates, columns and row headers together to 4 MiB.
    fn fits(sites: usize, dimensions: usize, patients: usize) -> bool {
        let row = std::mem::size_of::<SavedPoint>()
            .saturating_add(dimensions.saturating_mul(std::mem::size_of::<u64>()))
            .saturating_add(patients.saturating_mul(std::mem::size_of::<I>()));
        sites.saturating_mul(row) <= 4 << 20
    }

    #[cfg(feature = "experimental")]
    pub fn score(
        &mut self,
        model: &RegionalModel,
        t: &Theta,
        w: &Weights,
        raw: Option<&mut Vec<Vec<I>>>,
        counts: (&mut usize, &mut usize),
    ) -> Result<Batch> {
        Batch::integrate(model, t, w, raw, Some((self, counts)))
    }
}

#[test]
fn replay_storage_counts_coordinates_and_headers() {
    assert!(LastReplay::fits(60, 10, 1000));
    assert!(!LastReplay::fits(1, 1 << 20, 1));
    assert!(!LastReplay::fits(1, 1, 1 << 20));
    assert!(!LastReplay::fits(1 << 17, 1, 1));
    assert!(!LastReplay::fits(usize::MAX, usize::MAX, usize::MAX));
}

impl Batch {
    fn integrate(
        model: &RegionalModel,
        t: &Theta,
        w: &Weights,
        mut raw: Option<&mut Vec<Vec<I>>>,
        previous: Option<(&mut LastReplay, (&mut usize, &mut usize))>,
    ) -> Result<Self> {
        let mut keys = BTreeMap::new();
        let mut points = Vec::new();
        let rows = index_law(t, w, &mut points, &mut keys)?;
        use crate::regions::{rounding_supported, RegionError};
        // index_law already keyed all distinct positive sites by coordinate bits.
        let mut saved = Vec::new();
        if let Some((old, _)) = previous
            .as_ref()
            .filter(|(p, _)| p.problem == model.replay_fingerprint())
        {
            saved.resize(points.len(), None);
            for (key, point) in old.rows.iter() {
                if let Some(&i) = keys.get(key) {
                    saved[i] = Some(point);
                }
            }
        }
        let evaluate = |(i, x): (usize, &Vec<f64>)| {
            if !rounding_supported() {
                return Err(RegionError::Invalid(
                    "invalid arithmetic on ODE replay worker".into(),
                ));
            }
            if let Some(&Some(point)) = saved.get(i) {
                return Ok(point.clone());
            }
            super::enclosed::replay(model, x)
        };
        let patient = if points.len() > 1 && rayon::current_num_threads() > 1 {
            points
                .par_iter()
                .enumerate()
                .map(evaluate)
                .collect::<Vec<_>>()
        } else {
            points.iter().enumerate().map(evaluate).collect()
        };
        ensure!(
            patient.len() == points.len(),
            "missing ODE site evaluations"
        );
        // All distinct sites were visited, even if another site failed.
        // Retain only successful batches, before any selective refinement.
        let hits = saved.iter().flatten().count();
        if let Some((prior, (sites, reuses))) = previous {
            *sites += points.len() - hits;
            *reuses += hits;
            *prior = LastReplay::default();
            if LastReplay::fits(points.len(), points[0].len(), model.subject_count()) {
                let rows = keys
                    .iter()
                    .map(|(key, &i)| Some((key.clone(), patient[i].as_ref().ok()?.clone())));
                if let Some(all) = rows.collect::<Option<_>>() {
                    prior.rows = all;
                    prior.problem = model.replay_fingerprint();
                }
            }
        }
        // A hard error anywhere must survive an earlier unresolved site.
        // In particular a misconfigured Rayon worker must not be hidden
        // by falling back to an older law.
        let mut enclosed = None;
        let mut missing = None;
        let mut atoms = Vec::with_capacity(points.len());
        let mut widths = Vec::with_capacity(points.len());
        let mut steps = 0usize;
        for (point, res) in points.into_iter().zip(patient) {
            let scored = match res {
                Ok(pair) => pair,
                Err(e @ RegionError::Unresolved(_)) => {
                    missing.get_or_insert(e);
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            ensure!(
                enclosed
                    .replace(scored.enclosed)
                    .is_none_or(|x| x == scored.enclosed),
                "inconsistent point evaluators"
            );
            let (values, n) = (scored.logs, scored.steps);
            ensure!(
                values.len() == model.subject_count(),
                "missing ODE patient evaluations"
            );
            steps = steps.checked_add(n).context("ODE step count overflow")?;
            let (ll, error) = verify::split_logs(&values);
            if let Some(table) = raw.as_mut() {
                table.push(values);
            }
            widths.push(error);
            atoms.push(Atom { point, ll });
        }
        if let Some(e) = missing {
            return Err(e).context(SiteReplay);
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
        // Every distinct site belongs to this law. The step total includes
        // reused sites, while replay_sites charges only fresh evaluations.
        let law = Law {
            enclosed: enclosed.context("empty point replay")?,
            ll: (total.lower(), total.upper()),
            marginals,
            sites: atoms.len(),
            steps,
        };
        Ok(Self {
            law,
            atoms,
            #[cfg(feature = "experimental")]
            replay_key: super::support::replay_key(model, t)?,
        })
    }

    pub fn reference(&self) -> &Law {
        &self.law
    }

    // Only the numerical choice of dual depends on the merit calculation.
    // The full-domain proof is recomputed even if correction fails.
    pub(super) fn select(&self, options: OdeOptions) -> Vec<f64> {
        let q = &self.law.marginals;
        if options.max_boxes == 0 {
            return q.clone();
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
        let value = merit(q);
        if let Ok(rounded) = super::super::population::reference(self.atoms.clone()) {
            if merit(&rounded) < value {
                return rounded;
            }
        }
        q.clone()
    }
}

#[test]
fn replay_mixes_each_trajectory_once_and_keeps_duplicate_masses() -> Result<()> {
    use crate::model::ParameterSpace;
    use crate::observation::{Coefficient, ObservationModel, ObservationModels};
    use pharmsol::{Data, ErrorPoly, Subject, SubjectBuilderExt};

    let src = "name = location\nkind = ode\nparams = u\nstates = c\noutputs = cp\ndx(c) = 0\nout(cp) = u\n";
    let p = Subject::builder("p")
        .observation(0., 0., "cp")
        .observation(1., 0.75, "cp")
        .build();
    let errors = ObservationModels::new().add(
        "cp",
        ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(0.25, 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        },
    )?;
    let model = RegionalModel::new(src, &Data::new(vec![p]), &errors, Default::default())?;
    let theta = Theta::from_parts(
        faer::Mat::from_fn(4, 1, |i, _| [0., 1., 1., 0.5][i]),
        ParameterSpace::bounded().add("u", 0., 1.),
    )?;
    let weights = Weights::from_vec(vec![2., 1., 2., 0.]);
    let batch = replay(&model, &theta, &weights)?;
    // The full trajectory has squared standardized residual sums 9 and 17.
    // The repeated second location has combined probability 3/5.
    let expected = -std::f64::consts::TAU.ln() - 2. * 0.25_f64.ln()
        + (0.4 * (-4.5_f64).exp() + 0.6 * (-8.5_f64).exp()).ln();
    let (a, b) = batch.reference().ll;
    assert!(a <= expected && expected <= b && b - a < 1e-8);
    assert_eq!(batch.reference().sites, 2);
    assert_eq!(batch.atoms.len(), 2);
    assert!(replay(&model, &theta, &Weights::uniform(3)).is_err());
    Ok(())
}
