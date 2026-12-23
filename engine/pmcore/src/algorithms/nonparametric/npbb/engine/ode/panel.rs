//! One set of point integrations and one complete price search for many
//! fixed laws, for example different optimizers or random starts. The only
//! shared quantity on the primal side is the table of conditional kernels.
//! Supplied weights determine every reported likelihood.
use super::{
    bits, certify_replayed, domain, verify, Atom, Law, OdeBound, OdeOptions, OdeStop, OdeWitness,
    Population, RegionalModel, SiteReplay, Theta, Weights, I,
};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::collections::BTreeMap;
mod gain;
pub use gain::compare_ode_gain;
pub(super) use gain::gain_from_cache;

/// Which finite vector guided the single price search. This choice cannot
/// change the sites, masses or likelihood of any of the supplied laws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdeDual {
    /// Index in the original array of laws, counting from zero.
    Input(usize),
    /// Numerical weight correction over the union of active sites.
    CorrectedUnion,
    /// Recomputed from a previously saved recipe.
    Saved,
}

/// A per-law result. Use the complete comparison's bound for the common upper.
#[derive(Clone, Debug, PartialEq)]
pub struct OdeLawScore {
    pub likelihood_interval: (f64, f64),
    /// Minimum shortfall already demonstrated by another supplied law.
    /// Positive separation is informative even without a domain upper.
    /// Zero alone does not establish optimality or equal scores.
    pub gap_lower: f64,
    /// Maximum possible shortfall if a full-domain proof is available.
    pub gap_upper: Option<f64>,
    pub stop: OdeStop,
    /// Positive input rows, including repetitions, in this law.
    pub sites: usize,
}

/// Scores in input order. The shared verification applies to one immutable
/// objective and one exact parameter box. No population was fitted or pooled.
#[derive(Clone, Debug)]
pub struct OdeComparison {
    /// Index with the greatest verified lower endpoint, first on ties.
    /// Overlapping score intervals need not establish an ordering.
    pub best_lower: usize,
    /// The common proof and the gap for `best_lower` only.
    pub bound: OdeBound,
    pub dual: OdeDual,
    pub laws: Vec<OdeLawScore>,
    /// Actual number of distinct positive points evaluated once in total.
    pub distinct_sites: usize,
    pub site_steps: usize,
}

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

#[cfg(feature = "npbb-diagnostics")]
mod dictionary;
#[cfg(feature = "npbb-diagnostics")]
pub(super) use dictionary::audit_pool;
#[cfg(feature = "npbb-diagnostics")]
pub use dictionary::{
    audit_ode_extension, audit_ode_weights, OdeExtensionAudit, OdePoolPrecision, OdeWeightAudit,
    OdeWeightScore,
};

// Keep these only for a finite refit. Ordinary certification can drop
// this storage as soon as the supplied laws have been scored.
#[derive(Clone)]
struct Columns {
    index: BTreeMap<Vec<u64>, usize>,
    #[cfg(feature = "npbb-diagnostics")]
    widths: Vec<(Vec<f64>, usize)>,
}

#[derive(Clone)]
pub(super) struct Batch {
    laws: Vec<Law>,
    pub(super) atoms: Vec<Atom>,
    best: usize,
    steps: usize,
}

fn common_domain(model: &RegionalModel, laws: &[(&Theta, &Weights)]) -> Result<Vec<(f64, f64)>> {
    let first = laws.first().context("empty ODE comparison")?;
    let ranges = domain(model, first.0)?;
    let key = bits(&ranges);
    for &(t, _) in &laws[1..] {
        ensure!(
            bits(&domain(model, t)?) == key,
            "mismatched ODE comparison domain"
        );
    }
    Ok(ranges)
}

pub(super) fn replay(model: &RegionalModel, t: &Theta, w: &Weights) -> Result<Batch> {
    Batch::evaluate(model, &[(t, w)])
}

/// Directed log likelihoods for fixed support and weights, in the supplied
/// data order. Individual results are sensitive. Debug prints only totals.
#[derive(Clone, PartialEq)]
pub struct OdePatientScores {
    /// Total natural log likelihood, including assay normalization.
    pub likelihood_interval: (f64, f64),
    /// Distinct positive locations evaluated over the data.
    pub distinct_sites: usize,
    /// Attempted integration steps over the active sites.
    pub site_steps: usize,
    intervals: Vec<(f64, f64)>,
}

impl std::fmt::Debug for OdePatientScores {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OdePatientScores")
            .field("likelihood_interval", &self.likelihood_interval)
            .field("subjects", &self.intervals.len())
            .field("distinct_sites", &self.distinct_sites)
            .field("site_steps", &self.site_steps)
            .finish_non_exhaustive()
    }
}

impl OdePatientScores {
    /// One LL interval per patient. These are private patient-level values.
    pub fn patient_intervals(&self) -> &[(f64, f64)] {
        &self.intervals
    }
}

/// Evaluate a fixed population on whole patient trajectories without
/// reweighting, proposing sites or searching for an upper bound.
///
/// Each support point is used for all readings of one patient before
/// mixing over the supplied masses. Use a separate model built on the
/// held-out records, with the same equations, assay and parameter order.
/// This low-level routine treats every Subject as independent, even when
/// IDs repeat. Group records by patient before scoring.
/// A predictive log density requires a normalized observation model.
/// A standard deviation computed from the observed response alone does
/// not in general define such a density.
/// More active sites than held-out subjects are allowed. A failed
/// evaluation returns an error, never a partial set of patient scores.
pub fn score_ode_patients(
    model: &RegionalModel,
    theta: &Theta,
    weights: &Weights,
) -> Result<OdePatientScores> {
    domain(model, theta)?;
    let (batch, scores) = Batch::with_marginals(model, theta, weights)?;
    let intervals = scores.into_iter().map(|z| (z.lower(), z.upper())).collect();
    Ok(OdePatientScores {
        likelihood_interval: batch.reference().ll,
        distinct_sites: batch.atoms.len(),
        site_steps: batch.steps,
        intervals,
    })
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

/// Retain the original conditional intervals for a selective accuracy pass.
pub(super) fn replay_columns(
    model: &RegionalModel,
    t: &Theta,
    w: &Weights,
    raw: Option<&mut Vec<Vec<I>>>,
) -> Result<Batch> {
    Ok(Batch::integrate_with(model, &[(t, w)], raw, &mut |_| {})?.0)
}

impl Batch {
    // All domains were validated before entry. Deduplication affects the
    // integrations only. Preserve row order, duplicate rows and original
    // masses when forming each interval sum, exactly as for one law.
    fn evaluate(model: &RegionalModel, laws: &[(&Theta, &Weights)]) -> Result<Self> {
        Ok(Self::integrate(model, laws)?.0)
    }

    fn integrate(model: &RegionalModel, laws: &[(&Theta, &Weights)]) -> Result<(Self, Columns)> {
        Self::integrate_with(model, laws, None, &mut |_| {})
    }

    pub(super) fn with_marginals(
        model: &RegionalModel,
        t: &Theta,
        w: &Weights,
    ) -> Result<(Self, Vec<I>)> {
        let mut scores = Vec::with_capacity(model.subject_count());
        let (batch, _) =
            Self::integrate_with(model, &[(t, w)], None, &mut |m| scores.extend_from_slice(m))?;
        ensure!(
            scores.len() == model.subject_count() && scores.iter().all(|l| l.is_valid()),
            "incomplete patient scores"
        );
        Ok((batch, scores))
    }

    fn integrate_with(
        model: &RegionalModel,
        laws: &[(&Theta, &Weights)],
        mut raw: Option<&mut Vec<Vec<I>>>,
        observe: &mut dyn FnMut(&[I]),
    ) -> Result<(Self, Columns)> {
        ensure!(!laws.is_empty(), "empty ODE comparison");
        let mut keys = BTreeMap::new();
        let mut points = Vec::new();
        let mut plans = Vec::with_capacity(laws.len());
        for &(t, w) in laws {
            plans.push(index_law(t, w, &mut points, &mut keys)?);
        }
        use pharmsol::regions::{rounding_supported, RegionError};
        let evaluate = |x: &Vec<f64>| {
            if !rounding_supported() {
                return Err(RegionError::Invalid(
                    "invalid arithmetic on ODE replay worker".into(),
                ));
            }
            super::enclosed::replay(model, x)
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
        let mut enclosed = None;
        let mut missing = None;
        let attempted = points.len();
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
            let mut ll = Vec::with_capacity(values.len());
            let mut error = Vec::with_capacity(values.len());
            for &v in &values {
                let m = v.midpoint();
                ll.push(m);
                error.push((v - I::point(m)).magnitude());
            }
            if let Some(table) = raw.as_mut() {
                table.push(values);
            }
            widths.push((error, n));
            atoms.push(Atom { point, ll });
        }
        if let Some(e) = missing {
            return Err(e).context(SiteReplay { sites: attempted });
        }
        let mut results = Vec::<Law>::with_capacity(laws.len());
        let mut best = 0;
        for rows in plans {
            let columns = rows
                .iter()
                .map(|&(j, weight)| verify::Column {
                    ll: &atoms[j].ll,
                    error: &widths[j].0,
                    weight,
                })
                .collect::<Vec<_>>();
            let marginal =
                verify::marginals(&columns).context("could not normalize ODE population")?;
            observe(&marginal);
            let marginals = marginal.iter().map(|x| x.midpoint()).collect();
            let total = verify::sum(marginal);
            ensure!(total.is_valid(), "invalid likelihood sum");
            if !results.is_empty() && total.lower() > results[best].ll.0 {
                best = results.len();
            }
            let work = rows
                .iter()
                .map(|&(j, _)| j)
                .collect::<std::collections::BTreeSet<_>>();
            results.push(Law {
                enclosed: enclosed.context("empty point replay")?,
                ll: (total.lower(), total.upper()),
                marginals,
                sites: work.len(),
                steps: work.into_iter().map(|j| widths[j].1).sum(),
                rows: rows.len(),
            });
        }
        Ok((
            Self {
                laws: results,
                atoms,
                best,
                steps,
            },
            Columns {
                index: keys,
                #[cfg(feature = "npbb-diagnostics")]
                widths,
            },
        ))
    }

    pub(super) fn reference(&self) -> &Law {
        &self.laws[self.best]
    }

    // Only the numerical choice of dual depends on the merit calculation.
    // The full-domain proof is recomputed even if correction fails.
    pub(super) fn select(&self, t: &Theta, options: OdeOptions) -> (Vec<f64>, OdeDual) {
        let mut q = self.reference().marginals.clone();
        let mut source = OdeDual::Input(self.best);
        if options.max_boxes == 0 {
            return (q, source);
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
        let mut value = merit(&q);
        for (i, candidate) in self.laws.iter().enumerate() {
            if i == self.best {
                continue;
            }
            let m = merit(&candidate.marginals);
            if m < value {
                value = m;
                q.clone_from(&candidate.marginals);
                source = OdeDual::Input(i);
            }
        }
        if let Ok(p) = Population::empty(t.clone()).correct(self.atoms.clone()) {
            let rounded = p.rounded_marginals();
            if merit(&rounded) < value {
                q = rounded;
                source = OdeDual::CorrectedUnion;
            }
        }
        (q, source)
    }

    fn scores(self, bound: OdeBound, dual: OdeDual, tolerance: f64) -> Result<OdeComparison> {
        let mut laws = Vec::with_capacity(self.laws.len());
        let feasible = self.reference().ll.0;
        for law in self.laws {
            let (gap_upper, stop) =
                decision(bound.global_upper, law.ll.0, tolerance, &bound.cover_stop)?;
            // Compare against a *feasible* input, never a dual price or
            // an extra mixture fitted during the proof. Evaluate the
            // subtraction only when the intervals are disjoint.
            let gap_lower = if feasible > law.ll.1 {
                (feasible - law.ll.1).next_down().max(0.)
            } else {
                0.
            };
            ensure!(
                gap_upper.is_none_or(|u| u >= gap_lower),
                "inconsistent ODE gap endpoints"
            );
            laws.push(OdeLawScore {
                likelihood_interval: law.ll,
                gap_lower,
                gap_upper,
                stop,
                sites: law.rows,
            });
        }
        Ok(OdeComparison {
            best_lower: self.best,
            bound,
            dual,
            laws,
            distinct_sites: self.atoms.len(),
            site_steps: self.steps,
        })
    }
}

/// Independently evaluate several fixed populations and construct one
/// continuous upper for all of them. Use the same model, subjects, assay,
/// parameter order and exact domain for every population. The strongest
/// feasible lower sets the target. An optional weight correction over the
/// union supplies only a dual proposal. Results remain in input order.
pub fn certify_ode_many(
    model: &RegionalModel,
    laws: &[(&Theta, &Weights)],
    options: OdeOptions,
) -> Result<OdeComparison> {
    options.check()?;
    let ranges = common_domain(model, laws)?;
    let batch = Batch::evaluate(model, laws)?;
    let (b, dual) = certify_replayed(model, laws[0].0, options, &ranges, &batch)?;
    batch.scores(b, dual, options.tolerance)
}

impl OdeWitness {
    /// Rebuild one saved recipe and evaluate any number of compatible laws.
    /// No previously claimed likelihood, upper or stopping status is trusted.
    pub fn recheck_many(
        &self,
        model: &RegionalModel,
        laws: &[(&Theta, &Weights)],
        limits: OdeOptions,
    ) -> Result<OdeComparison> {
        limits.check()?;
        let ranges = common_domain(model, laws)?;
        let options = self.checked_options(model, &ranges, limits)?;
        let batch = Batch::evaluate(model, laws)?;
        let b = self.run(model, &ranges, batch.reference(), options, None)?;
        batch.scores(b, OdeDual::Saved, limits.tolerance)
    }
}
