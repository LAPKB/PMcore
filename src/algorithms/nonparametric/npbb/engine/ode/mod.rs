//! Continuous NPMLE bounds for ODE models. Keep the saved law, the
//! approximate dual reference, and the certified global upper distinct.
mod ceiling;
mod enclosed;
mod fit;
mod panel;
mod precision;
mod price;
mod snapshot;
mod tree;

pub(crate) use fit::{Completed, Numerical, OdeCycle, OdeFitOptions};
pub use fit::{OdeFit, OdeFitWork, OdeSearchStop};
use panel::{replay, Batch};
pub use snapshot::{OdePool, SavedOdeFit};

use super::{
    kernel::Atom,
    physical::{ResponseChart, Targets},
    population::Population,
    validate_grid, verify, RegionalModel, Theta, Weights,
};
use anyhow::{ensure, Result};
use pharmsol::regions::{rounding_supported, Interval as I};
use serde::{Deserialize, Serialize};

/// How to parameterize the continuous ODE price search. The law and
/// error model are always scored in the original coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OdeCoordinates {
    /// Try a proved scalar response chart for eligible explicit
    /// observations, then a scale reduction. With multiple
    /// measured outputs, also try a joint two-scale cover. Otherwise
    /// use regional integration and allow charged patient reuse.
    #[default]
    Automatic,
    /// Disable structural scale elimination. Local chart orientation
    /// and time integration remain available.
    Physical,
    /// Try a scaling symmetry including simultaneous changes in several
    /// parameters. Fall back to the physical search if no proof exists.
    Rescale,
    /// Use an affine model with one bounded remainder on cells away
    /// from active sites. Keep second-order models at stationary sites.
    Contracted,
    /// Reuse a parent enclosure for negligible price contributions on
    /// an entire region. All subjects remain in the likelihood.
    Reuse,
    /// Also attempt the compiled acyclic transfer representation with
    /// a single output or multiplier, outside automatic selection.
    Circuit,
    /// Seek disjoint positive multipliers for two response groups,
    /// allowing hidden states to rescale with the parameters. Use the
    /// physical search when the equation graph cannot prove both.
    Responses,
    /// Require the physical response chart for a recognized positive
    /// two- or three-component formula. Automatic selection records this
    /// variant on success. A changed, ineligible model fails on replay.
    ResponseChart,
    /// Require a verified analytical scalar response, including its
    /// coefficient map and full rate range. Recorded on recognition.
    AnalyticalRate,
}
impl OdeCoordinates {
    fn accepts_rate(self) -> bool {
        matches!(
            self,
            Self::Responses | Self::Automatic | Self::AnalyticalRate
        )
    }
}

enum Prepared {
    Response(Box<ResponseChart>),
    Rate(Box<tree::RateCover>),
}

/// Work limits never imply a proof. Tolerance is in total natural log
/// likelihood for the whole cohort, with the supplied fixed error law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OdeOptions {
    pub tolerance: f64,
    /// Successful and rejected regional ODE solves, excluding point replay.
    pub max_patches: usize,
    /// Proof cells visited, including the root, internal nodes and
    /// optional probes that precondition the search. Point-only
    /// proposals after the search count toward screens, not boxes.
    pub max_boxes: usize,
    pub coordinates: OdeCoordinates,
}
impl Default for OdeOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-3,
            max_patches: 128,
            max_boxes: 32_767,
            coordinates: OdeCoordinates::Automatic,
        }
    }
}
impl OdeOptions {
    /// Evaluate only the returned law. No global optimum is asserted.
    pub fn replay_only() -> Self {
        Self {
            max_patches: 0,
            max_boxes: 0,
            ..Self::default()
        }
    }
    pub(crate) fn check(&self) -> Result<()> {
        ensure!(
            self.tolerance.is_finite()
                && self.tolerance > 0.
                && (self.max_patches == 0) == (self.max_boxes == 0),
            "invalid ODE certification budget"
        );
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OdeStop {
    Certified,
    /// Explicit point-only assessment. No search of the domain was requested.
    ReplayOnly,
    BoxLimit,
    PatchLimit,
    ResolutionLimit,
    /// A price guide exceeded the internal downward-rounded goal.
    /// With a projection this guide may only bound a relaxed price.
    /// This alone says nothing about distance to the primal optimum.
    ReferenceLimit,
    /// Complete cover, but inadequate for the requested law or tolerance.
    TargetNotMet,
}
/// Which search actually covered the domain, after recognition and fallbacks.
/// A route records the method, irrespective of how small a gap it reached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OdeCover {
    #[default]
    PointsOnly,
    Physical,
    OneScale,
    TwoScales,
    ResponsePair,
    /// A proved physical chart for an explicit scalar response mixture.
    ResponseChart,
    /// Enclosures on physical boxes for a retained analytical structure.
    Analytical,
    /// A proved rate and coefficient over every physical subbox.
    AnalyticalRate,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OdeWork {
    pub cover: OdeCover,
    /// Number of response value/derivative enclosures for an analytical table.
    pub rate_nodes: usize,
    /// Distinct occupied sites used for this law's score, including any
    /// previously evaluated columns. For actual fitting dispatches, see
    /// [OdeFitWork::replay_sites].
    pub sites: usize,
    /// Sum of the original integration attempts at those sites.
    pub site_steps: usize,
    pub patches: usize,
    pub failed_patches: usize,
    /// Subset of patches that propagated a contracted remainder.
    pub contracted: usize,
    /// Subset of contracted attempts for which no enclosure was returned.
    pub contracted_failures: usize,
    /// Patient integrations avoided through proved parent bounds.
    pub patient_reuses: usize,
    /// Attempted steps in successful regional calls only.
    pub regional_steps: usize,
    pub boxes: usize,
    pub reused: usize,
    /// Successful whole-cohort direct range enclosures.
    pub screens: usize,
    /// In-search point attempts to bound the maximum price from below.
    /// Each consumes one box. Successful enclosures also count as screens.
    pub price_probes: usize,
    /// Number of shape nodes and scale-only prices on a recognized symmetry.
    pub shapes: usize,
    pub scale_checks: usize,
    pub open: usize,
    /// Open leaves with no finite inherited bound.
    pub unbounded: usize,
}
/// Fixed-law verification. An absent upper means at least one uncovered
/// region. A finite endpoint may be available before reaching the target.
#[derive(Clone, Debug)]
pub struct OdeBound {
    pub likelihood_interval: (f64, f64),
    /// The unmodified AM–GM upper at the requested dual reference.
    pub price_upper: Option<f64>,
    /// A whole-law upper after also enforcing per-patient assay peaks.
    /// It can be below the AM–GM expression at a particular trial site.
    pub global_upper: Option<f64>,
    pub gap_upper: Option<f64>,
    pub stop: OdeStop,
    pub work: OdeWork,
    /// Best new anchor seen, ranked by a lower bound on the log price.
    /// No proposed site is silently added to the evaluated population.
    pub proposal: Option<Vec<f64>>,
    pub first_failure: Option<String>,
    targets: Targets,
    witness: OdeWitness,
    // Stop of the original cover, before applying a law-specific tolerance.
    cover_stop: OdeStop,
}

/// Private reproduction recipe. Contains per-patient dual coordinates.
/// Anchors guide the search. They need not be the support of the fitted law.
/// Replay recomputes the supplied law and repeats the recorded coverage
/// attempt, including a zero budget. Larger replay limits permit a saved
/// recipe to run but do not expand it. Call [certify_ode] for a new search.
/// No cached site values, cell upper bounds or decisions are trusted.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OdeWitness {
    names: Vec<String>,
    domain: Vec<[u64; 2]>,
    anchors: Vec<Vec<u64>>,
    dual: Vec<u64>,
    goal: u64,
    search_tolerance: u64,
    #[serde(default)]
    coordinates: OdeCoordinates,
    boxes: usize,
    patches: usize,
}
// The dual is indexed by patient. Debug output often enters application
// logs, so only explicit serialization exposes the private replay data.
impl std::fmt::Debug for OdeWitness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OdeWitness")
            .field("dimensions", &self.names.len())
            .field("anchor_count", &self.anchors.len())
            .field("subject_count", &self.dual.len())
            .field("coordinates", &self.coordinates)
            .field("boxes", &self.boxes)
            .field("patches", &self.patches)
            .finish_non_exhaustive()
    }
}
impl OdeBound {
    /// Whether this check proved the requested total log-likelihood tolerance.
    pub fn is_certified(&self) -> bool {
        self.stop == OdeStop::Certified
    }

    // The same law and upper have the same directed gap. Only the
    // requested tolerance changes, so no interval arithmetic is needed.
    pub(crate) fn at_tolerance(&self, tolerance: f64) -> Self {
        Self {
            stop: panel::classify(self.gap_upper, tolerance, &self.cover_stop),
            ..self.clone()
        }
    }

    pub fn witness(&self) -> &OdeWitness {
        &self.witness
    }
}

// Only this error class may discard an unavailable numerical trial and
// revert to a separately checked law. Proof inconsistencies remain errors.
#[derive(Debug)]
struct SiteReplay;
impl std::fmt::Display for SiteReplay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ODE support replay failed")
    }
}

struct Law {
    enclosed: bool,
    ll: (f64, f64),
    marginals: Vec<f64>,
    sites: usize,
    steps: usize,
}
fn domain(model: &RegionalModel, t: &Theta) -> Result<Vec<(f64, f64)>> {
    ensure!(rounding_supported(), "invalid arithmetic environment");
    ensure!(
        model.parameters() == t.param_names(),
        "parameter order mismatch"
    );
    let r = t.parameters().finite_ranges();
    ensure!(
        !r.is_empty() && r.iter().all(|&(a, b)| a < b && (b - a).is_finite()),
        "invalid ODE parameter domain"
    );
    ensure!(
        model.subject_count() > 0 && (model.subject_count() as u128) <= 1u128 << 53,
        "invalid patient count"
    );
    validate_grid(t, &r)?;
    Ok(r)
}
fn bits(r: &[(f64, f64)]) -> Vec<[u64; 2]> {
    r.iter().map(|&(a, b)| [a.to_bits(), b.to_bits()]).collect()
}
/// Enclose the given law and the supremum over all distributions on its
/// parameter domain. A weight correction supplies a trial dual only. The
/// input support locations and masses still define the reported likelihood.
pub fn certify_ode(
    model: &RegionalModel,
    t: &Theta,
    w: &Weights,
    options: OdeOptions,
) -> Result<OdeBound> {
    options.check()?;
    let ranges = domain(model, t)?;
    let law = replay(model, t, w)?;
    certify_replayed(model, t, options, &ranges, &law, tree::Purpose::Verify)
}

fn certify_replayed(
    model: &RegionalModel,
    t: &Theta,
    options: OdeOptions,
    ranges: &[(f64, f64)],
    batch: &Batch,
    purpose: tree::Purpose,
) -> Result<OdeBound> {
    let law = batch.reference();
    let q = batch.select(t, options);
    let n = I::point(q.len() as f64);
    let sum = verify::sum(q.iter().copied().map(I::point).collect());
    let goal = n.ln() + (I::point(law.ll.0) + I::point(options.tolerance) - sum) / n;
    ensure!(goal.is_valid(), "invalid price goal");
    let mut anchors = batch
        .atoms
        .iter()
        .map(|a| a.point.clone())
        .collect::<Vec<_>>();
    anchors.sort_by(|x, y| {
        x.iter()
            .zip(y)
            .map(|(a, b)| a.total_cmp(b))
            .find(|u| !u.is_eq())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    anchors.dedup();
    // A guide is optional. Keeping all sites in the primal and dual is
    // independent of choosing a small, deterministic set for the cover.
    // Avoid exhausting the entire patch budget just separating anchors.
    let cap = options.max_patches.clamp(1, 65_536);
    if anchors.len() > cap {
        let n = anchors.len();
        anchors = (0..cap)
            // k < cap, so the quotient fits usize. Compute the product
            // in a wider type even on 32-bit targets.
            .map(|k| anchors[((k as u128 * n as u128) / cap as u128) as usize].clone())
            .collect();
    }
    // Resolve automatic selection once. A prior Automatic witness keeps
    // its original ODE algorithm on replay. A new successful recognition
    // is persisted explicitly and must be proved again during replay.
    let chart = CoverRequest {
        model,
        dual: &q,
        goal: goal.lower(),
        enclosed: law.enclosed,
        options,
    }
    .prepare(ranges)?;
    let witness = OdeWitness {
        names: t.param_names(),
        domain: bits(ranges),
        anchors: anchors
            .iter()
            .map(|a| a.iter().map(|x| x.to_bits()).collect())
            .collect(),
        dual: q.iter().map(|z| z.to_bits()).collect(),
        goal: goal.lower().to_bits(),
        search_tolerance: options.tolerance.to_bits(),
        coordinates: match &chart {
            Some(Prepared::Response(_)) => OdeCoordinates::ResponseChart,
            Some(Prepared::Rate(_)) => OdeCoordinates::AnalyticalRate,
            None => options.coordinates,
        },
        boxes: options.max_boxes,
        patches: options.max_patches,
    };
    witness.run(model, ranges, law, options, chart, purpose)
}

impl OdeWitness {
    /// Options that generated the recorded search. These may differ from
    /// the work ceilings and final tolerance supplied to [Self::recheck].
    /// Set independent work ceilings when handling an imported recipe.
    pub fn recorded_options(&self) -> OdeOptions {
        OdeOptions {
            tolerance: f64::from_bits(self.search_tolerance),
            coordinates: self.coordinates,
            max_boxes: self.boxes,
            max_patches: self.patches,
        }
    }

    /// Recompute on the intended model and domain. Another population can
    /// be scored against the very same upper. Work limits cap imported data.
    pub fn recheck(
        &self,
        model: &RegionalModel,
        t: &Theta,
        w: &Weights,
        limits: OdeOptions,
    ) -> Result<OdeBound> {
        limits.check()?;
        let ranges = domain(model, t)?;
        let options = self.checked_options(model, &ranges, limits)?;
        let batch = replay(model, t, w)?;
        self.run(
            model,
            &ranges,
            batch.reference(),
            options,
            None,
            tree::Purpose::Verify,
        )
    }
    fn checked_options(
        &self,
        model: &RegionalModel,
        ranges: &[(f64, f64)],
        limits: OdeOptions,
    ) -> Result<OdeOptions> {
        ensure!(
            self.names == model.parameters() && self.domain == bits(ranges),
            "ODE witness model order or domain mismatch"
        );
        ensure!(
            (self.patches == 0) == (self.boxes == 0)
                && self.patches <= limits.max_patches
                && self.boxes <= limits.max_boxes,
            "ODE witness exceeds replay limits"
        );
        ensure!(
            !self.anchors.is_empty()
                && self.anchors.len() <= self.patches.clamp(1, 65_536)
                && self.anchors.iter().all(|row| row.len() == ranges.len()
                    && row
                        .iter()
                        .zip(ranges)
                        .all(|(&x, &(a, b))| (a..=b).contains(&f64::from_bits(x))))
                && self.dual.len() == model.subject_count()
                && self.dual.iter().all(|&x| f64::from_bits(x).is_finite())
                && f64::from_bits(self.goal).is_finite()
                && f64::from_bits(self.search_tolerance).is_finite()
                && f64::from_bits(self.search_tolerance) > 0.,
            "invalid ODE replay inputs"
        );
        Ok(OdeOptions {
            max_boxes: self.boxes,
            max_patches: self.patches,
            ..limits
        })
    }
    fn run(
        &self,
        model: &RegionalModel,
        ranges: &[(f64, f64)],
        law: &Law,
        options: OdeOptions,
        prepared: Option<Prepared>,
        purpose: tree::Purpose,
    ) -> Result<OdeBound> {
        let q = self
            .dual
            .iter()
            .map(|&z| f64::from_bits(z))
            .collect::<Vec<_>>();
        let goal = f64::from_bits(self.goal);
        ensure!(
            q.len() == model.subject_count() && q.iter().all(|x| x.is_finite()) && goal.is_finite(),
            "invalid ODE witness reference"
        );
        let sites = self
            .anchors
            .iter()
            .map(|row| row.iter().map(|&x| f64::from_bits(x)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        ensure!(
            !sites.is_empty()
                && sites.iter().all(|x| x.len() == ranges.len()
                    && x.iter().zip(ranges).all(|(&x, &(a, b))| a <= x && x <= b)),
            "invalid ODE anchors"
        );
        // Replay the original branching policy even if a different final
        // acceptance threshold is requested.
        let search = self.recorded_options();
        search.check()?;
        let (mut run, targets) = CoverRequest {
            model,
            dual: &q,
            goal,
            enclosed: law.enclosed,
            options: search,
        }
        .price(ranges, &sites, prepared, purpose)?;
        let mut witness = self.clone();
        if matches!(purpose, tree::Purpose::Estimate)
            && run.work.cover == OdeCover::Physical
            && run.stop == OdeStop::BoxLimit
        {
            // The physical search can finish on a reproducible prefix.
            // Retain that ordinary box limit for independent replay.
            witness.boxes = run.work.boxes;
        }
        run.work.sites = law.sites;
        run.work.site_steps = law.steps;
        let price_upper = run.maximum.and_then(|m| verify::from_maximum(m, &q));
        let global_upper = run
            .maximum
            .zip(price_upper)
            .map(|(m, h)| ceiling::combine(model, m, &q, h));
        let (gap_upper, stop) =
            panel::decision(global_upper, law.ll.0, options.tolerance, &run.stop)?;
        Ok(OdeBound {
            likelihood_interval: law.ll,
            price_upper,
            global_upper,
            gap_upper,
            stop,
            work: run.work,
            proposal: run.proposal,
            targets,
            first_failure: run.first_failure,
            witness,
            cover_stop: run.stop,
        })
    }
}

// A replay always uses the recorded dual and price target.
struct CoverRequest<'a> {
    model: &'a RegionalModel,
    dual: &'a [f64],
    goal: f64,
    enclosed: bool,
    options: OdeOptions,
}

impl CoverRequest<'_> {
    fn prepare(&self, ranges: &[(f64, f64)]) -> Result<Option<Prepared>> {
        let options = self.options;
        let model = self.model;
        let chart = if self.enclosed
            && options.coordinates.accepts_rate()
            && (options.max_boxes >= 1024
                || (options.max_boxes > 0 && options.coordinates == OdeCoordinates::AnalyticalRate))
        {
            tree::RateCover::build(model, ranges).map(|r| Prepared::Rate(Box::new(r)))
        } else if options.max_boxes > 0 && options.coordinates == OdeCoordinates::Automatic {
            ResponseChart::recognize(model, ranges, self.dual, self.goal, options.max_boxes)?
                .map(|r| Prepared::Response(Box::new(r)))
        } else {
            None
        };
        Ok(chart)
    }

    fn price(
        &self,
        ranges: &[(f64, f64)],
        sites: &[Vec<f64>],
        prepared: Option<Prepared>,
        purpose: tree::Purpose,
    ) -> Result<(tree::Outcome, Targets)> {
        let mut targets = Vec::new();
        let model = self.model;
        let q = self.dual;
        let goal = self.goal;
        let mut search = self.options;
        // Automatic selection is resolved only on a fresh calculation.
        // On replay with no prepared object, use the recorded options.
        search.coordinates = match &prepared {
            Some(Prepared::Response(_)) => OdeCoordinates::ResponseChart,
            Some(Prepared::Rate(_)) => OdeCoordinates::AnalyticalRate,
            None => search.coordinates,
        };
        let tree = tree::Search::new(model, ranges, sites, q, goal, search);
        let run = if search.max_boxes == 0 {
            tree::Outcome {
                maximum: None,
                stop: OdeStop::ReplayOnly,
                work: OdeWork {
                    open: 1,
                    unbounded: 1,
                    ..Default::default()
                },
                first_failure: None,
                proposal: None,
            }
        } else if search.coordinates == OdeCoordinates::ResponseChart {
            let chart = match prepared {
                Some(Prepared::Response(chart)) => *chart,
                Some(Prepared::Rate(_)) => anyhow::bail!("wrong prepared response"),
                None => ResponseChart::recognize(model, ranges, q, goal, search.max_boxes)?
                    .ok_or_else(|| anyhow::anyhow!("no supported physical response chart"))?,
            };
            let proof = chart.run()?;
            if matches!(purpose, tree::Purpose::Estimate) {
                targets = proof.targets;
            }
            let stop = if proof.pending > proof.unresolved {
                OdeStop::BoxLimit
            } else if proof.unresolved > 0 {
                OdeStop::ResolutionLimit
            } else {
                OdeStop::TargetNotMet
            };
            tree::Outcome {
                maximum: Some(proof.maximum_log_price),
                stop,
                work: OdeWork {
                    cover: OdeCover::ResponseChart,
                    boxes: proof.nodes,
                    open: proof.pending,
                    ..Default::default()
                },
                first_failure: None,
                proposal: None,
            }
        } else if search.coordinates == OdeCoordinates::AnalyticalRate {
            ensure!(
                self.enclosed,
                "scalar-rate cover requires a retained analytical structure"
            );
            let rate = match prepared {
                Some(Prepared::Rate(cover)) => *cover,
                Some(Prepared::Response(_)) => anyhow::bail!("wrong prepared response"),
                None => tree::RateCover::build(model, ranges)
                    .ok_or_else(|| anyhow::anyhow!("no supported analytical rate cover"))?,
            };
            tree.analytical(Some(&rate))?
        } else if self.enclosed {
            tree.analytical(None)?
        } else {
            tree.cover(purpose)?
        };
        Ok((run, targets))
    }
}
