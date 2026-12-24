//! Fit real support locations. All local calculations are proposals.
//! Neither a small gradient nor exhaustion of a search budget certifies
//! convergence. The final bound is reconstructed from the returned law.
mod blocks;
mod boundary;
mod continuation;
mod contributions;
mod evidence;
use evidence::WideLaw;
use pmcore::experimental::support::trial;
mod cycle;
pub(crate) use cycle::OdeCycle;
mod numerical;
pub(crate) use numerical::Numerical;
mod metric;
mod newton;
mod patients;
mod planes;
mod profile;
mod profile_search;
mod rate;
mod responses;
mod ridge;
mod scaled;
mod sparse;
mod table;
use table::DerivativeTable;
mod terminal;
mod tilt;
mod transfer;
mod trust;
use super::CurrentFit;
use super::{
    domain, verify, Atom, OdeBound, OdeOptions, OdeStop, Population, RegionalModel, Theta, Weights,
};
use anyhow::{ensure, Context, Result};
use pmcore::experimental::support::Interval as I;
use pmcore::experimental::support::{log_sum, LogMarginal};
use std::collections::BTreeMap;
pub(crate) use terminal::Completed;
pub use terminal::OdeSearchStop;

#[derive(Clone, Copy, Debug)]
pub(crate) struct OdeFitOptions {
    pub analytical: bool,
    /// Limits per full-domain check, in addition to the local proposals.
    pub verification: OdeOptions,
    /// Number of opportunities to introduce a new support location.
    pub exchanges: usize,
    /// Iterations in each local position or pricing solve.
    pub local_steps: usize,
    pub trust_region: bool,
    /// Distinct trial locations beyond the supplied starting grid.
    pub max_new_sites: usize,
    /// Optional final price searches from distinct patient contribution
    /// profiles in fast mode. Disabled by default. At most min(4*d+4,32)
    /// starts, sharing the existing site budget.
    pub contribution_starts: usize,
    /// Only on the final law, after the last exchange. A refit must
    /// retain the original value up to 1e-8 *total* LL, outward.
    pub prune_at_end: bool,
    pub adaptive: bool,
    pub polish_seed: Option<u32>,
}
impl Default for OdeFitOptions {
    fn default() -> Self {
        Self {
            analytical: false,
            verification: Default::default(),
            exchanges: 12,
            local_steps: 10,
            trust_region: false,
            max_new_sites: 256,
            contribution_starts: 0,
            prune_at_end: true,
            adaptive: false,
            polish_seed: None,
        }
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OdeFitWork {
    /// Returned the starting law or its checked support reduction.
    pub retained_initial: bool,
    /// An earlier replayed exchange was preferred to a later trial.
    pub retained_verified: bool,
    /// Distinct initial sites attempted, including unresolved offers.
    pub initial_sites: usize,
    /// Zero-mass prior rows skipped because their scores were unresolved.
    pub skipped_initial_offers: usize,
    /// A weighted restart skipped patient and block starts in four or more dimensions.
    pub warm_start: bool,
    /// Search locations charged after initialization. For native equations
    /// this includes finite-difference perturbations, even for one patient.
    /// A location can require many patient simulations.
    pub new_sites: usize,
    pub ad_calls: usize,
    /// Affine slope enclosures used only for analytical trial directions.
    pub analytical_slopes: usize,
    /// Ordinary PMcore subject/site values checked on the final support.
    pub analytical_checks: usize,
    /// Directed scalar-response column attempts, including fallback.
    pub rate_columns: usize,
    /// Numerical response Jacobian attempts used to propose locations.
    pub rate_metrics: usize,
    /// Value and derivative enclosures for analytical tables across covers.
    pub rate_nodes: usize,
    /// Numerical trials on a recognized stationary response expression.
    pub static_trials: usize,
    /// Jacobian attempts included in the stationary trial count.
    pub static_metrics: usize,
    pub scalar_calls: usize,
    pub failed_calls: usize,
    /// Attempted steps in successful local evaluations.
    pub step_attempts: usize,
    /// Finite correction calls in the search, excluding terminal
    /// simplification and the verifier's optional separate dual.
    pub weight_solves: usize,
    pub relocations: usize,
    /// Extra weight solves on partial trust-region moves.
    pub subset_trials: usize,
    /// Partial moves accepted in preference to the full trial.
    pub subset_steps: usize,
    pub exchanges: usize,
    /// Whole-law verification attempts, including unresolved ones and
    /// repeated checks of a fallback. Excludes initial point scoring.
    pub checks: usize,
    /// Active point integrations dispatched for verification, including
    /// separate initial replay when applicable. Count only dispatched
    /// integrations, excluding reused columns and including failed batches.
    pub replay_sites: usize,
    /// Distinct point columns supplied by the preceding replay. For each
    /// batch, even a failed one, this count plus [Self::replay_sites]
    /// accounts for all distinct sites with positive mass.
    pub replay_reuses: usize,
    /// Extra point evaluations to narrow uncertain observation scores.
    /// These are additional to `replay_sites`, not trial locations.
    pub accuracy_sites: usize,
    /// Number of score replays still wider than 1e-6 after selective refinement.
    pub wide_scores: usize,
    pub regional_calls: usize,
    pub screens: usize,
    /// Additional normalized trajectory attempts for scalar searches.
    /// These are separate from physical sites. A physical confirmation
    /// still consumes a new-site slot unless the site is already cached.
    pub profile_calls: usize,
    /// Optional response-scale search. Each pricing call uses cached
    /// observations and no integration. Physical confirmation still
    /// consumes the ordinary new-site budget.
    pub response_shapes: usize,
    pub response_prices: usize,
    pub response_rounds: usize,
    pub response_launches: usize,
    pub response_batches: usize,
    /// Fast non-validated trial evaluations, separately counted.
    pub approximate_calls: usize,
    /// Per-patient derivative requests. Includes sparse automatic
    /// differentiation and upgrades, or each perturbed row requested
    /// for native finite differences. A solver cache can reduce work.
    pub sparse_calls: usize,
    pub sparse_upgrades: usize,
    pub patient_calls: usize,
    pub patient_steps: usize,
    pub patient_batches: usize,
    /// SHA-256 of the occupied rows protected before the optional restarts.
    /// Each row is its natural parameters and weight as little-endian f64.
    pub polish_baseline: Option<[u8; 32]>,
    /// Adaptive and seeded restart rounds. Only the first two may be seeded.
    pub restart_batches: usize,
    /// Patient memberships across restart rounds, counting repeated patients.
    pub restart_patients: usize,
    /// Single-patient calls during the restarts, included in patient_calls.
    pub restart_calls: usize,
    /// Restart offers promoted to a full cohort trial.
    pub restart_promotions: usize,
    /// Tentatively improving population corrections. Final replay still applies.
    pub restart_moves: usize,
    /// Last search among separated patient contribution profiles.
    pub contribution_launches: usize,
    pub contribution_sites: usize,
    pub contribution_batches: usize,
    /// Single-patient calls and steps for the selected-cohort restarts.
    pub block_calls: usize,
    pub block_steps: usize,
    pub block_rounds: usize,
    pub block_batches: usize,
    /// Additional single-patient trajectory calls and steps for ridge restarts.
    pub ridge_calls: usize,
    pub ridge_steps: usize,
    pub ridge_rounds: usize,
    /// Whole-cohort pricing starts and the subset of new_sites they used.
    pub ridge_launches: usize,
    pub ridge_sites: usize,
    pub ridge_batches: usize,
    /// Optional trials changing a weak patient's weight before re-pricing.
    pub tilt_rounds: usize,
    pub tilt_calls: usize,
    pub tilt_steps: usize,
    pub tilt_launches: usize,
    pub tilt_sites: usize,
    pub tilt_batches: usize,
    /// Auxiliary fixed-share continuation, counted separately.
    pub path_rounds: usize,
    pub path_calls: usize,
    pub path_steps: usize,
    pub path_launches: usize,
    pub path_sites: usize,
    pub path_batches: usize,
    /// Accepted terminal corrections over complete, already evaluated columns.
    pub cached_batches: usize,
    /// Reassessments using a previous, stronger whole-domain witness.
    pub inherited_bounds: usize,
    /// Optional terminal numerical operations that could not be completed.
    pub terminal_failures: usize,
    /// Numerical trial laws rejected for missing a directed site replay.
    pub unresolved_replays: usize,
    pub boxes: usize,
}
/// A fitted mixing law and a separate continuous verification.
///
/// Keep this object intact so the reported training likelihood, the saved
/// population, and its verification always agree.
/// To experiment with a different population, clone the sites or weights
/// and use [super::certify_ode] or fit again with new starting values.
///
/// ```
/// use pmcore_algorithms::cnpo::OdeFit;
/// fn read(fit: &OdeFit) {
///     assert_eq!(fit.theta().nspp(), fit.weights().len());
///     let (lo, hi) = fit.bound().likelihood_interval;
///     assert!(lo <= hi);
/// }
/// ```
/// ```compile_fail,E0616
/// use pmcore_algorithms::cnpo::OdeFit;
/// fn change_sites(a: &mut OdeFit, b: &OdeFit) {
///     a.theta = b.theta().clone();
/// }
/// ```
/// ```compile_fail,E0616
/// use pmcore_algorithms::cnpo::OdeFit;
/// fn change_weights(a: &mut OdeFit, b: &OdeFit) {
///     a.weights = b.weights().clone();
/// }
/// ```
/// ```compile_fail,E0616
/// use pmcore_algorithms::cnpo::OdeFit;
/// fn change_proof(a: &mut OdeFit, b: &OdeFit) {
///     a.bound = b.bound().clone();
/// }
/// ```
#[derive(Clone, Debug)]
pub struct OdeFit {
    pub(crate) integration: pmcore::regions::Integration,
    pub(super) replay_fingerprint: [u8; 32],
    theta: Theta,
    weights: Weights,
    initial_interval: (f64, f64),
    report_interval: (f64, f64),
    improvement_interval: (f64, f64),
    bound: OdeBound,
    search_stop: OdeSearchStop,
    work: OdeFitWork,
}

impl OdeFit {
    pub(crate) fn checked_analytical(mut self, count: usize) -> Self {
        self.work.analytical_checks = count;
        self
    }
    /// Positive support sites, in the same order as [Self::weights].
    pub fn theta(&self) -> &Theta {
        &self.theta
    }
    /// Fitted relative masses for [Self::theta].
    pub fn weights(&self) -> &Weights {
        &self.weights
    }
    /// Directed likelihood of the supplied weighted population, or the
    /// corrected initial grid when no starting masses were given.
    pub fn initial_interval(&self) -> (f64, f64) {
        self.initial_interval
    }
    /// Outward enclosure of returned LL minus initial LL. A strictly
    /// positive lower endpoint establishes an improvement. Evidence
    /// may include two consecutive verified gains through the same law.
    /// The upper bound on gains still available is computed separately.
    pub fn improvement_interval(&self) -> (f64, f64) {
        self.improvement_interval
    }
    /// Directed interval for the reported scalar and its physical law.
    /// Wide raw scores trigger selective re-integration for the PMcore
    /// likelihood matrix. Among ordinary eligible checkpoints, a larger
    /// report lower endpoint wins unless a verified paired difference or
    /// preservation of a certificate decides the comparison. The raw
    /// certificate remains replayable via [Self::bound] and [Self::snapshot].
    pub fn report_interval(&self) -> (f64, f64) {
        self.report_interval
    }
    /// The directed likelihood and result of continuous verification.
    pub fn bound(&self) -> &OdeBound {
        &self.bound
    }
    /// Why the proposal loop ended. See `bound().stop` for verification.
    pub fn search_stop(&self) -> OdeSearchStop {
        self.search_stop
    }
    /// Solver, proposal and verification counts for the complete fit.
    pub fn work(&self) -> &OdeFitWork {
        &self.work
    }
}
#[derive(Clone)]
struct Derivatives {
    gradient: Vec<f64>,
    hessian: Vec<f64>,
}
struct Point {
    atom: Atom,
    error: Vec<f64>,
    ad: Option<DerivativeTable>,
    ad_tried: bool,
}
impl Point {
    fn subset(&self) -> Option<&[usize]> {
        self.ad.as_ref().and_then(DerivativeTable::offsets)
    }
}

#[derive(Clone)]
struct Span {
    bounds: Vec<(f64, f64)>,
    widths: Vec<f64>,
    breaks: Vec<(usize, f64)>,
}
impl Span {
    fn new(bounds: Vec<(f64, f64)>, breaks: Vec<(usize, f64)>) -> Self {
        let widths = bounds.iter().map(|(a, b)| b - a).collect();
        Self {
            bounds,
            widths,
            breaks,
        }
    }
    fn near(&self, x: &[f64], y: &[f64], radius: f64) -> bool {
        x.iter()
            .zip(y)
            .zip(&self.widths)
            .all(|((&s, &t), &w)| (s - t).abs() < radius * w)
    }
    fn within(&self, x: &[f64], y: &[f64], radius: f64) -> bool {
        x.iter()
            .zip(y)
            .zip(&self.widths)
            .all(|((&s, &t), &w)| (s - t).abs() <= radius * w)
    }
    fn unit(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(&self.bounds)
            .map(|(&s, &(l, h))| (s - l) / (h - l))
            .collect()
    }
    fn patch(&self, x: &[f64]) -> Vec<(f64, f64)> {
        self.bounds
            .iter()
            .zip(x)
            .enumerate()
            .map(|(i, (&(l, h), &m))| {
                let at_cut = self.breaks.contains(&(i, m));
                (
                    if m == l || at_cut { m } else { m.next_down() },
                    if m == h { m } else { m.next_up() },
                )
            })
            .collect()
    }
    fn moved(&self, x: &[f64], delta: &[f64], rate: f64) -> Vec<f64> {
        x.iter()
            .zip(delta)
            .zip(&self.bounds)
            .map(|((&s, &v), &(l, h))| (s + (h - l) * rate * v).clamp(l, h))
            .collect()
    }
}
// Starts in unit-box coordinates, including logarithmic charts.
fn distinct(starts: &mut Vec<Vec<f64>>, u: Vec<f64>, radius: f64) -> bool {
    if starts
        .iter()
        .any(|a| a.iter().zip(&u).all(|(s, t)| (s - t).abs() < radius))
    {
        return false;
    }
    starts.push(u);
    true
}

type Key = Vec<u64>;
fn key<'a>(x: impl IntoIterator<Item = &'a f64>) -> Key {
    x.into_iter()
        .map(|&z| if z == 0. { 0 } else { z.to_bits() })
        .collect()
}
// An exact identity permits returning the unmodified input law even
// when numerical uncertainty is wider than the total LL loss tolerance.
// Equal interval endpoints, by themselves, do not imply equal laws.
fn law_key(theta: &Theta, w: &Weights) -> Vec<(Key, u64)> {
    theta
        .matrix()
        .row_iter()
        .zip(w.iter())
        .filter(|(_, w)| *w > 0.)
        .map(|(x, w)| (key(x.iter()), w.to_bits()))
        .collect()
}
struct Initial {
    n: usize,
    interval: (f64, f64),
    law: Vec<(Key, u64)>,
    backup: Option<(Theta, Weights)>,
    evidence: Option<WideLaw>,
}
impl Initial {
    fn new(theta: &Theta, w: &Weights, n: usize, interval: (f64, f64)) -> Self {
        let law = law_key(theta, w);
        // Keep the first occurrence of each occupied site. The initial LL
        // still refers to all supplied rows. The merged fallback must pass
        // the same directed comparison as any new candidate.
        let mut rows = Vec::new();
        let mut sums = Vec::<f64>::new();
        let mut index = BTreeMap::new();
        for ((i, w), (k, _)) in w.iter().enumerate().filter(|(_, w)| *w > 0.).zip(&law) {
            let j = *index.entry(k).or_insert_with(|| {
                rows.push(i);
                sums.push(0.);
                rows.len() - 1
            });
            sums[j] += w;
        }
        let backup = if !rows.is_empty() && rows.len() <= n {
            let mut active = theta.clone();
            if rows.len() != theta.nspp() {
                pmcore::experimental::support::filter_indices(&mut active, &rows);
            }
            let mut weights = Weights::from_vec(sums);
            weights.normalize();
            let feasible = weights.iter().all(|w| w.is_finite() && w > 0.);
            feasible.then_some((active, weights))
        } else {
            None
        };
        Self {
            n,
            interval,
            law,
            backup,
            evidence: None,
        }
    }
}
struct Core<M> {
    model: M,
    span: Span,
    cfg: OdeFitOptions,
    approximate: bool,
    profiles: Vec<profile::Profile>,
    responses: Option<responses::Bank>,
    rate: Option<pmcore::experimental::support::Responses>,
    pair_cursor: usize,
    cache: BTreeMap<Key, Option<Point>>,
    work: OdeFitWork,
    history: terminal::History,
}

// A runner owns its caches and the PMcore problem owns the matching
// immutable model. Bind the reference only during one pass. No raw
// pointers, self references or cloning of simulation caches are needed.
type Search<'a> = Core<&'a RegionalModel>;

impl<M> Core<M> {
    fn new(model: M, span: Span, cfg: OdeFitOptions, approximate: bool) -> Self {
        Self {
            model,
            span,
            cfg,
            approximate,
            profiles: Vec::new(),
            responses: None,
            rate: None,
            pair_cursor: 0,
            cache: BTreeMap::new(),
            work: OdeFitWork::default(),
            history: Default::default(),
        }
    }

    fn bind<T>(self, model: T) -> Core<T> {
        Core {
            model,
            span: self.span,
            cfg: self.cfg,
            approximate: self.approximate,
            profiles: self.profiles,
            responses: self.responses,
            rate: self.rate,
            pair_cursor: self.pair_cursor,
            cache: self.cache,
            work: self.work,
            history: self.history,
        }
    }
}

// The population calculations do not require a validated ODE extension.
// Only the regional backend can create point or domain proofs.
trait Trial {
    fn cache_key(x: &[f64]) -> Key {
        key(x)
    }
    fn offer(&mut self, x: &[f64]) -> Option<&Atom>;
    fn ensure_ad(&mut self, x: &[f64], q: &[LogMarginal]) -> bool;
    fn improves(&self, next: &Population, previous: &Population) -> Result<bool>;
    fn special_starts(&mut self, _: &mut Population) -> Result<bool> {
        Ok(false)
    }
    fn transfer_starts(&mut self, _: &mut Population) -> Result<bool> {
        Ok(false)
    }
    fn output_profiles(&mut self, _: &Population) -> Result<()> {
        Ok(())
    }
}
impl Trial for Search<'_> {
    fn offer(&mut self, x: &[f64]) -> Option<&Atom> {
        Search::offer(self, x)
    }
    fn ensure_ad(&mut self, x: &[f64], q: &[LogMarginal]) -> bool {
        Search::ensure_ad(self, x, q)
    }
    fn improves(&self, next: &Population, previous: &Population) -> Result<bool> {
        Search::improves(self, next, previous)
    }
    fn transfer_starts(&mut self, pop: &mut Population) -> Result<bool> {
        Search::transfer_starts(self, pop)
    }
    fn output_profiles(&mut self, pop: &Population) -> Result<()> {
        Search::output_profiles(self, pop)
    }
    fn special_starts(&mut self, pop: &mut Population) -> Result<bool> {
        // Try response shapes before ordinary exchanges consume the budget.
        Ok(
            (!self.work.warm_start && self.work.block_rounds < 2 && self.block_starts(pop)?)
                || self.tilt_starts(pop)?
                || self.continuation(pop)?
                || self.ridge_starts(pop)?
                || self.response_starts(pop)?,
        )
    }
}
impl<M> Core<M>
where
    Self: Trial,
{
    fn get(&self, x: &[f64]) -> Option<&Point> {
        self.cache.get(&Self::cache_key(x))?.as_ref()
    }

    fn exchange_pass(&mut self, pop: &mut Population, pass: usize) -> Result<bool> {
        let cfg = self.cfg;
        let approximate = self.approximate;
        self.refine(pop)?;
        let more = pass < cfg.exchanges && self.work.new_sites < cfg.max_new_sites;
        if !more {
            return Ok(false);
        }
        if approximate && self.special_starts(pop)? {
            return Ok(true);
        }
        // A promising cached column needs no new global solve.
        if self
            .cache
            .values()
            .flatten()
            .any(|pt| pt.atom.price(&pop.q) > 1e-7)
            && self.propose(pop, None, false)?
        {
            return Ok(true);
        }
        Ok(approximate
            && (self.propose(pop, None, true)?
                || (self.work.polish_baseline.is_some() && self.transfer_starts(pop)?)))
    }
}

impl Search<'_> {
    fn ensure_site(&mut self, x: &[f64], ad: bool, initial: bool) -> bool {
        // A failed exploratory point cannot be used. The mandatory
        // initial scan below separately propagates structural errors.
        self.try_site(x, ad, initial).ok().flatten().is_some()
    }

    // Scalar proposals consume the cached column directly. Do not construct
    // and look up a second key just to price or copy it.
    fn offer(&mut self, x: &[f64]) -> Option<&Atom> {
        self.try_site(x, false, false).ok()?.map(|p| &p.atom)
    }

    // Upgrade an existing value to AD without overwriting the verified
    // column used in the original finite mixture comparison.
    fn try_site(
        &mut self,
        x: &[f64],
        ad: bool,
        initial: bool,
    ) -> Result<Option<&Point>, pmcore::regions::RegionError> {
        let k = key(x);
        let cached = self.cache.get(&k);
        let new = cached.is_none();
        if let Some(site) = cached {
            let Some(p) = site else {
                return Ok(None);
            };
            if !ad || (p.ad_tried && p.subset().is_none()) {
                return Ok(self.cache[&k].as_ref());
            }
        } else if initial {
            self.work.initial_sites += 1;
        } else {
            if self.work.new_sites >= self.cfg.max_new_sites {
                return Ok(None);
            }
            self.work.new_sites += 1;
        }
        let mut derivatives = None;
        let mut logs = None;
        let numerical = if self.approximate {
            self.work.approximate_calls += 1;
            let order = if ad { 2 } else { 0 };
            if let Some(v) = self.static_trial(x, ad) {
                Some(v)
            } else if let Some(bank) = self.responses.as_mut().filter(|b| new && b.has_room()) {
                self.model
                    .ode_trial_readings(x, order)
                    .ok()
                    .map(|(v, terms)| {
                        bank.offer(&self.span, x, terms);
                        v
                    })
            } else {
                self.model.ode_proposal(x, order).ok()
            }
        } else {
            None
        };
        let mut approximate_logs = None;
        if let Some(v) = numerical {
            self.work.step_attempts += v.attempts;
            if ad {
                self.work.ad_calls += 1;
                let widths = &self.span.widths;
                derivatives = Some(
                    v.gradients
                        .into_iter()
                        .zip(v.hessians)
                        .map(|(g, h)| Derivatives::scaled(g, h, widths))
                        .collect(),
                );
            } else {
                self.work.scalar_calls += 1;
            }
            approximate_logs = Some(v.logs);
        } else if ad && self.cfg.analytical {
            derivatives = self.rate_metric(x);
            if derivatives.is_none() {
                derivatives = self.plane_metric(x)?;
            }
            if derivatives.is_none() {
                self.work.failed_calls += 1;
            }
        } else if ad {
            self.work.ad_calls += 1;
            let cell = self.span.patch(x);
            if let Ok(p) = trial::patch(self.model, &cell, x) {
                self.work.step_attempts += p.attempts();
                if let Ok(rows) = p.scores(&cell) {
                    let widths = &self.span.widths;
                    derivatives = Some(
                        rows.iter()
                            .map(|s| {
                                let mut g: Vec<f64> = s
                                    .log
                                    .gradient
                                    .iter()
                                    .zip(widths)
                                    .map(|(r, &width)| r.midpoint() * width)
                                    .collect();
                                let mut h = Vec::with_capacity(s.log.curvature.len());
                                for (i, &u) in widths.iter().enumerate() {
                                    for &w in &widths[i..] {
                                        h.push(2. * s.log.curvature[h.len()].midpoint() * u * w);
                                    }
                                }
                                // At a known corner a two-sided gradient
                                // may not exist. Optimize on this face.
                                for &(axis, c) in &self.span.breaks {
                                    if x[axis] == c {
                                        newton::freeze(&mut g, &mut h, axis, 0.);
                                    }
                                }
                                Derivatives {
                                    gradient: g,
                                    hessian: h,
                                }
                            })
                            .collect(),
                    );
                    logs = p.anchor_logs().ok();
                }
            }
            if derivatives.is_none() {
                self.work.failed_calls += 1;
            }
        }
        if !new {
            let Some(Some(p)) = self.cache.get_mut(&k) else {
                return Ok(None);
            };
            p.ad = derivatives;
            p.ad_tried = true;
            return Ok(Some(p));
        }
        let (ll, error) = if let Some(ll) = approximate_logs {
            (ll, vec![])
        } else {
            let logs = if let Some(logs) = logs {
                logs
            } else {
                self.work.scalar_calls += 1;
                let value = if self.cfg.analytical {
                    match self.rate_column(x) {
                        Some(v) => Ok((v, 0)),
                        None => super::enclosed::at(self.model, x),
                    }
                } else {
                    trial::values(self.model, x)
                };
                match value {
                    Ok((l, n)) => {
                        self.work.step_attempts += n;
                        l
                    }
                    Err(error) => {
                        self.work.failed_calls += 1;
                        self.cache.insert(k, None);
                        return match error {
                            pmcore::regions::RegionError::Unresolved(_) => Ok(None),
                            e => Err(e),
                        };
                    }
                }
            };
            verify::split_logs(&logs)
        };
        let site = self.cache.entry(k).or_insert(Some(Point {
            atom: Atom {
                point: x.to_vec(),
                ll,
            },
            error,
            ad: derivatives,
            ad_tried: ad,
        }));
        Ok(site.as_ref())
    }
    // Keep fast trial ordering separate from directed acceptance.
    fn improves(&self, next: &Population, previous: &Population) -> Result<bool> {
        if self.approximate {
            return Ok(next.improves(previous));
        }
        let now = self.score(next)?;
        let then = self.score(previous)?;
        if now.0 > then.1 {
            return Ok(true);
        }
        if now.1 <= then.0 || !(next.centered || previous.centered) {
            return Ok(false);
        }
        let old = self.directed_columns(previous)?;
        let new = self.directed_columns(next)?;
        let change = super::gain::gain_from_cache([(&previous.theta, &old), (&next.theta, &new)])?;
        Ok(change.0 > 0.)
    }
    fn score(&self, p: &Population) -> Result<(f64, f64)> {
        verify::primal(&self.directed_columns(p)?).context("unresolved finite ODE likelihood")
    }
    fn directed_columns(&self, p: &Population) -> Result<Vec<verify::Column<'_>>> {
        debug_assert!(!self.approximate);
        let mut columns = Vec::with_capacity(p.atoms.len());
        for (atom, weight) in p.atoms.iter().zip(p.weights.iter()) {
            let site = self.get(&atom.point).context("incomplete ODE column")?;
            columns.push(verify::Column {
                ll: &site.atom.ll,
                error: &site.error,
                weight,
            });
        }
        Ok(columns)
    }
}
impl<M> Core<M>
where
    Self: Trial,
{
    // The evolving search law can differ from the last returnable checkpoint.
    // Report only committed updates, never rejected trials or patient data.
    fn trace_move(&self, stage: &'static str, p: &Population) {
        tracing::debug!(target: "pmcore::cnpo::progress",
            stage, working_ll = p.ll, supports = p.atoms.len(), new_sites = self.work.new_sites);
    }
    fn correct(&mut self, p: &Population, sites: Vec<Atom>) -> Result<Population> {
        self.work.weight_solves += 1;
        p.correct(sites)
    }
    // Proposal batches start with the entire current dictionary. Refit once
    // if anything was appended, and commit only after the population check.
    // Relocations and terminal corrections have different failure policies.
    fn accept_extension(&mut self, pop: &mut Population, sites: Vec<Atom>) -> Result<bool> {
        if sites.len() <= pop.atoms.len() {
            return Ok(false);
        }
        let next = self.correct(pop, sites)?;
        if !self.improves(&next, pop)? {
            return Ok(false);
        }
        *pop = next;
        self.trace_move("extension", pop);
        Ok(true)
    }

    fn accept_site(&mut self, pop: &mut Population, site: Atom) -> Result<bool> {
        let mut sites = pop.atoms.clone();
        sites.push(site);
        self.accept_extension(pop, sites)
    }

    // A non-smooth maximum may lie exactly at the time of a sample.
    // Test this face in the original objective. A nearby trial that
    // would be worse on the face is never forced to remain there.
    fn event_faces(&mut self, p: &mut Population) -> Result<bool> {
        if self.span.breaks.is_empty() {
            return Ok(false);
        }
        let mut candidates = Vec::new();
        for (i, a) in p.atoms.iter().enumerate() {
            for &(j, c) in &self.span.breaks {
                let x = a.point[j];
                if (x - c).abs() > self.span.widths[j] * 2e-3 {
                    continue;
                }
                let (l, h) = self.span.bounds[j];
                if x != c {
                    candidates.push((i, j, c));
                } else {
                    for side in [-1., 1.] {
                        candidates.push((
                            i,
                            j,
                            (c + side * self.span.widths[j] * 1e-5).clamp(l, h),
                        ));
                    }
                }
            }
        }
        let mut best = None;
        for (i, j, c) in candidates {
            let mut x = p.atoms[i].point.clone();
            x[j] = c;
            let Some(col) = self.offer(&x) else {
                continue;
            };
            if col.price(&p.q) <= -1e-8 {
                continue;
            }
            let mut sites = p.atoms.clone();
            sites[i] = col.clone();
            if let Some(trial) = self.better_move(p, sites, best.as_ref().unwrap_or(p))? {
                best = Some(trial);
            }
        }
        if let Some(t) = best {
            *p = t;
            self.work.relocations += 1;
            self.trace_move("face", p);
            return Ok(true);
        }
        Ok(false)
    }
    // Failed optional relocation trials leave the feasible population intact.
    fn better_move(
        &mut self,
        p: &Population,
        sites: Vec<Atom>,
        best: &Population,
    ) -> Result<Option<Population>> {
        let Ok(next) = self.correct(p, sites) else {
            return Ok(None);
        };
        Ok(self.improves(&next, best)?.then_some(next))
    }

    fn line_search(&mut self, p: &Population, direction: &[f64]) -> Result<Option<Population>> {
        let d = self.span.widths.len();
        for k in 0..10 {
            let mut trial = Vec::with_capacity(p.atoms.len());
            for (site, delta) in p.atoms.iter().zip(direction.chunks_exact(d)) {
                let x = self.span.moved(&site.point, delta, 0.5_f64.powi(k));
                let Some(col) = self.offer(&x) else { break };
                trial.push(col.clone());
            }
            if trial.len() == p.atoms.len() {
                if let Some(next) = self.better_move(p, trial, p)? {
                    return Ok(Some(next));
                }
            }
        }
        Ok(None)
    }

    fn refine(&mut self, p: &mut Population) -> Result<()> {
        let mut radius = 0.5;
        let trust = self.cfg.trust_region;
        for pass in 0..self.cfg.local_steps {
            if self.work.new_sites >= self.cfg.max_new_sites {
                break;
            }
            for a in &p.atoms {
                self.ensure_ad(&a.point, &p.q);
            }
            let points = p
                .atoms
                .iter()
                .map(|a| self.get(&a.point))
                .collect::<Option<Vec<_>>>()
                .context("missing active site")?;
            // Every fourth trust pass tries the ordinary Newton direction.
            let bound = (trust && pass % 4 != 3).then_some(radius);
            let Some(mut direction) = newton::relocate(&self.span, &points, p, bound) else {
                if self.event_faces(p)? {
                    continue;
                }
                break;
            };
            newton::restrict(
                &mut direction,
                &points,
                p,
                self.cfg.max_new_sites - self.work.new_sites,
            );
            let next = if trust {
                self.trust_step(p, &direction, &mut radius)?
            } else {
                self.line_search(p, &direction)?
            };
            if let Some(next) = next {
                self.work.relocations += 1;
                *p = next;
                self.trace_move(if trust { "trust" } else { "relocation" }, p);
            } else if !self.event_faces(p)? {
                break;
            }
        }
        Ok(())
    }
    fn try_exchanges(
        &mut self,
        pop: &mut Population,
        starts: impl IntoIterator<Item = (Vec<f64>, Vec<usize>)>,
        threshold: f64,
    ) -> Result<bool> {
        let limit = self.cfg.max_new_sites;
        for (x, face) in starts {
            if let Some(a) = self.maximize_price_to(x, &pop.q, &face, limit) {
                if a.price(&pop.q) > threshold && self.accept_site(pop, a)? {
                    self.work.exchanges += 1;
                    return Ok(true);
                }
            }
            if self.work.new_sites >= limit {
                break;
            }
        }
        Ok(false)
    }

    // Re-distribute unused evaluations when an earlier start exits early.
    // Ridge and tilt may still search cached columns at an exhausted limit.
    fn share_limit(&self, end: usize, left: &mut usize) -> usize {
        let used = self.work.new_sites;
        let limit = used + (end - used).div_ceil(*left);
        *left -= 1;
        limit
    }

    // These batches polish unconstrained starts against the same population.
    // Preserve insertion order and screen duplicates only after polishing.
    fn append_priced_site(
        &mut self,
        x: Vec<f64>,
        q: &[LogMarginal],
        limit: usize,
        sites: &mut Vec<Atom>,
    ) {
        if let Some(site) = self.maximize_price_to(x, q, &[], limit) {
            if site.price(q) > 1e-10 && !sites.iter().any(|a| a.compare(&site).is_eq()) {
                sites.push(site);
            }
        }
    }

    fn maximize_price_to(
        &mut self,
        mut x: Vec<f64>,
        q: &[LogMarginal],
        face: &[usize],
        limit: usize,
    ) -> Option<Atom> {
        for _ in 0..self.cfg.local_steps {
            if !self.ensure_ad(&x, q) {
                break;
            }
            let point = self.get(&x)?;
            let l = point.atom.log_ratio_sum(q);
            let Some(dir) = newton::pricing(&self.span, point, q, l, face) else {
                break;
            };
            let mut moved = false;
            for k in 0..9 {
                let y = self.span.moved(&x, &dir, 0.5_f64.powi(k));
                if y == x {
                    break;
                }
                let trial = if self.work.new_sites >= limit {
                    self.get(&y).map(|p| &p.atom)
                } else {
                    self.offer(&y)
                };
                let Some(t) = trial else { continue };
                let ll = t.log_ratio_sum(q);
                if ll > l + 1e-12 {
                    x = y;
                    moved = true;
                    break;
                }
            }
            if !moved {
                break;
            }
        }
        Some(self.get(&x)?.atom.clone())
    }
}
impl Search<'_> {
    fn output_profiles(&mut self, p: &Population) -> Result<()> {
        // With no remaining physical site a profile can add nothing to
        // the cache. Cached sites still take part in ordinary ranking.
        if self.work.new_sites >= self.cfg.max_new_sites {
            return Ok(());
        }
        let d = self.span.widths.len();
        if self.work.profile_calls == 0 && d >= 2 {
            if let Some(scale) = trial::scales(self.model, &self.span.bounds)?
                .into_iter()
                .next()
            {
                let cap = (64 * d).min(512).min(self.cfg.max_new_sites / 3);
                if cap == 0 {
                    return Ok(());
                }
                // A fixed auxiliary design makes the coverage reproducible.
                // This search consumes no reference support locations.
                let samples = Theta::sobol_with_seed(p.theta.parameters(), cap, 0xBB15)?;
                for (i, r) in samples.matrix().row_iter().enumerate() {
                    let mut x = r.iter().copied().collect::<Vec<_>>();
                    for (j, &(a, b)) in self.span.bounds.iter().enumerate() {
                        let u = (x[j] - a) / (b - a);
                        if a > 0. && b / a > 4. && i % 2 == 0 {
                            x[j] = (a.ln() + u * (b.ln() - a.ln())).exp().clamp(a, b);
                        }
                    }
                    if i % 4 == 3 {
                        let j = (i / 4) % d;
                        let (a, b) = self.span.bounds[j];
                        x[j] = if (i / (4 * d)).is_multiple_of(2) {
                            a
                        } else {
                            b
                        };
                    }
                    self.work.profile_calls += 1;
                    if let Some(pr) = profile::Profile::from(self.model, &x, &self.span, scale) {
                        self.profiles.push(pr);
                    }
                    if self.work.profile_calls >= 8 && self.profiles.is_empty() {
                        break;
                    }
                }
            }
        }
        let mut starts = self
            .profiles
            .iter()
            .filter_map(|s| s.best(&self.span, &p.q))
            .collect::<Vec<_>>();
        starts.sort_by(|x, y| y.0.total_cmp(&x.0));
        for (_, x) in starts.into_iter().take(3 * d + 2) {
            self.ensure_site(&x, false, false);
        }
        Ok(())
    }
}
impl<M> Core<M>
where
    Self: Trial,
{
    fn extra_starts(&mut self, p: &Population) {
        for a in &p.atoms {
            if self.work.new_sites >= self.cfg.max_new_sites {
                break;
            }
            let x = &a.point;
            self.ensure_ad(x, &p.q);
            let dir = self.get(x).and_then(|pt| {
                let l = pt.atom.log_ratio_sum(&p.q);
                newton::split(&self.span, pt, &p.q, l)
            });
            if let Some(dir) = dir {
                for step in [-0.025, 0.025, -0.1, 0.1] {
                    let y = self.span.moved(x, &dir, step);
                    self.offer(&y);
                }
            }
            // Test the nearest dose-order changes on each side.
            for j in 0..x.len() {
                let cuts = self
                    .span
                    .breaks
                    .iter()
                    .filter(|&&(a, _)| a == j)
                    .map(|&(_, c)| c);
                let lo = cuts.clone().filter(|&t| t < x[j]).max_by(f64::total_cmp);
                let hi = cuts.filter(|&t| t > x[j]).min_by(f64::total_cmp);
                let (l, h) = self.span.bounds[j];
                let mut targets = vec![l, h];
                targets.extend([lo, hi].into_iter().flatten());
                let stride = self.span.breaks.len().div_ceil(4 * x.len() + 8).max(1);
                targets.extend(
                    self.span
                        .breaks
                        .iter()
                        .step_by(stride)
                        .filter(|&&(axis, _)| axis == j)
                        .map(|&(_, c)| c),
                );
                targets.sort_by(f64::total_cmp);
                targets.dedup();
                for c in targets {
                    if x[j] == c || (x[j] - c).abs() > 0.45 * self.span.widths[j] {
                        continue;
                    }
                    let predicted = self.get(x).and_then(|pt| {
                        let cost = pt.atom.log_ratio_sum(&p.q);
                        newton::face_start(&self.span, pt, &p.q, cost, j, c)
                    });
                    if let Some(y) = predicted {
                        self.offer(&y);
                    }
                    let mut y = x.clone();
                    y[j] = c;
                    self.offer(&y);
                }
            }
        }
    }
    fn propose(
        &mut self,
        p: &mut Population,
        hint: Option<Vec<f64>>,
        thorough: bool,
    ) -> Result<bool> {
        if let Some(x) = hint {
            self.offer(&x);
        }
        let mut mid = self
            .span
            .bounds
            .iter()
            .map(|&(l, h)| l.midpoint(h))
            .collect::<Vec<_>>();
        self.offer(&mid);
        for i in 0..mid.len() {
            let center = mid[i];
            let (l, h) = self.span.bounds[i];
            for y in [l, h] {
                mid[i] = y;
                self.offer(&mid);
            }
            mid[i] = center;
        }
        if thorough {
            // A user-supplied initial grid may exceed the sampler's
            // dimension limit. Skip optional Sobol starts in that case.
            if !self.cfg.analytical
                && self.span.widths.len() <= sobol_burley::NUM_DIMENSIONS as usize
            {
                self.partial_boundary(p)?;
                self.output_profiles(p)?;
            }
            self.extra_starts(p);
        }
        let scores = self
            .cache
            .values()
            .flatten()
            .map(|c| &c.atom)
            .filter(|a| !p.atoms.iter().any(|b| b.compare(a).is_eq()))
            .map(|a| (a.price(&p.q), &a.point));
        if !thorough {
            // First in descending price order, including ties, without a full sort.
            let first = scores
                .min_by(|a, b| b.0.total_cmp(&a.0))
                .map(|(_, x)| (x.clone(), Vec::new()));
            return self.try_exchanges(p, first, 0.);
        }
        let mut ranked = scores
            .map(|(price, x)| (price, x.clone()))
            .collect::<Vec<_>>();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut used: Vec<Vec<f64>> = vec![];
        let d = self.span.widths.len();
        let mut starts = Vec::new();
        for (_, x) in &ranked {
            if !distinct(&mut used, self.span.unit(x), 0.08) {
                continue;
            }
            starts.push((x.clone(), Vec::new()));
            if used.len() >= (2 * d + 2).min(16) {
                break;
            }
        }
        let mut faces = Vec::<(usize, f64)>::new();
        for (_, x) in &ranked {
            if faces.len() >= (2 * d + self.span.breaks.len()).min(36) {
                break;
            }
            if p.atoms.iter().any(|a| self.span.near(&a.point, x, 0.02)) {
                continue;
            }
            for (j, &c) in x.iter().enumerate() {
                let (l, h) = self.span.bounds[j];
                if (c == l || c == h || self.span.breaks.contains(&(j, c)))
                    && !faces.contains(&(j, c))
                {
                    starts.push((x.clone(), vec![j]));
                    faces.push((j, c));
                    break;
                }
            }
        }
        Ok(self.try_exchanges(p, starts, 0.)?
            || self.boundary(p)?
            || self.contributions(p, &ranked)?)
    }
}

#[cfg(test)]
fn unit_search(model: &RegionalModel, dimensions: usize, cfg: OdeFitOptions) -> Search<'_> {
    Search::new(
        model,
        Span::new(vec![(0., 1.); dimensions], vec![]),
        cfg,
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;
    use pmcore::prelude::{
        AssayErrorModel, AssayErrorModels, Data, ErrorPoly, ParameterSpace, Subject,
        SubjectBuilderExt,
    };

    fn grid() -> Theta {
        Theta::from_parts(
            Mat::from_fn(2, 2, |i, _| if i == 0 { 0.25 } else { 0.75 }),
            ParameterSpace::bounded().add("u", 0., 1.).add("v", 0., 1.),
        )
        .unwrap()
    }

    #[test]
    fn law_keys_match_cache_keys_for_strided_rows_and_signed_zero() {
        let mut t = grid();
        t.matrix_mut()[(0, 0)] = -0.;
        let w = Weights::from_vec(vec![1., 0.]);
        assert_eq!(law_key(&t, &w), [(key(&[0., 0.25]), 1_f64.to_bits())]);
    }

    #[test]
    fn matching_wide_intervals_do_not_establish_identity() {
        let t = grid();
        let w = Weights::uniform(2);
        let initial = Initial::new(&t, &w, 2, (-100., -99.));
        assert!(initial.backup.is_some());
        assert!(Initial::new(&t, &w, 1, (-100., -99.)).backup.is_none());
        let changed = Weights::from_vec(vec![0.4, 0.6]);
        assert!(initial.retained(-100., &t, &w));
        assert!(!initial.retained(-100., &t, &changed));
        assert!(initial.retained(-98., &t, &changed));
    }

    fn point(g: f64) -> Point {
        Point {
            atom: Atom {
                point: vec![0.5; 2],
                ll: vec![0.],
            },
            error: vec![],
            ad: Some(
                vec![Derivatives {
                    gradient: vec![g, 0.],
                    hessian: vec![-2., 1., -2.],
                }]
                .into(),
            ),
            ad_tried: true,
        }
    }

    #[test]
    fn coupled_axes_survive_large_systems_and_missing_columns() {
        let span = Span {
            bounds: vec![(0., 1.); 2],
            widths: vec![1.; 2],
            breaks: vec![],
        };
        for k in [2, 129] {
            let mut pop = Population::empty(grid());
            pop.weights = Weights::uniform(k);
            pop.q = vec![LogMarginal::plain(0.)];
            let active = point(0.1);
            let mut missing = point(0.);
            missing.ad = None;
            let mut points = vec![&active; k];
            if k == 2 {
                points[1] = &missing;
            }
            let step = newton::relocate(&span, &points, &pop, None).unwrap();
            // The second partial gradient is zero, but its coupled step
            // is half the first one. A diagonal approximation misses it.
            assert!(step[0] > 0. && (step[1] - 0.5 * step[0]).abs() < 1e-12);
            if k == 2 {
                assert_eq!(step[2..], [0., 0.]);
            }
        }
    }

    #[test]
    fn last_trial_slot_uses_the_largest_directional_contribution() {
        let mut pop = Population::empty(grid());
        pop.weights = Weights::uniform(3);
        pop.q = vec![LogMarginal::plain(0.)];
        let sites = [point(0.02), point(0.1), point(0.04)];
        let mut step = [0.1, 0., 0.1, 0., 0.1, 0.];
        newton::restrict(&mut step, &sites.each_ref(), &pop, 1);
        assert_eq!(step, [0., 0., 0.1, 0., 0., 0.]);
    }

    fn cached_model() -> Result<RegionalModel> {
        let source = r#"
name = cached
kind = ode
params = u,v
states = amount
outputs = cp
init(amount) = u
dx(amount) = -v * amount
out(cp) = amount
"#;
        let data = Data::new(vec![Subject::builder("p")
            .observation(0., 0.75, "cp")
            .build()]);
        let errors = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.25, 0., 0., 0.), 0.),
        )?;
        Ok(RegionalModel::new(
            source,
            &data,
            &errors,
            Default::default(),
        )?)
    }

    #[test]
    fn short_search_retains_first_price_tie_and_handles_empty_cache() -> Result<()> {
        let model = cached_model()?;
        let cfg = OdeFitOptions {
            max_new_sites: 0,
            local_steps: 0,
            ..Default::default()
        };
        let mut s = unit_search(&model, 2, cfg);
        assert!(s.ensure_site(&[0.25; 2], false, true));
        let mut current =
            Population::empty(grid()).correct(vec![s.get(&[0.25; 2]).unwrap().atom.clone()])?;
        assert!(!s.propose(&mut current, None, false)?);
        // The only observation is at t = 0. v has no effect on price.
        for v in [0.75, 0.25, 0.5] {
            assert!(s.ensure_site(&[0.75, v], false, true));
        }
        assert!(s.propose(&mut current, None, false)?);
        assert!(current.atoms.iter().any(|a| a.point == [0.75, 0.25]));
        assert_eq!(s.work.exchanges, 1);
        assert_eq!(s.work.new_sites, 0);
        Ok(())
    }

    #[test]
    fn terminal_batch_recovers_an_orphaned_trial_only_after_replay() -> Result<()> {
        let model = cached_model()?;
        let verification = OdeOptions::replay_only();
        let cfg = OdeFitOptions {
            max_new_sites: 1,
            verification,
            ..Default::default()
        };
        let mut s = unit_search(&model, 2, cfg);
        assert!(s.ensure_site(&[0.25; 2], false, true));
        let old =
            Population::empty(grid()).correct(vec![s.get(&[0.25; 2]).unwrap().atom.clone()])?;
        let b = s.check(&old, verification)?;
        assert!(s.ensure_site(&[0.75; 2], false, false));
        let (new, replay, gain) = s.cached_correction(&old, &b)?.unwrap();
        assert!(gain.lower() > 1.99);
        assert_eq!(s.work.new_sites, 1);
        assert_eq!(s.work.cached_batches, 1);
        assert!(replay.likelihood_interval.0 > b.likelihood_interval.1 + 1.99);
        assert_eq!(new.atoms[0].point, [0.75; 2]);
        // A falsely promising numerical score cannot pass the replay.
        s.cache
            .get_mut(&key(&[0.25; 2]))
            .unwrap()
            .as_mut()
            .unwrap()
            .atom
            .ll[0] = 100.;
        assert!(s.cached_correction(&new, &replay)?.is_none());
        assert_eq!(s.work.cached_batches, 1);
        // Reject a bad terminal proposal. A zero-weight donor must not
        // inflate the support or change the original positive mass.
        s.cache.clear();
        let initial = Initial::new(
            &grid(),
            &Weights::from_vec(vec![0., 1.]),
            1,
            replay.likelihood_interval,
        );
        let kept = s.finish(old, &initial, b, OdeSearchStop::Sites)?;
        assert!(kept.work.retained_initial);
        assert_eq!(kept.theta.nspp(), 1);
        assert_eq!(law_key(&kept.theta, &kept.weights), initial.law);
        assert_eq!(kept.bound.likelihood_interval, replay.likelihood_interval);
        Ok(())
    }
}
