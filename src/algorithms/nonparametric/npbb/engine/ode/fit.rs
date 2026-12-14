//! Fit real support locations. All local calculations are proposals.
//! Neither a small gradient nor exhaustion of a search budget certifies
//! convergence. The final bound is reconstructed from the returned law.
mod blocks;
mod boundary;
mod continuation;
mod contributions;
mod cycle;
pub(crate) use cycle::OdeCycle;
mod metric;
mod newton;
mod patients;
mod profile;
mod responses;
mod ridge;
mod sparse;
mod terminal;
mod tilt;
use super::super::kernel::log_sum;
use super::{
    domain, verify, Atom, OdeBound, OdeOptions, OdeStop, Population, RegionalModel, Theta, Weights,
};
use anyhow::{ensure, Context, Result};
use pharmsol::regions::Interval as I;
use std::collections::BTreeMap;
pub use terminal::OdeSearchStop;

#[derive(Clone, Copy, Debug)]
pub(crate) struct OdeFitOptions {
    /// Limits per full-domain check, in addition to the local proposals.
    pub verification: OdeOptions,
    /// Number of opportunities to introduce a new support location.
    pub exchanges: usize,
    /// Iterations in each local position or pricing solve.
    pub local_steps: usize,
    /// Distinct trial locations beyond the supplied starting grid.
    pub max_new_sites: usize,
    /// Optional final price searches from distinct patient contribution
    /// profiles in fast mode. Disabled by default. At most min(4*d+4,32)
    /// starts, sharing the existing site budget.
    pub contribution_starts: usize,
    /// Only on the final law, after the last exchange. A refit must
    /// retain the original value up to 1e-8 *total* LL, outward.
    pub prune_at_end: bool,
}
impl Default for OdeFitOptions {
    fn default() -> Self {
        Self {
            verification: Default::default(),
            exchanges: 12,
            local_steps: 10,
            max_new_sites: 256,
            contribution_starts: 0,
            prune_at_end: true,
        }
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OdeFitWork {
    /// An update failed the terminal safeguard and the
    /// already feasible starting law was returned after a fresh check.
    pub retained_initial: bool,
    /// An earlier replayed exchange was preferred to a later trial.
    pub retained_verified: bool,
    /// Distinct initial sites attempted, including unresolved offers.
    pub initial_sites: usize,
    pub new_sites: usize,
    pub ad_calls: usize,
    pub scalar_calls: usize,
    pub failed_calls: usize,
    /// Attempted steps in successful local evaluations.
    pub step_attempts: usize,
    /// Finite correction calls in the search, excluding terminal
    /// simplification and the verifier's optional separate dual.
    pub weight_solves: usize,
    pub relocations: usize,
    pub subset_trials: usize,
    pub subset_steps: usize,
    pub exchanges: usize,
    /// Whole-law verification attempts, including unresolved ones and
    /// repeated checks of a fallback. Excludes initial point scoring.
    pub checks: usize,
    /// Active point integrations dispatched for verification, including
    /// separate initial replay when applicable. Duplicates count once per
    /// batch. A failed batch still consumed all of its dispatched work.
    pub replay_sites: usize,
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
    /// Approximate trial AD restricted to influential patients. Counts
    /// individual solves, including upgrades after changing the mixture.
    pub sparse_calls: usize,
    pub sparse_upgrades: usize,
    pub patient_calls: usize,
    pub patient_steps: usize,
    pub patient_batches: usize,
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
/// use pmcore::prelude::npbb::OdeFit;
/// fn read(fit: &OdeFit) {
///     assert_eq!(fit.theta().nspp(), fit.weights().len());
///     let (lo, hi) = fit.bound().likelihood_interval;
///     assert!(lo <= hi);
/// }
/// ```
/// ```compile_fail,E0616
/// use pmcore::prelude::npbb::OdeFit;
/// fn change_sites(a: &mut OdeFit, b: &OdeFit) {
///     a.theta = b.theta().clone();
/// }
/// ```
/// ```compile_fail,E0616
/// use pmcore::prelude::npbb::OdeFit;
/// fn change_weights(a: &mut OdeFit, b: &OdeFit) {
///     a.weights = b.weights().clone();
/// }
/// ```
/// ```compile_fail,E0616
/// use pmcore::prelude::npbb::OdeFit;
/// fn change_proof(a: &mut OdeFit, b: &OdeFit) {
///     a.bound = b.bound().clone();
/// }
/// ```
#[derive(Clone, Debug)]
pub struct OdeFit {
    pub(super) replay_fingerprint: [u8; 32],
    theta: Theta,
    weights: Weights,
    initial_interval: (f64, f64),
    improvement_interval: (f64, f64),
    bound: OdeBound,
    search_stop: OdeSearchStop,
    work: OdeFitWork,
}

impl OdeFit {
    /// Positive support sites, in the same order as [Self::weights].
    pub fn theta(&self) -> &Theta {
        &self.theta
    }
    /// Fitted relative masses for [Self::theta].
    pub fn weights(&self) -> &Weights {
        &self.weights
    }
    /// Directed likelihood of the corrected initial grid.
    pub fn initial_interval(&self) -> (f64, f64) {
        self.initial_interval
    }
    /// Outward enclosure of returned LL minus initial LL. A strictly
    /// positive lower endpoint establishes an improvement. This is
    /// distinct from the upper bound on gains still available.
    pub fn improvement_interval(&self) -> (f64, f64) {
        self.improvement_interval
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
    ad: Option<Vec<Derivatives>>,
    ad_tried: bool,
    subset: Option<Vec<bool>>,
}
#[derive(Clone)]
struct Span {
    bounds: Vec<(f64, f64)>,
    widths: Vec<f64>,
    breaks: Vec<(usize, f64)>,
}
impl Span {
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
type Key = Vec<u64>;
fn key(x: &[f64]) -> Key {
    x.iter()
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
        .map(|(x, w)| (key(&x.iter().copied().collect::<Vec<_>>()), w.to_bits()))
        .collect()
}
struct Initial {
    n: usize,
    interval: (f64, f64),
    law: Vec<(Key, u64)>,
    backup: Option<(Theta, Weights)>,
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
                active.filter_indices(&rows);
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
    fn bind<T>(self, model: T) -> Core<T> {
        Core {
            model,
            span: self.span,
            cfg: self.cfg,
            approximate: self.approximate,
            profiles: self.profiles,
            responses: self.responses,
            pair_cursor: self.pair_cursor,
            cache: self.cache,
            work: self.work,
            history: self.history,
        }
    }
}

impl Search<'_> {
    fn get(&self, x: &[f64]) -> Option<&Point> {
        self.cache.get(&key(x))?.as_ref()
    }
    // Upgrade an existing value to AD without overwriting the verified
    // column used in the original finite mixture comparison.
    fn ensure_site(&mut self, x: &[f64], ad: bool, initial: bool) -> bool {
        // A failed exploratory point cannot be used. The mandatory
        // initial scan below separately propagates structural errors.
        self.try_site(x, ad, initial).unwrap_or(false)
    }

    fn try_site(
        &mut self,
        x: &[f64],
        ad: bool,
        initial: bool,
    ) -> Result<bool, pharmsol::regions::RegionError> {
        let k = key(x);
        let new = !self.cache.contains_key(&k);
        if !new {
            let Some(p) = self.get(x) else {
                return Ok(false);
            };
            if !ad || p.ad_tried {
                return Ok(true);
            }
        } else if initial {
            self.work.initial_sites += 1;
        } else {
            if self.work.new_sites >= self.cfg.max_new_sites {
                return Ok(false);
            }
            self.work.new_sites += 1;
        }
        let mut derivatives = None;
        let mut logs = None;
        let numerical = if self.approximate {
            self.work.approximate_calls += 1;
            let order = if ad { 2 } else { 0 };
            if let Some(bank) = self.responses.as_mut().filter(|b| new && b.has_room()) {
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
            if new {
                self.cache.insert(
                    k,
                    Some(Point {
                        atom: Atom {
                            point: x.to_vec(),
                            ll: v.logs,
                        },
                        error: vec![],
                        ad: derivatives,
                        ad_tried: ad,
                        subset: None,
                    }),
                );
            } else if let Some(Some(p)) = self.cache.get_mut(&k) {
                p.ad = derivatives;
                p.ad_tried = true;
            }
            return Ok(true);
        }
        if ad {
            self.work.ad_calls += 1;
            let cell = self.span.patch(x);
            if let Ok(p) = self.model.ode_patch(&cell, x) {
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
                                        g[axis] = 0.;
                                        let mut j = 0;
                                        for r in 0..g.len() {
                                            for s in r..g.len() {
                                                if axis == r || axis == s {
                                                    h[j] = 0.;
                                                }
                                                j += 1;
                                            }
                                        }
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
            if let Some(Some(p)) = self.cache.get_mut(&k) {
                p.ad = derivatives;
                p.ad_tried = true;
            }
            return Ok(true);
        }
        if logs.is_none() {
            self.work.scalar_calls += 1;
            match self.model.ode_values(x) {
                Ok((l, n)) => {
                    logs = Some(l);
                    self.work.step_attempts += n;
                }
                Err(error) => {
                    self.work.failed_calls += 1;
                    self.cache.insert(k, None);
                    return match error {
                        pharmsol::regions::RegionError::Unresolved(_) => Ok(false),
                        e => Err(e),
                    };
                }
            }
        }
        let mut error = vec![];
        let ll = logs
            .unwrap()
            .into_iter()
            .map(|r| {
                let m = r.midpoint();
                error.push((r - I::point(m)).magnitude());
                m
            })
            .collect();
        self.cache.insert(
            k,
            Some(Point {
                atom: Atom {
                    point: x.to_vec(),
                    ll,
                },
                error,
                ad: derivatives,
                ad_tried: ad,
                subset: None,
            }),
        );
        Ok(true)
    }
    fn score(&self, p: &Population) -> Result<(f64, f64)> {
        if self.approximate {
            // Ranking only. These numbers must not escape as LL bounds.
            return Ok((p.ll, p.ll + 1e-10));
        }
        let mut columns = Vec::with_capacity(p.atoms.len());
        for (atom, weight) in p.atoms.iter().zip(p.weights.iter()) {
            let site = self.get(&atom.point).context("incomplete ODE column")?;
            columns.push(verify::Column {
                ll: &site.atom.ll,
                error: &site.error,
                weight,
            });
        }
        verify::primal(&columns).context("unresolved finite ODE likelihood")
    }
    fn correct(&mut self, p: &Population, sites: Vec<Atom>) -> Result<Population> {
        self.work.weight_solves += 1;
        p.correct(sites)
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
        let mut base = self.score(p)?.1;
        for (i, j, c) in candidates {
            let mut x = p.atoms[i].point.clone();
            x[j] = c;
            if !self.ensure_site(&x, false, false) {
                continue;
            }
            let col = &self.get(&x).unwrap().atom;
            if col.price(&p.q) <= -1e-8 {
                continue;
            }
            let mut sites = p.atoms.clone();
            sites[i] = col.clone();
            if let Ok(trial) = self.correct(p, sites) {
                let score = self.score(&trial)?;
                if score.0 > base {
                    base = score.1;
                    best = Some(trial);
                }
            }
        }
        if let Some(t) = best {
            *p = t;
            self.work.relocations += 1;
            return Ok(true);
        }
        Ok(false)
    }
    fn refine(&mut self, p: &mut Population) -> Result<()> {
        let d = self.span.widths.len();
        for _ in 0..self.cfg.local_steps {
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
            let Some(mut direction) = newton::relocate(&self.span, &points, p) else {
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
            let before = self.score(p)?;
            let mut moved = false;
            for k in 0..10 {
                let mut trial = Vec::with_capacity(p.atoms.len());
                for (site, delta) in p.atoms.iter().zip(direction.chunks_exact(d)) {
                    let x = self.span.moved(&site.point, delta, 0.5_f64.powi(k));
                    if !self.ensure_site(&x, false, false) {
                        break;
                    }
                    trial.push(self.get(&x).unwrap().atom.clone());
                }
                if trial.len() != p.atoms.len() {
                    continue;
                }
                let Ok(next) = self.correct(p, trial) else {
                    continue;
                };
                if next.ll <= before.0 {
                    continue;
                }
                if self.score(&next)?.0 > before.1 {
                    self.work.relocations += 1;
                    *p = next;
                    moved = true;
                    break;
                }
            }
            if !moved && !self.event_faces(p)? {
                break;
            }
        }
        Ok(())
    }
    fn maximize_price(&mut self, x: Vec<f64>, q: &[f64], face: &[usize]) -> Option<Atom> {
        self.maximize_price_to(x, q, face, self.cfg.max_new_sites)
    }
    fn maximize_price_to(
        &mut self,
        mut x: Vec<f64>,
        q: &[f64],
        face: &[usize],
        limit: usize,
    ) -> Option<Atom> {
        for _ in 0..self.cfg.local_steps {
            if !self.ensure_ad(&x, q) {
                break;
            }
            let point = self.get(&x)?;
            let l = log_sum(point.atom.ll.iter().zip(q).map(|(a, b)| a - b));
            let Some(dir) = newton::pricing(&self.span, point, q, l, face) else {
                break;
            };
            let mut moved = false;
            for k in 0..9 {
                let y = self.span.moved(&x, &dir, 0.5_f64.powi(k));
                if y == x {
                    break;
                }
                if self.work.new_sites >= limit && self.get(&y).is_none() {
                    continue;
                }
                if !self.ensure_site(&y, false, false) {
                    continue;
                }
                let t = self.get(&y)?;
                let ll = log_sum(t.atom.ll.iter().zip(q).map(|(a, b)| a - b));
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
    fn output_profiles(&mut self, p: &Population) -> Result<()> {
        // With no remaining physical site a profile can add nothing to
        // the cache. Cached sites still take part in ordinary ranking.
        if self.work.new_sites >= self.cfg.max_new_sites {
            return Ok(());
        }
        let d = self.span.widths.len();
        if self.work.profile_calls == 0 && d >= 2 {
            if let Some(scale) = self.model.ode_scales(&self.span.bounds)?.into_iter().next() {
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
    fn extra_starts(&mut self, p: &Population) {
        for a in &p.atoms {
            if self.work.new_sites >= self.cfg.max_new_sites {
                break;
            }
            let x = &a.point;
            self.ensure_ad(x, &p.q);
            let dir = self.get(x).and_then(|pt| {
                let l = log_sum(pt.atom.ll.iter().zip(&p.q).map(|(a, b)| a - b));
                newton::split(&self.span, pt, &p.q, l)
            });
            if let Some(dir) = dir {
                for step in [-0.025, 0.025, -0.1, 0.1] {
                    let y = self.span.moved(x, &dir, step);
                    self.ensure_site(&y, false, false);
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
                        let cost = log_sum(pt.atom.ll.iter().zip(&p.q).map(|(a, b)| a - b));
                        newton::face_start(&self.span, pt, &p.q, cost, j, c)
                    });
                    if let Some(y) = predicted {
                        self.ensure_site(&y, false, false);
                    }
                    let mut y = x.clone();
                    y[j] = c;
                    self.ensure_site(&y, false, false);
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
        let mut candidates = hint.into_iter().collect::<Vec<_>>();
        let mid = self
            .span
            .bounds
            .iter()
            .map(|&(l, h)| l.midpoint(h))
            .collect::<Vec<_>>();
        candidates.push(mid.clone());
        for (i, &(l, h)) in self.span.bounds.iter().enumerate() {
            for y in [l, h] {
                let mut x = mid.clone();
                x[i] = y;
                candidates.push(x);
            }
        }
        for x in candidates {
            self.ensure_site(&x, false, false);
        }
        if thorough {
            // A user-supplied initial grid may exceed the sampler's
            // dimension limit. Skip optional Sobol starts in that case.
            if self.span.widths.len() <= sobol_burley::NUM_DIMENSIONS as usize {
                self.partial_boundary(p)?;
                self.output_profiles(p)?;
            }
            self.extra_starts(p);
        }
        let mut ranked = self
            .cache
            .values()
            .flatten()
            .map(|c| &c.atom)
            .filter(|a| !p.atoms.iter().any(|b| b.point == a.point))
            .map(|a| (a.price(&p.q), a.point.clone()))
            .collect::<Vec<_>>();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut used: Vec<Vec<f64>> = vec![];
        let d = self.span.widths.len();
        let mut starts = Vec::new();
        for (_, x) in &ranked {
            let at = self.span.unit(x);
            if used
                .iter()
                .any(|u| u.iter().zip(&at).all(|(a, b)| (a - b).abs() < 0.08))
            {
                continue;
            }
            used.push(at);
            starts.push((x.clone(), Vec::new()));
            if !thorough || used.len() >= (2 * d + 2).min(16) {
                break;
            }
        }
        if thorough {
            let mut faces = Vec::<(usize, f64)>::new();
            for (_, x) in &ranked {
                if faces.len() >= (2 * d + self.span.breaks.len()).min(36) {
                    break;
                }
                if p.atoms.iter().any(|a| {
                    a.point
                        .iter()
                        .zip(x)
                        .zip(&self.span.widths)
                        .all(|((&s, &v), &w)| (s - v).abs() < 0.02 * w)
                }) {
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
        }
        for (x, face) in starts {
            if let Some(a) = self.maximize_price(x, &p.q, &face) {
                if a.price(&p.q) > 0. {
                    let mut sites = p.atoms.clone();
                    sites.push(a);
                    let trial = self.correct(p, sites)?;
                    if self.score(&trial)?.0 > self.score(p)?.1 {
                        *p = trial;
                        self.work.exchanges += 1;
                        return Ok(true);
                    }
                }
            }
            if self.work.new_sites >= self.cfg.max_new_sites {
                break;
            }
        }
        if thorough {
            if self.boundary(p)? {
                return Ok(true);
            }
            return self.contributions(p, &ranked);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::{
        AssayErrorModel, AssayErrorModels, Data, ErrorPoly, ParameterSpace, Subject,
        SubjectBuilderExt,
    };
    use faer::Mat;

    fn grid() -> Theta {
        Theta::from_parts(
            Mat::from_fn(2, 2, |i, _| if i == 0 { 0.25 } else { 0.75 }),
            ParameterSpace::bounded().add("u", 0., 1.).add("v", 0., 1.),
        )
        .unwrap()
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
            ad: Some(vec![Derivatives {
                gradient: vec![g, 0.],
                hessian: vec![-2., 1., -2.],
            }]),
            ad_tried: true,
            subset: None,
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
            pop.q = vec![0.];
            let active = point(0.1);
            let mut missing = point(0.);
            missing.ad = None;
            let mut points = vec![&active; k];
            if k == 2 {
                points[1] = &missing;
            }
            let step = newton::relocate(&span, &points, &pop).unwrap();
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
        pop.q = vec![0.];
        let sites = [point(0.02), point(0.1), point(0.04)];
        let mut step = [0.1, 0., 0.1, 0., 0.1, 0.];
        newton::restrict(&mut step, &sites.each_ref(), &pop, 1);
        assert_eq!(step, [0., 0., 0.1, 0., 0., 0.]);
    }

    #[test]
    fn terminal_batch_recovers_an_orphaned_trial_only_after_replay() -> Result<()> {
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
        let model = RegionalModel::new(source, &data, &errors, Default::default())?;
        let verification = OdeOptions::replay_only();
        let mut s = Search {
            model: &model,
            span: Span {
                bounds: vec![(0., 1.); 2],
                widths: vec![1.; 2],
                breaks: vec![],
            },
            cfg: OdeFitOptions {
                max_new_sites: 1,
                verification,
                ..Default::default()
            },
            approximate: true,
            profiles: vec![],
            responses: None,
            pair_cursor: 0,
            cache: BTreeMap::new(),
            work: OdeFitWork::default(),
            history: Default::default(),
        };
        assert!(s.ensure_site(&[0.25; 2], false, true));
        let old =
            Population::empty(grid()).correct(vec![s.get(&[0.25; 2]).unwrap().atom.clone()])?;
        let b = s.check(&old, verification)?;
        assert!(s.ensure_site(&[0.75; 2], false, false));
        let (new, replay) = s.cached_correction(&old, &b)?.unwrap();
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
