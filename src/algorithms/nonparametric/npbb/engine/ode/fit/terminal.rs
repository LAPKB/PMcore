//! Safeguards specific to one fit. No bound can cross a model, domain or
//! data change. Keep the witness of a complete cover and recompute the gap
//! against the current verified law. Never splice prices across duals.
use super::super::{certify_replayed, domain, replay, Batch, Law, SiteReplay};
use super::{
    law_key, Initial, Key, OdeBound, OdeFit, OdeOptions, OdeStop, Population, Search, Theta,
    Weights, I,
};
use crate::estimation::nonparametric::Psi;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

const LOSS: f64 = 1e-8;

/// An exit from the proposal loop. Only the gap of the returned law can
/// certify optimality, irrespective of how that loop stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdeSearchStop {
    /// The current law met the continuous tolerance during the search.
    TargetReached,
    /// Reached the allowed number of exchanges.
    Exchanges,
    /// No more distinct whole-population trial sites were allowed.
    Sites,
    /// No further accepted move with the enabled proposal mechanisms.
    NoMove,
    /// A final numerical candidate failed support replay.
    ReplayFailed,
    /// An earlier feasible law was retained after checking the stopping candidate.
    Retention,
    /// A PMcore observer, controller or stop file ended the search between passes.
    Interrupted,
}

// Keep the verified population together with its own likelihood columns.
// A valid cover can be reused for another law. Its support, patient
// probabilities and interval cannot.
#[derive(Clone)]
pub(super) struct Checked {
    pub(super) theta: Theta,
    pub(super) weights: Weights,
    pub(super) psi: Psi,
    pub(super) ll: f64,
    bound: OdeBound,
}
impl std::ops::Deref for Checked {
    type Target = OdeBound;
    fn deref(&self) -> &OdeBound {
        &self.bound
    }
}

// Keep the reporting calculation separate from site selection and proof.
// A left fold can drift outside a narrow directed interval on a large cohort.
fn compensated(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0_f64, 0_f64);
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

fn nominal_log_sum(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let peak = values.clone().fold(f64::NEG_INFINITY, f64::max);
    peak + compensated(values.map(|v| (v - peak).exp())).ln()
}

fn reported_ll(values: impl Iterator<Item = f64>, (lo, hi): (f64, f64)) -> Result<f64> {
    let ll = compensated(values);
    ensure!((-2. * ll).is_finite(), "nonfinite ODE reporting objective");
    ensure!(
        lo <= ll && ll <= hi,
        "nominal ODE likelihood outside verified interval"
    );
    Ok(ll)
}

impl Checked {
    fn new(t: &Theta, w: &Weights, batch: &Batch, bound: OdeBound) -> Result<Self> {
        // Batch evaluates identical sites once. Restore the exact input
        // order for PMcore, even when two occupied rows coincide.
        let mut keys = BTreeMap::new();
        let mut points = Vec::new();
        let plan = super::super::panel::index_law(t, w, &mut points, &mut keys)?;
        ensure!(
            plan.len() == t.nspp()
                && points.len() == batch.atoms.len()
                && points
                    .iter()
                    .zip(&batch.atoms)
                    .all(|(p, a)| super::key(p) == super::key(&a.point))
                && bound.likelihood_interval == batch.reference().ll,
            "inconsistent ODE result columns"
        );
        let n = batch.reference().marginals.len();
        let psi = Psi::from_log_likelihoods(ndarray::Array2::from_shape_fn(
            (n, plan.len()),
            |(i, j)| batch.atoms[plan[j].0].ll[i],
        ))?;
        let normalization = nominal_log_sum(plan.iter().map(|&(_, p)| p.ln()));
        let rows = (0..n).map(|i| {
            nominal_log_sum(plan.iter().map(|&(j, p)| batch.atoms[j].ll[i] + p.ln()))
                - normalization
        });
        let ll = reported_ll(rows, bound.likelihood_interval)?;
        Ok(Self {
            theta: t.clone(),
            weights: w.clone(),
            psi,
            ll,
            bound,
        })
    }
    pub(super) fn eligible(&self, initial: &Initial) -> bool {
        self.theta.nspp() <= initial.n
            && initial.retained(self.likelihood_interval.0, &self.theta, &self.weights)
    }
}

/// The numerical PMcore point estimate and its matrix are distinct from
/// the interval that controls selection and the optimality statement.
#[derive(Clone)]
pub(crate) struct Completed {
    pub(crate) fit: OdeFit,
    pub(crate) psi: Psi,
    pub(crate) ll: f64,
}
impl std::ops::Deref for Completed {
    type Target = OdeFit;
    fn deref(&self) -> &OdeFit {
        &self.fit
    }
}

#[derive(Default, Clone)]
pub(super) struct History {
    pub(super) incumbent: Option<Checked>,
    best: Option<OdeBound>,
    // A trial from the most recent search can still be useful even if
    // an older search supplies a smaller, complete upper bound.
    pub(super) proposal: Option<Vec<f64>>,
    pub(super) highest: Option<f64>,
}

fn reassess(
    cover: &OdeBound,
    interval: (f64, f64),
    sites: usize,
    steps: usize,
    tolerance: f64,
) -> Result<OdeBound> {
    let mut b = cover.clone();
    b.likelihood_interval = interval;
    b.work.sites = sites;
    b.work.site_steps = steps;
    ensure!(b.global_upper.is_some(), "missing reusable upper bound");
    (b.gap_upper, b.stop) =
        super::super::panel::decision(b.global_upper, interval.0, tolerance, &b.cover_stop)?;
    Ok(b)
}

impl History {
    // All laws here were replayed on the immutable model and box of this
    // search. A contradiction is a hard error, including on rejected trials.
    fn observe(&mut self, law: &Law) -> Result<()> {
        self.highest = Some(self.highest.map_or(law.ll.0, |x| x.max(law.ll.0)));
        if let Some(u) = self.best.as_ref().and_then(|b| b.global_upper) {
            ensure!(
                u >= law.ll.0,
                "an ODE law exceeds the previous continuous bound"
            );
        }
        Ok(())
    }
    fn record(&mut self, b: &OdeBound) -> Result<()> {
        self.proposal = b.proposal.clone();
        if let Some(u) = b.global_upper {
            ensure!(
                b.work.unbounded == 0 && u.is_finite(),
                "incomplete ODE cover"
            );
            ensure!(
                self.highest.is_none_or(|ll| u >= ll),
                "ODE upper below an earlier feasible law"
            );
            if self
                .best
                .as_ref()
                .and_then(|x| x.global_upper)
                .is_none_or(|prior| u < prior)
            {
                self.best = Some(b.clone());
            }
        }
        Ok(())
    }
}

// Replaying two nearly equal laws separately can produce a very wide
// interval for the difference. With the same distinct support, if
// a <= v_j/w_j <= b for all unnormalised positive masses, every patient's
// normalized marginal changes by a factor in [a/b, b/a]. Merge exact
// duplicate locations before taking the ratios. This proof needs no oracle
// for the conditional likelihoods and makes no inference from equal scores.
fn same_support_loss(old: &[(Key, u64)], new: &[(Key, u64)], n: usize) -> Option<f64> {
    if old == new {
        return Some(0.);
    }
    fn merge(rows: &[(Key, u64)]) -> Option<BTreeMap<&Key, I>> {
        let mut out = BTreeMap::new();
        for (x, v) in rows {
            let z = out.entry(x).or_insert(I::ZERO);
            *z = *z + I::point(f64::from_bits(*v));
            if !z.is_valid() || z.lower() <= 0. {
                return None;
            }
        }
        Some(out)
    }
    let a = merge(old)?;
    let b = merge(new)?;
    if a.is_empty() || !a.keys().eq(b.keys()) {
        return None;
    }
    if a.len() == 1 {
        return Some(0.);
    }
    let mut lo = f64::INFINITY;
    let mut hi = 0_f64;
    for (x, y) in a.values().zip(b.values()) {
        let q = *y / *x;
        if !q.is_valid() || q.lower() <= 0. {
            return None;
        }
        lo = lo.min(q.lower());
        hi = hi.max(q.upper());
    }
    let bound = I::point(n as f64) * (I::point(hi).ln() - I::point(lo).ln());
    bound.is_valid().then_some(bound.upper())
}
fn accepted(before: f64, after: f64, old: &[(Key, u64)], new: &[(Key, u64)], n: usize) -> bool {
    let d = I::point(before) - I::point(after);
    (d.is_valid() && d.upper() <= LOSS) || same_support_loss(old, new, n).is_some_and(|g| g <= LOSS)
}
impl Initial {
    fn improvement(&self, b: &OdeBound, t: &Theta, w: &Weights) -> Result<(f64, f64)> {
        let (lo, hi) = b.likelihood_interval;
        let delta = I::new(lo, hi) - I::new(self.interval.0, self.interval.1);
        let gain = match same_support_loss(&self.law, &law_key(t, w), self.n) {
            Some(r) if delta.is_valid() => I::new(delta.lower().max(-r), delta.upper().min(r)),
            Some(r) => I::symmetric(r),
            None => delta,
        };
        ensure!(
            gain.is_valid() && gain.lower() >= -LOSS,
            "inconsistent or unresolved ODE likelihood change"
        );
        Ok((gain.lower(), gain.upper()))
    }
    pub(super) fn retained(&self, lower: f64, t: &Theta, w: &Weights) -> bool {
        accepted(self.interval.1, lower, &self.law, &law_key(t, w), self.n)
    }
}

impl Search<'_> {
    pub(super) fn check(&mut self, p: &Population, options: OdeOptions) -> Result<Checked> {
        self.check_law(&p.theta, &p.weights, options)
    }
    fn check_law(&mut self, t: &Theta, w: &Weights, options: OdeOptions) -> Result<Checked> {
        options.check()?;
        let ranges = domain(self.model, t)?;
        ensure!(ranges == self.span.bounds, "mismatched ODE search box");
        self.work.checks += 1;
        let batch = replay(self.model, t, w).inspect_err(|error| {
            if let Some(failed) = error.downcast_ref::<SiteReplay>() {
                self.work.replay_sites += failed.sites;
            }
        })?;
        let law = batch.reference();
        self.work.replay_sites += law.sites;
        self.history.observe(law)?;
        self.history.proposal = None;
        let prior = self
            .history
            .best
            .as_ref()
            .map(|b| reassess(b, law.ll, law.sites, law.steps, options.tolerance))
            .transpose()?;
        if let Some(b) = prior.as_ref().filter(|b| b.stop == OdeStop::Certified) {
            self.work.inherited_bounds += 1;
            return Checked::new(t, w, &batch, b.clone());
        }
        let fresh = certify_replayed(self.model, t, options, &ranges, &batch)?;
        self.work.regional_calls += fresh.work.patches;
        self.work.screens += fresh.work.screens;
        self.work.boxes += fresh.work.boxes;
        self.history.record(&fresh)?;
        if let Some(b) = prior {
            if fresh
                .global_upper
                .is_none_or(|u| b.global_upper.is_some_and(|v| v < u))
            {
                self.work.inherited_bounds += 1;
                return Checked::new(t, w, &batch, b);
            }
        }
        Checked::new(t, w, &batch, fresh)
    }

    // Only failed site integrations are optional here. An inconsistent
    // proof, invalid input or environmental failure is always propagated.
    pub(super) fn optional_check(&mut self, p: &Population) -> Result<Option<Checked>> {
        match self.check(p, self.cfg.verification) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.is::<SiteReplay>() => {
                self.work.unresolved_replays += 1;
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    // An unused trial slot must not discard a profitable column already
    // computed in a pass. At every eligible exit try one finite weight solve.
    pub(super) fn cached_correction(
        &mut self,
        pop: &Population,
        bound: &OdeBound,
    ) -> Result<Option<(Population, Checked)>> {
        if bound.stop == OdeStop::Certified
            || self.cfg.exchanges == 0
            || self.cfg.max_new_sites == 0
        {
            return Ok(None);
        }
        let columns = || self.cache.values().flatten().map(|pt| &pt.atom);
        if !columns().any(|a| {
            a.price(&pop.q) > 1e-8 / (pop.q.len() as f64)
                && !pop.atoms.iter().any(|b| b.point == a.point)
        }) {
            return Ok(None);
        }
        let sites = columns().cloned().collect();
        let mut trial = match self.correct(pop, sites) {
            Ok(p) => p,
            Err(_) => {
                self.work.terminal_failures += 1;
                return Ok(None);
            }
        };
        if trial.atoms.len() > trial.q.len() {
            let Ok(Some(short)) = trial.compressed() else {
                self.work.terminal_failures += 1;
                return Ok(None);
            };
            trial = short;
        }
        if self.score(&trial)?.0 <= self.score(pop)?.1 {
            return Ok(None);
        }
        let Some(next) = self.optional_check(&trial)? else {
            return Ok(None);
        };
        if next.likelihood_interval.0 <= bound.likelihood_interval.1 {
            return Ok(None);
        }
        self.work.cached_batches += 1;
        Ok(Some((trial, next)))
    }

    // Called at the boundary between two exchange passes. Save only
    // complete, admissible, already-replayed laws. Earlier wins a tie.
    pub(super) fn remember(&mut self, current: &Checked, initial: &Initial) {
        if current.eligible(initial)
            && self
                .history
                .incumbent
                .as_ref()
                .is_none_or(|old| current.likelihood_interval.0 > old.likelihood_interval.0)
        {
            self.history.incumbent = Some(current.clone());
        }
    }

    // Expose an already returnable population at every PMcore boundary.
    // Compression here is for reporting only. The next proposal still has
    // the full working support. Do not start a regional proof for a snapshot.
    pub(super) fn checkpoint(
        &mut self,
        pop: &mut Population,
        initial: &Initial,
    ) -> Result<Option<Checked>> {
        let options = OdeOptions {
            max_boxes: 0,
            max_patches: 0,
            ..self.cfg.verification
        };
        let compressed = if pop.theta.nspp() > initial.n {
            pop.compressed().unwrap_or_else(|_| {
                self.work.terminal_failures += 1;
                None
            })
        } else {
            None
        };
        let p = compressed.as_ref().unwrap_or(pop);
        if p.theta.nspp() <= initial.n
            && !self
                .history
                .incumbent
                .as_ref()
                .is_some_and(|x| law_key(&x.theta, &x.weights) == law_key(&p.theta, &p.weights))
        {
            match self.check(p, options) {
                Ok(snapshot)
                    if snapshot.stop == OdeStop::Certified && snapshot.eligible(initial) =>
                {
                    // A previous cover can already close the gap for this
                    // new law. Finish with its own matching working columns.
                    if let Some(short) = compressed {
                        *pop = short;
                    }
                    return Ok(Some(snapshot));
                }
                Ok(snapshot) => self.remember(&snapshot, initial),
                Err(e) if e.is::<SiteReplay>() => self.work.unresolved_replays += 1,
                Err(e) => return Err(e),
            }
        }
        if self.history.incumbent.is_none() {
            let (t, w) = initial
                .backup
                .as_ref()
                .context("no verified population within the support limit at cycle boundary")?;
            let snapshot = self.check_law(t, w, options)?;
            ensure!(
                snapshot.eligible(initial),
                "could not verify initial population"
            );
            self.history.incumbent = Some(snapshot);
        }
        Ok(None)
    }

    pub(super) fn incumbent_meets_target(&self) -> Result<bool> {
        let (Some(incumbent), Some(cover)) = (&self.history.incumbent, &self.history.best) else {
            return Ok(false);
        };
        let (_, stop) = super::super::panel::decision(
            cover.global_upper,
            incumbent.likelihood_interval.0,
            self.cfg.verification.tolerance,
            &cover.cover_stop,
        )?;
        Ok(stop == OdeStop::Certified)
    }

    pub(super) fn can_recover(&self, initial: &Initial) -> bool {
        self.history.incumbent.is_some() || initial.backup.is_some()
    }

    pub(super) fn recover(mut self, initial: &Initial, reason: OdeSearchStop) -> Result<Completed> {
        if let Some(old) = self.history.incumbent.take() {
            self.work.retained_verified = true;
            return self.complete(initial, old, reason);
        }
        let (theta, weights) = initial
            .backup
            .as_ref()
            .context("no verified initial population within the support limit")?;
        let checked = self.check_law(theta, weights, self.cfg.verification)?;
        ensure!(
            checked.eligible(initial),
            "could not verify normalized initial population"
        );
        self.work.retained_initial = true;
        self.complete(initial, checked, reason)
    }

    pub(super) fn prefer_verified(&self, candidate: &Checked) -> bool {
        self.history
            .incumbent
            .as_ref()
            .is_some_and(|old| old.likelihood_interval.0 > candidate.likelihood_interval.0)
    }

    pub(super) fn complete(
        mut self,
        initial: &Initial,
        selected: Checked,
        reason: OdeSearchStop,
    ) -> Result<Completed> {
        let Checked {
            theta,
            weights,
            psi,
            ll,
            mut bound,
        } = selected;
        // A later check can improve the proof even if the earlier law wins.
        if let Some(b) = self.history.best.as_ref().filter(|b| {
            b.global_upper
                .is_some_and(|u| bound.global_upper.is_none_or(|v| u < v))
        }) {
            bound = reassess(
                b,
                bound.likelihood_interval,
                bound.work.sites,
                bound.work.site_steps,
                self.cfg.verification.tolerance,
            )?;
            self.work.inherited_bounds += 1;
        }
        let search_stop =
            if reason == OdeSearchStop::TargetReached && bound.stop != OdeStop::Certified {
                OdeSearchStop::Retention
            } else {
                reason
            };
        let fit = OdeFit {
            replay_fingerprint: self.model.replay_fingerprint(),
            improvement_interval: initial.improvement(&bound, &theta, &weights)?,
            theta,
            weights,
            initial_interval: initial.interval,
            bound,
            work: self.work,
            search_stop,
        };
        Ok(Completed { fit, psi, ll })
    }

    pub(super) fn finish(
        mut self,
        mut pop: Population,
        initial: &Initial,
        mut bound: Checked,
        reason: OdeSearchStop,
    ) -> Result<Completed> {
        if let Some((corrected, check)) = self.cached_correction(&pop, &bound)? {
            pop = corrected;
            bound = check;
        }
        let compressed = pop.compressed().unwrap_or_else(|_| {
            self.work.terminal_failures += 1;
            None
        });
        let pruned = if self.cfg.prune_at_end {
            compressed
                .as_ref()
                .unwrap_or(&pop)
                .pruned()
                .unwrap_or_else(|_| {
                    self.work.terminal_failures += 1;
                    None
                })
        } else {
            None
        };
        let n = pop.q.len();
        let orig = law_key(&pop.theta, &pop.weights);
        for trial in pruned.into_iter().chain(compressed) {
            if trial.atoms.len() > n {
                continue;
            }
            let key = law_key(&trial.theta, &trial.weights);
            let safe = |lower| accepted(bound.likelihood_interval.1, lower, &orig, &key, n);
            if !self.approximate && !safe(self.score(&trial)?.0) {
                continue;
            }
            let Some(actual) = self.optional_check(&trial)? else {
                continue;
            };
            if safe(actual.likelihood_interval.0)
                && initial.retained(actual.likelihood_interval.0, &trial.theta, &trial.weights)
                && (bound.stop != OdeStop::Certified || actual.stop == OdeStop::Certified)
            {
                bound = actual;
                break;
            }
        }
        if !bound.eligible(initial) {
            if self.can_recover(initial) {
                return self.recover(initial, reason);
            }
            ensure!(
                bound.theta.nspp() <= n,
                "could not verify terminal QR compression"
            );
            anyhow::bail!(
                "terminal ODE gain inconclusive, retain the input law or refine numerical controls"
            );
        }
        // Terminal simplification may spend the documented LOSS only on
        // the current law. Never discard an earlier higher verified lower.
        if self.prefer_verified(&bound) {
            return self.recover(initial, reason);
        }
        self.complete(initial, bound, reason)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{OdeFitOptions, OdeFitWork, Span};
    use super::*;
    use crate::prelude::{
        AssayErrorModel, AssayErrorModels, Data, ErrorPoly, ParameterSpace, Subject,
        SubjectBuilderExt,
    };
    use faer::Mat;
    fn fixture(formula: &str, observation: f64) -> Result<super::super::RegionalModel> {
        let src=format!("name = check\nkind = ode\nparams = u\nstates = x\noutputs = cp\ndx(x) = 0\nout(cp) = {formula}\n");
        let p = Subject::builder("p")
            .observation(0., observation, "cp")
            .build();
        let err = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )?;
        Ok(super::super::RegionalModel::new(
            &src,
            &Data::new(vec![p]),
            &err,
            Default::default(),
        )?)
    }
    fn site(u: f64) -> Result<Theta> {
        Theta::from_parts(
            Mat::from_fn(1, 1, |_, _| u),
            ParameterSpace::bounded().add("u", 0., 1.),
        )
    }
    fn search(model: &super::super::RegionalModel) -> Search<'_> {
        Search {
            model,
            span: Span {
                bounds: vec![(0., 1.)],
                widths: vec![1.],
                breaks: vec![],
            },
            cfg: OdeFitOptions::default(),
            approximate: true,
            profiles: vec![],
            responses: None,
            pair_cursor: 0,
            cache: BTreeMap::new(),
            history: Default::default(),
            work: OdeFitWork::default(),
        }
    }
    #[test]
    fn large_cohort_reporting_respects_the_directed_total() -> Result<()> {
        // Repeat a single exact-fit unit-SD normal log density. There is
        // no need to run an integrator a hundred thousand times.
        let model = fixture("u", 0.5)?;
        let b = replay(&model, &site(0.5)?, &Weights::uniform(1))?;
        let (lo, hi) = b.reference().ll;
        let n = 100_000;
        let total = I::point(n as f64) * I::new(lo, hi);
        let terms = std::iter::repeat_n(b.atoms[0].ll[0], n);
        let reported = reported_ll(terms, (total.lower(), total.upper()))?;
        assert!((reported + 0.5 * (n as f64) * std::f64::consts::TAU.ln()).abs() < 1e-9);
        assert!(reported_ll([1e16, 1., -1e16].into_iter(), (1., 1.)).is_ok());
        assert!(reported_ll([2.].into_iter(), (0., 1.)).is_err());
        assert!(reported_ll([f64::MAX].into_iter(), (0., f64::MAX)).is_err());
        Ok(())
    }

    #[test]
    fn merged_positive_ratios_have_a_distribution_free_loss_bound() {
        let a = vec![
            (vec![0], 0.125_f64.to_bits()),
            (vec![1], 0.75_f64.to_bits()),
            (vec![0], 0.125_f64.to_bits()),
        ];
        let mut b = vec![(vec![1], 3_f64.to_bits()), (vec![0], 1_f64.to_bits())];
        assert!(same_support_loss(&a, &b, 10_000).unwrap() < 1e-8);
        b[0].1 = 3.1_f64.to_bits();
        assert!(same_support_loss(&a, &b, 10_000).unwrap() > 1.);
        b.pop();
        assert!(same_support_loss(&a, &b, 1).is_none());
    }
    #[test]
    fn earlier_proof_retains_its_own_witness_and_replays_the_new_law() -> Result<()> {
        let m = fixture("u", 0.5)?;
        let w = Weights::uniform(1);
        let mut s = search(&m);
        let cfg = s.cfg.verification;
        let first = s.check_law(&site(0.5)?, &w, cfg)?;
        assert_eq!(first.stop, OdeStop::Certified);
        let cells = s.work.boxes;
        let refined = site(0.50001)?;
        let second = s.check_law(&refined, &w, cfg)?;
        assert_ne!(first.likelihood_interval, second.likelihood_interval);
        assert!(second.gap_upper > first.gap_upper);
        assert_eq!(s.work.inherited_bounds, 1);
        assert_eq!(s.work.boxes, cells);
        let other = second.witness().recheck(&m, &refined, &w, cfg)?;
        assert_eq!(second.work, other.work);
        assert_eq!(second.likelihood_interval, other.likelihood_interval);
        assert_eq!(second.global_upper, other.global_upper);
        assert_eq!(second.gap_upper, other.gap_upper);
        assert_eq!(second.stop, other.stop);
        // An older certificate cannot promote a law with a large loss.
        let far = site(0.)?;
        let missing = s.check_law(
            &far,
            &w,
            OdeOptions {
                max_patches: 1,
                max_boxes: 1,
                ..cfg
            },
        )?;
        assert_ne!(missing.stop, OdeStop::Certified);
        assert!(missing.gap_upper.unwrap() >= 0.125);
        assert_eq!(missing.global_upper, first.global_upper);
        let replayed = missing.witness().recheck(&m, &far, &w, cfg)?;
        assert_eq!(missing.stop, replayed.stop);
        assert_eq!(missing.work, replayed.work);
        assert_eq!(missing.gap_upper, replayed.gap_upper);
        Ok(())
    }
    #[test]
    fn unresolved_optional_replay_leaves_a_verified_backup() -> Result<()> {
        let m = fixture("1/u", 2.)?;
        let mut s = search(&m);
        s.cfg.verification = OdeOptions::replay_only();
        let t = site(0.5)?;
        let w = Weights::from_vec(vec![8.]);
        let law = replay(&m, &t, &w)?;
        let old = Initial::new(&t, &w, 1, law.reference().ll);
        // Simulate an optimistic numerical trial at the singular endpoint.
        // Even when the first row fails, the whole batch ran. Count the
        // duplicate once and ignore the zero-mass row, then check the backup.
        let points = [0., 0.75, 0.75, 0.25];
        let grid = Theta::from_parts(Mat::from_fn(4, 1, |i, _| points[i]), t.parameters().clone())?;
        let mut bad = Population::empty(grid);
        bad.weights = Weights::from_vec(vec![1., 1., 2., 0.]);
        assert!(s.optional_check(&bad)?.is_none());
        assert_eq!(s.work.checks, 1);
        assert_eq!(s.work.replay_sites, 2);
        let kept = s.recover(&old, OdeSearchStop::ReplayFailed)?;
        assert_eq!(kept.work.unresolved_replays, 1);
        assert_eq!(kept.work.checks, 2);
        assert_eq!(kept.work.replay_sites, 3);
        assert!(kept.work.retained_initial);
        assert_eq!(kept.theta.matrix()[(0, 0)], 0.5);
        assert_eq!(kept.weights.to_vec(), vec![1.]);
        assert_eq!(kept.bound.stop, OdeStop::ReplayOnly);
        Ok(())
    }
    #[test]
    fn earlier_replayed_population_survives_a_later_worse_trial() -> Result<()> {
        // A -> B -> C. C improves on the original law A but loses to B.
        // Use the tighter continuous cover from C to certify B.
        let m = fixture("u", 0.5)?;
        let w = Weights::uniform(1);
        let mut s = search(&m);
        s.cfg.max_new_sites = 0;
        s.cfg.prune_at_end = false;
        let a = site(0.)?;
        let initial = Initial::new(&a, &w, 1, replay(&m, &a, &w)?.reference().ll);
        let b = s.check_law(&site(0.5)?, &w, OdeOptions::replay_only())?;
        assert!(b.global_upper.is_none());
        s.remember(&b, &initial);
        let c = site(0.75)?;
        let current = Population::empty(c.clone()).correct(replay(&m, &c, &w)?.atoms)?;
        let cfg = s.cfg.verification;
        let check = s.check(&current, cfg)?;
        assert!(initial.interval.1 < check.likelihood_interval.0);
        assert!(check.likelihood_interval.1 < b.likelihood_interval.0);
        let ceiling = check.global_upper;
        let kept = s.finish(current, &initial, check, OdeSearchStop::NoMove)?;
        assert!(kept.work.retained_verified && !kept.work.retained_initial);
        assert_eq!(kept.theta.matrix()[(0, 0)], 0.5);
        assert_eq!(kept.bound.likelihood_interval, b.likelihood_interval);
        assert_eq!(kept.bound.global_upper, ceiling);
        assert_eq!(kept.bound.stop, OdeStop::Certified);
        let replayed = kept.snapshot()?.recheck(&m, a.parameters(), cfg)?;
        assert_eq!(replayed.gap_upper, kept.bound.gap_upper);
        Ok(())
    }

    #[test]
    fn checkpoint_reuses_a_cover_before_another_proposal_pass() -> Result<()> {
        let m = fixture("u", 0.5)?;
        let w = Weights::uniform(1);
        let mut s = search(&m);
        let a = site(0.)?;
        let initial = Initial::new(&a, &w, 1, replay(&m, &a, &w)?.reference().ll);
        let check = s.check_law(&a, &w, s.cfg.verification)?;
        assert_ne!(check.stop, OdeStop::Certified);
        let work = (s.work.regional_calls, s.work.boxes);
        let best = site(0.5)?;
        let mut p = Population::empty(best.clone()).correct(replay(&m, &best, &w)?.atoms)?;
        let verified = s
            .checkpoint(&mut p, &initial)?
            .context("should close at the boundary")?;
        assert_eq!(verified.stop, OdeStop::Certified);
        assert_eq!(verified.global_upper, check.global_upper);
        assert_eq!(work, (s.work.regional_calls, s.work.boxes));
        assert_eq!(p.theta.matrix(), verified.theta.matrix());
        s.remember(&verified, &initial);
        assert!(s.incumbent_meets_target()?);
        Ok(())
    }

    #[test]
    fn an_unresolved_trial_recovers_the_best_eligible_replay() -> Result<()> {
        let m = fixture("1/u", 2.)?;
        let w = Weights::uniform(1);
        let mut s = search(&m);
        let a = site(1.)?;
        let initial = Initial::new(&a, &w, 1, replay(&m, &a, &w)?.reference().ll);
        let b = s.check_law(&site(0.5)?, &w, OdeOptions::replay_only())?;
        s.remember(&b, &initial);
        let mut bad = Population::empty(site(0.)?);
        bad.weights = w;
        assert!(s.optional_check(&bad)?.is_none());
        let kept = s.recover(&initial, OdeSearchStop::ReplayFailed)?;
        assert_eq!(kept.theta.matrix()[(0, 0)], 0.5);
        assert_eq!(kept.bound.likelihood_interval, b.likelihood_interval);
        assert_eq!(kept.search_stop(), OdeSearchStop::ReplayFailed);
        assert!(kept.work.retained_verified);
        assert_eq!(kept.work.unresolved_replays, 1);
        Ok(())
    }
}
