//! Safeguards specific to one fit. No bound can cross a model, domain or
//! data change. Keep the witness of a complete cover and recompute the gap
//! against the current verified law. Never splice prices across duals.
use super::super::{
    domain, gain::intersect, panel::LastReplay, precision, price_sites, support, Batch, SiteReplay,
};
use super::evidence::{relative, WideLaw};
use super::{
    law_key, Initial, Key, OdeBound, OdeFit, OdeOptions, OdeStop, Population, Search, Theta,
    Weights, I,
};
use anyhow::{ensure, Context, Result};
use pmcore::estimation::nonparametric::Psi;
#[cfg(test)]
use pmcore::experimental::support::replay;
use pmcore::experimental::support::trial;
use std::cmp::Ordering;
use std::collections::BTreeMap;

const LOSS: f64 = 1e-8;
const REPORT_WIDTH: f64 = 1e-6;
const REPORT_ROUNDS: usize = 3;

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
    /// A finite correction hit its pass limit after a verified checkpoint.
    WeightLimit,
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
    nominal: Option<std::sync::Arc<[Vec<I>]>>,
    pub(super) ll: f64,
    report_interval: (f64, f64),
    bound: OdeBound,
    evidence: Option<WideLaw>,
    // Optional directed gain from this fit's initial law via the exact
    // pre-correction population. Never a replacement for the raw score.
    via_initial: Option<I>,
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
    let ll = pmcore::experimental::support::compensated(values);
    ensure!((-2. * ll).is_finite(), "nonfinite ODE reporting objective");
    ensure!(
        lo <= ll && ll <= hi,
        "nominal ODE likelihood outside verified interval"
    );
    Ok(ll)
}

// Row shifts are part of the objective. Apply the mixture weight only
// after removing the shared shift, then include both parts separately in
// the final sum. A log weight can be smaller than one ulp of a raw log.
fn reporting_terms(
    plan: &[(usize, f64)],
    raw: &[Vec<I>],
    shifts: &[f64],
    interval: (f64, f64),
) -> Result<f64> {
    let normalization = nominal_log_sum(plan.iter().map(|&(_, p)| p.ln()));
    let terms = shifts.iter().enumerate().flat_map(|(i, &shift)| {
        let local = nominal_log_sum(
            plan.iter()
                .map(|&(j, p)| (raw[j][i].midpoint() - shift) + p.ln()),
        );
        [shift, local, -normalization]
    });
    reported_ll(terms, interval)
}

impl Checked {
    fn new(
        t: &Theta,
        w: &Weights,
        batch: &Batch,
        bound: OdeBound,
        raw: &mut [Vec<I>],
        search: &mut Search<'_>,
    ) -> Result<Self> {
        let model = search.model;
        let work = &mut search.work;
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
        let original = bound.likelihood_interval;
        // Save the original, unrefined enclosures. A later accuracy pass
        // changes only the reported columns and never this proof.
        let evidence = if pmcore::experimental::support::needs_center(
            original.0,
            batch.reference().marginals.iter().copied(),
        ) {
            Some(WideLaw::from_raw(t, w, raw)?)
        } else {
            None
        };
        ensure!(
            raw.len() == points.len() && raw.iter().all(|v| v.len() == n),
            "invalid point replay dimensions"
        );
        // A log-sum of broad *conditional* midpoints can be off by
        // multiple LL units even when it lies inside the original interval.
        // Tighten only the influential columns. Never mutate the batch
        // from which the original dual and proof were constructed.
        let mut report_interval = original;
        if precision::width(I::new(original.0, original.1)) > REPORT_WIDTH {
            let scored = precision::refine_table(
                model,
                &points,
                &plan,
                raw,
                batch.reference().steps,
                REPORT_WIDTH,
                if batch.reference().enclosed {
                    0
                } else {
                    REPORT_ROUNDS
                },
            )?;
            ensure!(
                scored.initial_interval == original,
                "reporting and proof columns differ"
            );
            work.accuracy_sites += scored.site_evaluations - scored.distinct_sites;
            report_interval = scored.likelihood_interval;
            // Keep the proof replayable with its original lower, but
            // reject any past or future ceiling contradicted by this
            // tighter feasible score, including on an unselected law.
            search.history.observe_lower(report_interval.0)?;
        }
        let value = |i: usize, j: usize| raw[j][i].midpoint();
        let psi = pmcore::experimental::support::from_log_likelihoods(
            ndarray::Array2::from_shape_fn((n, plan.len()), |(i, j)| value(i, plan[j].0)),
        )?;
        let ll = reporting_terms(&plan, raw, support::row_log_scales(&psi), original)?;
        // Intersected marginal enclosures can be narrower than the image
        // of the final midpoints. The hull includes both the exact score
        // and the scalar reconstructed from the returned Psi.
        report_interval.0 = report_interval.0.min(ll);
        report_interval.1 = report_interval.1.max(ll);
        work.wide_scores += usize::from(
            precision::width(I::new(report_interval.0, report_interval.1)) > REPORT_WIDTH,
        );
        Ok(Self {
            evidence,
            via_initial: None,
            // Retain original logs on analytical fits only. Exponentiating a
            // negligible column would hide a nominal implementation error.
            nominal: batch
                .reference()
                .enclosed
                .then(|| plan.iter().map(|&(j, _)| raw[j].clone()).collect()),
            report_interval,
            theta: t.clone(),
            weights: w.clone(),
            psi,
            ll,
            bound,
        })
    }
    fn paired(&self, old: &Checked) -> Result<Option<(f64, f64)>> {
        relative(
            self.evidence.as_ref(),
            old.evidence.as_ref(),
            self.likelihood_interval,
            old.likelihood_interval,
        )
    }
    fn gain_over_initial(&self, initial: &Initial) -> Result<Option<(f64, f64)>> {
        relative(
            self.evidence.as_ref(),
            initial.evidence.as_ref(),
            self.likelihood_interval,
            initial.interval,
        )
    }
    pub(super) fn eligible(&self, initial: &Initial) -> Result<bool> {
        Ok(self.theta.nspp() <= initial.n
            && (self.via_initial.is_some_and(|v| v.lower() >= -LOSS)
                || initial.retained(self.likelihood_interval.0, &self.theta, &self.weights)
                || self
                    .gain_over_initial(initial)?
                    .is_some_and(|(lo, _)| lo >= -LOSS)))
    }
}

/// The numerical PMcore point estimate and its matrix are distinct from
/// the interval that controls selection and the optimality statement.
#[derive(Clone)]
pub(crate) struct Completed {
    pub(crate) fit: OdeFit,
    pub(crate) psi: Psi,
    pub(crate) nominal: Option<std::sync::Arc<[Vec<I>]>>,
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
    // All profile rounds share the allowance set at the first plateau.
    pub(super) profile_budget: Option<usize>,
    pub(super) previous: LastReplay,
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
    (b.gap_upper, b.stop) = super::super::panel::decision(
        b.global_upper,
        interval.0,
        tolerance,
        support::cover_stop(&b),
    )?;
    Ok(b)
}

impl History {
    // All laws here were replayed on the immutable model and box of this
    // search. A contradiction is a hard error, including on rejected trials.
    fn observe_lower(&mut self, lo: f64) -> Result<()> {
        ensure!(lo.is_finite(), "nonfinite ODE feasible lower");
        self.highest = Some(self.highest.map_or(lo, |x| x.max(lo)));
        if let Some(u) = self.best.as_ref().and_then(|b| b.global_upper) {
            ensure!(u >= lo, "an ODE law exceeds the previous continuous bound");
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
    fn improvement(&self, b: &Checked) -> Result<(f64, f64)> {
        let (lo, hi) = b.likelihood_interval;
        let delta = I::new(lo, hi) - I::new(self.interval.0, self.interval.1);
        let gain = match same_support_loss(&self.law, &law_key(&b.theta, &b.weights), self.n) {
            Some(r) if delta.is_valid() => I::new(delta.lower().max(-r), delta.upper().min(r)),
            Some(r) => I::symmetric(r),
            None => delta,
        };
        ensure!(gain.is_valid(), "contradictory starting score enclosures");
        let gain = b
            .gain_over_initial(self)?
            .into_iter()
            .map(|(l, h)| I::new(l, h))
            .chain(b.via_initial)
            .try_fold(gain, intersect)?;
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
        pmcore::experimental::support::check(&options)?;
        let ranges = domain(self.model, t)?;
        ensure!(ranges == self.span.bounds, "mismatched ODE search box");
        self.work.checks += 1;
        let mut raw = Vec::new();
        let batch = self.history.previous.score(
            self.model,
            t,
            w,
            Some(&mut raw),
            (&mut self.work.replay_sites, &mut self.work.replay_reuses),
        )?;
        let law = batch.reference();
        self.history.observe_lower(law.ll.0)?;
        self.history.proposal = None;
        let prior = self
            .history
            .best
            .as_ref()
            .map(|b| reassess(b, law.ll, law.sites, law.steps, options.tolerance))
            .transpose()?;
        if let Some(b) = prior.as_ref().filter(|b| b.stop == OdeStop::Certified) {
            self.work.inherited_bounds += 1;
            return Checked::new(t, w, &batch, b.clone(), &mut raw, self);
        }
        let mut fresh = price_sites(self.model, t, options, &ranges, &batch)?;
        self.work.regional_calls += fresh.work.patches;
        self.work.rate_nodes += fresh.work.rate_nodes;
        self.work.screens += fresh.work.screens;
        self.work.boxes += fresh.work.boxes;
        self.history.record(&fresh)?;
        if let Some(mut b) = prior {
            if fresh
                .global_upper
                .is_none_or(|u| b.global_upper.is_some_and(|v| v < u))
            {
                // A proof can outlive its pricing law. Chart starts belong to this pass.
                *support::targets_mut(&mut b) = std::mem::take(support::targets_mut(&mut fresh));
                self.work.inherited_bounds += 1;
                return Checked::new(t, w, &batch, b, &mut raw, self);
            }
        }
        Checked::new(t, w, &batch, fresh, &mut raw, self)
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
        bound: &Checked,
    ) -> Result<Option<(Population, Checked, I)>> {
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
        if !self.improves(&trial, pop)? {
            return Ok(None);
        }
        let Some(next) = self.optional_check(&trial)? else {
            return Ok(None);
        };
        let (a, b) = next.likelihood_interval;
        let (c, d) = bound.likelihood_interval;
        let gain = if a > d {
            I::new(a, b) - I::new(c, d)
        } else if let Some((lo, hi)) = next.paired(bound)?.filter(|g| g.0 > 0.) {
            I::new(lo, hi)
        } else {
            return Ok(None);
        };
        self.work.cached_batches += 1;
        Ok(Some((trial, next, gain)))
    }

    // Freeze the actual returnable ordinary law, including final weight
    // correction and compression. The restarts still use the full working
    // population. Preserve a matching incumbent for collection or abort.
    pub(super) fn protect(&mut self, current: &Checked) {
        use sha2::{Digest, Sha256};
        self.history.incumbent = Some(current.clone());
        if self.work.polish_baseline.is_some() {
            return; // Keep the first law's fingerprint for the whole fit.
        }
        let mut h = Sha256::new();
        for (row, w) in current
            .theta
            .matrix()
            .row_iter()
            .zip(current.weights.iter())
        {
            for x in row.iter() {
                h.update(x.to_le_bytes());
            }
            h.update(w.to_le_bytes());
        }
        self.work.polish_baseline = Some(h.finalize().into());
    }

    // Both laws can use the best current cover, including one discovered
    // while scoring the replacement. Prefer a proved lower-scoring law only
    // when it is the only one of the two meeting the requested tolerance.
    fn loses_certificate(&self, new: &Checked, old: &Checked) -> Result<bool> {
        Ok(new.likelihood_interval.0 < old.likelihood_interval.0
            && self.meets_target(old)?
            && !self.meets_target(new)?)
    }

    // Compare replayed laws without transferring a lower endpoint. A
    // proved difference can resolve overlapping absolute intervals.
    fn compare_candidate(&self, new: &Checked, initial: &Initial) -> Result<Ordering> {
        let Some(old) = &self.history.incumbent else {
            return Ok(Ordering::Greater);
        };
        let (lo, hi) = new.likelihood_interval;
        let (old_lo, old_hi) = old.likelihood_interval;
        if self.work.polish_baseline.is_some() {
            // Require separation for the physical scores AND the PMcore
            // reporting values. Keep the protected law on a tie.
            return Ok(
                if new.report_interval.0 > old.report_interval.1 && lo >= old_lo {
                    Ordering::Greater
                } else {
                    Ordering::Less
                },
            );
        }
        if lo <= old_hi && old_lo <= hi {
            // The directed report still encloses the physical score. Use its
            // lower endpoint for ordinary ties in the available gain evidence.
            let (a, b) = (new.report_interval, old.report_interval);
            let mut proof = relative(new.evidence.as_ref(), old.evidence.as_ref(), a, b)?;
            if new.via_initial.is_some() || old.via_initial.is_some() {
                let (p, q) = initial.improvement(new)?;
                let (r, s) = initial.improvement(old)?;
                let delta = I::new(p, q) - I::new(r, s);
                if delta.is_valid() {
                    let (l, h) = proof.unwrap_or((delta.lower(), delta.upper()));
                    let edge = intersect(I::new(l, h), delta)?;
                    proof = Some((edge.lower(), edge.upper()));
                }
            }
            let order = match proof {
                Some((l, _)) if l > 0. => Ordering::Greater,
                Some((_, h)) if h < 0. => Ordering::Less,
                _ => a.0.partial_cmp(&b.0).context("invalid ODE report lower")?,
            };
            if order.is_gt() && !self.loses_certificate(new, old)? {
                return Ok(order);
            }
            if order.is_lt() && !self.loses_certificate(old, new)? {
                return Ok(order);
            }
        }
        lo.partial_cmp(&old_lo)
            .context("invalid ODE likelihood lower")
    }

    // Called at the boundary between two exchange passes. Save only
    // complete, admissible, already-replayed laws. Earlier wins a tie.
    pub(super) fn remember(&mut self, current: Checked, initial: &Initial) -> Result<()> {
        if current.eligible(initial)? && self.compare_candidate(&current, initial)?.is_gt() {
            self.history.incumbent = Some(current);
        }
        Ok(())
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
                    if snapshot.stop == OdeStop::Certified && snapshot.eligible(initial)? =>
                {
                    // A previous cover can already close the gap for this
                    // new law. Finish with its own matching working columns.
                    if let Some(short) = compressed {
                        *pop = short;
                        self.trace_move("compression", pop);
                    }
                    return Ok(Some(snapshot));
                }
                Ok(snapshot) => self.remember(snapshot, initial)?,
                Err(e) if e.is::<SiteReplay>() => self.work.unresolved_replays += 1,
                Err(e) => return Err(e),
            }
        }
        if self.history.incumbent.is_none() {
            let (t, w) = initial
                .backup
                .as_ref()
                .context("no verified population within the support limit at cycle boundary")?;
            // The initial fallback always receives a fresh replay.
            self.history.previous = LastReplay::default();
            let snapshot = self.check_law(t, w, options)?;
            ensure!(
                snapshot.eligible(initial)?,
                "could not verify initial population"
            );
            self.history.incumbent = Some(snapshot);
        }
        Ok(None)
    }

    fn meets_target(&self, law: &Checked) -> Result<bool> {
        let Some(cover) = &self.history.best else {
            return Ok(false);
        };
        let (_, stop) = super::super::panel::decision(
            cover.global_upper,
            law.likelihood_interval.0,
            self.cfg.verification.tolerance,
            support::cover_stop(cover),
        )?;
        Ok(stop == OdeStop::Certified)
    }

    pub(super) fn incumbent_meets_target(&self) -> Result<bool> {
        self.history
            .incumbent
            .as_ref()
            .map_or(Ok(false), |old| self.meets_target(old))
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
        self.history.previous = LastReplay::default();
        let checked = self.check_law(theta, weights, self.cfg.verification)?;
        ensure!(
            checked.eligible(initial)?,
            "could not verify normalized initial population"
        );
        self.work.retained_initial = true;
        self.complete(initial, checked, reason)
    }

    // A regular cycle and an optional restart can both exhaust a
    // finite weight correction. Recover only this typed numerical
    // exit, only after an eligible law has passed directed replay.
    pub(super) fn guard_trial<T>(
        &mut self,
        trial: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<Option<T>> {
        match trial(self) {
            Ok(x) => Ok(Some(x)),
            Err(e)
                if self.history.incumbent.is_some()
                    && e.is::<pmcore::experimental::support::WeightLimit>() =>
            {
                self.work.terminal_failures += 1;
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    pub(super) fn complete(
        mut self,
        initial: &Initial,
        selected: Checked,
        reason: OdeSearchStop,
    ) -> Result<Completed> {
        let improvement_interval = initial.improvement(&selected)?;
        let Checked {
            evidence: _,
            via_initial: _,
            nominal,
            theta,
            weights,
            psi,
            ll,
            report_interval,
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
            integration: self.model.integration(),
            replay_fingerprint: trial::fingerprint(self.model),
            improvement_interval,
            theta,
            weights,
            initial_interval: initial.interval,
            report_interval,
            bound,
            work: self.work,
            search_stop,
        };
        Ok(Completed {
            fit,
            psi,
            ll,
            nominal,
        })
    }

    pub(super) fn finish(
        mut self,
        pop: Population,
        initial: &Initial,
        bound: Checked,
        reason: OdeSearchStop,
    ) -> Result<Completed> {
        match self.guard_trial(|s| s.terminal_candidate(&pop, initial, bound))? {
            Some(Some(p)) => self.complete(initial, p, reason),
            Some(None) => self.recover(initial, reason),
            None => self.recover(initial, OdeSearchStop::WeightLimit),
        }
    }

    pub(super) fn terminal_candidate(
        &mut self,
        pop: &Population,
        initial: &Initial,
        mut bound: Checked,
    ) -> Result<Option<Checked>> {
        let corrected = self.cached_correction(pop, &bound)?;
        let pop = if let Some((ref improved, mut check, gain)) = corrected {
            // P -> Q and Q -> R may resolve a gain that P -> R alone
            // cannot. The exact same Q was replayed on both edges.
            if self.loses_certificate(&check, &bound)? {
                self.remember(bound, initial)?;
            } else if !check.eligible(initial)? && bound.eligible(initial)? {
                let (lo, hi) = initial.improvement(&bound)?;
                let sum = I::new(lo, hi) + gain;
                if sum.is_valid() {
                    // The correction was strictly profitable, so padding
                    // the sum cannot weaken the already proved floor.
                    check.via_initial = Some(I::new(lo.max(sum.lower()), sum.upper()));
                } else {
                    self.remember(bound, initial)?;
                }
            }
            bound = check;
            improved
        } else {
            pop
        };
        let compressed = pop.compressed().unwrap_or_else(|_| {
            self.work.terminal_failures += 1;
            None
        });
        let pruned = if self.cfg.prune_at_end {
            compressed
                .as_ref()
                .unwrap_or(pop)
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
            if !self.approximate && !pop.centered && !safe(self.score(&trial)?.0) {
                continue;
            }
            let Some(actual) = self.optional_check(&trial)? else {
                continue;
            };
            if (safe(actual.likelihood_interval.0)
                || actual.paired(&bound)?.is_some_and(|(lo, _)| lo >= -LOSS))
                && actual.eligible(initial)?
                && (!self.loses_certificate(&actual, &bound)? || !bound.eligible(initial)?)
            {
                bound = actual;
                break;
            }
        }
        if !bound.eligible(initial)? {
            if self.can_recover(initial) {
                return Ok(None);
            }
            ensure!(
                bound.theta.nspp() <= n,
                "could not verify terminal QR compression"
            );
            anyhow::bail!(
                "terminal ODE gain inconclusive, retain the input law or refine numerical controls"
            );
        }
        // An ordinary terminal tie keeps the simplified candidate.
        if self.compare_candidate(&bound, initial)?.is_lt() {
            return Ok(None);
        }
        Ok(Some(bound))
    }
}

#[cfg(test)]
mod tests {
    use super::super::unit_search;
    use super::*;
    use faer::Mat;
    use pmcore::prelude::{
        AssayErrorModel, AssayErrorModels, Data, ErrorPoly, ParameterSpace, Subject,
        SubjectBuilderExt,
    };
    fn fixture(formula: &str, observation: f64) -> Result<super::super::RegionalModel> {
        observations(formula, &[observation])
    }
    fn observations(formula: &str, values: &[f64]) -> Result<super::super::RegionalModel> {
        let src=format!("name = check\nkind = ode\nparams = u\nstates = x\noutputs = cp\ndx(x) = 0\nout(cp) = {formula}\n");
        let subjects = values
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                Subject::builder(i.to_string())
                    .observation(0., y, "cp")
                    .build()
            })
            .collect();
        let err = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1., 0., 0., 0.), 0.),
        )?;
        Ok(super::super::RegionalModel::new(
            &src,
            &Data::new(subjects),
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
        unit_search(model, 1, Default::default())
    }

    #[test]
    fn exact_replay_reuses_only_shared_positive_binary64_sites() -> Result<()> {
        let model = observations("u", &[0., 1., 2.])?;
        let make = |values: &[f64]| {
            Theta::from_parts(
                Mat::from_fn(values.len(), 1, |i, _| values[i]),
                ParameterSpace::bounded().add("u", 0., 1.),
            )
        };
        let mut last = LastReplay::default();
        for (points, weights, expected) in [
            (vec![-0., 0.5, 0.5, 1.], vec![1., 2., 3., 4.], 0),
            (
                vec![1., 0.5, 0.5_f64.next_up(), 0.],
                vec![4., 1., 3., 2.],
                2,
            ),
            (vec![1., 0., 0.5, 0.5], vec![2., 0., 1., 5.], 2),
            (vec![0.5_f64.next_up(), 0., 0.5], vec![1., 1., 1.], 1),
        ] {
            let t = make(&points)?;
            let w = Weights::from_vec(weights);
            let mut raw = vec![];
            let mut work = super::super::OdeFitWork::default();
            let cached = last.score(
                &model,
                &t,
                &w,
                Some(&mut raw),
                (&mut work.replay_sites, &mut work.replay_reuses),
            )?;
            let mut reference = vec![];
            let mut cold = super::super::OdeFitWork::default();
            let fresh = LastReplay::default().score(
                &model,
                &t,
                &w,
                Some(&mut reference),
                (&mut cold.replay_sites, &mut cold.replay_reuses),
            )?;
            assert_eq!(work.replay_reuses, expected);
            assert_eq!(work.replay_sites + expected, fresh.reference().sites);
            assert_eq!(cold.replay_sites, fresh.reference().sites);
            assert_eq!(cold.replay_reuses, 0);
            assert_eq!(cached.reference().ll, fresh.reference().ll);
            assert_eq!(cached.reference().steps, fresh.reference().steps);
            assert_eq!(cached.reference().sites, fresh.reference().sites);
            assert_eq!(cached.reference().marginals, fresh.reference().marginals);
            assert_eq!(raw, reference);
            // Refinement may overwrite the report, never the saved columns.
            raw.iter_mut()
                .for_each(|column| column.fill(I::point(100.)));
        }
        let other = observations("u", &[3., 1., 2.])?;
        let t = site(0.5)?;
        let w = Weights::uniform(1);
        let mut raw = vec![];
        let mut work = super::super::OdeFitWork::default();
        let actual = last.score(
            &other,
            &t,
            &w,
            Some(&mut raw),
            (&mut work.replay_sites, &mut work.replay_reuses),
        )?;
        assert_eq!((work.replay_sites, work.replay_reuses), (1, 0));
        assert_eq!(
            actual.reference().ll,
            replay(&other, &t, &w)?.reference().ll
        );
        Ok(())
    }

    #[test]
    fn exact_replay_counts_misses_including_unresolved_batches() -> Result<()> {
        let model = fixture("1/u", 2.)?;
        let mut s = search(&model);
        s.approximate = true;
        s.cfg.verification = OdeOptions::replay_only();
        let option = s.cfg.verification;
        let t = site(0.5)?;
        let w = Weights::uniform(1);
        let before = s.check_law(&t, &w, option)?;
        assert_eq!(s.work.replay_sites, 1);
        let again = s.check_law(&t, &w, option)?;
        assert_eq!(before.likelihood_interval, again.likelihood_interval);
        assert_eq!(again.work.sites, before.work.sites);
        assert_eq!(again.work.site_steps, before.work.site_steps);
        assert_eq!(s.work.replay_sites, 1);
        let rows = [0., 0.5, 0.5, 0.75];
        let bad = Theta::from_parts(
            Mat::from_fn(rows.len(), 1, |i, _| rows[i]),
            t.parameters().clone(),
        )?;
        let Err(error) = s.check_law(&bad, &Weights::uniform(rows.len()), option) else {
            panic!("singular site accepted")
        };
        assert!(error.is::<SiteReplay>());
        assert_eq!(s.work.replay_reuses, 2);
        assert_eq!(s.work.replay_sites, 3);
        let after = s.check_law(&t, &w, option)?;
        assert_eq!(s.work.replay_sites, 4);
        assert_eq!(before.likelihood_interval, after.likelihood_interval);
        assert_eq!(s.work.replay_reuses, 2);
        // Falling back to the initial law is a separate, cold check even
        // when the same column is warm from the last successful batch.
        let initial = Initial::new(&t, &w, 1, before.likelihood_interval);
        let kept = s.recover(&initial, OdeSearchStop::WeightLimit)?;
        assert!(kept.work.retained_initial);
        assert_eq!((kept.work.replay_sites, kept.work.replay_reuses), (5, 2));
        Ok(())
    }

    #[test]
    fn cached_scalar_survives_derivative_upgrade_and_budget_exhaustion() -> Result<()> {
        let model = fixture("u", 1.)?;
        for approximate in [true, false] {
            let mut s = search(&model);
            s.approximate = approximate;
            s.cfg.max_new_sites = 1;
            assert!(s.offer(&[0.]).is_some());
            // A derivative proposal must never replace a previously verified score.
            let p = s
                .cache
                .get_mut(&super::super::key(&[0.]))
                .unwrap()
                .as_mut()
                .unwrap();
            p.atom.ll[0] = 123.;
            let error = p.error.clone();
            let upgraded = s.try_site(&[-0.], true, false)?.unwrap();
            assert!(upgraded.ad_tried && upgraded.ad.is_some());
            assert_eq!(upgraded.atom.ll, [123.]);
            assert_eq!(upgraded.error, error);
            assert_eq!(s.work.new_sites, 1);
            assert_eq!(s.work.ad_calls, 1);
            assert_eq!(s.work.scalar_calls, 1);
            let work = s.work.clone();
            assert_eq!(s.offer(&[-0.]).unwrap().ll, [123.]);
            assert!(s.try_site(&[0.], true, false)?.is_some());
            assert!(s.offer(&[1.]).is_none());
            assert_eq!(s.work, work);
            assert_eq!(s.cache.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn unresolved_and_invalid_sites_are_recorded_once() -> Result<()> {
        let model = fixture("1/u", 2.)?;
        let mut s = search(&model);
        s.approximate = false;
        assert!(s.try_site(&[0.], false, false)?.is_none());
        assert!(s.try_site(&[f64::NAN], false, true).is_err());
        assert_eq!(s.work.new_sites, 1);
        assert_eq!(s.work.initial_sites, 1);
        assert_eq!(s.work.scalar_calls, 2);
        assert_eq!(s.work.failed_calls, 2);
        let work = s.work.clone();
        assert!(s.offer(&[-0.]).is_none());
        assert!(s.offer(&[f64::NAN]).is_none());
        assert_eq!(s.work, work);
        Ok(())
    }

    #[test]
    fn extensions_commit_only_after_a_successful_population_check() -> Result<()> {
        let model = fixture("u", 1.)?;
        for approximate in [true, false] {
            let mut s = search(&model);
            s.approximate = approximate;
            s.cfg.local_steps = 0;
            assert!(s.ensure_site(&[0.], false, true));
            assert!(s.ensure_site(&[1.], false, true));
            let old = s.get(&[0.]).unwrap().atom.clone();
            let mut pop = Population::empty(site(0.)?).correct(vec![old.clone()])?;
            let mut sites = pop.atoms.clone();
            assert!(!s.accept_extension(&mut pop, sites.clone())?);
            assert_eq!(s.work.weight_solves, 0);
            for x in [0., 1., 1.] {
                s.append_priced_site(vec![x], &pop.q, 0, &mut sites);
            }
            assert_eq!(sites.len(), 2);
            let expected = pop.correct(sites.clone())?;
            assert!(s.accept_extension(&mut pop, sites)?);
            assert!(!s.accept_site(&mut pop, old.clone())?);
            s.cache.clear();
            s.approximate = false;
            assert!(s.accept_site(&mut pop, old).is_err());
            assert_eq!(s.work.weight_solves, 3);
            assert_eq!(pop.ll.to_bits(), expected.ll.to_bits());
            assert_eq!(
                law_key(&pop.theta, &pop.weights),
                law_key(&expected.theta, &expected.weights)
            );
        }
        Ok(())
    }

    #[test]
    fn overlapping_absolute_likelihoods_can_admit_a_proven_move() -> Result<()> {
        // Both extreme conditional densities round to about -5e15. Only
        // location zero explains this patient, so the mass ratio is decisive.
        let model = fixture("u", -1e8)?;
        let mut s = search(&model);
        s.approximate = false;
        for x in [0., 1.] {
            assert!(s.ensure_site(&[x], false, true));
        }
        let make = |mass: f64| -> Result<Population> {
            let atoms = [0., 1.].map(|x| s.get(&[x]).unwrap().atom.clone()).to_vec();
            let psi = pmcore::experimental::support::from_log_likelihoods(
                ndarray::Array2::from_shape_fn((1, 2), |(_, j)| atoms[j].ll[0]),
            )?;
            Population::empty(site(0.)?).assemble(
                atoms,
                psi,
                Weights::from_vec(vec![mass, 1. - mass]),
            )
        };
        let old = make(0.38)?;
        let new = make(0.40)?;
        assert!(s.score(&new)?.0 <= s.score(&old)?.1);
        assert!(s.improves(&new, &old)?);
        assert!(!s.improves(&old, &new)?);
        let b = s.check(&old, OdeOptions::replay_only())?;
        let mut initial = Initial::new(&old.theta, &old.weights, 1, b.likelihood_interval);
        initial.evidence = b.evidence.clone();
        let correct = old.correct(vec![old.atoms[0].clone()])?;
        let c = s.check(&correct, OdeOptions::replay_only())?;
        assert!(!initial.retained(c.likelihood_interval.0, &c.theta, &c.weights));
        assert!(c.eligible(&initial)?);
        let (lo, hi) = initial.improvement(&c)?;
        let known = -(0.38_f64).ln();
        assert!(lo <= known && known <= hi && hi - lo < 1e-12);
        // Replay evidence permits strict comparison but cannot relax a
        // protected restart's stronger displayed-likelihood guard.
        s.protect(&b);
        assert!(s.compare_candidate(&c, &initial)?.is_lt());
        Ok(())
    }

    #[test]
    fn tighter_score_can_reverse_a_checkpoint_choice_in_either_order() -> Result<()> {
        // With x(0)=1, x(1)=1/(1+2u). The exact output is 2u/1e6.
        // At y=5.0001e-7 the middle site beats zero by 1e-5 LL.
        let src = "name = score\nkind = ode\nparams = u\nstates = x\noutputs = cp\n\
                   dx(x) = bolus(iv)-2*u*x*x\nout(cp) = x-1/(1+2*u)+2*u/1000000\n";
        let subject = Subject::builder("p")
            .bolus(0., 1., "iv")
            .observation(1., 5.0001e-7, "cp")
            .build();
        let err = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(1e-6, 0., 0., 0.), 0.),
        )?;
        let model = super::super::RegionalModel::new(
            src,
            &Data::new(vec![subject]),
            &err,
            pmcore::regions::Integration {
                order: 10,
                remainder_target: 1e-10,
                max_attempts: 8192,
            },
        )?;
        let w = Weights::uniform(1);
        let start = site(1.)?;
        let initial = Initial::new(&start, &w, 1, replay(&model, &start, &w)?.reference().ll);
        for (prev, next) in [(0., 0.5), (0.5, 0.)] {
            let mut s = search(&model);
            let cfg = OdeOptions::replay_only();
            s.cfg.verification = cfg;
            let old = s.check_law(&site(prev)?, &w, cfg)?;
            let t = site(next)?;
            let pop = Population::empty(t.clone()).correct(replay(&model, &t, &w)?.atoms)?;
            let new = s.check(&pop, cfg)?;
            let (low, high) = if prev == 0. {
                (&old, &new)
            } else {
                (&new, &old)
            };
            assert!(low.eligible(&initial)? && high.eligible(&initial)?);
            assert!(low.likelihood_interval.0 > high.likelihood_interval.0);
            assert!(low.report_interval.1 + 9.9e-6 < high.report_interval.0);
            assert!(new.paired(&old)?.is_none());
            s.remember(old, &initial)?;
            let done = s.finish(pop, &initial, new, OdeSearchStop::NoMove)?;
            assert_eq!(done.theta().matrix()[(0, 0)], 0.5);
            assert_eq!(done.work().retained_verified, prev == 0.5);
            assert_eq!(done.bound().stop, OdeStop::ReplayOnly);
        }
        Ok(())
    }

    #[test]
    fn overlapping_reports_use_the_tighter_lower_endpoint_then_the_raw_one() -> Result<()> {
        let model = fixture("u", 0.)?;
        let mut s = search(&model);
        let at = OdeOptions::replay_only();
        let w = Weights::uniform(1);
        let mut a = s.check_law(&site(0.)?, &w, at)?;
        let mut b = s.check_law(&site(1.)?, &w, at)?;
        let initial = Initial::new(&b.theta, &w, 1, b.likelihood_interval);
        // Widen valid intervals to give A the weaker raw lower, but
        // the stronger report lower. A strict separation test is inconclusive.
        a.bound.likelihood_interval.0 -= 4.;
        b.bound.likelihood_interval.0 -= 1.;
        a.report_interval.0 -= 0.75;
        b.report_interval.0 = b.likelihood_interval.0;
        assert!(a.report_interval.0 < b.report_interval.1);
        s.history.incumbent = Some(b.clone());
        assert!(s.compare_candidate(&a, &initial)?.is_gt());
        s.history.incumbent = Some(a.clone());
        assert!(s.compare_candidate(&b, &initial)?.is_lt());
        a.report_interval.0 = b.report_interval.0;
        s.history.incumbent = Some(a);
        assert!(s.compare_candidate(&b, &initial)?.is_gt());
        Ok(())
    }

    #[test]
    fn paired_order_preserves_a_replayable_certificate() -> Result<()> {
        let model = observations("u", &[-1e8, 1.5])?;
        let mut s = search(&model);
        let replay = OdeOptions::replay_only();
        let a = s.check_law(&site(0.)?, &Weights::uniform(1), replay)?;
        let t = Theta::from_parts(
            Mat::from_fn(2, 1, |i, _| i as f64),
            a.theta.parameters().clone(),
        )?;
        let b = s.check_law(&t, &Weights::from_vec(vec![0.9, 0.1]), replay)?;
        let c = s.check_law(&t, &Weights::from_vec(vec![0.8, 0.2]), replay)?;
        let mut initial = Initial::new(&a.theta, &a.weights, 2, a.likelihood_interval);
        initial.evidence = a.evidence.clone();
        assert!(a.likelihood_interval.0 > b.likelihood_interval.0);
        assert_eq!(b.likelihood_interval.0, c.likelihood_interval.0);
        s.remember(b.clone(), &initial)?;
        // A better raw lower cannot overturn a proved loss, and a raw
        // tie cannot hide a proved gain in either direction.
        assert!(s.compare_candidate(&a, &initial)?.is_lt());
        assert!(s.compare_candidate(&c, &initial)?.is_gt());
        s.remember(c.clone(), &initial)?;
        assert!(s.compare_candidate(&b, &initial)?.is_lt());
        assert!(s.compare_candidate(&c, &initial)?.is_eq());

        // Replay one real cover at three tolerances. With only A certified,
        // keep its proof. If both qualify, prefer C by the paired gain.
        let options = OdeOptions {
            max_boxes: 3,
            max_patches: 3,
            ..s.cfg.verification
        };
        let proof = s.check_law(&a.theta, &a.weights, options)?;
        let gap_a = proof.gap_upper.context("missing cover")?;
        let gap_c = proof
            .witness()
            .recheck(&model, &t, &c.weights, options)?
            .gap_upper
            .context("missing replayed cover")?;
        assert!(gap_a < gap_c);
        s.cfg.verification.tolerance = gap_a;
        assert!(s.compare_candidate(&a, &initial)?.is_gt());
        s.remember(a, &initial)?;
        assert!(s.incumbent_meets_target()?);
        assert!(s.compare_candidate(&c, &initial)?.is_lt());
        s.cfg.verification.tolerance = gap_c;
        assert!(s.compare_candidate(&c, &initial)?.is_gt());

        // A strict tolerance leaves both uncertified. Inherit only the
        // upper and recompute the gap against C's own replay lower.
        s.cfg.verification = options;
        let expected = c.likelihood_interval;
        s.remember(c, &initial)?;
        let kept = s.recover(&initial, OdeSearchStop::NoMove)?;
        assert_eq!(kept.bound.likelihood_interval, expected);
        assert_eq!(kept.bound.global_upper, proof.global_upper);
        assert_eq!(kept.bound.gap_upper, Some(gap_c));
        assert_eq!(kept.search_stop(), OdeSearchStop::NoMove);
        assert_ne!(kept.bound.stop, OdeStop::Certified);
        Ok(())
    }

    #[test]
    fn indirect_gain_survives_an_inconclusive_direct_comparison() -> Result<()> {
        let model = observations("u", &[-1e8, 1.5])?;
        let mut s = search(&model);
        s.approximate = false;
        s.cfg.prune_at_end = false;
        s.cfg.verification = OdeOptions::replay_only();
        assert!(s.ensure_site(&[0.], false, true));
        assert!(s.ensure_site(&[1.], false, false));
        let pop = Population::empty(site(0.)?).correct(vec![s.get(&[0.]).unwrap().atom.clone()])?;
        let q = s.check(&pop, s.cfg.verification)?;
        let p = s.check_law(&site(1e-5)?, &Weights::uniform(1), s.cfg.verification)?;
        // Deliberately keep only a valid coarse absolute score for P.
        // Q clears its upper endpoint. R improves on Q but its own
        // absolute lower endpoint does not clear P's upper endpoint.
        assert!(p.likelihood_interval.1 < q.likelihood_interval.0);
        let initial = Initial::new(
            &p.theta,
            &p.weights,
            2,
            (p.likelihood_interval.0, q.likelihood_interval.0),
        );
        let trial = pop.correct(s.cache.values().flatten().map(|p| p.atom.clone()).collect())?;
        let r = s.check(&trial, s.cfg.verification)?;
        assert!(q.eligible(&initial)? && !r.eligible(&initial)?);
        assert!(r.paired(&q)?.unwrap().0 > 0.072);
        let replay = r.likelihood_interval;
        let mut contradiction = r.clone();
        contradiction.via_initial = Some(I::point(1e10));
        assert!(initial.improvement(&contradiction).is_err());
        s.remember(p, &initial)?;
        let done = s.finish(pop, &initial, q, OdeSearchStop::Sites)?;
        assert_eq!(done.work().cached_batches, 1);
        assert!(!done.work().retained_verified && !done.work().retained_initial);
        assert_eq!(done.theta().nspp(), 2);
        assert!(done.improvement_interval().0 > 0.072);
        assert_eq!(done.bound().likelihood_interval, replay);
        Ok(())
    }

    #[test]
    fn correction_can_certify_only_the_previous_law() -> Result<()> {
        let model = observations("u", &[-1e8, 1.5])?;
        let mut s = search(&model);
        s.approximate = false;
        s.cfg.prune_at_end = false;
        assert!(s.ensure_site(&[0.], false, true));
        assert!(s.ensure_site(&[1.], false, false));
        let pop = Population::empty(site(0.)?).correct(vec![s.get(&[0.]).unwrap().atom.clone()])?;
        let old = s.check(&pop, OdeOptions::replay_only())?;
        let mut initial = Initial::new(&old.theta, &old.weights, 2, old.likelihood_interval);
        initial.evidence = old.evidence.clone();
        // Use an independent run to choose a tolerance between the two
        // gaps. The search must obtain this cover from the correction.
        let opts = OdeOptions {
            max_boxes: 1,
            max_patches: 1,
            ..s.cfg.verification
        };
        let trial = pop.correct(s.cache.values().flatten().map(|p| p.atom.clone()).collect())?;
        let proof = search(&model).check(&trial, opts)?;
        assert!(proof.paired(&old)?.unwrap().0 > 0.);
        let gap = proof
            .witness()
            .recheck(&model, &old.theta, &old.weights, opts)?
            .gap_upper
            .context("missing cover")?;
        assert!(proof.gap_upper.unwrap() > gap);
        s.cfg.verification = OdeOptions {
            tolerance: gap,
            ..opts
        };
        let cfg = s.cfg.verification;
        assert!(s.history.best.is_none() && s.history.incumbent.is_none());
        let done = s.finish(pop, &initial, old, OdeSearchStop::NoMove)?;
        assert_eq!(done.work().cached_batches, 1);
        assert_eq!(done.theta().nspp(), 1);
        assert_eq!(done.bound().stop, OdeStop::Certified);
        let replayed = done
            .snapshot()?
            .recheck(&model, done.theta().parameters(), cfg)?;
        assert_eq!(replayed.gap_upper, done.bound().gap_upper);
        assert_eq!(replayed.stop, OdeStop::Certified);
        Ok(())
    }

    #[test]
    fn restart_counts_only_first_full_attempt_even_after_failure() -> Result<()> {
        let model = fixture("u", 0.2)?;
        let mut s = search(&model);
        s.cache.insert(super::super::key(&[0.4]), None);
        assert!(s.promote_restart(&[0.4]).is_none());
        assert_eq!(s.work.restart_promotions, 0);
        assert!(s.promote_restart(&[0.2]).is_some());
        assert!(s.promote_restart(&[0.2]).is_none());
        assert_eq!(s.work.restart_promotions, 1);
        assert_eq!(s.work.new_sites, 1);
        s.cfg.max_new_sites = 1;
        assert!(s.promote_restart(&[0.6]).is_none());
        assert_eq!(s.work.restart_promotions, 1);
        Ok(())
    }

    #[test]
    fn mixture_weights_survive_large_row_offsets() -> Result<()> {
        // The exact centered log factor is log(.6 + .4/e) ≈ -.2954.
        // One row rounds to its shift. On repeated rows the small
        // residuals must survive summation over subjects.
        let x = -5e15;
        let w = [(0, 0.6), (1, 0.4)];
        let raw = [vec![I::point(x); 7], vec![I::point(x - 1.); 7]];
        let wide = (-3e16, 0.);
        let old = nominal_log_sum([x + 0.6f64.ln(), (x - 1.) + 0.4f64.ln()].into_iter());
        assert_eq!(old, x - 1.);
        assert_eq!(reporting_terms(&w, &raw, &[x], wide)?, x);
        // At 7*x the spacing is four. Seven centered terms sum to
        // approximately -2.04 and together change the reported total.
        assert_eq!(
            reporting_terms(&w, &raw, &[x; 7], (-4e16, 0.))?,
            7. * x - 4.
        );
        Ok(())
    }

    #[test]
    fn returned_likelihood_is_recoverable_from_scaled_patient_rows() -> Result<()> {
        // A nonlinear decay with known solution. A duplicate atom tests
        // restoration of input order and masses after selective refinement.
        // A dose of two gives x(t) = 2 / (1 + 2ut).
        let src = "name = check\nkind = ode\nparams = u\nstates = x\noutputs = cp\ndx(x) = bolus(iv) - u*x*x\nout(cp) = x\n";
        let times = [1., 1.05, 1.25];
        let cohort = Data::new(
            times
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    Subject::builder(i.to_string())
                        .bolus(0., 2., "iv")
                        .observation(t, 0.9, "cp")
                        .build()
                })
                .collect(),
        );
        let err = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.1, 0., 0., 0.), 0.),
        )?;
        let model = super::super::RegionalModel::new(
            src,
            &cohort,
            &err,
            pmcore::regions::Integration {
                order: 6,
                remainder_target: 1e-4,
                ..Default::default()
            },
        )?;
        let values = [0.94, 1., 0.94];
        let t = Theta::from_parts(
            Mat::from_fn(3, 1, |i, _| values[i]),
            site(1.)?.parameters().clone(),
        )?;
        let masses = [0.2, 0.55, 0.25];
        let w = Weights::from_vec(masses.to_vec());
        let mut s = search(&model);
        let b = s.check_law(&t, &w, OdeOptions::replay_only())?;
        let matrix = b.psi.matrix();
        let recovered = compensated(support::row_log_scales(&b.psi).iter().enumerate().map(
            |(i, &c)| {
                let row = compensated((0..masses.len()).map(|j| masses[j] * matrix[(i, j)]));
                c + (row / masses.iter().sum::<f64>()).ln()
            },
        ));
        let expected = compensated(times.iter().map(|&time| {
            let ll = values
                .iter()
                .zip(masses)
                .map(|(&u, p)| {
                    let x = 2. / (1. + 2. * u * time);
                    p * (-0.5 * ((0.9 - x) / 0.1).powi(2)).exp()
                })
                .sum::<f64>();
            (ll / (0.1 * std::f64::consts::TAU.sqrt())).ln()
        }));
        assert!(s.work.accuracy_sites > 0, "{:?}", b.likelihood_interval);
        // The raw supports can be reused. Selective refinement still runs,
        // starting from the same raw proof columns each time.
        let refinements = s.work.accuracy_sites;
        let repeated = s.check_law(&t, &w, OdeOptions::replay_only())?;
        assert_eq!((s.work.replay_sites, s.work.replay_reuses), (2, 2));
        assert_eq!(s.work.accuracy_sites, 2 * refinements);
        assert_eq!(b.likelihood_interval, repeated.likelihood_interval);
        assert_eq!(b.report_interval, repeated.report_interval);
        assert_eq!(b.psi, repeated.psi);
        assert!(b.report_interval.0 <= expected && expected <= b.report_interval.1);
        assert!((recovered - b.ll).abs() < 1e-12);
        assert!((recovered - expected).abs() <= REPORT_WIDTH);
        // A cover above the raw lower but below the refined feasible
        // lower is impossible, whether obtained before or after this law.
        let high = s.history.highest.unwrap();
        assert!(high >= b.report_interval.0 && high > b.likelihood_interval.0);
        let mut bad = b.bound.clone();
        bad.global_upper = Some(b.likelihood_interval.0.midpoint(high));
        bad.work.unbounded = 0;
        assert!(s.history.record(&bad).is_err());
        let mut prior = search(&model);
        prior.history.record(&bad)?;
        assert!(prior.check_law(&t, &w, OdeOptions::replay_only()).is_err());
        for i in 0..3 {
            assert_eq!(matrix[(i, 0)], matrix[(i, 2)]);
        }
        Ok(())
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
    fn inherited_upper_does_not_inherit_chart_starts() -> Result<()> {
        let m = fixture("u", 0.5)?;
        let w = Weights::uniform(1);
        let mut s = search(&m);
        let old = s.check_law(&site(0.5)?, &w, s.cfg.verification)?;
        let saved = s.history.best.as_mut().unwrap();
        support::targets_mut(saved).push(([0, 1], [1., 2.]));
        // A replay without branching generates no fresh search targets.
        let new = s.check_law(&site(0.)?, &w, OdeOptions::replay_only())?;
        assert_eq!(s.work.inherited_bounds, 1);
        assert_eq!(new.global_upper, old.global_upper);
        assert_ne!(new.stop, OdeStop::Certified);
        assert!(support::targets(&new).is_empty());
        Ok(())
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
    fn ordinary_cycle_keeps_its_verified_law_on_a_weight_pass_limit() -> Result<()> {
        use pmcore::experimental::support::WeightLimit;
        let model = fixture("u", 0.5)?;
        let mut s = search(&model);
        let old = s.check_law(
            &site(0.25)?,
            &Weights::uniform(1),
            OdeOptions::replay_only(),
        )?;
        let initial = Initial::new(&old.theta, &old.weights, 1, old.likelihood_interval);
        let expected = old.ll;
        s.remember(old, &initial)?;
        assert!(s.work.polish_baseline.is_none());
        assert!(s
            .guard_trial::<()>(|_| Err(anyhow::anyhow!("changed model")))
            .is_err());
        let err = anyhow::Error::new(WeightLimit(128)).context("ordinary pass");
        assert!(s.guard_trial::<()>(|_| Err(err)).is_ok_and(|v| v.is_none()));
        let end = s.recover(&initial, OdeSearchStop::WeightLimit)?;
        assert_eq!(end.ll, expected);
        assert!(end.work().retained_verified);
        assert_eq!(end.search_stop(), OdeSearchStop::WeightLimit);
        Ok(())
    }

    #[test]
    fn protected_correction_recovers_only_a_weight_iteration_limit() -> Result<()> {
        use pmcore::experimental::support::WeightLimit;
        let model = fixture("u", 0.5)?;
        let mut s = search(&model);
        let limit = || anyhow::Error::new(WeightLimit(128)).context("optional correction");
        assert!(s.guard_trial::<()>(|_| Err(limit())).is_err());
        let w = Weights::uniform(1);
        let t = site(0.25)?;
        let old = s.check_law(&t, &w, OdeOptions::replay_only())?;
        let initial = Initial::new(&t, &w, 1, old.likelihood_interval);
        s.protect(&old);
        assert!(s
            .guard_trial::<()>(|_| Err(anyhow::anyhow!("inconsistent upper")))
            .is_err());
        assert_eq!(s.guard_trial(|_| Ok(3))?, Some(3));
        assert!(s.guard_trial::<()>(|_| Err(limit()))?.is_none());
        let end = s.recover(&initial, OdeSearchStop::WeightLimit)?;
        assert_eq!(end.ll, old.ll);
        assert_eq!(end.work().terminal_failures, 1);
        assert!(end.work().retained_verified);
        assert_eq!(end.search_stop(), OdeSearchStop::WeightLimit);
        Ok(())
    }

    #[test]
    fn post_plateau_replacements_require_separation_and_retain_the_proof_floor() -> Result<()> {
        let m = fixture("u", 0.5)?;
        let w = Weights::uniform(1);
        let mut s = search(&m);
        let a = site(0.)?;
        let initial = Initial::new(&a, &w, 1, replay(&m, &a, &w)?.reference().ll);
        let mut baseline = s.check_law(&site(0.25)?, &w, OdeOptions::replay_only())?;
        let better = s.check_law(&site(0.4)?, &w, OdeOptions::replay_only())?;
        let best = s.check_law(&site(0.5)?, &w, OdeOptions::replay_only())?;
        baseline.report_interval.1 = better.report_interval.0;
        s.protect(&baseline);
        assert!(s.work.polish_baseline.is_some());
        // Touching intervals do not give strict improvement.
        assert!(s.compare_candidate(&better, &initial)?.is_lt());
        s.remember(better.clone(), &initial)?;
        assert_eq!(s.history.incumbent.as_ref().unwrap().ll, baseline.ll);
        assert!(s.compare_candidate(&baseline, &initial)?.is_lt());
        let mut drifted = baseline.clone();
        drifted.ll -= 0.25;
        drifted.report_interval.0 = drifted.ll;
        drifted.bound.likelihood_interval.0 -= 0.3;
        assert!(s.compare_candidate(&drifted, &initial)?.is_lt());
        s.remember(drifted, &initial)?;
        assert_eq!(s.history.incumbent.as_ref().unwrap().ll, baseline.ll);
        let mut weak = best.clone();
        weak.bound.likelihood_interval.0 = baseline.bound.likelihood_interval.0 - 1.;
        assert!(s.compare_candidate(&weak, &initial)?.is_lt());
        assert!(s.compare_candidate(&best, &initial)?.is_gt());
        let expected = best.ll;
        s.remember(best, &initial)?;
        assert!(s.compare_candidate(&better, &initial)?.is_lt());
        let still = s.recover(&initial, OdeSearchStop::ReplayFailed)?;
        assert_eq!(still.ll, expected);
        assert_eq!(still.theta().matrix()[(0, 0)], 0.5);
        assert!(still.work().retained_verified);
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
        let expected = b.likelihood_interval;
        s.remember(b, &initial)?;
        let c = site(0.75)?;
        let current = Population::empty(c.clone()).correct(replay(&m, &c, &w)?.atoms)?;
        let cfg = s.cfg.verification;
        let check = s.check(&current, cfg)?;
        assert!(initial.interval.1 < check.likelihood_interval.0);
        assert!(check.likelihood_interval.1 < expected.0);
        let ceiling = check.global_upper;
        let kept = s.finish(current, &initial, check, OdeSearchStop::NoMove)?;
        assert!(kept.work.retained_verified && !kept.work.retained_initial);
        assert_eq!(kept.theta.matrix()[(0, 0)], 0.5);
        assert_eq!(kept.bound.likelihood_interval, expected);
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
        s.remember(verified, &initial)?;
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
        let expected = b.likelihood_interval;
        s.remember(b, &initial)?;
        let mut bad = Population::empty(site(0.)?);
        bad.weights = w;
        assert!(s.optional_check(&bad)?.is_none());
        let kept = s.recover(&initial, OdeSearchStop::ReplayFailed)?;
        assert_eq!(kept.theta.matrix()[(0, 0)], 0.5);
        assert_eq!(kept.bound.likelihood_interval, expected);
        assert_eq!(kept.search_stop(), OdeSearchStop::ReplayFailed);
        assert!(kept.work.retained_verified);
        assert_eq!(kept.work.unresolved_replays, 1);
        Ok(())
    }
}
