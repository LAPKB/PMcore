//! Select a law after several independent searches on the same training
//! problem. Refit weights on the union of positive sites. Never use the
//! test data, an optimizer's convergence flag, or an old upper for selection.
use super::super::{
    certify_ode, panel::audit_pool, OdeBound, OdeOptions, OdePoolPrecision, OdeWeightAudit,
    RegionalModel, I,
};
use super::SavedOdeFit;
use crate::model::{BoundedParameter, ParameterSpace};
use anyhow::{ensure, Context, Result};

/// Which population was selected after pooling?
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OdePoolSource {
    /// Zero-based index of the input with greatest replayed lower LL.
    /// In a tie, use the earliest input.
    Input(usize),
    /// A finite refit with a strictly higher LL than every input.
    Reweighted,
}

/// A checked multi-start decision. Call [Self::saved] to use the chosen
/// population for later verification. The finite-dictionary audit
/// and the new continuous check have different scopes and work counts.
pub struct OdePool {
    source: OdePoolSource,
    best_input: usize,
    audit: OdeWeightAudit,
    proposal_gain: (f64, f64),
    precision: Option<OdePoolPrecision>,
    bound: OdeBound,
    saved: SavedOdeFit,
}

impl OdePool {
    /// Provenance of the population returned by [Self::saved].
    pub fn source(&self) -> OdePoolSource {
        self.source
    }

    /// Input index chosen by greatest LL lower endpoint, before pooling.
    pub fn best_input(&self) -> usize {
        self.best_input
    }

    /// Candidate LL minus the maximum true LL among the input populations.
    /// This interval describes the proposal even when it was rejected.
    pub fn proposal_gain(&self) -> (f64, f64) {
        self.proposal_gain
    }

    /// Fresh scores, refitted candidate and finite optimum enclosure. The
    /// upper in this audit covers the positive input locations only.
    pub fn audit(&self) -> &OdeWeightAudit {
        &self.audit
    }

    /// Optional work on finite-dictionary precision. Initial integrations
    /// are counted in [Self::audit], selected-law verification in [Self::bound].
    pub fn precision(&self) -> Option<&OdePoolPrecision> {
        self.precision.as_ref()
    }

    /// LL interval used to choose this law. With extra refinement this
    /// can be narrower than the native score recorded by [Self::saved].
    pub fn selection_interval(&self) -> (f64, f64) {
        match self.source {
            OdePoolSource::Input(i) => self.audit.laws[i].likelihood_interval,
            OdePoolSource::Reweighted => self.audit.candidate_interval,
        }
    }

    /// Fresh verification of the selected law with the requested limits.
    /// In replay-only mode there is no continuous upper or certificate.
    pub fn bound(&self) -> &OdeBound {
        &self.bound
    }

    /// The actual selected law with its new recipe. Keep the original
    /// saved fits separately to reproduce earlier proof results.
    pub fn saved(&self) -> &SavedOdeFit {
        &self.saved
    }
}

impl SavedOdeFit {
    /// Compare saved NPBB starts on one unchanged objective. Integrate the
    /// union of positive sites once for the finite audit, verify the input
    /// scores, then verify the chosen law independently. No location search.
    ///
    /// Adopt a reweighted law only if its lower endpoint exceeds every
    /// input upper endpoint. Otherwise select the greatest input lower
    /// endpoint, breaking ties in input order. Overlapping score intervals
    /// need not identify the best true score.
    ///
    /// All snapshots must match the model, cohort, assay, integration
    /// controls, ordered domain and saved score. Earlier upper endpoints
    /// are never used. A failed replay or refit is an error. For unrelated
    /// or externally supplied populations use [super::super::audit_ode_weights].
    pub fn pool(
        model: &RegionalModel,
        domain: &ParameterSpace<BoundedParameter>,
        starts: &[Self],
        options: OdeOptions,
    ) -> Result<OdePool> {
        Self::choose(model, domain, starts, options, None)
    }

    /// Like [Self::pool], with an explicit target on the width of the finite
    /// optimum. Recompute uncertain site columns with tighter integration,
    /// intersect the enclosures and refit the finite dictionary. The per-round
    /// work is at most one extra evaluation of each distinct positive site.
    ///
    /// The original score must still reproduce bit for bit. Inspect
    /// [OdePool::precision] to see whether the width target was achieved.
    /// No continuous bound is derived from this finite width. The chosen law
    /// is independently checked and saved at the original solver settings.
    pub fn pool_refined(
        model: &RegionalModel,
        domain: &ParameterSpace<BoundedParameter>,
        starts: &[Self],
        options: OdeOptions,
        max_width: f64,
        max_rounds: usize,
    ) -> Result<OdePool> {
        Self::choose(
            model,
            domain,
            starts,
            options,
            Some((max_width, max_rounds)),
        )
    }

    fn choose(
        model: &RegionalModel,
        domain: &ParameterSpace<BoundedParameter>,
        starts: &[Self],
        options: OdeOptions,
        target: Option<(f64, usize)>,
    ) -> Result<OdePool> {
        options.check()?;
        ensure!(!starts.is_empty(), "empty ODE start pool");
        let inputs = starts
            .iter()
            .map(|s| s.checked_population(model, domain))
            .collect::<Result<Vec<_>>>()?;
        let laws = inputs.iter().map(|(t, w)| (t, w)).collect::<Vec<_>>();
        let replay = audit_pool(model, &laws, target)?;
        let audit = replay.audit;
        ensure!(
            starts.len() == audit.laws.len() && starts.len() == replay.original.len(),
            "incomplete ODE start audit"
        );
        let mut best = 0;
        let mut max_hi = f64::NEG_INFINITY;
        for (i, (s, law)) in starts.iter().zip(&audit.laws).enumerate() {
            let (lo, hi) = replay.original[i];
            ensure!(
                s.likelihood_bits == [lo.to_bits(), hi.to_bits()],
                "saved ODE score differs at input {i}"
            );
            let (lo, hi) = law.likelihood_interval;
            if lo > audit.laws[best].likelihood_interval.0 {
                best = i;
            }
            max_hi = max_hi.max(hi);
        }
        let (lo, hi) = audit.candidate_interval;
        let max_lo = audit.laws[best].likelihood_interval.0;
        let gain = I::new(lo, hi) - I::new(max_lo, max_hi);
        ensure!(gain.is_valid(), "unrepresentable pooled ODE gain");
        let (source, t, w, expected) = if audit.improves_all() {
            (
                OdePoolSource::Reweighted,
                &audit.theta,
                &audit.weights,
                replay.plain_candidate,
            )
        } else {
            (
                OdePoolSource::Input(best),
                laws[best].0,
                laws[best].1,
                replay.original[best],
            )
        };
        let bound = certify_ode(model, t, w, options)?;
        let (a, b) = bound.likelihood_interval;
        ensure!(
            [a.to_bits(), b.to_bits()] == [expected.0.to_bits(), expected.1.to_bits()],
            "selected ODE population changed on replay"
        );
        ensure!(
            bound
                .global_upper
                .is_none_or(|u| u >= audit.finite_optimum_interval.0),
            "continuous ODE upper below a feasible union score"
        );
        let saved = Self::from_verified(model.replay_fingerprint(), t, w, &bound)?;
        // Confirm that the reweighted law meets the saved-format invariants.
        saved
            .population(domain)
            .context("invalid selected ODE law")?;
        Ok(OdePool {
            source,
            best_input: best,
            audit,
            proposal_gain: (gain.lower(), gain.upper()),
            precision: replay.precision,
            bound,
            saved,
        })
    }
}
