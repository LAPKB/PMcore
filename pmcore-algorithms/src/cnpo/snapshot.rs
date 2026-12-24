//! Exact private replay of the final ODE law. A witness alone is a search
//! recipe whose anchors need not include the positive support of the fit.
use super::{
    support, validate_grid, OdeBound, OdeFit, OdeOptions, OdeWitness, RegionalModel, Theta, Weights,
};
use anyhow::{ensure, Result};
use pmcore::experimental::support::trial;
use pmcore::model::{BoundedParameter, ParameterSpace};
use serde::{Deserialize, Serialize};

/// Final ODE population, input identity, and a recipe for independent replay.
///
/// This object includes patient-level dual coordinates. Store privately.
/// JSON readers must preserve unsigned 64-bit integers. The identity detects
/// accidental changes, not malicious edits. Keep the software revision, original
/// data, model text, controls and experimental protocol separately.
///
/// No cached score can establish a bound. [Self::recheck] recomputes both
/// the likelihood and the original search, and requires identical endpoints.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SavedOdeFit {
    format: u32,
    replay_fingerprint: [u8; 32],
    witness: OdeWitness,
    site_bits: Vec<Vec<u64>>,
    weight_bits: Vec<u64>,
    likelihood_bits: [u64; 2],
    upper_bits: Option<u64>,
    checksum: [u8; 32],
}

impl std::fmt::Debug for SavedOdeFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SavedOdeFit")
            .field("format", &self.format)
            .field("site_count", &self.site_bits.len())
            .field("recipe", &self.witness)
            .finish_non_exhaustive()
    }
}

impl OdeFit {
    /// Save the complete final support, including on an inconclusive or
    /// replay-only exit. Saving never implies certification.
    pub fn snapshot(&self) -> Result<SavedOdeFit> {
        SavedOdeFit::from_verified(
            self.replay_fingerprint,
            self.theta(),
            self.weights(),
            self.bound(),
        )
    }
}

mod pool;
pub use pool::OdePool;

impl SavedOdeFit {
    fn from_verified(
        replay_fingerprint: [u8; 32],
        theta: &Theta,
        weights: &Weights,
        bound: &OdeBound,
    ) -> Result<Self> {
        let (lo, hi) = bound.likelihood_interval;
        let mut saved = Self {
            format: 1,
            replay_fingerprint,
            witness: bound.witness().clone(),
            site_bits: theta
                .matrix()
                .row_iter()
                .map(|r| r.iter().map(|x| x.to_bits()).collect())
                .collect(),
            weight_bits: weights.iter().map(f64::to_bits).collect(),
            likelihood_bits: [lo.to_bits(), hi.to_bits()],
            upper_bits: bound.global_upper.map(f64::to_bits),
            checksum: [0; 32],
        };
        saved.checksum = saved.content_digest()?;
        Ok(saved)
    }
}

impl SavedOdeFit {
    // All floats are encoded as integer words. The fixed tuple order makes
    // this independent of whitespace or key order in the outer JSON. A
    // different law can have exactly the same score, so endpoints alone
    // cannot detect a changed support location.
    fn content_digest(&self) -> Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        // Keep the original v1 domain tag so earlier saved fits still replay.
        h.update(b"pmcore.npbb.saved-ode-fit.v1\0");
        serde_json::to_writer(
            &mut h,
            &(
                self.format,
                &self.replay_fingerprint,
                &self.witness,
                &self.site_bits,
                &self.weight_bits,
                &self.likelihood_bits,
                self.upper_bits,
            ),
        )?;
        Ok(h.finalize().into())
    }

    /// Restore the exact positive sites and weights for the caller's domain.
    /// This checks the law only. To change the input data or budget,
    /// use this law with [super::certify_ode] and report a new evaluation.
    pub fn population(
        &self,
        domain: &ParameterSpace<BoundedParameter>,
    ) -> Result<(Theta, Weights)> {
        ensure!(
            self.checksum == self.content_digest()?,
            "saved ODE checksum mismatch"
        );
        let n = self.site_bits.len();
        let d = domain.len();
        ensure!(
            self.format == 1
                && n > 0
                && n <= support::subject_count(&self.witness)
                && d > 0
                && n == self.weight_bits.len()
                && self.site_bits.iter().all(|row| row.len() == d),
            "invalid saved ODE law shape or format"
        );
        let bounds = domain.finite_ranges();
        ensure!(
            support::same_domain(&self.witness, &domain.names(), &bounds)
                && bounds.iter().all(|&(a, b)| a < b && (b - a).is_finite()),
            "saved ODE parameter order or bounds do not match"
        );
        let points = faer::Mat::from_fn(n, d, |i, j| f64::from_bits(self.site_bits[i][j]));
        let theta = Theta::from_parts(points, domain.clone())?;
        validate_grid(&theta, &bounds)?;
        let w = Weights::from_vec(
            self.weight_bits
                .iter()
                .copied()
                .map(f64::from_bits)
                .collect(),
        );
        ensure!(
            w.iter().all(|v| v.is_finite() && v > 0.) && (w.iter().sum::<f64>() - 1.).abs() <= 1e-8,
            "invalid saved ODE probabilities"
        );
        Ok((theta, w))
    }

    fn checked_population(
        &self,
        model: &RegionalModel,
        domain: &ParameterSpace<BoundedParameter>,
    ) -> Result<(Theta, Weights)> {
        ensure!(
            self.replay_fingerprint == trial::fingerprint(model),
            "saved ODE source, cohort, assay or integration controls differ"
        );
        self.population(domain)
    }

    /// Run a new verification on the unchanged law, returning the new
    /// bound and an independently replayable snapshot of that calculation.
    ///
    /// The new budget replaces the old recipe. This does not recheck the
    /// previous bound or require the new one to be tighter. Keep the old
    /// snapshot if both results matter. Check the returned `stop` and gap.
    pub fn with_new_verification(
        &self,
        model: &RegionalModel,
        domain: &ParameterSpace<BoundedParameter>,
        options: OdeOptions,
    ) -> Result<(OdeBound, Self)> {
        let (theta, weights) = self.checked_population(model, domain)?;
        let checked = super::certify_ode(model, &theta, &weights, options)?;
        let (lo, hi) = checked.likelihood_interval;
        ensure!(
            self.likelihood_bits == [lo.to_bits(), hi.to_bits()],
            "saved ODE likelihood differs from fresh verification"
        );
        let mut next = Self {
            witness: checked.witness().clone(),
            upper_bits: checked.global_upper.map(f64::to_bits),
            checksum: [0; 32],
            ..self.clone()
        };
        next.checksum = next.content_digest()?;
        Ok((checked, next))
    }

    /// Check the exact input identity and replay the recorded proof from scratch.
    /// The caller sets ceilings on the recorded work, not a larger search budget.
    /// Its tolerance determines the final decision from the recomputed gap.
    /// A replay-only law stays replay-only.
    pub fn recheck(
        &self,
        model: &RegionalModel,
        domain: &ParameterSpace<BoundedParameter>,
        limits: OdeOptions,
    ) -> Result<OdeBound> {
        let (theta, weights) = self.checked_population(model, domain)?;
        let checked = self.witness.recheck(model, &theta, &weights, limits)?;
        let (lo, hi) = checked.likelihood_interval;
        ensure!(
            self.likelihood_bits == [lo.to_bits(), hi.to_bits()]
                && self.upper_bits == checked.global_upper.map(f64::to_bits),
            "saved ODE endpoints differ from fresh replay, check inputs and software revision"
        );
        Ok(checked)
    }
}
