//! Separate what could be obtained by reweighting the original support
//! from what requires other locations. No continuous enclosure is used.
use super::{
    common_domain, refit, verify, Batch, OdeWeightScore, RegionalModel, Theta, Weights, I,
};
use anyhow::{ensure, Context, Result};

/// Comparison of a fixed target population to an optimally reweighted
/// dictionary of original sites. Every number refers to the same objective.
#[derive(Clone, Debug, PartialEq)]
pub struct OdeExtensionAudit {
    /// Each original input, in order, and what changing its weights on the
    /// entire original dictionary could achieve.
    pub origins: Vec<OdeWeightScore>,
    /// Finite optimum on the union of positive original sites alone.
    pub original_optimum_interval: (f64, f64),
    /// The new law as supplied, without optimization.
    pub target_interval: (f64, f64),
    /// Target LL minus the original finite optimum. A strictly positive
    /// lower endpoint rules out reweighting the original sites alone.
    pub location_gain_interval: (f64, f64),
    /// For laws restricted to the union of original and target sites, any
    /// law attaining the target LL needs at least this much probability off
    /// the original dictionary. Even a very small displacement counts.
    /// A zero may be uninformative. This does not measure parameter distance.
    pub required_outside_mass_lower: f64,
    pub original_sites: usize,
    pub target_sites: usize,
    /// Integrations are deduplicated separately within the two groups.
    pub site_steps: usize,
}

// Lower bound (exp(d)-1)/(exp(r)-1). Use only nonpositive exponential
// arguments, including in the extreme case d = r = 1250.
fn fraction(d: f64, r: f64) -> Result<f64> {
    ensure!(d > 0. && d <= r, "inconsistent ODE price and target");
    let (a, b) = (I::point(d), I::point(r));
    let rho = (a - b).exp() * (I::ONE - (-a).exp()) / (I::ONE - (-b).exp());
    // exp(d)-1 >= d and 1-exp(-r) <= r. This second lower bound
    // survives cancellation near zero. Round d/r down directly so even
    // a subnormal r need not have a representable reciprocal.
    let simple = I::point((d / r).next_down().max(0.)) * (-b).exp();
    let lower = [rho, simple]
        .into_iter()
        .filter(|v| v.is_valid())
        .map(|v| v.lower())
        .fold(0., f64::max);
    ensure!(lower <= 1., "inconsistent ODE mass lower bound");
    Ok(lower)
}

/// Compare a target to the best possible reweighting of the positive
/// sites in `originals`. Input populations can use different numbers
/// of sites but must use the same domain and parameter order. All active
/// likelihoods are replayed. A failed replay or refit returns an error.
///
/// For one common price vector, a cap A on old sites and B ≥ A on
/// target sites imply a cap (1−p)A + pB for any mixture on the union
/// with mass p outside the originals. Invert the log-likelihood upper
/// bound to get a necessary p. Each bound uses its own consistent pair
/// of prices. This conditional diagnostic does not enclose the global
/// maximum over the continuous domain or assess clinical relevance.
pub fn audit_ode_extension(
    model: &RegionalModel,
    originals: &[(&Theta, &Weights)],
    target: (&Theta, &Weights),
) -> Result<OdeExtensionAudit> {
    let first = originals.first().context("empty original ODE dictionary")?;
    common_domain(model, originals)?;
    common_domain(model, &[*first, target])?;
    let (old, table) = Batch::integrate(model, originals)?;
    let (new, extra) = Batch::integrate(model, &[target])?;
    let (audit, fitted) = refit(model, first.0, &old, &table)?;
    let ll = new.reference().ll;
    let mut optimum = audit.finite_optimum_interval;
    let mut mass = |q: &[f64]| -> Result<f64> {
        let Some(m) = table.log_cap(&old, q) else {
            return Ok(0.);
        };
        let Some(u) = verify::from_maximum(m, q) else {
            return Ok(0.);
        };
        ensure!(u >= optimum.0, "old price below a feasible score");
        // Use the new old-site cap to tighten the separate finite optimum.
        // Never feed that minimum back into a mass calculation with another q.
        optimum.1 = optimum.1.min(u);
        if ll.0 <= u {
            return Ok(0.);
        }
        let Some(n) = extra.log_cap(&new, q) else {
            return Ok(0.);
        };
        let d = (I::point(ll.0) - I::point(u)) / I::point(q.len() as f64);
        let r = I::point(n.max(m)) - I::point(m);
        if !d.is_valid() || !r.is_valid() || d.lower() <= 0. {
            return Ok(0.);
        }
        fraction(d.lower(), r.upper())
    };
    let mut lower = mass(&old.reference().marginals)?;
    // Any finite q is admissible. Interpolating log marginals can improve
    // the tradeoff between the old and new caps. The bridge itself is not
    // used as a likelihood or as a bound.
    for j in 0..=8 {
        let a = f64::from(j) / 8.;
        let q = fitted
            .iter()
            .zip(&new.reference().marginals)
            .map(|(x, y)| (1. - a) * x + a * y)
            .collect::<Vec<_>>();
        lower = lower.max(mass(&q)?);
    }
    let gain = I::new(ll.0, ll.1) - I::new(optimum.0, optimum.1);
    ensure!(gain.is_valid(), "unresolved ODE location gain");
    Ok(OdeExtensionAudit {
        origins: super::law_scores(&old, optimum)?,
        original_optimum_interval: optimum,
        target_interval: ll,
        location_gain_interval: (gain.lower(), gain.upper()),
        required_outside_mass_lower: lower,
        original_sites: audit.distinct_sites,
        target_sites: new.atoms.len(),
        site_steps: audit
            .site_steps
            .checked_add(new.steps)
            .context("ODE step count overflow")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mass_handles_cancellation_overflow_and_inconsistent_prices() {
        for (d, r, min, max) in [
            (1250., 1250., 0.999999999, 1.),
            (1250., 1251., 0.36787944116, 0.36787944118),
            (1., 1250., 0., 1e-300),
            (1e-300, 1e-290, 0.99999e-10, 1.00001e-10),
            (f64::from_bits(1), f64::from_bits(2), 0.49999999999, 0.5),
        ] {
            let b = fraction(d, r).unwrap();
            assert!((min..=max).contains(&b), "{d}, {r}, {b}");
        }
        assert!(fraction(0.3, 0.2).is_err());
    }
}
