//! Shared operations for fitting and checking a population. Exposed only
//! to applications that opt into experimental estimators.
use super::{bits, OdeBound, OdeCoordinates, OdeOptions, OdeStop, OdeWitness, Targets};
pub use super::{
    domain,
    panel::{replay, Batch},
    SiteReplay,
};

pub mod panel {
    pub use super::super::panel::{decision, index_law, LastReplay};
}
pub mod enclosed {
    pub use super::super::enclosed::{at, packed, replay};
}

pub fn check(options: &OdeOptions) -> anyhow::Result<()> {
    options.check()
}
pub fn accepts_rate(coords: OdeCoordinates) -> bool {
    coords.accepts_rate()
}
pub fn cover_stop(bound: &OdeBound) -> &OdeStop {
    &bound.cover_stop
}
pub fn targets(bound: &OdeBound) -> &Targets {
    &bound.targets
}
pub fn targets_mut(bound: &mut OdeBound) -> &mut Targets {
    &mut bound.targets
}

pub fn subject_count(witness: &OdeWitness) -> usize {
    witness.dual.len()
}
pub fn same_domain(witness: &OdeWitness, names: &[String], bounds: &[(f64, f64)]) -> bool {
    witness.same_domain(names, bounds)
}

// Bind the private, already weighted law to its input grid. Public atoms
// are mutable dual guides and cannot serve as evidence of feasibility.
pub(super) fn replay_key(
    model: &super::RegionalModel,
    theta: &super::Theta,
) -> anyhow::Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(model.replay_fingerprint());
    bincode::serialize_into(&mut h, &(theta.parameters(), theta.nspp()))?;
    for row in theta.matrix().row_iter() {
        for x in row.iter() {
            h.update(x.to_le_bytes());
        }
    }
    Ok(h.finalize().into())
}

/// Reuse the directed site evaluation for one estimation pass.
/// Use the same model, integration controls and grid that produced the
/// batch. The batch supplies the original masses. Cover the full domain.
pub fn price_sites(
    model: &super::RegionalModel,
    theta: &super::Theta,
    options: OdeOptions,
    domain: &[(f64, f64)],
    batch: &Batch,
) -> anyhow::Result<OdeBound> {
    options.check()?;
    anyhow::ensure!(
        bits(domain) == bits(&super::domain(model, theta)?)
            && batch.replay_key == replay_key(model, theta)?,
        "ODE replay model, support or domain mismatch"
    );
    anyhow::ensure!(
        !batch.atoms.is_empty()
            && batch.atoms.iter().all(|atom| {
                atom.point.len() == domain.len()
                    && atom
                        .point
                        .iter()
                        .zip(domain)
                        .all(|(&x, &(lo, hi))| lo <= x && x <= hi)
                    && atom.ll.len() == model.subject_count()
                    && atom.ll.iter().all(|l| l.is_finite())
            }),
        "invalid ODE guide dimensions, location or log likelihood"
    );
    super::certify_replayed(
        model,
        theta,
        options,
        domain,
        batch,
        super::tree::Purpose::Estimate,
    )
}
