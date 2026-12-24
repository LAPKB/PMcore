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
    names == witness.names && bits(bounds) == witness.domain
}

/// Reuse the directed site evaluation for one estimation pass.
pub fn price_sites(
    model: &super::RegionalModel,
    theta: &super::Theta,
    options: OdeOptions,
    domain: &[(f64, f64)],
    batch: &Batch,
) -> anyhow::Result<OdeBound> {
    super::certify_replayed(
        model,
        theta,
        options,
        domain,
        batch,
        super::tree::Purpose::Estimate,
    )
}
