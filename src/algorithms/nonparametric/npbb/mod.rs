//! Nonparametric Branch and Bound (NPBB) for deterministic ODEs and analytical models.
//!
//! Use [NpbbConfig] through [crate::estimation::EstimationProblem::fit_with]
//! or [crate::estimation::EstimationProblem::fit_controller]. The default
//! fits the population and checks its score. Use [NpbbConfig::branching]
//! to request additional support points from the domain search. To check the
//! fitted population, call [result.certify()](crate::estimation::nonparametric::NonParametricResult::certify).
//! Call [NonParametricResult::npbb_work] for the work counters, or
//! [NonParametricResult::npbb] for a regional fit and its evidence.
//! Use [SavedOdeFit::pool] to reweight existing locations across regional
//! fits. Use [NpbbConfig::with_weights] to continue from fitted masses.
//! [NpbbConfig::trust_region] allows partial joint moves with fast ODE trials.
//! Use [NpbbConfig::numerical] for deterministic native callbacks that
//! cannot be enclosed. The numerical fit does not certify optimality.
//!
//! [NonParametricResult::npbb_work]: crate::estimation::nonparametric::NonParametricResult::npbb_work
//! [NonParametricResult::npbb]: crate::estimation::nonparametric::NonParametricResult::npbb
//!
//! A finite [OdeBound::global_upper] bounds
//! the best log likelihood over the parameter box. [OdeBound::gap_upper]
//! bounds the possible improvement over the reported law. Either can be
//! unavailable if the regional computation was disabled or incomplete.
//!
//! For detailed timing, enable the `tracing` target `pmcore::npbb::progress`
//! at DEBUG level during a fit. The `working_ll` events follow accepted
//! changes to the working population. They can precede compression and
//! verification. Only the normal PMcore cycle log records returnable fits.
//! Each `cover` reports cumulative box checks, binary splits, regional
//! evaluations and open cells within that traversal. `done` marks its last
//! sample. Box checks include probes and can outnumber splits. A split
//! changes the search region without changing the fitted likelihood.

mod engine;
mod runner;
#[cfg(test)]
mod tests;
pub use crate::regions::{Integration, RegionalModel};
pub use engine::*;
pub use pharmsol::ode_with_source;
pub use runner::NpbbConfig;
pub(super) use runner::Runner;

// A numerical fit has work counters but cannot carry a directed score.
#[derive(Debug)]
pub(crate) enum Report {
    Regional(Box<OdeFit>),
    Numerical(Box<OdeFitWork>),
}
