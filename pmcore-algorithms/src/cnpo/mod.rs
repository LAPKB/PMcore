//! Certifiable Nonparametric Optimization (CNPO) for deterministic ODEs and analytical models.
//!
//! Use [CNPO] through [pmcore::estimation::EstimationProblem::fit_with]
//! or [pmcore::estimation::EstimationProblem::fit_controller]. The default
//! fits the population and checks its score. Use [CNPO::branching]
//! to request additional support points from the domain search. To check the
//! fitted population, call [result.certify()](pmcore::estimation::nonparametric::NonParametricResult::certify).
//! Call [CnpoResult::cnpo_work] for the work counters, or
//! [CnpoResult::cnpo] for a regional fit and its evidence.
//! Use [SavedOdeFit::pool] to reweight existing locations across regional
//! fits. Use [CNPO::with_weights] to continue from fitted masses.
//! [CNPO::trust_region] allows partial joint moves with fast ODE trials.
//! Use [CNPO::numerical] for deterministic native callbacks that
//! cannot be enclosed. The numerical fit does not certify optimality.
//!
//! A finite [OdeBound::global_upper] bounds
//! the best log likelihood over the parameter box. [OdeBound::gap_upper]
//! bounds the possible improvement over the reported law. Either can be
//! unavailable if the regional computation was disabled or incomplete.
//!
//! For detailed timing, enable the `tracing` target `pmcore::cnpo::progress`
//! at DEBUG level during a fit. The `working_ll` events follow accepted
//! changes to the working population. They can precede compression and
//! verification. Only the normal PMcore cycle log records returnable fits.
//! Each `cover` reports cumulative box checks, binary splits, regional
//! evaluations and open cells within that traversal. `done` marks its last
//! sample. Box checks include probes and can outnumber splits. A split
//! changes the search region without changing the fitted likelihood.

mod fit;
mod population;
mod terminal_qr;
use population::{CurrentFit, Population};
mod gain;
mod precision;
mod runner;
mod snapshot;

pub use fit::{OdeFit, OdeFitWork, OdeSearchStop};
pub use pmcore::certification::{
    certify_ode, OdeBound, OdeCoordinates, OdeCover, OdeOptions, OdeStop, OdeWitness, OdeWork,
};
use pmcore::estimation::nonparametric::{Theta, Weights};
use pmcore::experimental::support::{
    self, domain, enclosed, panel, price_sites, validate_grid, verify, Atom, Batch, Interval as I,
    SiteReplay,
};
use pmcore::regions::{Integration, RegionalModel};
pub use runner::{CnpoResult, CNPO};
pub use snapshot::{OdePool, SavedOdeFit};

// A numerical fit has work counters but cannot carry a directed score.
#[derive(Debug)]
pub(crate) enum Report {
    Regional(Box<OdeFit>),
    Numerical(Box<OdeFitWork>),
}
