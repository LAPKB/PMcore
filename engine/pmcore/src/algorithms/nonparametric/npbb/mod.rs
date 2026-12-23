//! Nonparametric Branch and Bound (NPBB) for deterministic ODEs and analytical models.
//!
//! Use [NpbbConfig] through [crate::estimation::EstimationProblem::fit_with]
//! or [crate::estimation::EstimationProblem::fit_controller]. The returned
//! [crate::estimation::nonparametric::NonParametricResult] exposes its
//! verification through `npbb()`. A finite [OdeBound::global_upper] bounds
//! the best log likelihood over the parameter box. [OdeBound::gap_upper]
//! bounds the possible improvement over the reported law. Either can be
//! unavailable if the regional computation was disabled or incomplete.

mod engine;
mod runner;
pub use engine::*;
pub use pharmsol::{
    ode_with_source,
    regions::{Integration, OdePatchControl, RegionalModel},
};
pub use runner::NpbbConfig;
pub(super) use runner::Runner;
