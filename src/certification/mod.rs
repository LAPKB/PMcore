//! Bounds on the global log likelihood of a fitted population.
//!
//! Use [NonParametricResult::certify](crate::estimation::nonparametric::NonParametricResult::certify)
//! after fitting. Use [OdeOptions](crate::certification::OdeOptions) to change the work budget or tolerance.
mod kernel;
mod ode;
mod physical;
mod population;
mod result;
#[cfg(test)]
mod tests;
mod verify;
mod weights;

use crate::estimation::nonparametric::{Theta, Weights};
use crate::regions::RegionalModel;
pub use ode::{
    certify_ode, OdeBound, OdeCoordinates, OdeCover, OdeOptions, OdeStop, OdeWitness, OdeWork,
};
use result::validate_grid;

#[cfg(feature = "experimental")]
pub(crate) mod support {
    pub use super::{
        kernel::{log_sum, Atom, LogMarginal},
        ode::support::*,
        population::{
            compensated, marginal_logs, needs_center, reweight, table, MOVE, WEIGHT_TOLERANCE,
        },
        result::{default_integration, inputs, regional_model, validate_grid},
        weights::WeightLimit,
    };
    pub mod verify {
        pub use super::super::verify::{
            from_maximum, gap, intersect, log_sum_exp, marginals, primal, split_logs, sum, Column,
        };
    }
}
