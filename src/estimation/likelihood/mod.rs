//! Parametric residual likelihoods. Nonparametric likelihoods use pharmsol.
pub(crate) mod batch;
mod distributions;
pub use distributions::NormalDistributionError;
pub(crate) mod objective;
pub(crate) mod residual;
