pub mod nonparametric;
pub mod problem;

#[allow(deprecated)]
pub use crate::algorithms::nonparametric::{NcnpagConfig, NpagConfig, NpmapConfig, NpodConfig};
pub use crate::algorithms::nonparametric::{NonParametricAlgorithm, NCNPAG, NPAG, NPMAP, NPOD};
pub use problem::{EstimationProblem, Framework, NonParametric, Parametric, ParametricBuilder};
