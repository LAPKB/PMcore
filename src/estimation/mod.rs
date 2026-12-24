pub mod nonparametric;
pub mod problem;

#[cfg(feature = "cnpo")]
pub use crate::algorithms::nonparametric::CNPO;
pub use crate::algorithms::nonparametric::{NonParametricAlgorithm, NCNPAG, NPAG, NPMAP, NPOD};
pub use crate::algorithms::parametric::{ParametricAlgorithm, SAEM};
#[allow(deprecated)]
pub use crate::algorithms::{
    nonparametric::{NcnpagConfig, NpagConfig, NpmapConfig, NpodConfig},
    parametric::SaemConfig,
};
pub use problem::{EstimationProblem, Framework, NonParametric, Parametric, ParametricBuilder};
