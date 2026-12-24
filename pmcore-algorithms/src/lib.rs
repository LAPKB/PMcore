//! Experimental estimators that use PMcore's regular fitting API.
//!
//! Import [CNPO] alongside `pmcore::prelude::*`. To inspect CNPO-specific
//! diagnostics, import [CnpoResult] as well.
//!
//! ```no_run
//! use pmcore::prelude::*;
//! use pmcore_algorithms::CNPO;
//! # fn fit(problem: EstimationProblem<ODE, NonParametric>) -> Result<()> {
//! let fit = problem.fit_with(CNPO::new())?;
//! # Ok(()) }
//! ```
pub mod cnpo;
pub use cnpo::{CnpoResult, CNPO};
