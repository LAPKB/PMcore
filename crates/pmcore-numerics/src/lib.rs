//! Numerical kernels used by PMcore. The caller must check
//! [rounding_supported] on each worker and keep the floating-point environment
//! unchanged. Invalid intervals and unsuccessful enclosures cannot be used as
//! bounds. Model semantics and certification decisions belong to the caller.
mod affine;
pub use affine::A as Affine;
mod interval;
pub use interval::{rounding_supported, Interval};
use Interval as I;

pub mod algebra;
pub mod collocation;
pub mod quadratic;
pub mod taylor;

/// For each common physical displacement v, enclose a + b'v + v'Cv.
/// C is symmetric, stored by upper rows (00, 01, ..., 11, 12, ...).
#[derive(Clone, Debug, PartialEq)]
pub struct OdeExpansion {
    pub value: I,
    pub gradient: Vec<I>,
    pub curvature: Vec<I>,
}
