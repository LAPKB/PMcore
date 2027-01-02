//! Convert an affine enclosure into a likelihood plane for PMcore.
use super::{Interval as I, LogPlane};
pub(super) use pmcore_numerics::Affine as A;

pub(super) fn plane(x: &A, dimensions: usize) -> Option<LogPlane> {
    if !x.valid() || x.b.len() > dimensions {
        return None;
    }
    let center = x.a.midpoint();
    let mut error = I::point((x.a - I::point(center)).magnitude());
    let slopes = (0..dimensions)
        .map(|j| {
            let b = x.coeff(j);
            let slope = b.midpoint();
            error = error + I::point((b - I::point(slope)).magnitude());
            slope
        })
        .collect();
    let range = x.range();
    error.is_valid().then_some(LogPlane {
        center,
        slopes,
        error: error.upper(),
        lower: range.lower(),
        upper: range.upper(),
        tangent: None,
        proposal: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn common_coordinates_and_nonlinear_remainder() {
        let x = A::coordinate(0.1, 0.6, 0);
        let y = A::coordinate(1.0, 1.2, 1);
        assert!(x.sub(&x).range().magnitude() < 1e-14);
        let z = x.mul(&y.exp()).div(&y.sqrt()).add(&x.square()).sub(&y.ln());
        let p = plane(&z, 2).unwrap();
        for j in -8..=8 {
            for k in -8..=8 {
                let (u, v) = (j as f64 / 8., k as f64 / 8.);
                let (x, y) = (0.35 + 0.25 * u, 1.1 + 0.1 * v);
                let truth = x * y.exp() / y.sqrt() + x * x - y.ln();
                assert!((truth - p.center - p.slopes[0] * u - p.slopes[1] * v).abs() <= p.error);
            }
        }
        assert!(plane(&A::coordinate(-1., 1., 0).recip(), 1).is_none());
    }
}
