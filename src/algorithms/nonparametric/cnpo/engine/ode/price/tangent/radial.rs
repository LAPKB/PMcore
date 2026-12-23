//! Bound a patient's likelihood as a function of its residual norm.
//!
//! A measured residual stays signed. A signed censoring limit z becomes
//! sqrt(-2 log Phi(z)), which is positive and convex. Indeed m = phi/Phi
//! is decreasing convex. Integrating its tangent to its zero gives
//! -2 log Phi >= m²/(-m'), the required sign of the second derivative.
//!
//! Write a = log assay peak - reference, r = true residual norm, t =
//! contact norm, T = log tangent - reference. The supporting planes of
//! the censored residuals and Cauchy-Schwarz give
//!
//!   S = a + t²/2 - T <= t r,   price = exp(a - r²/2).
//!
//! A nonincreasing affine upper in r therefore yields an affine upper
//! in S/t. We add all of them before optimizing one common displacement.

use super::{upper, I};

/// Return an upper line intercept + coefficient * T. Only use it on
/// points for which log(price) and T meet the specified lower bounds.
pub(super) fn line(
    peak: I,
    norm_squared: I,
    high: I,
    low_price: f64,
    low_tangent: f64,
) -> Option<(I, I)> {
    if !peak.is_valid() || !norm_squared.is_valid() || norm_squared.lower() <= 1e-14 {
        return None;
    }
    let p = I::point;
    let norm = norm_squared.sqrt();
    let shift = peak + p(0.5) * norm_squared;
    let radius_squared = upper(p(2.) * (peak - p(low_price)))?;
    let projection = upper((shift - p(low_tangent)) / norm)?;
    // If projection < r, replacing r by projection only raises the price.
    // The projected value can also be negative. Clamp both bounds to
    // nonnegative radii before the reduction.
    let radius = upper(p(radius_squared.max(0.)).sqrt())?.min(projection.max(0.));
    let lower_squared = p(2.) * (peak - high);
    if !lower_squared.is_valid() {
        return None;
    }
    let lower = p(lower_squared.lower().max(0.)).sqrt().lower();
    if !lower.is_finite() || radius <= lower {
        return None;
    }
    let tail = (peak - p(0.5) * p(radius).square()).fast_exp();
    if !tail.is_valid() {
        return None;
    }

    if lower > 0. {
        // On [1,infinity) the Gaussian is convex. A chord starting
        // earlier also works if its initial slope is at least the
        // derivative there. The negative derivative is unimodal.
        let top = (peak - p(0.5) * p(lower).square()).fast_exp();
        let k = (top - tail) / (p(radius) - p(lower));
        if k.is_valid() && k.lower() >= 0. && (lower >= 1. || k.upper() <= (top * p(lower)).lower())
        {
            let coefficient = k / norm;
            let intercept = top + k * p(lower) - coefficient * shift;
            if intercept.is_valid() && coefficient.is_valid() {
                return Some((intercept, coefficient));
            }
        }
    }

    // Any rho in [0,1] works. Try to make the price at the endpoint
    // lie on or below the tangent. Neither the quality of this guess
    // nor the floating-point signs in the bisection enter the proof.
    let rho = p(contact(norm.midpoint(), radius)?);
    let at = (peak - p(0.5) * rho.square()).fast_exp();
    let k = at * rho;
    // exp(a-r²/2)+k r is concave up to 1 with stationary point rho,
    // then convex. Its upper is at rho or the far endpoint.
    let maximum = upper(at * (I::ONE + rho.square()))?.max(upper(tail + k * p(radius))?);
    let coefficient = k / norm;
    let intercept = p(maximum) - coefficient * shift;
    (coefficient.is_valid() && intercept.is_valid()).then_some((intercept, coefficient))
}

fn contact(norm: f64, radius: f64) -> Option<f64> {
    let guess = norm.min(1.).min(radius);
    let high = |x: f64| ((x * x - radius * radius) * 0.5).exp() + x * radius > 1. + x * x;
    let mut lo = 0.0_f64;
    let mut hi = guess;
    if radius > 1. && high(hi) {
        for _ in 0..15 {
            let m = lo.midpoint(hi);
            if high(m) {
                hi = m;
            } else {
                lo = m;
            }
        }
    } else {
        lo = guess;
    }
    (0.0..=1.0).contains(&lo).then_some(lo)
}
