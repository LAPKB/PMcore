//! Gaussian density and tail probabilities on the log scale.
//! Keep the operation order of the existing assay likelihood for ordinary units.
use pharmsol::Censor;
use statrs::function::erf::erfc;
use std::f64::consts::FRAC_1_SQRT_2;

const LOG_2PI: f64 = 1.8378770664093453;

// Preserve the evaluation order of existing assay fits. Fall back to the
// standardized residual if either square would overflow or underflow.
#[inline]
pub(super) fn assay_density(y: f64, f: f64, sd: f64) -> f64 {
    let diff = y - f;
    let square = diff * diff;
    let twice_variance = 2. * sd * sd;
    if twice_variance.is_normal() && (square.is_normal() || diff == 0.) {
        -0.5 * LOG_2PI - sd.ln() - square / twice_variance
    } else {
        score(y, f, sd, Censor::None)
    }
}

#[inline]
pub(super) fn score(y: f64, f: f64, sd: f64, censor: Censor) -> f64 {
    let diff = y - f;
    let z = if diff.is_infinite() {
        y / sd - f / sd
    } else {
        diff / sd
    };
    match censor {
        Censor::BLOQ => log_cdf(z),
        Censor::ALOQ => log_cdf(-z),
        Censor::None => -0.5 * LOG_2PI - sd.ln() - 0.5 * z * z,
    }
}

fn log_cdf(z: f64) -> f64 {
    if z >= 0. {
        return (-0.5 * erfc(z * FRAC_1_SQRT_2)).ln_1p();
    }
    if z > -32. {
        return (0.5 * erfc(-z * FRAC_1_SQRT_2)).ln();
    }
    // Mills ratio through 1/z^10. The next relative term is < 1e-14 here.
    let t = (1. / z).powi(2);
    let correction = t * (-1. + t * (3. + t * (-15. + t * (105. - 945. * t))));
    (-0.5 * z) * z - 0.5 * LOG_2PI - (-z).ln() + correction.ln_1p()
}
