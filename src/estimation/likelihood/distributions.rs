use thiserror::Error;

const LOG_2PI: f64 = 1.8378770664093453_f64;

/// Invalid inputs to PMcore's normal-distribution scoring primitives.
#[derive(Clone, Copy, Debug, Error, PartialEq)]
pub enum NormalDistributionError {
    /// The standard deviation was non-finite, zero, or negative.
    #[error("normal standard deviation must be finite and greater than zero, got {0}")]
    InvalidSigma(f64),
    /// The observation or prediction was non-finite.
    #[error("normal observation and prediction must be finite")]
    NonFiniteInput,
}

fn standardized(obs: f64, pred: f64, sigma: f64) -> Result<f64, NormalDistributionError> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(NormalDistributionError::InvalidSigma(sigma));
    }
    if !obs.is_finite() || !pred.is_finite() {
        return Err(NormalDistributionError::NonFiniteInput);
    }
    Ok((obs - pred) / sigma)
}

#[inline(always)]
pub(crate) fn log_normal_pdf(
    obs: f64,
    pred: f64,
    sigma: f64,
) -> Result<f64, NormalDistributionError> {
    let z = standardized(obs, pred, sigma)?;
    Ok(-0.5 * LOG_2PI - sigma.ln() - 0.5 * z * z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdf_matches_standard_normal_at_mean() {
        let ll = log_normal_pdf(0.0, 0.0, 1.0).unwrap();
        assert!((ll + 0.5 * LOG_2PI).abs() < 1e-12);
    }

    #[test]
    fn invalid_sigma_is_typed() {
        for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                log_normal_pdf(0.0, 0.0, sigma),
                Err(NormalDistributionError::InvalidSigma(value)) if value.to_bits() == sigma.to_bits()
            ));
        }
    }

    #[test]
    fn non_finite_pdf_inputs_are_typed() {
        for (observation, prediction) in [(f64::NAN, 0.0), (0.0, f64::INFINITY)] {
            assert_eq!(
                log_normal_pdf(observation, prediction, 1.0),
                Err(NormalDistributionError::NonFiniteInput)
            );
        }
    }
}
