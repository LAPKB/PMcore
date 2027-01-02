//! Whole-subject log likelihoods at one support point.
use std::cmp::Ordering;

/// A trial mixture log likelihood split at a subject-specific anchor.
/// For ordinary scores keep the historical arithmetic (anchor = 0).
/// A large common negative conditional score must not round away a
/// support's probability before taking a likelihood ratio.
#[derive(Clone, Copy, Debug)]
pub struct LogMarginal {
    anchor: f64,
    tail: f64,
}

impl LogMarginal {
    pub fn plain(value: f64) -> Self {
        Self {
            anchor: 0.,
            tail: value,
        }
    }
    pub fn centered(anchor: f64, tail: f64) -> Self {
        Self { anchor, tail }
    }
    pub fn rounded(self) -> f64 {
        self.anchor + self.tail
    }
    // Preserve the low part of each subtraction even when the dominant
    // negative penalty switches patients. Never round a pair before the sum.
    pub fn difference(self, reference: Self) -> [f64; 4] {
        [self.anchor, -reference.anchor, self.tail, -reference.tail]
    }
}

#[cfg(any(test, feature = "experimental"))]
impl LogMarginal {
    /// Log kernel-to-mixture ratio.
    #[inline]
    pub fn ratio(self, ll: f64) -> f64 {
        (ll - self.anchor) - self.tail
    }
    // Preserve the usual ordering for the cheap linear response profiles.
    // On large rows evaluate all residual terms before removing the anchor.
    #[cfg(feature = "experimental")]
    pub fn adjusted(self, base: f64, adjust: impl FnOnce(f64) -> f64) -> f64 {
        if self.anchor == 0. {
            adjust(base - self.tail)
        } else {
            self.ratio(adjust(base))
        }
    }
    #[cfg(feature = "experimental")]
    #[inline]
    pub fn responsibility(self, ll: f64, log_mass: f64) -> f64 {
        if self.anchor == 0. {
            (ll + log_mass - self.tail).exp()
        } else {
            ((ll - self.anchor) + (log_mass - self.tail)).exp()
        }
    }
}

#[derive(Clone)]
pub struct Atom {
    pub point: Vec<f64>,
    pub ll: Vec<f64>,
}

pub fn log_sum(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let high = values.clone().fold(f64::NEG_INFINITY, f64::max);
    if !high.is_finite() {
        return high;
    }
    high + values.map(|x| (x - high).exp()).sum::<f64>().ln()
}

#[cfg(any(test, feature = "experimental"))]
impl Atom {
    /// Log of the sum of patient likelihood ratios, before dividing by N.
    pub fn log_ratio_sum(&self, q: &[LogMarginal]) -> f64 {
        log_sum(self.ll.iter().zip(q).map(|(x, y)| y.ratio(*x)))
    }

    /// Log of the mean kernel-to-mixture ratio.
    pub fn price(&self, q: &[LogMarginal]) -> f64 {
        debug_assert_eq!(self.ll.len(), q.len());
        self.log_ratio_sum(q) - (q.len() as f64).ln()
    }

    pub fn profile(&self, q: &[LogMarginal]) -> Vec<f64> {
        let norm = self.log_ratio_sum(q);
        self.ll
            .iter()
            .zip(q)
            .map(|(x, y)| (y.ratio(*x) - norm).exp())
            .collect()
    }
}

impl Atom {
    pub fn compare(&self, other: &Self) -> Ordering {
        self.point
            .iter()
            .zip(&other.point)
            .map(|(x, y)| x.total_cmp(y))
            .find(|c| !c.is_eq())
            .unwrap_or(Ordering::Equal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ratios_stay_finite_below_the_normal_underflow_threshold() {
        let a = Atom {
            point: vec![],
            ll: vec![-9001., -5000.],
        };
        let q = [-9000., -5001.].map(LogMarginal::plain);
        assert!((a.price(&q) - 1_f64.cosh().ln()).abs() < 1e-12);
    }

    #[test]
    fn log_ratio_sum_keeps_patient_order_and_low_parts() {
        // Each trailing exponential is less than half an ulp at one.
        // Summing those two first would change the last bit.
        let x = -5e15;
        let a = Atom {
            point: vec![],
            ll: vec![x, x - 37., x - 37.],
        };
        let q = [0.125, 0.25, 0.25].map(|tail| LogMarginal::centered(x, tail));
        assert_eq!(a.log_ratio_sum(&q).to_bits(), (-0.125_f64).to_bits());
        assert_eq!(a.price(&q).to_bits(), (-0.125 - 3_f64.ln()).to_bits());
        assert_eq!(a.profile(&q)[0], 1.);
    }
}
