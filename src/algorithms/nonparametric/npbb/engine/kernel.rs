//! Whole-subject log likelihoods at one support point.
use std::cmp::Ordering;

#[derive(Clone)]
pub(super) struct Atom {
    pub point: Vec<f64>,
    pub ll: Vec<f64>,
}

pub(super) fn log_sum(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let high = values.clone().fold(f64::NEG_INFINITY, f64::max);
    if !high.is_finite() {
        return high;
    }
    high + values.map(|x| (x - high).exp()).sum::<f64>().ln()
}

/// Log of the mean kernel-to-mixture ratio. Both arguments are in log units.
pub(super) fn price(ll: &[f64], q: &[f64]) -> f64 {
    debug_assert_eq!(ll.len(), q.len());
    log_sum(ll.iter().zip(q).map(|(x, y)| x - y)) - (q.len() as f64).ln()
}

impl Atom {
    pub fn price(&self, q: &[f64]) -> f64 {
        price(&self.ll, q)
    }

    pub fn profile(&self, q: &[f64]) -> Vec<f64> {
        let ratios = self.ll.iter().zip(q).map(|(x, y)| x - y);
        let norm = log_sum(ratios.clone());
        ratios.map(|s| (s - norm).exp()).collect()
    }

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
        let a = price(&[-9001., -5000.], &[-9000., -5001.]);
        assert!((a - 1_f64.cosh().ln()).abs() < 1e-12);
    }
}
