//! Independent, directed verification. Neither a solver success flag nor
//! the objective of a virtual feasible law is a global upper bound.
use pharmsol::regions::{rounding_supported, Interval as I};

pub(super) fn sum(mut v: Vec<I>) -> I {
    sum_slice(&mut v)
}

// Overwrite the terms so callers pricing many planes can reuse one buffer.
pub(super) fn sum_slice(mut v: &mut [I]) -> I {
    if v.is_empty() {
        return I::ZERO;
    }
    // Pairwise accumulation limits rounding growth for large cohorts.
    while v.len() > 1 {
        let n = v.len();
        for j in 0..n / 2 {
            v[j] = v[2 * j] + v[2 * j + 1];
        }
        if n % 2 == 1 {
            v[n / 2] = v[n - 1];
        }
        v = &mut v[..n.div_ceil(2)];
    }
    v[0]
}

pub(super) struct Column<'a> {
    pub ll: &'a [f64],
    pub error: &'a [f64],
    pub weight: f64,
}

/// Interval for the actual feasible probability law, normalized in real
/// arithmetic. The same positive weights are used for every patient.
pub(super) fn primal(columns: &[Column<'_>]) -> Option<(f64, f64)> {
    let score = sum(marginals(columns)?);
    score.is_valid().then_some((score.lower(), score.upper()))
}

// If a tiny mass dominates a row, shifting only by the largest log kernel
// may leave the entire sum in the subnormal range. Include the mass in the
// shift instead. Shifting each endpoint separately keeps even a wide input
// enclosure away from log(0).
pub(super) fn log_sum_exp(terms: &[I]) -> Option<I> {
    log_sum_exp_with(terms, I::exp)
}

// Keep MPFR for fixed-law scores. Price searches can use the directed
// fast exponential with exactly the same shifts and pairwise summation.
pub(super) fn log_sum_exp_with(terms: &[I], exp: impl Fn(I) -> I) -> Option<I> {
    if terms.is_empty() || terms.iter().any(|t| !t.is_valid()) {
        return None;
    }
    let at = |edge: fn(I) -> f64| {
        let peak = I::point(
            terms
                .iter()
                .copied()
                .map(edge)
                .fold(f64::NEG_INFINITY, f64::max),
        );
        peak + sum(terms
            .iter()
            .map(|&v| exp(I::point(edge(v)) - peak))
            .collect())
        .ln()
    };
    let result = I::new(at(I::lower).lower(), at(I::upper).upper());
    result.is_valid().then_some(result)
}

/// One certified log marginal interval per patient.
pub(super) fn marginals(columns: &[Column<'_>]) -> Option<Vec<I>> {
    if !rounding_supported() {
        return None;
    }
    let n = columns.first()?.ll.len();
    if n == 0
        || columns.iter().any(|c| {
            c.ll.len() != n || c.error.len() != n || !c.weight.is_finite() || c.weight <= 0.
        })
    {
        return None;
    }
    // A kernel-only shift is fast for ordinary probability vectors. With
    // unnormalised masses its exp tail can underflow *before* multiplication
    // by a huge weight, and even the denominator can overflow. Limit this
    // path to a 900-bit span, leaving headroom for 64-bit column counts.
    // These are exact powers of two. This choice affects width, not validity.
    const MIN_MASS: f64 = f64::from_bits((1023 - 450) << 52);
    const MAX_MASS: f64 = f64::from_bits((1023 + 450) << 52);
    let extreme = columns
        .iter()
        .any(|c| !(MIN_MASS..=MAX_MASS).contains(&c.weight));
    let mass_logs = extreme.then(|| {
        columns
            .iter()
            .map(|c| I::point(c.weight).ln())
            .collect::<Vec<_>>()
    });
    let total = if let Some(logs) = &mass_logs {
        log_sum_exp(logs)?
    } else {
        sum(columns.iter().map(|c| I::point(c.weight)).collect()).ln()
    };
    let mut scores = Vec::with_capacity(n);
    for i in 0..n {
        let entries = columns
            .iter()
            .map(|c| I::point(c.ll[i]) + I::symmetric(c.error[i]))
            .collect::<Vec<_>>();
        if entries.iter().any(|s| !s.is_valid()) {
            return None;
        }
        if let Some(logs) = &mass_logs {
            let terms = entries
                .iter()
                .zip(logs)
                .map(|(&ll, &w)| ll + w)
                .collect::<Vec<_>>();
            scores.push(log_sum_exp(&terms)? - total);
            continue;
        }
        let evaluate = |endpoint: fn(I) -> f64| {
            let shift = I::point(
                entries
                    .iter()
                    .copied()
                    .map(endpoint)
                    .fold(f64::NEG_INFINITY, f64::max),
            );
            let scaled = entries
                .iter()
                .zip(columns)
                .map(|(&ll, c)| I::point(c.weight) * (I::point(endpoint(ll)) - shift).exp())
                .collect();
            shift + sum(scaled).ln() - total
        };
        scores.push(I::new(
            evaluate(I::lower).lower(),
            evaluate(I::upper).upper(),
        ));
    }
    scores.iter().all(|v| v.is_valid()).then_some(scores)
}

/// For the exact positive vector p_i = exp(-q_i), AM-GM gives
/// sum q_i + n log(max_B M_B(p)/n). q can be approximate or suboptimal.
pub(super) fn from_maximum(maximum: f64, q: &[f64]) -> Option<f64> {
    if !rounding_supported() || q.is_empty() || q.len() as u128 > (1u128 << 53) {
        return None;
    }
    let n = I::point(q.len() as f64);
    let u = sum(q.iter().copied().map(I::point).collect()) + n * (I::point(maximum) - n.ln());
    u.is_valid().then_some(u.upper())
}

pub(super) fn gap(upper: f64, lower: f64) -> Option<f64> {
    let d = I::point(upper) - I::point(lower);
    (d.is_valid() && upper >= lower).then_some(d.upper().max(0.))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_subnormal_mass_can_supply_most_of_a_marginal() {
        let small = f64::from_bits(1);
        let columns = [
            Column {
                ll: &[0.],
                error: &[0.],
                weight: small,
            },
            Column {
                ll: &[-745.],
                error: &[0.],
                weight: 1.,
            },
        ];
        let a = small.ln();
        let expected = a + (-745. - a).exp().ln_1p() - small.ln_1p();
        let (lo, hi) = primal(&columns).unwrap();
        assert!(
            lo <= expected && hi >= expected && hi - lo < 3e-12,
            "{lo} {expected} {hi}"
        );
    }

    #[test]
    fn normal_masses_can_need_a_joint_log_shift() {
        let w = f64::MIN_POSITIVE;
        let v = 1e307_f64;
        let c = [
            Column {
                ll: &[0.],
                error: &[0.],
                weight: w,
            },
            Column {
                ll: &[-1500.],
                error: &[0.],
                weight: v,
            },
        ];
        // Even in normal range exp(-1500) rounds to zero. The first
        // weighted term dominates, despite its vanishingly small mass.
        let a = w.ln() - v.ln();
        let expected = a + (-1500. - a).exp().ln_1p() - (w / v).ln_1p();
        let (lo, hi) = primal(&c).unwrap();
        assert!(
            lo <= expected && hi >= expected && hi - lo < 1e-10,
            "{lo} {hi}"
        );
    }

    #[test]
    fn normalizing_large_common_masses_does_not_overflow() {
        for weight in [f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1), 1.] {
            let c = [
                Column {
                    ll: &[0.],
                    error: &[0.],
                    weight,
                },
                Column {
                    ll: &[-3.],
                    error: &[0.],
                    weight,
                },
            ];
            let expected = (-3_f64).exp().ln_1p() - 2_f64.ln();
            let (lo, hi) = primal(&c).unwrap();
            assert!(
                lo <= expected && hi >= expected && hi - lo < 1e-10,
                "{lo} {hi}"
            );
        }
    }

    #[test]
    fn feasible_law_is_normalized_and_robust_to_log_scales() {
        let cols = [
            Column {
                ll: &[-1000., -1e4],
                error: &[0., 0.],
                weight: 7.,
            },
            Column {
                ll: &[-1e5, -2000.],
                error: &[0., 0.],
                weight: 3.,
            },
        ];
        let exact = -3000. + (0.21_f64).ln();
        let (lo, hi) = primal(&cols).unwrap();
        assert!(lo <= exact && hi >= exact && hi - lo < 1e-10);
    }
}
