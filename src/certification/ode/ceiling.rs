//! Intersect the certified whole-population price with the per-patient
//! assay ceilings. A scalar multiplier suffices, even if the maximizing
//! mixture and all the maximizing sites are unknown.
use super::{verify, RegionalModel, I};

/// A finite price log-maximum m at q gives sum_i p_i exp(-q_i-m) <= 1
/// for *every* mixture (p_i). If log p_i <= b_i, the Lagrangian of this
/// relaxation separates. For any t, log p - p exp(-q_i-m-t) is maximized
/// on (0, exp b_i] at log p = min(b_i,q_i+m+t).
fn at(levels: &[(I, f64)], t: f64) -> Option<f64> {
    let t = I::point(t);
    let mut terms = Vec::with_capacity(levels.len() + 1);
    terms.push((-t).exp());
    for &(base, b) in levels {
        let v = base + t;
        if !v.is_valid() {
            return None;
        }
        if v.upper() <= b {
            terms.push(v - I::ONE);
        } else {
            // b is itself a proved (upper) cap. Use a separate upper
            // on the log term and lower on the amount subtracted.
            let diff = I::point(b) - v;
            if !diff.is_valid() {
                return None;
            }
            let amount = I::point(diff.lower().min(0.)).exp();
            if !amount.is_valid() {
                return None;
            }
            terms.push(I::point(b) - amount);
        }
    }
    let h = verify::sum(terms);
    h.is_valid().then_some(h.upper())
}
fn relax(m: f64, q: &[f64], peaks: &[I]) -> Option<f64> {
    if q.is_empty()
        || q.len() != peaks.len()
        || !m.is_finite()
        || !peaks.iter().all(|v| v.is_valid())
    {
        return None;
    }
    let cap = verify::sum(peaks.to_vec());
    if !cap.is_valid() {
        return None;
    }
    let levels: Vec<_> = q
        .iter()
        .zip(peaks)
        .map(|(&s, b)| (I::point(s) + I::point(m), b.upper()))
        .collect();
    if levels.iter().any(|(x, _)| !x.is_valid()) {
        return Some(cap.upper());
    }
    // Bisection only chooses a multiplier. No inequality relies on the
    // computed breakpoints, the optimizer or exact convergence.
    let mut lo = -(q.len() as f64).ln();
    if !levels.iter().any(|(v, b)| v.midpoint() + lo > *b) {
        return Some(cap.upper());
    }
    let mut hi = 0.;
    let shares: Vec<_> = levels
        .iter()
        .map(|(v, b)| (b - v.midpoint()).min(0.).exp())
        .collect();
    for _ in 0..56 {
        let t = lo.midpoint(hi);
        if t == lo || t == hi {
            break;
        }
        let u = t.exp();
        let sum = shares.iter().map(|x| x.min(u)).sum::<f64>();
        if sum < 1. {
            lo = t;
        } else {
            hi = t;
        }
    }
    Some(at(&levels, hi).map_or(cap.upper(), |x| x.min(cap.upper())))
}

pub(super) fn combine(model: &RegionalModel, maximum: f64, q: &[f64], price: f64) -> f64 {
    // The assay caps alone imply neither ODE existence nor coverage.
    // Called only when the price search itself has a complete cover.
    model
        .ode_assay_log_peaks()
        .ok()
        .and_then(|peaks| relax(maximum, q, &peaks))
        .map_or(price, |u| price.min(u))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_bounds_are_needed_and_any_multiplier_is_safe() {
        // p1<=1/8, p2<=1, p1+p2<=1. The optimum is (1/8,7/8).
        let log = I::point(0.125).ln();
        let truth = log + I::point(0.875).ln();
        for shift in [-1000., 0., 1000.] {
            let price = verify::from_maximum(-shift, &[shift; 2]).unwrap();
            let cap = relax(-shift, &[shift; 2], &[log, I::ZERO]).unwrap();
            assert!(cap >= truth.lower() && cap - truth.upper() < 1e-10);
            assert!(cap < price - 0.1 && cap < log.lower() - 0.1);
        }
        let levels = [(I::ZERO, log.upper()), (I::ZERO, 0.)];
        for i in -80..=80 {
            assert!(at(&levels, f64::from(i) / 4.).unwrap() >= truth.lower());
        }
    }
    #[test]
    fn intersect_physical_price_with_patient_assay_peaks() -> anyhow::Result<()> {
        use crate::prelude::{
            Coefficient, Data, ErrorPoly, ObservationModel, ObservationModels, Subject,
            SubjectBuilderExt,
        };
        use pharmsol::Censor;

        let src = "name = caps\nkind = ode\nparams = k\nstates = x\noutputs = cp\ndx(x) = k\nout(cp) = x\n";
        let data = Data::new(vec![
            Subject::builder("p").observation(0., 1., "cp").build(),
            Subject::builder("q")
                .censored_observation(1., 1., "cp", Censor::BLOQ)
                .build(),
        ]);
        let assay = ObservationModel::AssayAdditive {
            poly: ErrorPoly::new(2., 0., 0., 0.),
            lambda: Coefficient::Fixed(0.),
        };
        let errors = ObservationModels::new().add("cp", assay)?;
        let model = RegionalModel::new(src, &data, &errors, Default::default())?;
        let q = [0.; 2];
        let price = verify::from_maximum(10., &q).unwrap();
        let capped = combine(&model, 10., &q, price);
        let expected = -0.5 * std::f64::consts::TAU.ln() - 2_f64.ln();
        assert!(capped < price && capped >= expected && capped - expected < 1e-12);
        Ok(())
    }

    #[test]
    fn negligible_and_unconstrained_rows_are_retained() {
        let peaks = [I::point(-1e4), I::ZERO, I::point(1e4)];
        let h = relax(0., &[0.; 3], &peaks).unwrap();
        let truth = -1e4 - 2. * 2f64.ln();
        assert!(h >= truth - 1e-11 && h < truth + 1e-9);
        let cap = relax(0., &[0.; 2], &[I::point(-3.), I::point(-2.)]).unwrap();
        assert!((-5. ..-5. + 1e-12).contains(&cap));
        assert!(relax(0., &[0.], &peaks).is_none());
    }
}
