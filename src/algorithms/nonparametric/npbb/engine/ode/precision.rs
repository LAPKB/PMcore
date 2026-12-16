//! Tighten the score of the unchanged population for PMcore reporting.
use super::{verify, RegionalModel, I};
use anyhow::{ensure, Context, Result};
use pharmsol::regions::RegionError;
use rayon::prelude::*;

pub(super) struct Refinement {
    pub initial_interval: (f64, f64),
    pub likelihood_interval: (f64, f64),
    pub distinct_sites: usize,
    /// Includes the initial batch and attempts that failed to resolve.
    pub site_evaluations: usize,
}

pub(super) fn width(a: I) -> f64 {
    if a.lower() == a.upper() {
        0.
    } else {
        (a.upper() - a.lower()).next_up()
    }
}

fn intersection(a: I, b: I) -> Result<I> {
    ensure!(
        a.is_valid() && b.is_valid(),
        "invalid fixed-law score enclosure"
    );
    let r = I::new(a.lower().max(b.lower()), a.upper().min(b.upper()));
    ensure!(
        r.is_valid(),
        "inconsistent ODE enclosures for the same fixed objective"
    );
    Ok(r)
}

// Match the point replay's exact reduction order, including repeated
// masses. The midpoint representation may add a final rounding unit.
fn marginal(table: &[Vec<I>], plan: &[(usize, f64)]) -> Result<Vec<I>> {
    let prepared = table
        .iter()
        .map(|column| {
            let mid = column.iter().map(|x| x.midpoint()).collect::<Vec<_>>();
            let errors = column
                .iter()
                .zip(&mid)
                .map(|(&x, &m)| (x - I::point(m)).magnitude())
                .collect::<Vec<_>>();
            (mid, errors)
        })
        .collect::<Vec<_>>();
    let columns = plan
        .iter()
        .map(|&(j, weight)| verify::Column {
            ll: &prepared[j].0,
            error: &prepared[j].1,
            weight,
        })
        .collect::<Vec<_>>();
    verify::marginals(&columns).context("could not normalize fixed-law likelihood")
}

// In exact arithmetic write the relative uncertainty in a patient
// marginal as sum_j a_ij, with a_ij >= 0. Then
// log(1 + sum_j a_ij) <= sum_j log(1 + a_ij).
// This ordinary floating-point calculation only prioritizes work.
// All sites, including unselected ones, remain in every interval sum.
fn selection(table: &[Vec<I>], plan: &[(usize, f64)], current: &[I], goal: f64) -> Vec<usize> {
    let logs = plan
        .iter()
        .map(|&(_, w)| I::point(w).ln())
        .collect::<Vec<_>>();
    let Some(total) = verify::log_sum_exp(&logs) else {
        return (0..table.len()).collect();
    };
    let mut impact = vec![0.; table.len()];
    for (&(j, _), weight) in plan.iter().zip(logs) {
        for (&ell, &m) in table[j].iter().zip(current) {
            let span = ell.upper() - ell.lower();
            if span == 0. {
                continue;
            }
            let r =
                weight.upper() - total.lower() + ell.upper() - m.lower() + (-(-span).exp_m1()).ln();
            // Softplus with no exp overflow.
            let value = r.max(0.) + (-r.abs()).exp().ln_1p();
            impact[j] += if value.is_finite() {
                value
            } else {
                f64::INFINITY
            };
        }
    }
    let mut ids = (0..impact.len()).collect::<Vec<_>>();
    ids.sort_by(|&i, &j| impact[i].total_cmp(&impact[j]));
    let mut omitted = 0.;
    let mut skip = 0;
    for &j in &ids {
        if omitted + impact[j] > 0.5 * goal {
            break;
        }
        omitted += impact[j];
        skip += 1;
    }
    // When the estimated uncertainty vanishes, arithmetic padding may
    // dominate. Never report success from this estimate alone.
    if skip == ids.len() {
        return Vec::new();
    }
    ids.drain(..skip);
    ids.sort_unstable();
    ids
}

/// Start at the original score, without integrating the initial sites twice.
/// The caller may use the narrowed conditional intervals to construct Psi.
pub(super) fn refine_table(
    model: &RegionalModel,
    points: &[Vec<f64>],
    plan: &[(usize, f64)],
    table: &mut [Vec<I>],
    mut steps: usize,
    max_width: f64,
    max_rounds: usize,
) -> Result<Refinement> {
    let mut target = model.integration().remainder_target;
    let mut attempts = points.len();
    let mut current = marginal(table, plan)?;
    let mut score = verify::sum(current.clone());
    ensure!(score.is_valid(), "invalid initial ODE interval");
    let initial_interval = (score.lower(), score.upper());
    let mut rounds = 0;
    while rounds < max_rounds && width(score) > max_width {
        let next = target / 100.;
        if next <= 0. || next >= target {
            break;
        }
        let sites = selection(table, plan, &current, max_width);
        if sites.is_empty() {
            break;
        }
        target = next;
        rounds += 1;
        attempts = attempts
            .checked_add(sites.len())
            .context("site count overflow")?;
        let results = sites
            .par_iter()
            .map(|&j| model.ode_values_at_target(&points[j], target))
            .collect::<Vec<_>>();
        for (j, result) in sites.into_iter().zip(results) {
            let (values, n) = match result {
                Ok(r) => r,
                Err(RegionError::Unresolved(_)) => continue,
                Err(e) => return Err(e.into()),
            };
            steps = steps
                .checked_add(n)
                .context("integration step count overflow")?;
            ensure!(
                values.len() == model.subject_count(),
                "incomplete ODE refinement"
            );
            for (slot, value) in table[j].iter_mut().zip(values) {
                *slot = intersection(*slot, value)?;
            }
        }
        let updated = marginal(table, plan)?;
        ensure!(
            updated.len() == current.len(),
            "missing patient score after refinement"
        );
        for (slot, value) in current.iter_mut().zip(updated) {
            *slot = intersection(*slot, value)?;
        }
        score = intersection(score, verify::sum(current.clone()))?;
    }
    Ok(Refinement {
        initial_interval,
        likelihood_interval: (score.lower(), score.upper()),
        distinct_sites: points.len(),
        site_evaluations: attempts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arithmetic_and_inconsistency_fail_closed() -> Result<()> {
        assert_eq!(width(I::point(2.)), 0.);
        assert_eq!(intersection(I::new(-1., 1.), I::new(1., 2.))?, I::point(1.));
        assert!(intersection(I::new(1., 2.), I::new(2_f64.next_up(), 3.)).is_err());
        assert!(intersection(I::new(1., 2.), I::new(2., 1.)).is_err());
        Ok(())
    }
    #[test]
    fn relevance_depends_on_mass_and_other_sites() {
        let x = vec![
            vec![I::new(-4., -1.)],
            vec![I::new(-2000., -1800.)],
            vec![I::new(-1., 0.)],
        ];
        let w = vec![(0, 1.), (1, 1.), (2, f64::from_bits(1))];
        let m = marginal(&x, &w).unwrap();
        assert_eq!(selection(&x, &w, &m, 1e-6), vec![0]);
    }

    #[test]
    fn failed_refinement_keeps_the_last_verified_score() -> Result<()> {
        use pharmsol::{
            regions::Integration, AssayErrorModel, AssayErrorModels, Data, ErrorPoly, Subject,
            SubjectBuilderExt,
        };

        let src = r#"
name = time_varying
kind = ode
params = k
states = c
outputs = cp
dx(c) = bolus(iv) - k*(1+time)*c
out(cp) = c
"#;
        let p = Subject::builder("p")
            .bolus(0., 2., "iv")
            .observation(1., 1.4, "cp")
            .observation(2., 0.9, "cp")
            .build();
        let data = Data::new(vec![p]);
        let errors = AssayErrorModels::new().add(
            "cp",
            AssayErrorModel::additive_fixed(ErrorPoly::new(0.1, 0., 0., 0.), 0.),
        )?;
        let model = |max_attempts| {
            RegionalModel::new(
                src,
                &data,
                &errors,
                Integration {
                    order: 6,
                    remainder_target: 1e-4,
                    max_attempts,
                },
            )
        };
        let (raw, steps) = model(100_000)?.ode_values(&[0.2])?;
        // With this allowance the first refinement resolves the site.
        // Tightening once more exhausts the step budget.
        let limited = model(steps)?;
        assert!(matches!(
            limited.ode_values_at_target(&[0.2], 1e-8),
            Err(RegionError::Unresolved(_))
        ));
        let refine = |rounds| {
            refine_table(
                &limited,
                &[vec![0.2]],
                &[(0, 1.)],
                &mut [raw.clone()],
                steps,
                1e-20,
                rounds,
            )
        };
        let first = refine(1)?;
        let next = refine(2)?;
        assert_eq!(next.site_evaluations, 3);
        assert_eq!(first.likelihood_interval, next.likelihood_interval);
        let (lo, hi) = next.likelihood_interval;
        assert!(hi - lo < next.initial_interval.1 - next.initial_interval.0);
        let residual = |t: f64, y: f64| (y - 2. * (-0.2 * (t + 0.5 * t * t)).exp()) / 0.1;
        let expected = -std::f64::consts::TAU.ln()
            - 2. * 0.1_f64.ln()
            - 0.5 * (residual(1., 1.4).powi(2) + residual(2., 0.9).powi(2));
        assert!(lo <= expected && expected <= hi);
        Ok(())
    }
}
