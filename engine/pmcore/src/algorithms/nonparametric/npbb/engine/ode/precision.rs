//! Optional numerical refinement for one unchanged physical law.
//! Tightening the step target changes cost, never the statistical objective.
use super::{domain, panel::index_law, verify, RegionalModel, Theta, Weights, I};
use anyhow::{ensure, Context, Result};
use pharmsol::regions::RegionError;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// A score interval for one feasible law, with an explicit accuracy test.
/// No optimization or global likelihood bound is implied.
#[derive(Clone, Debug, PartialEq)]
pub struct OdeScoreRefinement {
    pub initial_interval: (f64, f64),
    pub likelihood_interval: (f64, f64),
    /// Conservative upper bound on the width of the final score interval.
    pub width_upper: f64,
    pub requested_width: f64,
    /// Number of refinement batches after the first complete replay.
    pub rounds: usize,
    /// Distinct positive locations in the law.
    pub distinct_sites: usize,
    /// Counts all dispatched sites, including the initial sites and
    /// attempts that failed to produce a tighter enclosure.
    pub site_evaluations: usize,
    /// Optional refinements that failed to resolve. Initial failures and
    /// structural errors invalidate the calculation.
    pub unresolved_refinements: usize,
    /// Integration steps in completed site evaluations only.
    pub completed_steps: usize,
    /// Strictest local time-step remainder target attempted.
    pub last_target: f64,
}

impl OdeScoreRefinement {
    pub fn met_target(&self) -> bool {
        self.width_upper <= self.requested_width
    }
}

pub(super) fn width(a: I) -> f64 {
    if a.lower() == a.upper() {
        0.
    } else {
        (a.upper() - a.lower()).next_up()
    }
}

pub(super) fn intersection(a: I, b: I) -> Result<I> {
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

/// Refine only the active locations that account for a wide likelihood
/// interval. `max_width` is an absolute **total LL** accuracy target.
/// `max_rounds` limits additional batches beyond the first replay. A
/// value of zero requests the initial score and its width only.
///
/// Retain a previous enclosure on a solver resolution failure during
/// refinement, reject contradictory enclosures, and check [OdeScoreRefinement::met_target]
/// on the final result. Integration accuracy alone says nothing about
/// the remaining gap to the global optimum. This routine does not edit
/// the fit, change its saved recipe, or intersect different populations.
pub fn refine_ode_score(
    model: &RegionalModel,
    t: &Theta,
    w: &Weights,
    max_width: f64,
    max_rounds: usize,
) -> Result<OdeScoreRefinement> {
    domain(model, t)?;
    ensure!(
        max_width.is_finite() && max_width > 0.,
        "invalid LL width target"
    );
    let mut points = Vec::new();
    let plan = index_law(t, w, &mut points, &mut BTreeMap::new())?;
    let mut steps = 0usize;
    let mut table = Vec::with_capacity(points.len());
    let mut enclosed = false;
    for r in points
        .par_iter()
        .map(|x| super::enclosed::replay(model, x))
        .collect::<Vec<_>>()
    {
        let scored = r?;
        enclosed |= scored.enclosed;
        let (values, n) = (scored.logs, scored.steps);
        ensure!(
            values.len() == model.subject_count() && values.iter().all(|v| v.is_valid()),
            "incomplete initial ODE score"
        );
        steps = steps
            .checked_add(n)
            .context("integration step count overflow")?;
        table.push(values);
    }
    refine_table(
        model,
        &points,
        &plan,
        &mut table,
        steps,
        max_width,
        if enclosed { 0 } else { max_rounds },
    )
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
) -> Result<OdeScoreRefinement> {
    let mut target = model.integration().remainder_target;
    let mut attempts = points.len();
    let mut unresolved = 0usize;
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
                Err(RegionError::Unresolved(_)) => {
                    unresolved += 1;
                    continue;
                }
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
    Ok(OdeScoreRefinement {
        initial_interval,
        likelihood_interval: (score.lower(), score.upper()),
        width_upper: width(score),
        requested_width: max_width,
        rounds,
        distinct_sites: points.len(),
        site_evaluations: attempts,
        unresolved_refinements: unresolved,
        completed_steps: steps,
        last_target: target,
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
}
