//! Optional precision control on a fixed union of locations. Work
//! selection uses ordinary arithmetic. Every finite upper still requires
//! an outward price scan of all columns, even those skipped by the scheduler.
use super::super::super::precision::{intersection, width};
use super::{
    common_domain, law_scores, refit, verify, Batch, Columns, OdeWeightAudit, RegionalModel, Theta,
    Weights, I,
};
use anyhow::{ensure, Context, Result};
use pharmsol::regions::RegionError;
use rayon::prelude::*;

type Ends = (f64, f64);
type Law<'a> = (&'a Theta, &'a Weights);

/// Accuracy and extra work of finite reweighting on a fixed dictionary.
/// The target concerns the finite optimum. It does not specify the score
/// width of every input, the gain from pooling, or a continuous gap.
#[derive(Clone, Debug, PartialEq)]
pub struct OdePoolPrecision {
    /// Interval before any extra integration.
    pub initial_optimum: Ends,
    /// Proposed LL before any extra integration.
    pub initial_candidate: Ends,
    /// Requested absolute width, in total natural log units.
    pub requested_width: f64,
    pub max_rounds: usize,
    /// Upward-rounded width of the final finite optimum interval.
    pub width_upper: f64,
    /// Additional batches after initial scoring and refitting.
    pub rounds: usize,
    /// Every attempted new site evaluation, including unresolved ones.
    pub additional_evaluations: usize,
    pub unresolved_refinements: usize,
    /// Steps in completed additional evaluations only.
    pub additional_steps: usize,
    /// Smallest local integration target attempted.
    pub last_target: f64,
}

impl OdePoolPrecision {
    pub fn met_target(&self) -> bool {
        self.width_upper <= self.requested_width
    }
}

fn meet(a: Ends, b: Ends) -> Result<Ends> {
    let v = intersection(I::new(a.0, a.1), I::new(b.0, b.1))?;
    Ok((v.lower(), v.upper()))
}

fn diameter(x: Ends) -> f64 {
    width(I::new(x.0, x.1))
}

// Any reference is valid for scheduling. With q the marginal log
// likelihood of the incumbent, this estimates the sum of the changes
// in price due to the width of one kernel column, in units of exp(q).
// Avoid subtracting close exponentials or forming a large likelihood ratio.
fn important(ll: &[f64], error: &[f64], q: &[f64], goal: f64) -> bool {
    let mut budget = 0.;
    let cutoff = goal * 0.25;
    for ((&x, &h), &base) in ll.iter().zip(error).zip(q) {
        if h == 0. {
            continue;
        }
        let log_delta = x - base + h + (-(-2. * h).exp_m1()).ln();
        budget += log_delta.exp();
        if !budget.is_finite() || budget > cutoff {
            return true;
        }
    }
    false
}

fn schedule(
    batch: &Batch,
    table: &Columns,
    audit: &OdeWeightAudit,
    laws: &[Law<'_>],
    goal: f64,
) -> Result<Vec<usize>> {
    let (t, w) = if audit.candidate_interval.0 > batch.reference().ll.0 {
        (&audit.theta, &audit.weights)
    } else {
        laws[batch.best]
    };
    let guide = table
        .marginals_on(&batch.atoms, t, w)?
        .into_iter()
        .map(|x| x.lower())
        .collect::<Vec<_>>();
    Ok(batch
        .atoms
        .iter()
        .zip(&table.widths)
        .enumerate()
        .filter_map(|(j, (a, (v, _)))| important(&a.ll, v, &guide, goal).then_some(j))
        .collect())
}

// Midpoint/radius is for the weight solver. It can cover points outside
// the raw enclosure, so only raw endpoints decide consistency on retries.
fn update(raw: &mut I, center: &mut f64, radius: &mut f64, new: I) -> Result<()> {
    *raw = intersection(*raw, new)?;
    let m = raw.midpoint();
    let h = (*raw - I::point(m)).magnitude();
    if h < *radius {
        *center = m;
        *radius = h;
    }
    Ok(())
}

fn tighten(
    batch: &mut Batch,
    table: &mut Columns,
    raw: &mut [Vec<I>],
    list: &[usize],
    model: &RegionalModel,
    stats: &mut OdePoolPrecision,
) -> Result<()> {
    stats.additional_evaluations = stats
        .additional_evaluations
        .checked_add(list.len())
        .context("finite reweighting evaluation overflow")?;
    let answers = list
        .par_iter()
        .map(|&j| model.ode_values_at_target(&batch.atoms[j].point, stats.last_target))
        .collect::<Vec<_>>();
    for (&j, answer) in list.iter().zip(answers) {
        let (values, n) = match answer {
            Ok(x) => x,
            Err(RegionError::Unresolved(_)) => {
                stats.unresolved_refinements += 1;
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        stats.additional_steps = stats
            .additional_steps
            .checked_add(n)
            .context("finite reweighting step overflow")?;
        let ll = &mut batch.atoms[j].ll;
        let err = &mut table.widths[j].0;
        ensure!(
            values.len() == ll.len() && ll.len() == err.len(),
            "missing finite score"
        );
        ensure!(raw[j].len() == ll.len(), "incomplete raw ODE scores");
        for (((m, h), v), old) in ll.iter_mut().zip(err).zip(values).zip(&mut raw[j]) {
            update(old, m, h, v)?;
        }
    }
    Ok(())
}

// Keep the original laws, not the current refitted masses, in the input
// list. At each step intersect bounds only for identical quantities.
fn rescore(batch: &mut Batch, table: &Columns, laws: &[Law<'_>]) -> Result<()> {
    let mut best = 0;
    let mut best_value = f64::NEG_INFINITY;
    for (i, (law, &(t, w))) in batch.laws.iter_mut().zip(laws).enumerate() {
        let m = table.marginals_on(&batch.atoms, t, w)?;
        law.marginals = m.iter().map(|x| x.midpoint()).collect();
        let sum = verify::sum(m);
        law.ll = meet(law.ll, (sum.lower(), sum.upper()))?;
        if law.ll.0 > best_value {
            best = i;
            best_value = law.ll.0;
        }
    }
    batch.best = best;
    Ok(())
}

pub(in super::super::super) struct Audited {
    pub audit: OdeWeightAudit,
    pub original: Vec<Ends>,
    pub plain_candidate: Ends,
    pub precision: Option<OdePoolPrecision>,
}

pub(in super::super::super) fn audit_pool(
    model: &RegionalModel,
    laws: &[Law<'_>],
    target: Option<(f64, usize)>,
) -> Result<Audited> {
    common_domain(model, laws)?;
    if let Some((goal, _)) = target {
        ensure!(goal.is_finite() && goal > 0., "invalid finite width target");
    }
    let mut raw = Vec::new();
    let keep = target.is_some_and(|(_, rounds)| rounds > 0);
    let (initial, base) =
        Batch::integrate_with(model, laws, keep.then_some(&mut raw), &mut |_| {})?;
    ensure!(
        !keep || raw.len() == initial.atoms.len(),
        "incomplete initial ODE table"
    );
    let (mut current, _) = refit(model, laws[0].0, &initial, &base)?;
    let original = current.laws.iter().map(|r| r.likelihood_interval).collect();
    let mut precision = target.map(|(requested_width, max_rounds)| OdePoolPrecision {
        initial_optimum: current.finite_optimum_interval,
        initial_candidate: current.candidate_interval,
        requested_width,
        max_rounds,
        rounds: 0,
        width_upper: diameter(current.finite_optimum_interval),
        additional_evaluations: 0,
        additional_steps: 0,
        unresolved_refinements: 0,
        last_target: model.integration().remainder_target,
    });
    if let Some(stats) = precision
        .as_mut()
        .filter(|s| s.max_rounds > 0 && !s.met_target())
    {
        // Keep pristine columns to check the native score of whichever law
        // is finally saved. Only make this copy when requesting refinement.
        let mut batch = initial.clone();
        let mut table = base.clone();
        while !batch.reference().enclosed && stats.rounds < stats.max_rounds && !stats.met_target()
        {
            let target = stats.last_target / 100.;
            if target <= 0. || target >= stats.last_target {
                break;
            }
            let list = schedule(&batch, &table, &current, laws, stats.requested_width)?;
            if list.is_empty() {
                break;
            }
            stats.rounds += 1;
            stats.last_target = target;
            tighten(&mut batch, &mut table, &mut raw, &list, model, stats)?;
            rescore(&mut batch, &table, laws)?;
            let previous = meet(
                current.candidate_interval,
                table.score(&batch, &current.theta, &current.weights)?,
            )?;
            let (mut trial, _) = refit(model, laws[0].0, &batch, &table)?;
            let native = base.score(&initial, &trial.theta, &trial.weights)?;
            trial.candidate_interval = meet(native, trial.candidate_interval)?;
            if previous.0 >= trial.candidate_interval.0 {
                trial.candidate_interval = previous;
                trial.theta = current.theta;
                trial.weights = current.weights;
            }
            // The higher lower endpoint has a concrete primal witness.
            // Every independent upper has scanned all original locations.
            let (lo, hi) = meet(
                current.finite_optimum_interval,
                trial.finite_optimum_interval,
            )?;
            let lo = lo.max(trial.candidate_interval.0);
            ensure!(lo <= hi, "finite reweighting upper below a feasible law");
            trial.finite_optimum_interval = (lo, hi);
            trial.laws = law_scores(&batch, (lo, hi))?;
            stats.width_upper = diameter((lo, hi));
            current = trial;
        }
    }
    let plain_candidate = if precision.as_ref().is_some_and(|s| s.rounds > 0) {
        base.score(&initial, &current.theta, &current.weights)?
    } else {
        current.candidate_interval
    };
    Ok(Audited {
        audit: current,
        original,
        plain_candidate,
        precision,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_endpoints_detect_conflicts_inside_symmetric_padding() -> Result<()> {
        let mut raw = I::new(0., 2.);
        let (mut center, mut radius) = (1., 1.);
        let narrow = I::new(1., 1_f64.next_up());
        update(&mut raw, &mut center, &mut radius, narrow)?;
        assert_eq!(raw, narrow);
        let x = 1_f64.next_down();
        assert!((I::point(center) + I::symmetric(radius)).lower() <= x);
        assert!(update(&mut raw, &mut center, &mut radius, I::point(x)).is_err());
        Ok(())
    }

    #[test]
    fn relevance_can_discard_uncertainty_far_below_the_patient_marginal() {
        assert!(!important(&[-20000.], &[1000.], &[1.], 1e-6));
        assert!(important(&[-20000.], &[1000.], &[-20000.], 1e-6));
        assert!(!important(&[0.], &[0.], &[-1e5], 1e-8));
        assert!(important(&[0.], &[1e-18], &[-40.], 1e-8));
    }
}
