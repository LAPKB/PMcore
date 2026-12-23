//! How much can reweighting help on a *fixed finite* support dictionary?
//! No domain search takes place here. The numerical solve proposes a primal
//! and a dual. Neither its convergence flag nor its tolerance proves a gap.
use super::{common_domain, verify, Batch, Columns, Population, RegionalModel, Theta, Weights, I};
use anyhow::{ensure, Context, Result};

mod extension;
mod refine;
pub use extension::{audit_ode_extension, OdeExtensionAudit};
pub(in super::super) use refine::audit_pool;
pub use refine::OdePoolPrecision;

/// Verified score of one input and its possible improvement on the union of
/// all positive input locations. A gain close to zero does not rule out
/// improvement at an untested location.
#[derive(Clone, Debug, PartialEq)]
pub struct OdeWeightScore {
    pub likelihood_interval: (f64, f64),
    /// Encloses the optimal LL on the finite union minus this input's LL.
    pub finite_gain_interval: (f64, f64),
}

/// An optional new law on existing locations, scored against each input.
/// **Neither endpoint of `finite_optimum_interval` is a continuous upper.**
/// Use `certify_ode` on the proposed law for a separate continuous check.
pub struct OdeWeightAudit {
    /// Candidate from numerical reweighting, with at most one row per patient.
    pub theta: Theta,
    pub weights: Weights,
    /// Directed LL of this candidate. It is never silently adopted.
    pub candidate_interval: (f64, f64),
    /// Feasible lower and dual upper for the listed dictionary only.
    pub finite_optimum_interval: (f64, f64),
    /// Fixed laws and finite gains, in the original input order.
    pub laws: Vec<OdeWeightScore>,
    pub distinct_sites: usize,
    pub site_steps: usize,
}

impl OdeWeightAudit {
    /// Re-evaluate and reweight a finite union of positive support locations
    /// from any method on this model and domain. All inputs are scored afresh.
    /// Tightening targets the finite optimum. It does not certify the full
    /// continuous domain or guarantee a particular width for each input.
    /// Check [OdePoolPrecision::met_target] and inspect each returned interval.
    pub fn refined(
        model: &RegionalModel,
        laws: &[(&Theta, &Weights)],
        max_width: f64,
        max_rounds: usize,
    ) -> Result<(Self, OdePoolPrecision)> {
        let run = audit_pool(model, laws, Some((max_width, max_rounds)))?;
        Ok((
            run.audit,
            run.precision.context("missing finite precision report")?,
        ))
    }

    /// Strict separation of the proposed LL from *every* original interval.
    /// A false result can also reflect overlapping intervals.
    pub fn improves_all(&self) -> bool {
        self.laws
            .iter()
            .all(|law| self.candidate_interval.0 > law.likelihood_interval.1)
    }
}

impl Columns {
    // Look up the real returned locations in the original interval table.
    // Score actual, normalized binary weights. A QR reduction or a numerical
    // change of active set cannot remove a column from the dual scan.
    fn score(&self, batch: &Batch, t: &Theta, w: &Weights) -> Result<(f64, f64)> {
        let v = verify::sum(self.marginals_on(&batch.atoms, t, w)?);
        ensure!(v.is_valid(), "unable to verify the reweighted population");
        Ok((v.lower(), v.upper()))
    }
    fn marginals_on(&self, atoms: &[super::Atom], t: &Theta, w: &Weights) -> Result<Vec<I>> {
        ensure!(t.nspp() == w.len(), "invalid finite ODE candidate");
        let mut cols = Vec::with_capacity(w.len());
        for (x, weight) in t.matrix().row_iter().zip(w.iter()) {
            let key = x.iter().map(|z| z.to_bits()).collect::<Vec<_>>();
            let j = *self
                .index
                .get(&key)
                .context("refit left the finite dictionary")?;
            cols.push(verify::Column {
                ll: &atoms[j].ll,
                error: &self.widths[j].0,
                weight,
            });
        }
        verify::marginals(&cols).context("unable to verify the reweighted population")
    }

    fn price_upper(&self, batch: &Batch, q: &[f64]) -> Option<f64> {
        verify::from_maximum(self.log_cap(batch, q)?, q)
    }

    fn log_cap(&self, batch: &Batch, q: &[f64]) -> Option<f64> {
        if q.is_empty() || batch.atoms.is_empty() || self.widths.len() != batch.atoms.len() {
            return None;
        }
        let mut max_price = f64::NEG_INFINITY;
        let mut terms = Vec::with_capacity(q.len());
        for (atom, (errors, _)) in batch.atoms.iter().zip(&self.widths) {
            if atom.ll.len() != q.len() || errors.len() != q.len() {
                return None;
            }
            terms.clear();
            terms.extend(
                atom.ll
                    .iter()
                    .zip(errors)
                    .zip(q)
                    .map(|((&z, &e), &a)| I::point(z) + I::symmetric(e) - I::point(a)),
            );
            max_price = max_price.max(verify::log_sum_exp(&terms)?.upper());
        }
        max_price.is_finite().then_some(max_price)
    }
}

/// Re-optimize probabilities on the union of the positive support locations
/// of one or more fits on a single, immutable ODE problem. A zero-weight row
/// proposes no location. Duplicate coordinates share one integration. No
/// additional locations are generated and the supplied laws are unchanged.
///
/// The maximum over this finite set is bounded independently of the optimizer
/// using the price at **every** input location, including ones assigned zero
/// mass in the refit. This diagnostic can detect a missed weight correction
/// or complementary support among starts. It cannot certify global convergence.
/// An unresolved active site or failed numerical refit returns an error.
pub fn audit_ode_weights(
    model: &RegionalModel,
    laws: &[(&Theta, &Weights)],
) -> Result<OdeWeightAudit> {
    common_domain(model, laws)?;
    let (batch, table) = Batch::integrate(model, laws)?;
    Ok(refit(model, laws[0].0, &batch, &table)?.0)
}

fn refit(
    model: &RegionalModel,
    initial: &Theta,
    batch: &Batch,
    table: &Columns,
) -> Result<(OdeWeightAudit, Vec<f64>)> {
    let trial = Population::empty(initial.clone())
        .correct(batch.atoms.clone())
        .context("finite ODE weight correction failed")?;
    let trial = trial.compressed()?.unwrap_or(trial);
    ensure!(
        trial.theta.nspp() <= model.subject_count(),
        "finite ODE correction exceeds patient count"
    );
    let candidate = table.score(batch, &trial.theta, &trial.weights)?;
    let lower = candidate.0.max(batch.reference().ll.0);
    // Each price vector supplies an independent upper on the same set.
    let mut upper: Option<f64> = None;
    let rounded = trial.rounded_marginals();
    for q in [&rounded, &batch.reference().marginals] {
        if let Some(u) = table.price_upper(batch, q) {
            ensure!(u >= lower, "finite ODE upper below a feasible score");
            upper = Some(upper.map_or(u, |x| x.min(u)));
        }
    }
    let upper = upper.context("no finite ODE dictionary upper")?;
    let scores = law_scores(batch, (lower, upper))?;
    Ok((
        OdeWeightAudit {
            theta: trial.theta,
            weights: trial.weights,
            candidate_interval: candidate,
            finite_optimum_interval: (lower, upper),
            laws: scores,
            distinct_sites: batch.atoms.len(),
            site_steps: batch.steps,
        },
        rounded,
    ))
}

fn law_scores(batch: &Batch, (lower, upper): (f64, f64)) -> Result<Vec<OdeWeightScore>> {
    let mut scores = Vec::with_capacity(batch.laws.len());
    for row in &batch.laws {
        let delta = I::new(lower, upper) - I::new(row.ll.0, row.ll.1);
        ensure!(
            delta.is_valid() && delta.upper() >= 0.,
            "invalid finite ODE gain"
        );
        scores.push(OdeWeightScore {
            likelihood_interval: row.ll,
            finite_gain_interval: (delta.lower().max(0.), delta.upper()),
        });
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::super::Atom;
    use super::*;

    #[test]
    fn omitted_better_site_still_sets_the_price() {
        let batch = Batch {
            laws: Vec::new(),
            best: 0,
            steps: 0,
            atoms: [-100., 0.]
                .into_iter()
                .enumerate()
                .map(|(i, z)| Atom {
                    point: vec![i as f64],
                    ll: vec![z],
                })
                .collect(),
        };
        let mut table = Columns {
            index: Default::default(),
            widths: vec![(vec![0.], 0); 2],
        };
        // The numerical law uses only site zero. Checking just that site
        // would falsely claim that -100 was optimal on the dictionary.
        let upper = table.price_upper(&batch, &[-100.]).unwrap();
        assert!((0. ..=1e-10).contains(&upper));
        table.widths.pop();
        assert!(table.price_upper(&batch, &[-100.]).is_none());
    }
}
