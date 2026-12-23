//! Directed differences between two fixed laws. Subtracting separately
//! summed absolute likelihoods can lose all the evidence for a small move.
use super::{common_domain, verify, Batch, Columns, RegionalModel, Theta, Weights, I};
use anyhow::{ensure, Context, Result};

struct Law {
    // Each index refers to one physical point on the common model.
    // Repeated rows remain separate, with their original log masses.
    rows: Vec<(usize, I)>,
    norm: I,
}

impl Law {
    fn new((t, w): (&Theta, &Weights), columns: &Columns) -> Result<Self> {
        let mut rows = Vec::new();
        for (x, mass) in t.matrix().row_iter().zip(w.iter()).filter(|(_, w)| *w > 0.) {
            let key = x.iter().map(|z| z.to_bits()).collect::<Vec<_>>();
            let j = *columns
                .index
                .get(&key)
                .context("missing site in paired replay")?;
            rows.push((j, I::point(mass).ln()));
        }
        Self::from_logs(rows)
    }
    fn from_logs(rows: Vec<(usize, I)>) -> Result<Self> {
        let norm = verify::log_sum_exp(&rows.iter().map(|r| r.1).collect::<Vec<_>>())
            .context("unresolved mass normalization")?;
        Ok(Self { rows, norm })
    }

    // log(m_i / K_ia) for an arbitrary common anchor a. Only identity
    // of the physical site permits exact cancellation of its log kernel.
    fn centered(&self, raw: &[Vec<I>], i: usize, a: usize) -> Option<I> {
        let terms = self
            .rows
            .iter()
            .map(|&(j, mass)| {
                if j == a {
                    mass
                } else {
                    mass + (raw[j][i] - raw[a][i])
                }
            })
            .collect::<Vec<_>>();
        let relative = verify::log_sum_exp(&terms)? - self.norm;
        relative.is_valid().then_some(relative)
    }
}

fn intersect(x: I, y: I) -> Result<I> {
    let v = I::new(x.lower().max(y.lower()), x.upper().min(y.upper()));
    ensure!(v.is_valid(), "inconsistent ODE gain enclosures");
    Ok(v)
}

/// Enclose LL(candidate) − LL(reference) for two fixed probability laws
/// on the same model, observations, error and parameter domain.
///
/// Every location is replayed once. For each subject the calculation
/// cancels a shared kernel when possible, then intersects the result
/// with the independent difference. A positive lower endpoint certifies
/// a strict improvement, even if the absolute LL intervals overlap.
/// Neither population is reweighted. This does not bound the optimum.
pub fn compare_ode_gain(
    model: &RegionalModel,
    reference: (&Theta, &Weights),
    candidate: (&Theta, &Weights),
) -> Result<(f64, f64)> {
    let pair = [reference, candidate];
    common_domain(model, &pair)?;
    let mut raw = Vec::new();
    let mut marginals = Vec::with_capacity(2);
    let (batch, columns) = Batch::integrate_with(model, &pair, Some(&mut raw), &mut |v| {
        marginals.push(v.to_vec())
    })?;
    let old = Law::new(reference, &columns)?;
    let new = Law::new(candidate, &columns)?;
    let absolute = |j: usize| {
        let (l, h) = batch.laws[j].ll;
        I::new(l, h)
    };
    paired(&old, &new, &raw, &marginals, absolute(1) - absolute(0))
}

// Called only for directed columns on the same model and observations.
// Intersect any two enclosures for the same physical site. The ordinary
// absolute bound is still used for reporting. No extra integrations.
pub(in super::super) fn gain_from_cache(
    pair: [(&Theta, &[verify::Column<'_>]); 2],
) -> Result<(f64, f64)> {
    let mut keys = std::collections::BTreeMap::new();
    let mut raw = Vec::<Vec<I>>::new();
    let mut marginal = Vec::with_capacity(2);
    let mut laws = Vec::with_capacity(2);
    let mut totals = Vec::with_capacity(2);
    for (theta, cols) in pair {
        ensure!(theta.nspp() == cols.len(), "unmatched cached column");
        let v = verify::marginals(cols).context("unresolved cached likelihood")?;
        totals.push(verify::sum(v.clone()));
        marginal.push(v);
        let mut rows = Vec::with_capacity(cols.len());
        for (x, c) in theta.matrix().row_iter().zip(cols) {
            let key = x.iter().map(|z| z.to_bits()).collect::<Vec<_>>();
            let id = *keys.entry(key).or_insert(raw.len());
            let interval =
                c.ll.iter()
                    .zip(c.error)
                    .map(|(&l, &e)| I::point(l) + I::symmetric(e));
            if id == raw.len() {
                raw.push(interval.collect());
            } else {
                ensure!(
                    raw[id].len() == c.ll.len(),
                    "different cached patient counts"
                );
                for (shared, candidate) in raw[id].iter_mut().zip(interval) {
                    ensure!(
                        candidate.is_valid() && shared.is_valid(),
                        "invalid cached site enclosure"
                    );
                    *shared = intersect(*shared, candidate)?;
                }
            }
            rows.push((id, I::point(c.weight).ln()));
        }
        laws.push(Law::from_logs(rows)?);
    }
    paired(&laws[0], &laws[1], &raw, &marginal, totals[1] - totals[0])
}

fn paired(
    old: &Law,
    new: &Law,
    raw: &[Vec<I>],
    marginals: &[Vec<I>],
    direct: I,
) -> Result<(f64, f64)> {
    ensure!(
        marginals[0].len() == marginals[1].len(),
        "different ODE patient counts"
    );
    let mut active = vec![false; raw.len()];
    for &(j, _) in &old.rows {
        active[j] = true;
    }
    let shared = new
        .rows
        .iter()
        .map(|r| r.0)
        .filter(|&j| active[j])
        .collect::<Vec<_>>();
    let mut differences = Vec::with_capacity(marginals[0].len());
    for (i, (&y, &x)) in marginals[1].iter().zip(&marginals[0]).enumerate() {
        let direct = y - x;
        ensure!(
            direct.is_valid(),
            "unresolved patient likelihood difference"
        );
        // Choosing the largest shared midpoint is only a conditioning
        // heuristic. Every shared site gives the same real difference.
        let relative = (|| {
            let &a = shared
                .iter()
                .max_by(|&&j, &&k| raw[j][i].midpoint().total_cmp(&raw[k][i].midpoint()))?;
            let v = new.centered(raw, i, a)? - old.centered(raw, i, a)?;
            v.is_valid().then_some(v)
        })();
        differences.push(match relative {
            Some(v) => intersect(direct, v)?,
            None => direct,
        });
    }
    let total = verify::sum(differences);
    ensure!(total.is_valid() && direct.is_valid(), "unresolved ODE gain");
    let result = intersect(total, direct)?;
    Ok((result.lower(), result.upper()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_intervals_from_distinct_points_do_not_cancel() {
        let law = Law {
            rows: vec![(1, I::point(0.))],
            norm: I::point(0.),
        };
        let raw = vec![vec![I::new(-8., -6.)]; 2];
        let value = law.centered(&raw, 0, 0).unwrap();
        assert!(value.lower() <= -2. && value.upper() >= 2.);
        let shared = law.centered(&raw, 0, 1).unwrap();
        assert!(shared.magnitude() < 1e-12);
        assert!(intersect(I::point(1.), I::point(2.)).is_err());
    }
}
