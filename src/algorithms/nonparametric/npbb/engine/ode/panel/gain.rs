//! Directed differences between two fixed laws. Subtracting separately
//! summed absolute likelihoods can lose all the evidence for a small move.
use super::{verify, Theta, I};
use anyhow::{ensure, Context, Result};

struct Law {
    // Each index refers to one physical point on the common model.
    // Repeated rows remain separate, with their original log masses.
    rows: Vec<(usize, I)>,
    norm: I,
}

impl Law {
    fn from_logs(rows: Vec<(usize, I)>) -> Result<Self> {
        let norm = verify::log_sum_exp(&rows.iter().map(|r| r.1).collect::<Vec<_>>())
            .context("unresolved mass normalization")?;
        Ok(Self { rows, norm })
    }

    // log(m_i) minus a common shift. Only the same physical site
    // permits exact cancellation of a kernel with the shared anchor.
    fn centered(&self, raw: &[Vec<I>], i: usize, a: Option<usize>, origin: f64) -> Option<I> {
        let shift = a.map_or_else(|| I::point(origin), |j| raw[j][i]);
        let terms = self
            .rows
            .iter()
            .map(|&(j, mass)| {
                if Some(j) == a {
                    mass
                } else {
                    mass + (raw[j][i] - shift)
                }
            })
            .collect::<Vec<_>>();
        let relative = verify::log_sum_exp(&terms)? - self.norm;
        relative.is_valid().then_some(relative)
    }
}

pub(in super::super) fn intersect(x: I, y: I) -> Result<I> {
    ensure!(x.is_valid() && y.is_valid(), "invalid ODE gain enclosure");
    let v = I::new(x.lower().max(y.lower()), x.upper().min(y.upper()));
    ensure!(v.is_valid(), "inconsistent ODE gain enclosures");
    Ok(v)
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
        // A shared site can be almost irrelevant for this patient.
        // Shift by a fixed number as well, before adding log masses.
        let origin = x.midpoint().max(y.midpoint());
        let anchor = shared
            .iter()
            .copied()
            .max_by(|&j, &k| raw[j][i].midpoint().total_cmp(&raw[k][i].midpoint()));
        let mut gain = direct;
        for a in std::iter::once(None).chain(anchor.map(Some)) {
            if let (Some(next), Some(old)) = (
                new.centered(raw, i, a, origin),
                old.centered(raw, i, a, origin),
            ) {
                let v = next - old;
                if v.is_valid() {
                    gain = intersect(gain, v)?;
                }
            }
        }
        differences.push(gain);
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
        let value = law.centered(&raw, 0, Some(0), 0.).unwrap();
        assert!(value.lower() <= -2. && value.upper() >= 2.);
        let shared = law.centered(&raw, 0, Some(1), 0.).unwrap();
        assert!(shared.magnitude() < 1e-12);
        // Equal midpoints at different physical sites do not identify
        // the two unknown values, even with a common constant shift.
        let fixed = law.centered(&raw, 0, None, -7.).unwrap();
        let delta = fixed - fixed;
        assert!(delta.lower() <= -2. && delta.upper() >= 2.);
        assert!(intersect(I::point(1.), I::point(2.)).is_err());
        assert!(intersect(I::new(1., 0.), I::point(1.)).is_err());
    }

    #[test]
    fn cached_gain_resolves_a_mass_change_below_one_ulp() -> Result<()> {
        use crate::model::ParameterSpace;
        let sites = |x: &[f64]| {
            Theta::from_parts(
                faer::Mat::from_fn(x.len(), 1, |i, _| x[i]),
                ParameterSpace::bounded().add("u", 0., 1.),
            )
        };
        let a = sites(&[0., 1.])?;
        let b = sites(&[1., 0., 0.])?;
        let column = |ll: &'static [f64], weight| verify::Column {
            ll,
            error: &[1.],
            weight,
        };
        let old = [column(&[-5e15], 38.), column(&[-2e16], 62.)];
        let new = [
            column(&[-2e16], 3.),
            column(&[-5e15], 1.),
            column(&[-5e15], 1.),
        ];
        // The dominant site carries 38% before and 40% after the move.
        let expected = (0.40_f64 / 0.38).ln();
        let x = (&a, old.as_slice());
        let y = (&b, new.as_slice());
        for (pair, target) in [([x, y], expected), ([y, x], -expected)] {
            let (lo, hi) = gain_from_cache(pair)?;
            assert!(lo <= target && target <= hi && hi - lo < 1e-12);
        }
        Ok(())
    }
}
