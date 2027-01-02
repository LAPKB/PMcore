//! Weight correction and subject log marginals shared by fitting and the
//! choice of a reference vector for a fixed population.
use super::{
    kernel::{log_sum, Atom, LogMarginal},
    weights,
};
use crate::estimation::nonparametric::{Psi, Weights};
use anyhow::{ensure, Result};

pub const WEIGHT_TOLERANCE: f64 = 1e-8;

// Costly re-evaluation is needed only if rounding on a row or on the
// total can swallow our 1e-10 move threshold. The test governs ranking,
// never the accuracy of a certificate.
pub const MOVE: f64 = 1e-10;

pub fn needs_center(total: f64, mut marginals: impl Iterator<Item = f64>) -> bool {
    total.abs() * f64::EPSILON >= MOVE || marginals.any(|x| x.abs() * f64::EPSILON >= MOVE)
}

// An expansion of nonoverlapping residuals. After ordering the operands
// by magnitude, FastTwoSum retains the rounding residual of x + y. The
// order of inputs is therefore immaterial to cancellation of large terms.
// Reject overflow. This is still only a sum of the numerical input scores.
pub fn compensated(terms: impl Iterator<Item = f64>) -> f64 {
    let mut parts = Vec::<f64>::with_capacity(4);
    for mut x in terms {
        let mut next = 0;
        for i in 0..parts.len() {
            let mut y = parts[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            if !hi.is_finite() {
                return f64::NAN;
            }
            let lo = y - (hi - x);
            if lo != 0. {
                parts[next] = lo;
                next += 1;
            }
            x = hi;
        }
        parts.truncate(next);
        if x != 0. {
            parts.push(x);
        }
    }
    parts.into_iter().sum()
}

/// Recompute the marginals after normalizing the occupied masses.
pub fn marginal_logs(
    atoms: &[Atom],
    weights: &mut Weights,
) -> Result<(Vec<LogMarginal>, bool, f64)> {
    ensure!(
        !atoms.is_empty()
            && atoms.len() == weights.len()
            && weights.iter().all(|w| w.is_finite() && w > 0.),
        "invalid mixture"
    );
    weights.normalize();
    ensure!(
        weights.iter().all(|w| w.is_finite() && w > 0.),
        "mixture weight vanished during normalization"
    );
    let log_w: Vec<_> = weights.iter().map(f64::ln).collect();
    let mut q: Vec<_> = (0..atoms[0].ll.len())
        .map(|i| LogMarginal::plain(log_sum(atoms.iter().zip(&log_w).map(|(a, w)| a.ll[i] + w))))
        .collect();
    let mut ll = q.iter().map(|v| v.rounded()).sum::<f64>();
    let centered = needs_center(ll, q.iter().map(|v| v.rounded()));
    if centered {
        let norm = log_sum(log_w.iter().copied());
        for (i, v) in q.iter_mut().enumerate() {
            let a = atoms
                .iter()
                .map(|t| t.ll[i])
                .fold(f64::NEG_INFINITY, f64::max);
            let b = log_sum(atoms.iter().zip(&log_w).map(|(t, &l)| (t.ll[i] - a) + l)) - norm;
            *v = LogMarginal::centered(a, b);
        }
        ll = compensated(q.iter().flat_map(|v| v.difference(LogMarginal::plain(0.))));
    }
    ensure!(ll.is_finite(), "nonfinite mixture log likelihood");
    Ok((q, centered, ll))
}

pub fn table(atoms: &[Atom]) -> Result<Psi> {
    ensure!(!atoms.is_empty(), "no feasible supports");
    Psi::from_log_likelihoods(ndarray::Array2::from_shape_fn(
        (atoms[0].ll.len(), atoms.len()),
        |(i, j)| atoms[j].ll[i],
    ))
}

/// Optimize the masses on all supplied sites. Retain the occupied rows
/// in the same order in the support, the likelihood matrix and the weights.
pub fn reweight(
    mut atoms: Vec<Atom>,
    previous: &[Atom],
    masses: &Weights,
) -> Result<(Vec<Atom>, Psi, Weights)> {
    atoms.sort_by(Atom::compare);
    // Use the same identity as sorting and locating the starting masses.
    atoms.dedup_by(|a, b| a.compare(b).is_eq());
    let mut psi = table(&atoms)?;
    let mut warm = vec![0.; atoms.len()];
    for (prev, w) in previous.iter().zip(masses.iter()) {
        if let Ok(j) = atoms.binary_search_by(|a| a.compare(prev)) {
            // Multiple input rows may describe one distinct support.
            warm[j] += w;
        }
    }
    let solution = weights::solve(psi.matrix(), warm, WEIGHT_TOLERANCE)?;
    tracing::trace!(
        columns = atoms.len(),
        passes = solution.passes,
        gap = solution.gap,
        "weight correction"
    );
    // A relocation often retains every column. The solver already
    // returns masses in dictionary order, so no gather is needed.
    if solution.mass.iter().all(|&w| w > 0.) {
        return Ok((atoms, psi, Weights::from_vec(solution.mass)));
    }
    let mut keep = vec![];
    let mut mass = vec![];
    let mut sites = vec![];
    for (j, (atom, w)) in atoms.into_iter().zip(solution.mass).enumerate() {
        if w > 0. {
            keep.push(j);
            mass.push(w);
            sites.push(atom);
        }
    }
    psi.filter_column_indices(&keep);
    Ok((sites, psi, Weights::from_vec(mass)))
}

// Only a trial dual. Keep the original likelihood and masses unchanged.
pub(super) fn reference(atoms: Vec<Atom>) -> Result<Vec<f64>> {
    let (active, _, mut w) = reweight(atoms, &[], &Weights::default())?;
    let (q, _, _) = marginal_logs(&active, &mut w)?;
    Ok(q.into_iter().map(LogMarginal::rounded).collect())
}
