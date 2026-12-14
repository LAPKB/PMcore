//! Keep parameter rows, likelihood columns and normalized probabilities aligned.
use super::{
    kernel::{log_sum, Atom},
    terminal_qr, weights,
};
use crate::estimation::nonparametric::{Psi, Theta, Weights};
use anyhow::{ensure, Result};
use faer::Mat;

pub(super) const WEIGHT_TOLERANCE: f64 = 1e-8;

pub(super) struct Population {
    pub theta: Theta,
    pub psi: Psi,
    pub weights: Weights,
    pub atoms: Vec<Atom>,
    /// Subject log marginals on the original scale.
    pub q: Vec<f64>,
    pub ll: f64,
}

impl Population {
    pub fn empty(theta: Theta) -> Self {
        Self {
            theta,
            psi: Psi::new(),
            weights: Weights::default(),
            atoms: vec![],
            q: vec![],
            ll: f64::NEG_INFINITY,
        }
    }

    pub(super) fn assemble(
        &self,
        atoms: Vec<Atom>,
        psi: Psi,
        mut weights: Weights,
    ) -> Result<Self> {
        ensure!(
            !atoms.is_empty()
                && atoms.len() == weights.len()
                && weights.iter().all(|w| w.is_finite() && w > 0.),
            "invalid NPBB population"
        );
        weights.normalize();
        ensure!(
            weights.iter().all(|w| w.is_finite() && w > 0.),
            "NPBB weight vanished during normalization"
        );
        let log_w: Vec<_> = weights.iter().map(f64::ln).collect();
        let q: Vec<_> = (0..atoms[0].ll.len())
            .map(|i| log_sum(atoms.iter().zip(&log_w).map(|(a, w)| a.ll[i] + w)))
            .collect();
        let ll = q.iter().sum::<f64>();
        ensure!(ll.is_finite(), "nonfinite NPBB log likelihood");
        let points = Mat::from_fn(atoms.len(), atoms[0].point.len(), |i, j| atoms[i].point[j]);
        let theta = Theta::from_parts(points, self.theta.parameters().clone())?;
        Ok(Self {
            theta,
            psi,
            weights,
            atoms,
            q,
            ll,
        })
    }

    /// Solve on the entire dictionary. Zero mass removes a location from
    /// the next local search. No occupied site is excluded by a price screen.
    pub fn correct(&self, mut atoms: Vec<Atom>) -> Result<Self> {
        atoms.sort_by(Atom::compare);
        atoms.dedup_by(|a, b| a.point == b.point);
        ensure!(!atoms.is_empty(), "no feasible supports");
        let mut psi = Psi::from_log_likelihoods(ndarray::Array2::from_shape_fn(
            (atoms[0].ll.len(), atoms.len()),
            |(i, j)| atoms[j].ll[i],
        ))?;
        let mut warm = vec![0.; atoms.len()];
        for (prev, w) in self.atoms.iter().zip(self.weights.iter()) {
            if let Ok(j) = atoms.binary_search_by(|a| a.compare(prev)) {
                // Multiple input rows may describe one distinct support.
                warm[j] += w;
            }
        }
        let solution = weights::solve(psi.matrix(), &warm, WEIGHT_TOLERANCE)?;
        tracing::trace!(
            columns = atoms.len(),
            passes = solution.passes,
            gap = solution.gap,
            "NPBB correction"
        );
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
        self.assemble(sites, psi, Weights::from_vec(mass))
    }

    /// Try the relative cutoff only after convergence. Refit the restricted
    /// weights and require the previous log likelihood to numerical precision.
    pub fn pruned(&self) -> Result<Option<Self>> {
        let cutoff = self.weights.iter().fold(0., f64::max) / 1000.;
        let kept: Vec<_> = self
            .atoms
            .iter()
            .zip(self.weights.iter())
            .filter(|(_, w)| *w > cutoff)
            .map(|(a, _)| a.clone())
            .collect();
        if kept.len() == self.atoms.len() {
            return Ok(None);
        }
        let trial = self.correct(kept)?;
        Ok((trial.ll >= self.ll - WEIGHT_TOLERANCE).then_some(trial))
    }

    pub fn compressed(&self) -> Result<Option<Self>> {
        let (indices, w) = terminal_qr::reduce(self.q.len(), &self.weights.to_vec(), |i, j| {
            self.atoms[j].ll[i]
        })?;
        if indices.len() == self.atoms.len() {
            return Ok(None);
        }
        let atoms = indices.iter().map(|&j| self.atoms[j].clone()).collect();
        let mut psi = self.psi.clone();
        psi.filter_column_indices(&indices);
        let reduced = self.assemble(atoms, psi, Weights::from_vec(w))?;
        ensure!(
            reduced.ll >= self.ll - WEIGHT_TOLERANCE,
            "terminal QR replay failed"
        );
        Ok(Some(reduced))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::ParameterSpace;

    #[test]
    fn a_tiny_weight_can_be_indispensable() -> Result<()> {
        let grid = Theta::from_parts(
            Mat::from_fn(2, 1, |i, _| i as f64),
            ParameterSpace::bounded().add("x", 0., 1.),
        )?;
        let mut pop = Population::empty(grid);
        // This intentionally nonoptimal incumbent puts very little mass on
        // the only plausible explanation for the second subject.
        pop.atoms = vec![
            Atom {
                point: vec![0.],
                ll: vec![0., -1000.],
            },
            Atom {
                point: vec![1.],
                ll: vec![-1000., 0.],
            },
        ];
        pop.weights = Weights::from_vec(vec![0.9999, 0.0001]);
        pop.ll = pop.weights.iter().map(f64::ln).sum::<f64>();
        assert!(pop.pruned()?.is_none());
        Ok(())
    }
}
