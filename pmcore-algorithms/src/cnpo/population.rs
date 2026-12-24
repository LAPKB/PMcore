//! Keep parameter rows, likelihood columns and normalized probabilities aligned.
use super::terminal_qr;
use anyhow::{ensure, Result};
use faer::Mat;
use pmcore::estimation::nonparametric::{Psi, Theta, Weights};
use pmcore::experimental::support::{self, compensated, Atom, LogMarginal, MOVE, WEIGHT_TOLERANCE};

/// One coherent view of the population exposed at a cycle boundary.
/// The matrix, weights and log likelihood must describe the same support.
pub(crate) struct CurrentFit<'a> {
    pub theta: &'a Theta,
    pub weights: &'a Weights,
    pub psi: &'a Psi,
    pub ll: f64,
}

impl<'a> From<&'a Population> for CurrentFit<'a> {
    fn from(pop: &'a Population) -> Self {
        Self {
            theta: &pop.theta,
            weights: &pop.weights,
            psi: &pop.psi,
            ll: pop.ll,
        }
    }
}

pub(super) struct Population {
    pub theta: Theta,
    pub psi: Psi,
    pub weights: Weights,
    pub atoms: Vec<Atom>,
    /// Subject log marginals on the original scale.
    pub q: Vec<LogMarginal>,
    pub(super) centered: bool,
    pub ll: f64,
}

impl Population {
    pub fn rounded_marginals(&self) -> Vec<f64> {
        self.q.iter().map(|q| q.rounded()).collect()
    }

    fn gain(&self, old: &Self) -> f64 {
        debug_assert_eq!(self.q.len(), old.q.len());
        compensated(
            self.q
                .iter()
                .zip(&old.q)
                .flat_map(|(new, prev)| new.difference(*prev)),
        )
    }

    pub(super) fn improves(&self, old: &Self) -> bool {
        self.better_by(old, MOVE)
    }

    pub(super) fn better_by(&self, old: &Self, margin: f64) -> bool {
        if self.centered || old.centered {
            let gain = self.gain(old);
            gain.is_finite() && gain > margin
        } else {
            self.ll > old.ll + margin
        }
    }

    pub(super) fn retains(&self, old: &Self) -> bool {
        if self.centered || old.centered {
            let gain = self.gain(old);
            gain.is_finite() && gain >= -WEIGHT_TOLERANCE
        } else {
            self.ll >= old.ll - WEIGHT_TOLERANCE
        }
    }

    pub fn empty(theta: Theta) -> Self {
        Self {
            theta,
            psi: Psi::new(),
            weights: Weights::default(),
            atoms: vec![],
            q: vec![],
            centered: false,
            ll: f64::NEG_INFINITY,
        }
    }

    pub(super) fn assemble(
        &self,
        atoms: Vec<Atom>,
        psi: Psi,
        mut weights: Weights,
    ) -> Result<Self> {
        let (q, centered, ll) = support::marginal_logs(&atoms, &mut weights)?;
        let points = Mat::from_fn(atoms.len(), atoms[0].point.len(), |i, j| atoms[i].point[j]);
        let theta = Theta::from_parts(points, self.theta.parameters().clone())?;
        Ok(Self {
            theta,
            psi,
            weights,
            atoms,
            q,
            centered,
            ll,
        })
    }

    pub fn correct(&self, atoms: Vec<Atom>) -> Result<Self> {
        let (sites, psi, weights) = support::reweight(atoms, &self.atoms, &self.weights)?;
        self.assemble(sites, psi, weights)
    }

    /// Try the relative cutoff only after convergence. Refit the restricted
    /// weights and require the previous log likelihood to numerical precision.
    pub fn pruned(&self) -> Result<Option<Self>> {
        let cutoff = self.weights.iter().fold(0., f64::max) / 1000.;
        if self.weights.iter().all(|w| w > cutoff) {
            return Ok(None);
        }
        let kept: Vec<_> = self
            .atoms
            .iter()
            .zip(self.weights.iter())
            .filter(|(_, w)| *w > cutoff)
            .map(|(a, _)| a.clone())
            .collect();
        let trial = self.correct(kept)?;
        Ok((trial.retains(self)).then_some(trial))
    }

    pub fn compressed(&self) -> Result<Option<Self>> {
        let (indices, w) = terminal_qr::reduce(self.q.len(), &self.weights.to_vec(), |i, j| {
            self.atoms[j].ll[i]
        })?;
        if indices.len() == self.atoms.len() {
            return Ok(None);
        }
        let atoms = indices.iter().map(|&j| self.atoms[j].clone()).collect();
        let psi = support::selected_columns(&self.psi, &indices);
        let reduced = self.assemble(atoms, psi, Weights::from_vec(w))?;
        ensure!(reduced.retains(self), "terminal QR replay failed");
        Ok(Some(reduced))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmcore::prelude::ParameterSpace;

    #[test]
    fn retaining_every_column_matches_gathering_the_same_active_law() -> Result<()> {
        let grid = Theta::from_parts(
            Mat::from_fn(2, 1, |i, _| i as f64),
            ParameterSpace::bounded().add("x", 0., 1.),
        )?;
        let empty = Population::empty(grid);
        let atom = |x, a, b| Atom {
            point: vec![x],
            ll: vec![a, b],
        };
        let mut sites = vec![atom(1., -1003., -5.), atom(0., -3., -1005.)];
        let full = empty.correct(sites.clone())?;
        // The extra column has no mass in either patient row.
        sites.push(atom(0.5, -1203., -1205.));
        let gathered = empty.correct(sites)?;
        assert_eq!(full.theta.matrix(), gathered.theta.matrix());
        assert_eq!(full.weights.to_vec(), vec![0.5, 0.5]);
        assert_eq!(full.weights.to_vec(), gathered.weights.to_vec());
        assert_eq!(support::row_log_scales(&full.psi), [-3., -5.]);
        assert_eq!(full.psi, gathered.psi);
        assert_eq!(full.ll.to_bits(), gathered.ll.to_bits());
        assert!(full.pruned()?.is_none());
        Ok(())
    }

    #[test]
    fn dominant_penalty_can_move_between_patients() -> Result<()> {
        let h = 2_f64.powi(51);
        let rounded = compensated([h - 3. / 32., 1. / 32. - h, 1. / 64.].into_iter());
        assert_eq!(rounded, 1. / 64.);
        let law = |ll: Vec<f64>| -> Result<Population> {
            let grid = Theta::from_parts(
                Mat::from_fn(1, 1, |_, _| 0.5),
                ParameterSpace::bounded().add("x", 0., 1.),
            )?;
            let atom = Atom {
                point: vec![0.5],
                ll,
            };
            let psi =
                support::from_log_likelihoods(ndarray::Array2::from_shape_fn((3, 1), |(i, _)| {
                    atom.ll[i]
                }))?;
            Population::empty(grid).assemble(vec![atom], psi, Weights::uniform(1))
        };
        // Rounding the differences before compensating would give +1/64.
        for (u, v) in [
            (vec![-h, -1. / 32., -1. / 64.], vec![-3. / 32., -h, 0.]),
            (vec![-1. / 64., -1. / 32., -h], vec![0., -h, -3. / 32.]),
        ] {
            let a = law(u)?;
            let b = law(v)?;
            assert_eq!(b.gain(&a), -3. / 64.);
            assert_eq!(a.gain(&b), 3. / 64.);
            assert!(!b.improves(&a) && a.improves(&b));
        }
        assert_eq!(
            compensated([1e150, 1e75, 1e-10, -1e150, -1e75].into_iter()),
            1e-10
        );
        assert!(compensated([f64::MAX, f64::MAX].into_iter()).is_nan());
        Ok(())
    }

    fn severe(mass: f64, flip: bool) -> Result<Population> {
        let grid = Theta::from_parts(
            Mat::from_fn(2, 1, |i, _| i as f64),
            ParameterSpace::bounded().add("x", 0., 1.),
        )?;
        let a = -2_073_691_316_889_942.0 - 0.75;
        let mut sites = vec![
            Atom {
                point: vec![0.],
                ll: vec![a, -2.],
            },
            Atom {
                point: vec![1.],
                ll: vec![a - 1000., -2.],
            },
        ];
        let mut weights = vec![mass, 1. - mass];
        if flip {
            sites.reverse();
            weights.reverse();
        }
        let psi =
            support::from_log_likelihoods(ndarray::Array2::from_shape_fn((2, 2), |(i, j)| {
                sites[j].ll[i]
            }))?;
        Population::empty(grid).assemble(sites, psi, Weights::from_vec(weights))
    }

    #[test]
    fn moves_below_one_ulp_of_the_total_survive_reordering() -> Result<()> {
        let old = severe(0.38, false)?;
        let new = severe(0.4, true)?;
        assert_eq!(old.ll, new.ll);
        let exact = (0.4_f64 / 0.38).ln();
        assert!((new.gain(&old) - exact).abs() < 2e-15);
        assert!(new.improves(&old) && !old.improves(&new));
        assert!(!old.retains(&new));
        assert!(!severe(0.380000000001, true)?.improves(&old));
        assert!(severe(0.37999999999, true)?.retains(&old));
        Ok(())
    }

    #[test]
    fn kernel_ratios_preserve_log_mass_even_when_the_denominator_rounds() -> Result<()> {
        let p = severe(0.4, false)?;
        let atom = &p.atoms[0];
        let exact = ((1. / 0.4_f64 + 1.) / 2.).ln();
        assert!((atom.price(&p.q) - exact).abs() < 1e-14);
        assert!((p.q[0].responsibility(atom.ll[0], 0.4_f64.ln()) - 1.).abs() < 1e-14);
        assert!((atom.profile(&p.q)[0] - 1. / 1.4).abs() < 1e-14);
        // Equal, very small conditional densities still share responsibility.
        let q = LogMarginal::centered(-1e30, 0.);
        assert!((q.responsibility(-1e30, 0.4_f64.ln()) - 0.4).abs() < 1e-14);
        Ok(())
    }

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
