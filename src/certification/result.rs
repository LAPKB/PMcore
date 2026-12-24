use super::{OdeBound, OdeOptions};
use crate::estimation::nonparametric::{NonParametricResult, Theta};
use crate::observation::ObservationModels;
use crate::regions::{Integration, RegionalModel};
use anyhow::{ensure, Context, Result};
use pharmsol::{Data, Equation};

/// Integration controls shared by estimation and independent verification.
pub fn default_integration() -> Integration {
    Integration {
        order: 10,
        remainder_target: 1e-10,
        ..Default::default()
    }
}

// A caller can mutate the matrix and its parameter metadata separately.
// Check both before using their indices in simulator or proposal code.
pub fn validate_grid(grid: &Theta, bounds: &[(f64, f64)]) -> Result<()> {
    ensure!(
        grid.nspp() > 0 && grid.matrix().ncols() == bounds.len(),
        "Expected a nonempty grid with one column per model parameter"
    );
    for row in grid.matrix().row_iter() {
        ensure!(
            row.iter()
                .zip(bounds)
                .all(|(x, (lo, hi))| x >= lo && x <= hi),
            "Support outside parameter bounds"
        );
    }
    Ok(())
}

pub fn inputs<E: Equation>(
    equation: &E,
    errors: &ObservationModels,
    prior: &Theta,
) -> Result<bool> {
    let errors = errors.require_assays()?;
    let meta = equation
        .metadata()
        .context("Likelihood bounds require equation metadata")?;
    let analytical = meta.kind() == pharmsol::ModelKind::Analytical;
    ensure!(
        meta.parameter_names() == prior.param_names(),
        "Likelihood bounds require prior parameters in equation order"
    );
    crate::observation::validate_output_labels(equation, errors.labels())?;
    ensure!(
        errors.iter().all(|(_, m)| !m.optimize()),
        "Likelihood bounds require fixed assay factors"
    );
    Ok(analytical)
}

// A certificate uses exactly the equation, domain and assay checked for estimation.
pub fn regional_model<E: Equation>(
    equation: &E,
    data: &Data,
    errors: &ObservationModels,
    prior: &Theta,
    integration: Integration,
) -> Result<(RegionalModel, bool)> {
    let analytical = inputs(equation, errors, prior)?;
    let model = RegionalModel::from_equation(equation, data, errors.require_assays()?, integration)
        .map_err(|error| {
            if equation.regional_source().is_none() {
                anyhow::Error::from(error)
                    .context("Likelihood bounds need a supported ode!, analytical! or DSL equation")
            } else {
                error.into()
            }
        })?;
    Ok((model, analytical))
}

impl<E: Equation> NonParametricResult<E> {
    /// Bound the possible gain in total log likelihood for this fixed population.
    ///
    /// The reported gap is an upper bound. Only `is_certified()` means
    /// that the gap is at most 0.001. An incomplete check is a normal result.
    /// This optional calculation never changes the estimate or its stop status.
    /// It requires a supported deterministic equation with source and fixed
    /// assay factors. The likelihood interval is for the verified model
    /// source. It may differ from a different solver's numerical estimate.
    ///
    /// Reuse an existing bound if it meets the target. Otherwise
    /// try automatic verification and return the stronger of the two bounds.
    /// The witness and work describe the selected proof. For an independent
    /// check with a fresh budget, use [Self::certify_with].
    ///
    /// ```no_run
    /// use pmcore::prelude::*;
    /// # fn run(problem: EstimationProblem<ODE, NonParametric>) -> Result<()> {
    /// let fit = problem.fit_with(NPAG::new())?;
    /// let proof = fit.certify()?;
    /// println!("Verified LL interval {:?}", proof.likelihood_interval);
    /// println!("Certified? {}", proof.is_certified());
    /// # Ok(()) }
    /// ```
    pub fn certify(&self) -> Result<OdeBound> {
        let options = OdeOptions::default();
        let prior = self.evidence().map(|(bound, _, _)| bound);
        if let Some(b) = prior.filter(|b| b.gap_upper.is_some_and(|g| g <= options.tolerance)) {
            return Ok(b.at_tolerance(options.tolerance));
        }
        let fresh = self.certify_with(options)?;
        if let Some(b) = prior.filter(|b| {
            b.global_upper
                .is_some_and(|u| fresh.global_upper.is_none_or(|v| u < v))
        }) {
            return Ok(b.at_tolerance(options.tolerance));
        }
        Ok(fresh)
    }

    /// Check the same population under a separate tolerance and work budget.
    ///
    /// Runs a fresh calculation. Keep any earlier bound, since this one
    /// need not be tighter. Other estimators are scored on the same fixed
    /// domain and assay using the regional solver. Compare against the
    /// returned likelihood interval when numerical solvers differ.
    pub fn certify_with(&self, options: OdeOptions) -> Result<OdeBound> {
        options.check()?;
        let model = self.verification_model()?;
        let evidence = self.evidence();
        if let Some((_, _, fingerprint)) = evidence {
            ensure!(
                fingerprint == model.replay_fingerprint(),
                "the fitted model or integration controls changed"
            );
        }
        let proof = super::certify_ode(&model, self.theta(), self.weights(), options)?;
        if let Some((prior, _, _)) = evidence {
            let (lo, hi) = prior.likelihood_interval;
            let (a, b) = proof.likelihood_interval;
            ensure!(
                [a.to_bits(), b.to_bits()] == [lo.to_bits(), hi.to_bits()],
                "saved ODE likelihood differs from fresh verification"
            );
        }
        Ok(proof)
    }

    fn evidence(&self) -> Option<(&OdeBound, Integration, [u8; 32])> {
        #[cfg(feature = "experimental")]
        if let Some(report) = &self.report {
            return report.evidence();
        }
        None
    }

    fn verification_model(&self) -> Result<RegionalModel> {
        ensure!(
            self.theta().parameters() == self.prior().parameters(),
            "estimation changed the parameter domain"
        );
        let integration = self
            .evidence()
            .map_or_else(default_integration, |(_, control, _)| control);
        let (model, _) = regional_model(
            self.equation(),
            self.data(),
            self.observation_models(),
            self.prior(),
            integration,
        )?;
        Ok(model)
    }
}
