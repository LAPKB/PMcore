use crate::observation::ObservationModels;
use std::path::Path;

use pharmsol::Equation;
use serde::Serialize;

#[cfg(feature = "cnpo")]
use crate::algorithms::nonparametric::cnpo::{OdeFit, OdeFitWork, Report};
use crate::algorithms::{Status, StopReason};
use crate::estimation::nonparametric::{
    CycleLog, NPPredictions, Posterior, PredictionGrid, Psi, Theta, Weights,
};

use crate::observation::AssayErrorModels;
use pharmsol::Data;

/// Fitted population and diagnostics for a nonparametric estimate.
///
/// Enable the `cnpo` feature for optional likelihood certification on
/// supported models with fixed assay errors, including NPAG and NPOD fits.
#[cfg_attr(
    feature = "cnpo",
    doc = "Use [Self::pool] to combine completed CNPO fits and [Self::certify] to bound the remaining gain."
)]
#[derive(Debug)]
pub struct NonParametricResult<E: Equation> {
    equation: E,
    data: Data,
    error_models: ObservationModels,
    prior: Theta,
    theta: Theta,
    psi: Psi,
    weights: Weights,
    objf: f64,
    cycles: usize,
    status: Status,
    cyclelog: CycleLog,
    #[cfg(feature = "cnpo")]
    cnpo: Option<Report>,
}

impl<E: Equation> NonParametricResult<E> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        equation: E,
        data: Data,
        error_models: impl Into<ObservationModels>,
        prior: Theta,
        theta: Theta,
        psi: Psi,
        weights: Weights,
        objf: f64,
        cycles: usize,
        status: Status,
        cyclelog: CycleLog,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            equation,
            data,
            error_models: error_models.into(),
            prior,
            theta,
            psi,
            weights,
            objf,
            cycles,
            status,
            cyclelog,
            #[cfg(feature = "cnpo")]
            cnpo: None,
        })
    }

    /// Search work for either CNPO evaluator. Other algorithms return `None`.
    #[cfg(feature = "cnpo")]
    pub fn cnpo_work(&self) -> Option<&OdeFitWork> {
        Some(match self.cnpo.as_ref()? {
            Report::Regional(fit) => fit.work(),
            Report::Numerical(work) => work,
        })
    }

    /// Directed score and evidence for the returned population. A native
    /// numerical fit has [Self::cnpo_work] but no directed evidence.
    #[cfg(feature = "cnpo")]
    pub fn cnpo(&self) -> Option<&OdeFit> {
        match self.cnpo.as_ref()? {
            Report::Regional(fit) => Some(fit),
            Report::Numerical(_) => None,
        }
    }

    #[cfg(feature = "cnpo")]
    pub(crate) fn with_cnpo(mut self, report: Report) -> Self {
        self.cnpo = Some(report);
        self
    }

    /// Number of completed cycles.
    pub fn cycles(&self) -> usize {
        self.cycles
    }

    /// The objective function, -2 × log-likelihood (`neg2ll` in `cycles.csv`).
    pub fn objf(&self) -> f64 {
        self.objf
    }

    pub fn converged(&self) -> bool {
        self.status.converged()
    }

    /// Why the fit stopped, or `None` if the result was taken from a fit that was still running
    /// (see [`FitController::into_result`](crate::algorithms::nonparametric::FitController::into_result)).
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.status.stop_reason()
    }

    /// The optimized support points.
    pub fn theta(&self) -> &Theta {
        &self.theta
    }

    /// The prior distribution ([`Theta`]) that seeded the algorithm.
    ///
    /// This is the initial set of support points, as opposed to the optimized
    /// solution returned by [`theta`](Self::theta).
    pub fn prior(&self) -> &Theta {
        &self.prior
    }

    pub fn data(&self) -> &Data {
        &self.data
    }

    pub fn equation(&self) -> &E {
        &self.equation
    }

    pub fn cycle_log(&self) -> &CycleLog {
        &self.cyclelog
    }

    /// Chain this result into a new fit with a different algorithm.
    ///
    /// Uses the optimized theta as the prior for the new run. Keeps the same
    /// equation, data, and error models. Consumes `self`.
    ///
    /// The number of cycles, cycle log, stop reason and prior of the new result describe only
    /// the new fit.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let result = problem
    ///     .fit_with(NPAG::new().max_cycles(100))?
    ///     .chain(NPOD::new().max_cycles(50))?;
    /// ```
    pub fn chain<A>(self, algorithm: A) -> anyhow::Result<NonParametricResult<E>>
    where
        A: crate::algorithms::Algorithm<
            E,
            crate::estimation::NonParametric,
            Output = NonParametricResult<E>,
        >,
        E: crate::model::EquationMetadataSource,
    {
        crate::estimation::EstimationProblem::nonparametric(
            self.equation,
            self.data,
            self.theta,
            self.error_models,
        )?
        .fit_with(algorithm)
    }

    pub fn psi(&self) -> &Psi {
        &self.psi
    }

    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// All fitted and prediction-only output declarations with their current coefficients.
    pub fn observation_models(&self) -> &ObservationModels {
        &self.error_models
    }

    /// Legacy assay entries only. Use [Self::observation_models] for all outputs.
    pub fn error_models(&self) -> &AssayErrorModels {
        self.observation_models().assays()
    }

    /// Compute the posterior probabilities on demand from [`Psi`] and the
    /// [`Weights`]. This is a cheap matrix operation and is intentionally not
    /// cached on the result.
    pub fn posterior(&self) -> anyhow::Result<Posterior> {
        Posterior::calculate(&self.psi, &self.weights)
    }

    /// Compute predictions on demand. Nothing is cached on the result; callers
    /// that need the predictions repeatedly should hold on to the returned
    /// value themselves.
    pub fn predictions(&self, grid: PredictionGrid) -> anyhow::Result<NPPredictions> {
        let posterior = self.posterior()?;
        self.predictions_with(&posterior, grid)
    }

    /// Like [`predictions`](Self::predictions), but reuses an already-computed
    /// [`Posterior`] instead of recomputing it.
    fn predictions_with(
        &self,
        posterior: &Posterior,
        grid: PredictionGrid,
    ) -> anyhow::Result<NPPredictions> {
        NPPredictions::calculate(
            &self.equation,
            &self.data,
            &self.theta,
            &self.weights,
            posterior,
            &self.error_models,
            grid,
        )
    }

    pub fn write_theta(&self, path: &Path) -> anyhow::Result<()> {
        use anyhow::bail;
        use csv::WriterBuilder;

        tracing::debug!("Writing population parameter distribution...");

        let w: Vec<f64> = self.weights.to_vec();
        if w.len() != self.theta.matrix().nrows() {
            bail!(
                "Number of weights ({}) and number of support points ({}) do not match.",
                w.len(),
                self.theta.matrix().nrows()
            );
        }

        crate::estimation::nonparametric::create_parent_dir(path)?;
        let file = std::fs::File::create(path)?;
        let mut writer = WriterBuilder::new().has_headers(true).from_writer(file);

        let mut theta_header = self.theta.param_names().clone();
        theta_header.push("prob".to_string());
        writer.write_record(&theta_header)?;

        for (theta_row, &w_val) in self.theta.matrix().row_iter().zip(w.iter()) {
            let mut row: Vec<String> = theta_row.iter().map(|&val| val.to_string()).collect();
            row.push(w_val.to_string());
            writer.write_record(&row)?;
        }
        writer.flush()?;
        Ok(())
    }

    pub fn write_posterior(&self, path: &Path) -> anyhow::Result<()> {
        let posterior = self.posterior()?;
        self.write_posterior_with(path, &posterior)
    }

    fn write_posterior_with(&self, path: &Path, posterior: &Posterior) -> anyhow::Result<()> {
        use csv::WriterBuilder;

        tracing::debug!("Writing posterior parameter probabilities...");

        crate::estimation::nonparametric::create_parent_dir(path)?;
        let file = std::fs::File::create(path)?;
        let mut writer = WriterBuilder::new().has_headers(true).from_writer(file);

        writer.write_field("id")?;
        writer.write_field("point")?;
        self.theta.param_names().iter().for_each(|name| {
            writer.write_field(name).unwrap();
        });
        writer.write_field("prob")?;
        writer.write_record(None::<&[u8]>)?;

        let subjects = self.data.subjects();
        posterior
            .matrix()
            .row_iter()
            .enumerate()
            .for_each(|(i, row)| {
                let subject = subjects.get(i).unwrap();
                let id = subject.id();

                row.iter().enumerate().for_each(|(spp, prob)| {
                    writer.write_field(id.clone()).unwrap();
                    writer.write_field(spp.to_string()).unwrap();

                    self.theta.matrix().row(spp).iter().for_each(|val| {
                        writer.write_field(val.to_string()).unwrap();
                    });

                    writer.write_field(prob.to_string()).unwrap();
                    writer.write_record(None::<&[u8]>).unwrap();
                });
            });

        writer.flush()?;
        Ok(())
    }

    pub fn write_covariates(&self, path: &Path) -> anyhow::Result<()> {
        use csv::WriterBuilder;
        use pharmsol::Event;

        tracing::debug!("Writing covariates...");
        crate::estimation::nonparametric::create_parent_dir(path)?;
        let file = std::fs::File::create(path)?;
        let mut writer = WriterBuilder::new().has_headers(true).from_writer(file);

        let mut covariate_names = std::collections::HashSet::new();
        for subject in self.data.subjects() {
            for occasion in subject.occasions() {
                let covmap = occasion.covariates().covariates();
                for cov_name in covmap.keys() {
                    covariate_names.insert(cov_name.clone());
                }
            }
        }
        let mut covariate_names: Vec<String> = covariate_names.into_iter().collect();
        covariate_names.sort();

        let mut headers = vec!["id", "time", "block"];
        headers.extend(covariate_names.iter().map(|s| s.as_str()));
        writer.write_record(&headers)?;

        for subject in self.data.subjects() {
            for occasion in subject.occasions() {
                let covmap = occasion.covariates().covariates();

                for event in occasion.iter() {
                    let time = match event {
                        Event::Bolus(bolus) => bolus.time(),
                        Event::Infusion(infusion) => infusion.time(),
                        Event::Observation(observation) => observation.time(),
                    };

                    let mut row: Vec<String> = Vec::new();
                    row.push(subject.id().clone());
                    row.push(time.to_string());
                    row.push(occasion.index().to_string());

                    for cov_name in &covariate_names {
                        if let Some(cov) = covmap.get(cov_name) {
                            if let Ok(value) = cov.interpolate(time) {
                                row.push(value.to_string());
                            } else {
                                row.push(String::new());
                            }
                        } else {
                            row.push(String::new());
                        }
                    }

                    writer.write_record(&row)?;
                }
            }
        }

        writer.flush()?;
        Ok(())
    }

    /// Write the cycle log to a CSV file readable by Pmetrics.
    pub fn write_cycles(&self, path: &Path) -> anyhow::Result<()> {
        self.cyclelog.write(path)
    }

    /// Compute and write the population and posterior predictions to a CSV file
    /// readable by Pmetrics.
    ///
    /// `grid` sets the prediction times; see [`PredictionGrid`].
    pub fn write_predictions(&self, path: &Path, grid: PredictionGrid) -> anyhow::Result<()> {
        let predictions = self.predictions(grid)?;
        predictions.write(path)
    }

    /// Serialize the complete result to a single JSON file.
    ///
    /// This includes the data, error models, prior, optimized support points,
    /// likelihoods, weights, objective function, status, cycle log, posterior
    /// probabilities, and predictions. `grid` sets the prediction times; see
    /// [`PredictionGrid`].
    pub fn write_json(&self, path: &Path, grid: PredictionGrid) -> anyhow::Result<()> {
        let posterior = self.posterior()?;
        let predictions = self.predictions_with(&posterior, grid)?;
        self.write_json_with(path, &posterior, &predictions)
    }

    fn write_json_with(
        &self,
        path: &Path,
        posterior: &Posterior,
        predictions: &NPPredictions,
    ) -> anyhow::Result<()> {
        tracing::debug!("Writing result as JSON...");

        crate::estimation::nonparametric::create_parent_dir(path)?;

        let view = NonParametricResultJson {
            data: &self.data,
            error_models: &self.error_models,
            prior: &self.prior,
            theta: &self.theta,
            psi: &self.psi,
            weights: &self.weights,
            objf: self.objf,
            cycles: self.cycles,
            status: &self.status,
            cyclelog: &self.cyclelog,
            posterior,
            predictions,
        };

        let file = std::fs::File::create(path)?;
        serde_json::to_writer_pretty(file, &view)?;
        Ok(())
    }

    /// Write the full set of result artifacts to `directory`.
    ///
    /// The directory is created if it does not exist, and the following files
    /// are produced (matching the names expected by Pmetrics):
    /// - `theta.csv` — optimized support points with weights
    /// - `posterior.csv` — per-subject posterior probabilities
    /// - `pred.csv` — population and posterior predictions
    /// - `covs.csv` — interpolated covariates
    /// - `cycles.csv` — cycle log
    ///
    /// Use [`write_json`](Self::write_json) to explicitly write the complete result.
    /// `grid` sets the prediction times; see [`PredictionGrid`].
    ///
    /// The predictions are written last. If they fail, for example because `grid` is invalid,
    /// this returns the error, but the other files are written and there is no `pred.csv`.
    pub fn write_outputs(
        &self,
        directory: impl AsRef<Path>,
        grid: PredictionGrid,
    ) -> anyhow::Result<()> {
        let dir = directory.as_ref();
        std::fs::create_dir_all(dir)?;

        // If the predictions fail, don't leave those of an earlier run next to the new files.
        let pred_path = dir.join("pred.csv");
        if pred_path.exists() {
            std::fs::remove_file(&pred_path)?;
        }

        let posterior = self.posterior()?;
        self.write_theta(&dir.join("theta.csv"))?;
        self.write_posterior_with(&dir.join("posterior.csv"), &posterior)?;
        self.write_covariates(&dir.join("covs.csv"))?;
        self.write_cycles(&dir.join("cycles.csv"))?;

        // Last, so that an invalid `grid` or a failed simulation doesn't cost the other files.
        let predictions = self.predictions_with(&posterior, grid)?;
        predictions.write(&pred_path)?;

        tracing::info!("Results written to {}", dir.display());
        Ok(())
    }
}

/// A borrowed, serializable view over [`NonParametricResult`] used to emit a
/// single JSON document. The equation is intentionally omitted because it is
/// generic and not necessarily serializable.
#[derive(Serialize)]
struct NonParametricResultJson<'a> {
    data: &'a Data,
    #[serde(serialize_with = "ObservationModels::serialize_fit")]
    error_models: &'a ObservationModels,
    prior: &'a Theta,
    theta: &'a Theta,
    psi: &'a Psi,
    weights: &'a Weights,
    objf: f64,
    cycles: usize,
    status: &'a Status,
    cyclelog: &'a CycleLog,
    posterior: &'a Posterior,
    predictions: &'a NPPredictions,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::nonparametric::{NPAG, NPOD};
    use crate::estimation::EstimationProblem;
    use crate::model::ParameterSpace;
    use crate::observation::{AssayErrorModel, AssayErrorModels};
    use pharmsol::equation::metadata;
    use pharmsol::{ErrorPoly, SubjectBuilderExt};

    fn minimal_ode() -> pharmsol::ODE {
        pharmsol::equation::ODE::new(
            |x, p, _t, dx, b, _rateiv, _cov| {
                let ke = p[0];
                dx[0] = -ke * x[0] + b[0];
            },
            |_p, _t, _cov| pharmsol::lag! {},
            |_p, _t, _cov| pharmsol::fa! {},
            |_p, _t, _cov, _x| {},
            |x, p, _t, _cov, y| {
                let v = p[1];
                y[0] = x[0] / v;
            },
        )
        .with_nstates(1)
        .with_ndrugs(1)
        .with_nout(1)
        .with_metadata(
            metadata::new("chain_test")
                .parameters(["ke", "v"])
                .states(["central"])
                .outputs(["cp"])
                .route(pharmsol::equation::Route::bolus("iv").to_state("central")),
        )
        .expect("metadata should validate")
    }

    fn minimal_data() -> pharmsol::Data {
        let subject = pharmsol::Subject::builder("1")
            .bolus(0.0, 100.0, "iv")
            .observation(1.0, 10.0, "cp")
            .observation(2.0, 8.0, "cp")
            .build();
        pharmsol::Data::new(vec![subject])
    }

    #[test]
    fn chain_npag_to_npod_preserves_support_points() {
        let ode = minimal_ode();
        let data = minimal_data();
        let params = ParameterSpace::bounded()
            .add("ke", 0.001, 3.0)
            .add("v", 25.0, 250.0);
        let prior = Theta::sobol_default(&params).unwrap();
        let err = AssayErrorModels::new()
            .add(
                "cp",
                AssayErrorModel::additive(ErrorPoly::new(0.0, 0.5, 0.0, 0.0), 0.0),
            )
            .unwrap();

        let r1 = EstimationProblem::nonparametric(ode, data, prior, err)
            .unwrap()
            .fit_with(NPAG::new().max_cycles(2))
            .unwrap();

        let n_spp = r1.theta().nspp();
        assert!(n_spp > 0, "NPAG should produce support points");

        // Chain into NPOD — should complete without error
        let r2 = r1.chain(NPOD::new().max_cycles(1)).unwrap();

        assert!(r2.theta().nspp() > 0);
        assert_eq!(r2.data().subjects().len(), 1);
        assert_eq!(r2.cycles(), 1);
    }

    #[test]
    fn chain_npag_to_npag_maintains_or_improves_objf() {
        let ode = minimal_ode();
        let data = minimal_data();
        let params = ParameterSpace::bounded()
            .add("ke", 0.001, 3.0)
            .add("v", 25.0, 250.0);
        let prior = Theta::sobol_with_seed(&params, 5, 42).unwrap();
        let err = AssayErrorModels::new()
            .add(
                "cp",
                AssayErrorModel::additive(ErrorPoly::new(0.0, 0.5, 0.0, 0.0), 0.0),
            )
            .unwrap();

        let r1 = EstimationProblem::nonparametric(ode, data, prior, err)
            .unwrap()
            .fit_with(NPAG::new().max_cycles(5))
            .unwrap();

        let objf1 = r1.objf();

        // Chain into another NPAG run
        let r2 = r1.chain(NPAG::new().max_cycles(3)).unwrap();

        // Second run should not regress significantly
        assert!(
            r2.objf() <= objf1 + 0.5,
            "OBJF regressed: {} -> {}",
            objf1,
            r2.objf()
        );
    }

    #[test]
    fn chain_npag_to_npod_with_unconverged_result() {
        let ode = minimal_ode();
        let data = minimal_data();
        let params = ParameterSpace::bounded()
            .add("ke", 0.001, 3.0)
            .add("v", 25.0, 250.0);
        let prior = Theta::sobol_with_seed(&params, 5, 42).unwrap();
        let err = AssayErrorModels::new()
            .add(
                "cp",
                AssayErrorModel::additive(ErrorPoly::new(0.0, 0.5, 0.0, 0.0), 0.0),
            )
            .unwrap();

        // Run only 1 cycle — will be unconverged
        let r1 = EstimationProblem::nonparametric(ode, data, prior, err)
            .unwrap()
            .fit_with(NPAG::new().max_cycles(1))
            .unwrap();

        // Chaining from unconverged should still work
        let r2 = r1.chain(NPOD::new().max_cycles(1));
        assert!(
            r2.is_ok(),
            "Chaining from unconverged result should succeed"
        );
    }

    #[test]
    fn predictions_include_assay_variance_at_each_prediction() {
        use pharmsol::Censor;

        let ode = minimal_ode();
        // The second observation carries its own error polynomial
        let data = pharmsol::Data::new(vec![pharmsol::Subject::builder("1")
            .bolus(0.0, 100.0, "iv")
            .observation(1.0, 10.0, "cp")
            .observation_with_error(
                2.0,
                8.0,
                "cp",
                ErrorPoly::new(1.0, 0.0, 0.0, 0.0),
                Censor::None,
            )
            .build()]);
        let params = ParameterSpace::bounded()
            .add("ke", 0.001, 3.0)
            .add("v", 25.0, 250.0);
        let prior = Theta::sobol_with_seed(&params, 20, 42).unwrap();
        let err = AssayErrorModels::new()
            .add(
                "cp",
                AssayErrorModel::additive(ErrorPoly::new(0.0, 0.5, 0.0, 0.0), 0.0),
            )
            .unwrap();

        let result = EstimationProblem::nonparametric(ode, data, prior, err)
            .unwrap()
            .fit_with(NPAG::new().max_cycles(3))
            .unwrap();

        let predictions = result.predictions(PredictionGrid::new()).unwrap();
        let rows = predictions.predictions();
        assert_eq!(rows.len(), 2);

        let close = |a: Option<f64>, b: f64| {
            let a = a.expect("variance should be computed");
            (a - b).abs() <= 1e-12 * b.max(1.0)
        };

        // First observation: the output's default error polynomial, evaluated
        // at each summary prediction
        let em = result.error_models();
        let r = &rows[0];
        assert!(close(
            r.pop_mean_var(),
            em.variance_from_value("cp", r.pop_mean()).unwrap()
        ));
        assert!(close(
            r.pop_median_var(),
            em.variance_from_value("cp", r.pop_median()).unwrap()
        ));
        assert!(close(
            r.post_mean_var(),
            em.variance_from_value("cp", r.post_mean()).unwrap()
        ));
        assert!(close(
            r.post_median_var(),
            em.variance_from_value("cp", r.post_median()).unwrap()
        ));
        assert!((r.post_mean_sd().unwrap() - r.post_mean_var().unwrap().sqrt()).abs() <= 1e-12);

        // Second observation: the observation's own polynomial (c0 = 1) is used,
        // so sigma^2 = 1 + lambda^2 regardless of the prediction
        let lambda = em.factor("cp").unwrap();
        let expected = 1.0 + lambda.powi(2);
        let r = &rows[1];
        assert!(close(r.pop_mean_var(), expected));
        assert!(close(r.pop_median_var(), expected));
        assert!(close(r.post_mean_var(), expected));
        assert!(close(r.post_median_var(), expected));

        // The new columns are written to pred.csv
        let dir = std::env::temp_dir().join(format!("pmcore_pred_var_{}", std::process::id()));
        let path = dir.join("pred.csv");
        predictions.write(&path).unwrap();
        let header = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .next()
            .unwrap()
            .to_string();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(
            header,
            "id,time,outeq,block,obs,cens,pop_mean,pop_median,post_mean,post_median,\
             pop_mean_var,pop_median_var,post_mean_var,post_median_var"
        );
    }
}

#[cfg(test)]
mod prediction_grid_tests {
    use crate::algorithms::nonparametric::testing::problem;
    use crate::prelude::*;

    #[test]
    fn prediction_grid_adds_times_at_an_interval_up_to_tad_after_the_last_dose(
    ) -> anyhow::Result<()> {
        let result = problem()?.fit_with(NPAG::new().progress(false).max_cycles(3))?;
        let times = |grid: PredictionGrid| -> anyhow::Result<Vec<f64>> {
            Ok(result
                .predictions(grid)?
                .predictions()
                .iter()
                .map(|row| row.time())
                .collect())
        };

        // The fixture's subject has a dose at 0 and observations at 1 and 2.
        assert_eq!(times(PredictionGrid::new())?, [1.0, 2.0]);
        // Without `tad`, the grid ends at the last dose.
        assert_eq!(times(PredictionGrid::every(0.5))?, [0.0, 1.0, 2.0]);
        let grid = times(PredictionGrid::every(0.5).tad(12.0))?;
        let expected: Vec<f64> = (0..=24).map(|i| i as f64 * 0.5).collect();
        assert_eq!(grid, expected);
        // `tad` only adds times: the observation at 2 stays although it is past the grid.
        assert_eq!(
            times(PredictionGrid::every(0.5).tad(0.5))?,
            [0.0, 0.5, 1.0, 2.0]
        );
        Ok(())
    }

    #[test]
    fn an_invalid_prediction_grid_is_an_error_and_costs_no_other_output() -> anyhow::Result<()> {
        let result = problem()?.fit_with(NPAG::new().progress(false).max_cycles(1))?;
        for grid in [
            PredictionGrid::new().tad(12.0),
            PredictionGrid::every(0.0),
            PredictionGrid::every(-0.5),
            PredictionGrid::every(1e-9),
            PredictionGrid::every(f64::NAN),
            PredictionGrid::every(f64::INFINITY),
            PredictionGrid::every(0.5).tad(-1.0),
            PredictionGrid::every(0.5).tad(f64::NAN),
        ] {
            assert!(result.predictions(grid).is_err(), "{grid:?}");
        }

        let dir = std::env::temp_dir().join(format!("pmcore-bad-grid-{}", std::process::id()));
        result.write_outputs(&dir, PredictionGrid::new())?;
        assert!(dir.join("pred.csv").exists());
        let written = result.write_outputs(&dir, PredictionGrid::new().tad(12.0));
        let stale_predictions = dir.join("pred.csv").exists();
        let theta_exists = dir.join("theta.csv").exists();
        let cycles_exist = dir.join("cycles.csv").exists();
        std::fs::remove_dir_all(&dir)?;
        assert!(written.is_err());
        assert!(theta_exists && cycles_exist);
        assert!(
            !stale_predictions,
            "predictions of the earlier run are gone"
        );
        Ok(())
    }
}
