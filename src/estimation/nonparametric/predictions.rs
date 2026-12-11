use std::path::Path;

use anyhow::{bail, Result};
use pharmsol::{
    prelude::{data::AssayErrorModels, simulator::Prediction},
    Censor, Data, OutputLabel, Predictions as PredTrait,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    estimation::nonparametric::{theta::Theta, weights::Weights},
    estimation::nonparametric::{weighted_median, Posterior},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NPPredictionRow {
    id: String,
    time: f64,
    outeq: OutputLabel,
    block: usize,
    obs: Option<f64>,
    cens: Censor,
    pop_mean: f64,
    pop_median: f64,
    post_mean: f64,
    post_median: f64,
    /// Assay error variance at `pop_mean`.
    pop_mean_var: Option<f64>,
    /// Assay error variance at `pop_median`.
    pop_median_var: Option<f64>,
    /// Assay error variance at `post_mean`.
    post_mean_var: Option<f64>,
    /// Assay error variance at `post_median`.
    post_median_var: Option<f64>,
}

impl NPPredictionRow {
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn time(&self) -> f64 {
        self.time
    }
    pub fn outeq(&self) -> &OutputLabel {
        &self.outeq
    }
    pub fn block(&self) -> usize {
        self.block
    }
    pub fn obs(&self) -> Option<f64> {
        self.obs
    }
    pub fn pop_mean(&self) -> f64 {
        self.pop_mean
    }
    pub fn pop_median(&self) -> f64 {
        self.pop_median
    }
    pub fn post_mean(&self) -> f64 {
        self.post_mean
    }
    pub fn post_median(&self) -> f64 {
        self.post_median
    }
    /// Assay error variance evaluated at [`pop_mean`](Self::pop_mean).
    pub fn pop_mean_var(&self) -> Option<f64> {
        self.pop_mean_var
    }
    /// Assay error variance evaluated at [`pop_median`](Self::pop_median).
    pub fn pop_median_var(&self) -> Option<f64> {
        self.pop_median_var
    }
    /// Assay error variance evaluated at [`post_mean`](Self::post_mean).
    pub fn post_mean_var(&self) -> Option<f64> {
        self.post_mean_var
    }
    /// Assay error variance evaluated at [`post_median`](Self::post_median).
    pub fn post_median_var(&self) -> Option<f64> {
        self.post_median_var
    }
    /// Assay error standard deviation evaluated at [`pop_mean`](Self::pop_mean).
    pub fn pop_mean_sd(&self) -> Option<f64> {
        self.pop_mean_var.map(f64::sqrt)
    }
    /// Assay error standard deviation evaluated at [`pop_median`](Self::pop_median).
    pub fn pop_median_sd(&self) -> Option<f64> {
        self.pop_median_var.map(f64::sqrt)
    }
    /// Assay error standard deviation evaluated at [`post_mean`](Self::post_mean).
    pub fn post_mean_sd(&self) -> Option<f64> {
        self.post_mean_var.map(f64::sqrt)
    }
    /// Assay error standard deviation evaluated at [`post_median`](Self::post_median).
    pub fn post_median_sd(&self) -> Option<f64> {
        self.post_median_var.map(f64::sqrt)
    }

    pub fn censoring(&self) -> Censor {
        self.cens
    }
}

/// The times at which to predict, besides the observation times.
///
/// The default predicts at the observation times only. With an `idelta`, predictions are also
/// made every `idelta` time units, up to `tad` time units after the last dose of each occasion.
///
/// ```
/// use pmcore::prelude::*;
///
/// let grid = PredictionGrid::new().idelta(0.5).tad(12.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct PredictionGrid {
    /// Interval between the added prediction times; `0` adds none.
    pub idelta: f64,
    /// How far past the last dose of each occasion to keep predicting.
    pub tad: f64,
}

impl PredictionGrid {
    /// Predictions at the observation times only.
    pub fn new() -> Self {
        Self::default()
    }

    /// Also predict every `idelta` time units.
    pub fn idelta(mut self, idelta: f64) -> Self {
        self.idelta = idelta;
        self
    }

    /// Keep predicting `tad` time units past the last dose of each occasion.
    pub fn tad(mut self, tad: f64) -> Self {
        self.tad = tad;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NPPredictions {
    predictions: Vec<NPPredictionRow>,
}

impl IntoIterator for NPPredictions {
    type Item = NPPredictionRow;
    type IntoIter = std::vec::IntoIter<NPPredictionRow>;

    fn into_iter(self) -> Self::IntoIter {
        self.predictions.into_iter()
    }
}

impl Default for NPPredictions {
    fn default() -> Self {
        NPPredictions::new()
    }
}

impl NPPredictions {
    pub fn new() -> Self {
        NPPredictions {
            predictions: Vec::new(),
        }
    }

    pub fn add(&mut self, row: NPPredictionRow) {
        self.predictions.push(row);
    }

    pub fn predictions(&self) -> &[NPPredictionRow] {
        &self.predictions
    }

    /// Write the predictions to a CSV file readable by Pmetrics.
    ///
    /// The parent directory is created if it does not already exist. The header
    /// matches the fields of [`NPPredictionRow`]:
    /// `id,time,outeq,block,obs,cens,pop_mean,pop_median,post_mean,post_median,`
    /// `pop_mean_var,pop_median_var,post_mean_var,post_median_var`.
    ///
    /// The `*_var` columns hold the assay error variance evaluated at the
    /// corresponding prediction, for use in weighted residuals. They are empty
    /// when no variance can be computed, for example when the output has no
    /// error model or the error model gives a zero standard deviation.
    pub fn write(&self, path: &Path) -> Result<()> {
        tracing::debug!("Writing predictions...");

        super::create_parent_dir(path)?;

        let mut writer = csv::WriterBuilder::new()
            .has_headers(true)
            .from_path(path)?;

        for row in &self.predictions {
            writer.serialize(row)?;
        }

        writer.flush()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn calculate(
        equation: &impl pharmsol::prelude::simulator::Equation,
        data: &Data,
        theta: &Theta,
        w: &Weights,
        posterior: &Posterior,
        error_models: &AssayErrorModels,
        grid: PredictionGrid,
    ) -> Result<Self> {
        let data = data.expand(grid.idelta, grid.tad);
        let subjects = data.subjects();

        if subjects.len() != posterior.matrix().nrows() {
            bail!("Number of subjects and number of posterior means do not match");
        };

        let support_points: Vec<Vec<f64>> = theta
            .matrix()
            .row_iter()
            .map(|spp| spp.iter().cloned().collect())
            .collect();

        let per_subject: Vec<Vec<NPPredictionRow>> = subjects
            .par_iter()
            .enumerate()
            .map(|(subject_index, subject)| -> Result<Vec<NPPredictionRow>> {
                let predictions: Vec<Vec<Prediction>> = support_points
                    .par_iter()
                    .map(|spp| Ok(equation.simulate(subject, spp, None)?.0.get_predictions()))
                    .collect::<Result<Vec<_>>>()?;

                let Some(first_spp_preds) = predictions.first() else {
                    return Ok(Vec::new());
                };
                let n_points = first_spp_preds.len();

                let pop_weights: Vec<f64> = (0..predictions.len()).map(|i| w[i]).collect();
                let post_weights: Vec<f64> = (0..predictions.len())
                    .map(|i| posterior.matrix()[(subject_index, i)])
                    .collect();

                let mut pop_mean: Vec<f64> = Vec::with_capacity(n_points);
                let mut pop_median: Vec<f64> = Vec::with_capacity(n_points);
                let mut posterior_mean: Vec<f64> = Vec::with_capacity(n_points);
                let mut posterior_median: Vec<f64> = Vec::with_capacity(n_points);

                for j in 0..n_points {
                    // Prediction at time point `j` for every support point
                    let values: Vec<f64> = predictions
                        .iter()
                        .map(|outer_pred| outer_pred[j].prediction())
                        .collect();

                    let pm: f64 = values.iter().zip(&pop_weights).map(|(v, wi)| v * wi).sum();
                    pop_mean.push(pm);
                    pop_median.push(weighted_median(&values, &pop_weights));

                    let qm: f64 = values.iter().zip(&post_weights).map(|(v, wi)| v * wi).sum();
                    posterior_mean.push(qm);
                    posterior_median.push(weighted_median(&values, &post_weights));
                }

                Ok(first_spp_preds
                    .iter()
                    .enumerate()
                    .map(|(j, p)| NPPredictionRow {
                        id: subject.id().clone(),
                        time: p.time(),
                        outeq: p.outeq().clone(),
                        block: p.occasion(),
                        obs: p.observation(),
                        cens: p.censoring(),
                        pop_mean: pop_mean[j],
                        pop_median: pop_median[j],
                        post_mean: posterior_mean[j],
                        post_median: posterior_median[j],
                        pop_mean_var: assay_variance(error_models, p, pop_mean[j]),
                        pop_median_var: assay_variance(error_models, p, pop_median[j]),
                        post_mean_var: assay_variance(error_models, p, posterior_mean[j]),
                        post_median_var: assay_variance(error_models, p, posterior_median[j]),
                    })
                    .collect())
            })
            .collect::<Result<Vec<_>>>()?;

        let mut container = NPPredictions::new();
        for rows in per_subject {
            for row in rows {
                container.add(row);
            }
        }

        Ok(container)
    }
}

/// Assay error variance for `prediction`'s output, evaluated at `value`.
///
/// Uses the error polynomial attached to the observation when there is one,
/// and the output's default polynomial otherwise. Returns `None` when the
/// output has no usable error model or the resulting variance is not valid
/// (zero, negative or non-finite).
fn assay_variance(
    error_models: &AssayErrorModels,
    prediction: &Prediction,
    value: f64,
) -> Option<f64> {
    let model = error_models.get(prediction.outeq().as_str())?;
    let variance = match prediction.errorpoly() {
        Some(poly) => {
            let mut model = model.clone();
            model.set_errorpoly(poly);
            model.variance_from_value(value)
        }
        None => model.variance_from_value(value),
    };
    variance.ok()
}
