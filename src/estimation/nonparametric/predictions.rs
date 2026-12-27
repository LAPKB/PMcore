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

/// The times at which to predict.
///
/// Predictions are always made at the observation times. [`every`](Self::every) adds times at a
/// regular interval up to the last dose of each occasion, and [`tad`](Self::tad) (time after
/// dose) continues them past it. Neither ever removes a time.
///
/// ```
/// use pmcore::prelude::*;
///
/// // At the observation times only
/// let grid = PredictionGrid::new();
///
/// // Also every 0.5 time units, until 12 time units after the last dose
/// let grid = PredictionGrid::every(0.5).tad(12.0);
/// ```
///
/// The values are checked when the grid is used. Predicting fails if the interval is less than
/// 1e-6, if `tad` is negative, if either isn't finite, or if `tad` is set without an interval.
/// An interval of 0 is therefore an error: for no added times, use [`new`](Self::new).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct PredictionGrid {
    /// Interval between the added times, or `None` to add none.
    interval: Option<f64>,
    /// How far past the last dose of each occasion the added times continue.
    tad: f64,
}

impl PredictionGrid {
    /// Predict at the observation times only.
    pub fn new() -> Self {
        Self::default()
    }

    /// Also predict every `interval` time units (`idelta` in Pmetrics), up to the last dose of
    /// each occasion. Use [`tad`](Self::tad) to continue past it.
    pub fn every(interval: f64) -> Self {
        Self {
            interval: Some(interval),
            tad: 0.0,
        }
    }

    /// Continue the added times until `tad` time units after the last dose of each occasion.
    ///
    /// The end of an infusion counts as the time of its dose. Observations later than this are
    /// still predicted.
    pub fn tad(mut self, tad: f64) -> Self {
        self.tad = tad;
        self
    }

    /// Add the times of this grid to `data`.
    fn expand(&self, data: &Data) -> Result<Data> {
        // pharmsol works in whole microseconds, and silently ignores an interval of 0.
        const MIN_INTERVAL: f64 = 1e-6;

        if !self.tad.is_finite() || self.tad < 0.0 {
            bail!(
                "Invalid prediction grid: tad must be a finite number, 0 or more, got {}",
                self.tad
            );
        }
        match self.interval {
            Some(interval) if interval.is_finite() && interval >= MIN_INTERVAL => {
                Ok(data.expand(interval, self.tad))
            }
            Some(interval) => bail!(
                "Invalid prediction grid: the interval must be a finite number of at least {MIN_INTERVAL}, \
                 got {interval}; for no added times, use PredictionGrid::new()"
            ),
            None if self.tad > 0.0 => bail!(
                "Invalid prediction grid: tad has no effect without an interval; \
                 use PredictionGrid::every(interval).tad({})",
                self.tad
            ),
            None => Ok(data.clone()),
        }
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

    pub fn calculate(
        equation: &impl pharmsol::prelude::simulator::Equation,
        data: &Data,
        theta: &Theta,
        w: &Weights,
        posterior: &Posterior,
        error_models: &AssayErrorModels,
        grid: PredictionGrid,
    ) -> Result<Self> {
        let data = grid.expand(data)?;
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

                    let (mean, median) = mean_median(&values, &pop_weights);
                    pop_mean.push(mean);
                    pop_median.push(median);

                    let (mean, median) = mean_median(&values, &post_weights);
                    posterior_mean.push(mean);
                    posterior_median.push(median);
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

/// The weighted mean and median of `values`.
///
/// A value without weight is left out, as it may be infinite or not a number, and would then
/// make the mean `NaN` even when multiplied by a weight of zero.
fn mean_median(values: &[f64], weights: &[f64]) -> (f64, f64) {
    let (values, weights): (Vec<f64>, Vec<f64>) = values
        .iter()
        .zip(weights)
        .filter(|(_, &weight)| weight != 0.0)
        .unzip();
    let mean = values.iter().zip(&weights).map(|(v, w)| v * w).sum();
    (mean, weighted_median(&values, &weights))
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
