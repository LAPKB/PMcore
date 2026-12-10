use std::path::Path;

use anyhow::{bail, Result};
use pharmsol::{
    prelude::simulator::Prediction, Censor, Data, OutputLabel, Predictions as PredTrait,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    estimation::nonparametric::{theta::Theta, weights::Weights},
    estimation::nonparametric::{weighted_median, weighted_variance, Posterior},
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
    /// Variance of the predictions over the support points, weighted by the
    /// population weights.
    pop_var: f64,
    /// Variance of the predictions over the support points, weighted by the
    /// subject's posterior probabilities.
    post_var: f64,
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
    /// Variance of the population prediction over the support points.
    pub fn pop_var(&self) -> f64 {
        self.pop_var
    }
    /// Standard deviation of the population prediction over the support points.
    pub fn pop_sd(&self) -> f64 {
        self.pop_var.sqrt()
    }
    /// Variance of the posterior prediction over the support points.
    pub fn post_var(&self) -> f64 {
        self.post_var
    }
    /// Standard deviation of the posterior prediction over the support points.
    pub fn post_sd(&self) -> f64 {
        self.post_var.sqrt()
    }

    pub fn censoring(&self) -> Censor {
        self.cens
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
    /// `id,time,outeq,block,obs,cens,pop_mean,pop_median,post_mean,post_median,pop_var,post_var`.
    ///
    /// `pop_var` and `post_var` are the variances of the predictions over the
    /// support points, weighted by the population weights and by the subject's
    /// posterior probabilities respectively. They can be used to compute
    /// weighted residuals.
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
        idelta: f64,
        tad: f64,
    ) -> Result<Self> {
        let data = data.clone().expand(idelta, tad);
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
                let mut pop_var: Vec<f64> = Vec::with_capacity(n_points);
                let mut posterior_mean: Vec<f64> = Vec::with_capacity(n_points);
                let mut posterior_median: Vec<f64> = Vec::with_capacity(n_points);
                let mut posterior_var: Vec<f64> = Vec::with_capacity(n_points);

                for j in 0..n_points {
                    // Prediction at time point `j` for every support point
                    let values: Vec<f64> = predictions
                        .iter()
                        .map(|outer_pred| outer_pred[j].prediction())
                        .collect();

                    let pm: f64 = values.iter().zip(&pop_weights).map(|(v, wi)| v * wi).sum();
                    pop_mean.push(pm);
                    pop_median.push(weighted_median(&values, &pop_weights));
                    pop_var.push(weighted_variance(&values, &pop_weights, pm));

                    let qm: f64 = values.iter().zip(&post_weights).map(|(v, wi)| v * wi).sum();
                    posterior_mean.push(qm);
                    posterior_median.push(weighted_median(&values, &post_weights));
                    posterior_var.push(weighted_variance(&values, &post_weights, qm));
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
                        pop_var: pop_var[j],
                        post_var: posterior_var[j],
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
