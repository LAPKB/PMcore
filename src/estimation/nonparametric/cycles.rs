use crate::observation::ObservationModels;
use std::{fs::File, path::Path};

use crate::observation::AssayErrorModels;
use anyhow::Result;
use csv::WriterBuilder;
use serde::Serialize;

use crate::{
    algorithms::Status,
    estimation::nonparametric::{median, theta::Theta, weights::Weights},
};

#[derive(Debug, Clone, Serialize)]
pub struct NPCycle {
    cycle: usize,
    objf: f64,
    #[serde(serialize_with = "ObservationModels::serialize_fit")]
    error_models: ObservationModels,
    theta: Theta,
    weights: Weights,
    nspp: usize,
    delta_objf: Option<f64>,
    status: Status,
}

impl NPCycle {
    pub fn new(
        cycle: usize,
        objf: f64,
        error_models: impl Into<ObservationModels>,
        theta: Theta,
        weights: Weights,
        nspp: usize,
        delta_objf: Option<f64>,
        status: Status,
    ) -> Self {
        Self {
            cycle,
            objf,
            error_models: error_models.into(),
            theta,
            weights,
            nspp,
            delta_objf,
            status,
        }
    }

    /// The number of this cycle, starting at 1.
    pub fn cycle(&self) -> usize {
        self.cycle
    }
    /// The objective function at the end of this cycle, -2 × log-likelihood.
    pub fn objf(&self) -> f64 {
        self.objf
    }
    /// All fitted and prediction-only output declarations with their current coefficients.
    pub fn observation_models(&self) -> &ObservationModels {
        &self.error_models
    }

    /// Legacy assay entries only. Use [Self::observation_models] for all outputs.
    pub fn error_models(&self) -> &AssayErrorModels {
        self.observation_models().assays()
    }
    pub fn theta(&self) -> &Theta {
        &self.theta
    }
    pub fn weights(&self) -> &Weights {
        &self.weights
    }
    pub fn nspp(&self) -> usize {
        self.nspp
    }
    /// How much the objective function changed in this cycle, as the absolute difference
    /// between this cycle's [`objf`](Self::objf) and the previous cycle's (-2 × log-likelihood).
    ///
    /// `None` in the first cycle, which has nothing to compare against. It is serialised as
    /// `null`.
    pub fn delta_objf(&self) -> Option<f64> {
        self.delta_objf
    }
    pub fn status(&self) -> &Status {
        &self.status
    }

    pub fn placeholder() -> Self {
        Self {
            cycle: 0,
            objf: 0.0,
            error_models: ObservationModels::default(),
            theta: Theta::new(),
            weights: Weights::default(),
            nspp: 0,
            delta_objf: None,
            status: Status::Continue,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CycleLog {
    cycles: Vec<NPCycle>,
}

impl CycleLog {
    pub fn new() -> Self {
        Self { cycles: Vec::new() }
    }

    pub fn cycles(&self) -> &[NPCycle] {
        &self.cycles
    }

    pub(crate) fn mark_aborted(&mut self) {
        if let Some(last) = self.cycles.last_mut() {
            last.status = Status::Stop(crate::algorithms::StopReason::Aborted);
        }
    }

    pub fn push(&mut self, cycle: NPCycle) {
        self.cycles.push(cycle);
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        tracing::debug!("Writing cycles...");

        super::create_parent_dir(path)?;
        let file = File::create(path)?;
        let mut writer = WriterBuilder::new().has_headers(true).from_writer(file);

        writer.write_field("cycle")?;
        writer.write_field("converged")?;
        writer.write_field("status")?;
        writer.write_field("neg2ll")?;
        writer.write_field("nspp")?;
        if let Some(first_cycle) = self.cycles.first() {
            for (output, model) in first_cycle.observation_models().iter() {
                if model.assay_factor().is_some() {
                    writer.write_field(format!("gamlam.{}", output))?;
                }
            }
        }

        let names = self
            .cycles
            .first()
            .map(|cycle| cycle.theta.param_names())
            .expect("No cycles");

        for param_name in names {
            writer.write_field(format!("{}.mean", param_name))?;
            writer.write_field(format!("{}.median", param_name))?;
            writer.write_field(format!("{}.sd", param_name))?;
        }

        writer.write_record(None::<&[u8]>)?;

        for cycle in &self.cycles {
            writer.write_field(format!("{}", cycle.cycle))?;
            writer.write_field(format!("{}", cycle.status.converged()))?;
            writer.write_field(format!("{}", cycle.status))?;
            writer.write_field(format!("{}", cycle.objf))?;
            writer
                .write_field(format!("{}", cycle.theta.nspp()))
                .unwrap();

            for (_, model) in cycle.observation_models().iter() {
                if let Some(factor) = model.assay_factor() {
                    writer.write_field(format!("{:.5}", factor.value()))?;
                }
            }

            for param in cycle.theta.matrix().col_iter() {
                let param_values: Vec<f64> = param.iter().cloned().collect();

                let mean: f64 = param_values.iter().sum::<f64>() / param_values.len() as f64;
                let median = median(&param_values);
                let std = param_values.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
                    / (param_values.len() as f64 - 1.0);

                writer.write_field(format!("{}", mean))?;
                writer.write_field(format!("{}", median))?;
                writer.write_field(format!("{}", std))?;
            }
            writer.write_record(None::<&[u8]>)?;
        }
        writer.flush()?;

        tracing::debug!("Cycles written to {:?}", path);
        Ok(())
    }
}

impl Default for CycleLog {
    fn default() -> Self {
        Self::new()
    }
}
