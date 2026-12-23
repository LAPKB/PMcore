//! Conditional log likelihoods before integrating over a population.
//!
//! The same evaluator scores a single parameter vector, a different vector
//! for each subject, or a grid of candidate vectors shared by all subjects.
//! Supply parameters in the order declared by the equation. Invalid data and
//! simulation errors are returned to the caller. A zero probability gives a
//! log likelihood of negative infinity.
//!
//! ```
//! use pmcore::{likelihood, prelude::*};
//! use Coefficient::Fixed;
//!
//! let model = analytical! {
//!     name: "example", params: [ke, v], states: [central], outputs: [cp],
//!     routes: [bolus(iv) -> central],
//!     structure: one_compartment,
//!     out: |x, _t, y| { y[cp] = x[central] / v; },
//! };
//! let subject = Subject::builder("p1")
//!     .bolus(0., 100., "iv").observation(1., 4.5, "cp").build();
//! let errors = ObservationModels::new().add("cp", ObservationModel::Combined {
//!     additive: Fixed(0.2), proportional: Fixed(0.1),
//! })?;
//! let ll = likelihood::log_likelihood_subject(&model, &subject, &[0.1, 20.], &errors)?;
//! assert!(ll.is_finite());
//! # Ok::<(), pmcore::observation::ObservationError>(())
//! ```

use crate::observation::{ObservationError, ObservationModel, ObservationModels};
use ndarray::{Array2, ShapeBuilder};
use pharmsol::{prelude::Prediction, Data, Equation, ParticleAction, PredictionVisitor, Subject};
use rayon::prelude::*;

type Result<T> = std::result::Result<T, ObservationError>;

struct Score<'a, const RETAIN: bool> {
    models: &'a ObservationModels,
    total: f64,
}

impl<const RETAIN: bool> PredictionVisitor for Score<'_, RETAIN> {
    type Error = ObservationError;

    #[inline]
    fn trajectory(&mut self, predictions: &[Prediction]) -> Result<()> {
        self.total = self.models.score_trajectory(predictions)?;
        Ok(())
    }

    fn particles(&mut self, cloud: &[Prediction]) -> Result<ParticleAction> {
        if RETAIN && self.total == f64::NEG_INFINITY {
            // Keep returning predictions after the data rule out all particles.
            return Ok(ParticleAction::Skip);
        }
        let first = cloud.first().ok_or(ObservationError::EmptyCloud)?;
        let model = match self.models.get(first.outeq().as_str()) {
            Some(ObservationModel::PredictOnly) => return Ok(ParticleAction::Skip),
            // Missing observations need no model. Preserve the random draw
            // reserved by the original filter, with uniform weights.
            _ if first.observation().is_none() => {
                return Ok(ParticleAction::Resample(vec![1.; cloud.len()]))
            }
            Some(model) => model,
            None => return Err(ObservationError::MissingModel(first.outeq().clone())),
        };
        let mut weights = Vec::with_capacity(cloud.len());
        let mut peak = f64::NEG_INFINITY;
        for row in cloud {
            let ll = match model.score(row) {
                Ok(value) => value,
                Err(ObservationError::InvalidPrediction(_)) => f64::NEG_INFINITY,
                Err(error) => return Err(error),
            };
            peak = peak.max(ll);
            weights.push(ll);
        }
        if peak == f64::NEG_INFINITY {
            self.total = peak;
            if RETAIN {
                // Keep the cloud and reserve the usual resampling draw.
                weights.fill(1.);
                return Ok(ParticleAction::Resample(weights));
            }
            return Ok(ParticleAction::Stop);
        }
        for w in &mut weights {
            *w = (*w - peak).exp();
        }
        self.total += peak + (weights.iter().sum::<f64>() / weights.len() as f64).ln();
        if !RETAIN && self.total == f64::NEG_INFINITY {
            return Ok(ParticleAction::Stop);
        }
        Ok(ParticleAction::Resample(weights))
    }
}

#[inline]
pub(crate) fn evaluate(
    eq: &impl Equation,
    subject: &Subject,
    parameters: &[f64],
    models: &ObservationModels,
) -> Result<f64> {
    eq.cached_particle_summary(subject, parameters, models.policy_key, || {
        let mut score = Score::<false> { models, total: 0. };
        eq.visit_predictions(subject, parameters, &mut score)?;
        Ok(score.total)
    })
}

/// Evaluate one subject. For SDEs this uses sequential particle filtering.
pub fn log_likelihood_subject(
    eq: &impl Equation,
    subject: &Subject,
    parameters: &[f64],
    models: &ObservationModels,
) -> Result<f64> {
    models.validate(eq)?;
    evaluate(eq, subject, parameters, models)
}

/// Simulate once and return both predictions and the subject's log likelihood.
///
/// For stochastic equations each column is the particle cloud immediately
/// before resampling. Use [log_likelihood_subject] when only the score is needed.
pub fn predict_and_score<E: Equation>(
    eq: &E,
    subject: &Subject,
    parameters: &[f64],
    models: &ObservationModels,
) -> Result<(E::P, f64)> {
    models.validate(eq)?;
    let mut score = Score::<true> { models, total: 0. };
    let predictions = eq.predict_with(subject, parameters, &mut score)?;
    Ok((predictions, score.total))
}

/// One log likelihood per subject using the corresponding parameter row.
/// Simulation failures are returned to the caller, who decides how to handle them.
pub fn log_likelihood_batch(
    eq: &impl Equation,
    data: &Data,
    parameters: &Array2<f64>,
    models: &ObservationModels,
) -> Result<Vec<f64>> {
    if parameters.nrows() != data.len() {
        return Err(ObservationError::Shape {
            subjects: data.len(),
            rows: parameters.nrows(),
        });
    }
    models.validate(eq)?;
    let parameters = parameters.as_standard_layout();
    data.iter()
        .as_slice()
        .par_iter()
        .enumerate()
        .map(|(i, subject)| evaluate(eq, subject, parameters.row(i).as_slice().unwrap(), models))
        .collect()
}

/// Rows are subjects and columns are support points. The matrix contains
/// unscaled natural log likelihoods and preserves both input orders.
/// Set `progress` to display progress in the terminal.
pub fn log_likelihood_matrix(
    eq: &impl Equation,
    data: &Data,
    sites: &Array2<f64>,
    models: &ObservationModels,
    progress: bool,
) -> Result<Array2<f64>> {
    models.validate(eq)?;
    let mut result = Array2::zeros((data.len(), sites.nrows()).f());
    let dest = faer::MatMut::from_column_major_slice_mut(
        result.as_slice_memory_order_mut().unwrap(),
        data.len(),
        sites.nrows(),
    );
    fill_grid(eq, data, sites, models, dest, progress)?;
    Ok(result)
}

// Fill the caller's storage. Estimation can scale its faer matrix in place,
// while the public grid evaluator retains its ndarray interface.
pub(crate) fn fill_grid(
    eq: &impl Equation,
    data: &Data,
    sites: &Array2<f64>,
    models: &ObservationModels,
    result: faer::MatMut<'_, f64>,
    progress: bool,
) -> Result<()> {
    let sites = sites.as_standard_layout();
    let subjects = data.iter().as_slice();
    let progress = progress.then(|| Progress::new(subjects.len(), sites.nrows()));
    let score = |subject: &Subject, site: &[f64]| {
        let value = evaluate(eq, subject, site, models)?;
        if let Some(p) = &progress {
            p.inc();
        }
        Ok::<_, ObservationError>(value)
    };
    // Preserve subject locality. With too few subjects for the worker pool,
    // a column per job lets a single patient use the available cores.
    if subjects.len() < sites.nrows() && subjects.len() < rayon::current_num_threads() {
        result
            .par_col_iter_mut()
            .enumerate()
            .try_for_each(|(i, column)| -> Result<()> {
                let site = sites.row(i);
                let p = site.as_slice().unwrap();
                for (dst, subject) in column.iter_mut().zip(subjects) {
                    *dst = score(subject, p)?;
                }
                Ok(())
            })?;
    } else {
        // Borrow each contiguous parameter vector once for the whole grid.
        let points: Vec<_> = sites
            .outer_iter()
            .map(|row| row.to_slice().unwrap())
            .collect();
        result
            .par_row_iter_mut()
            .zip(subjects.par_iter())
            .try_for_each(|(row, subject)| -> Result<()> {
                for (dst, site) in row.iter_mut().zip(&points) {
                    *dst = score(subject, site)?;
                }
                Ok(())
            })?;
    }
    if progress.is_some() {
        println!("\nSimulation complete!");
    }
    Ok(())
}

struct Progress {
    completed: std::sync::atomic::AtomicUsize,
    total: usize,
    start: std::time::Instant,
}

impl Progress {
    fn new(subjects: usize, points: usize) -> Self {
        println!(
            "Computing log-likelihood matrix: {subjects} subjects × {points} support points..."
        );
        Self {
            completed: Default::default(),
            total: subjects * points,
            start: std::time::Instant::now(),
        }
    }

    fn inc(&self) {
        use std::io::Write;
        let done = self
            .completed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        if done == self.total || done.is_multiple_of(self.total.div_ceil(20).min(1000)) {
            let eta = self.start.elapsed().as_secs_f64() * (self.total - done) as f64 / done as f64;
            print!(
                "\rProgress: {done}/{} ({}%) ETA: {:.0}s   ",
                self.total,
                100 * done / self.total,
                eta
            );
            let _ = std::io::stdout().flush();
        }
    }
}
