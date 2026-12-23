//! The standard PMcore NPAG controller calls Equation once per subject.
//! The archived solver computed the whole cohort column once per location.
//! Cache only for fitting. Verification evaluates the final population anew.
use anyhow::{ensure, Result};
use pharmsol::{prelude::SubjectPredictions, Equation, PharmsolError, ValidatedModelMetadata};
use pmcore::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

struct Cohort {
    model: npbb::RegionalModel,
    assay: AssayErrorModels,
    meta: ValidatedModelMetadata,
    subjects: HashMap<String, usize>,
    columns: Mutex<HashMap<[u64; 2], Vec<f64>>>,
}
#[derive(Clone)]
struct Fixed(Arc<Cohort>);
impl EquationMetadataSource for Fixed {
    fn equation_metadata(&self) -> Option<&ValidatedModelMetadata> {
        self.metadata()
    }
}
fn bad(reason: &str) -> PharmsolError {
    PharmsolError::OtherError(reason.into())
}
impl Equation for Fixed {
    type P = SubjectPredictions;
    fn metadata(&self) -> Option<&ValidatedModelMetadata> {
        Some(&self.0.meta)
    }
    fn nstates(&self) -> usize {
        1
    }
    fn nouteqs(&self) -> usize {
        1
    }
    fn predict(&self, _: &Subject, _: &[f64]) -> Result<Self::P, PharmsolError> {
        Err(bad("likelihood-only equation"))
    }
    fn log_likelihood(
        &self,
        patient: &Subject,
        x: &[f64],
        errors: &AssayErrorModels,
    ) -> Result<f64, PharmsolError> {
        if x.len() != 2 || errors != &self.0.assay {
            return Err(bad("unexpected model"));
        }
        let key = [x[0].to_bits(), x[1].to_bits()];
        let i = *self
            .0
            .subjects
            .get(patient.id().as_str())
            .ok_or_else(|| bad("unexpected subject"))?;
        let cache = || self.0.columns.lock().map_err(|_| bad("poisoned cache"));
        if let Some(column) = cache()?.get(&key) {
            return Ok(column[i]);
        }
        let column = self
            .0
            .model
            .ode_proposal(x, 0)
            .map_err(|e| bad(&e.to_string()))?
            .logs;
        if column.len() != self.0.subjects.len() || !column.iter().all(|v| v.is_finite()) {
            return Err(bad("invalid cohort column"));
        }
        let ll = column[i];
        cache()?.insert(key, column);
        Ok(ll)
    }
}

pub fn run(
    model: npbb::RegionalModel,
    data: Data,
    assay: AssayErrorModels,
    domain: &ParameterSpace<BoundedParameter>,
) -> Result<()> {
    let meta = pharmsol::ModelMetadata::new("pheno")
        .kind(pharmsol::ModelKind::Ode)
        .parameters(["ke", "v"])
        .states(["central"])
        .outputs(["cp"])
        .validate()?;
    let subjects = data
        .subjects()
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id().to_string(), i))
        .collect::<HashMap<_, _>>();
    ensure!(subjects.len() == 59);
    let eq = Fixed(Arc::new(Cohort {
        model,
        assay: assay.clone(),
        meta,
        subjects,
        columns: Mutex::default(),
    }));
    let mut count = 0;
    for line in include_str!("../../../evidence/grids.jsonl").lines() {
        let record: Value = serde_json::from_str(line)?;
        if record["model"] != "pheno" {
            continue;
        }
        let seed = serde_json::from_value(record["seed"].clone())?;
        let grid = Theta::sobol_with_seed(domain, 2028, seed)?;
        let mut h = Sha256::new();
        for row in grid.matrix().row_iter() {
            for x in row.iter() {
                h.update(x.to_le_bytes());
            }
        }
        ensure!(
            format!("{:x}", h.finalize()) == record["grid_sha256"],
            "unexpected grid"
        );
        eq.0.columns.lock().unwrap().clear();
        let problem =
            EstimationProblem::nonparametric(eq.clone(), data.clone(), grid, assay.clone())?;
        let result = problem.fit_with(NpagConfig::new().max_cycles(200000).progress(false))?;
        let score = npbb::score_ode_patients(&eq.0.model, result.get_theta(), result.weights())?;
        let (lo, hi) = score.likelihood_interval;
        let (a, b): (f64, f64) = serde_json::from_value(record["score"].clone())?;
        let points = result.weights().iter().filter(|w| *w > 0.).count();
        println!(
            "{}",
            json!({"seed":seed,"cycles":result.cycles(),"sites":points,"score":[lo,hi],"overlaps_archive":lo<=b&&hi>=a})
        );
        ensure!(
            result.converged()
                && result.cycles() == record["iterations"].as_u64().unwrap() as usize
                && record["K"] == points
                && lo <= b
                && hi >= a,
            "NPAG refit differs for seed {seed}"
        );
        count += 1;
    }
    ensure!(count == 3);
    Ok(())
}
