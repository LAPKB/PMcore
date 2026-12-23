//! Likelihood maximization and directed verification for the NPBB runner.
mod kernel;
mod ode;
mod physical;
mod population;
mod terminal_qr;
mod verify;
mod weights;

use crate::estimation::nonparametric::{Theta, Weights};
use anyhow::{ensure, Result};
use pharmsol::regions::RegionalModel;

#[cfg(feature = "npbb-diagnostics")]
pub use ode::{
    audit_ode_extension, audit_ode_weights, bound_ode_projection, bound_ode_repeated,
    bound_ode_repeated_on, bound_response_mixture, OdeExtensionAudit, OdeGainMap, OdeGainProbe,
    OdeGainRegion, OdeGainSplit, OdePool, OdePoolPrecision, OdePoolSource, OdeWeightAudit,
    OdeWeightScore, ProjectBound, ProjectOptions, RepeatedBound, ResponseBound, ResponseCheck,
    ResponseOptions,
};
pub use ode::{
    certify_ode, certify_ode_many, compare_ode_gain, refine_ode_score, score_ode_patients,
    OdeBound, OdeComparison, OdeCoordinates, OdeCover, OdeDual, OdeFit, OdeFitWork, OdeLawScore,
    OdeOptions, OdePatientScores, OdeScoreRefinement, OdeSearchStop, OdeStop, OdeWitness, OdeWork,
    SavedOdeFit,
};
pub(crate) use ode::{OdeCycle, OdeFitOptions};

// A caller can mutate the matrix and its parameter metadata separately.
// Check both before using their indices in simulator or proposal code.
fn validate_grid(grid: &Theta, bounds: &[(f64, f64)]) -> Result<()> {
    ensure!(
        grid.nspp() > 0 && grid.matrix().ncols() == bounds.len(),
        "NPBB needs a nonempty grid with one column per model parameter"
    );
    for row in grid.matrix().row_iter() {
        ensure!(
            row.iter()
                .zip(bounds)
                .all(|(x, (lo, hi))| x >= lo && x <= hi),
            "NPBB support outside parameter bounds"
        );
    }
    Ok(())
}
