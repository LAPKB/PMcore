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

pub use ode::{
    certify_ode, OdeBound, OdeCoordinates, OdeCover, OdeFit, OdeFitWork, OdeOptions, OdePool,
    OdeSearchStop, OdeStop, OdeWitness, OdeWork, SavedOdeFit,
};
pub(crate) use ode::{Completed, Numerical, OdeCycle, OdeFitOptions};
pub(crate) use population::CurrentFit;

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
