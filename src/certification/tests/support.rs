//! Fixtures for post-fit verification.
use super::*;
use crate::certification;

pub fn fixed(outputs: &[&str], sd: f64) -> Result<ObservationModels> {
    let mut errors = ObservationModels::new();
    for &name in outputs {
        errors = errors.add(
            name,
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(sd, 0., 0., 0.),
                lambda: Coefficient::Fixed(0.),
            },
        )?;
    }
    Ok(errors)
}

pub fn assay(sd: f64) -> Result<ObservationModels> {
    fixed(&["cp"], sd)
}

#[track_caller]
pub fn assert_same_cover(a: &certification::OdeBound, b: &certification::OdeBound) {
    assert_eq!(a.work, b.work);
    assert_eq!(a.global_upper, b.global_upper);
}
