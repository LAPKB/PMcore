//! Directed point evaluation for the retained source. A compiled analytical
//! structure has an enclosure but no ODE Taylor patch. Only an unsupported
//! patch permits the alternative calculation. Neither a hard error nor an
//! unresolved ODE integration is swallowed here.
use super::{RegionalModel, I};
use pharmsol::regions::{LogPlane, RegionError};

#[derive(Clone)]
pub(super) struct Point {
    pub logs: Vec<I>,
    pub steps: usize,
    pub enclosed: bool,
}

fn singleton(p: LogPlane, d: usize) -> Result<I, RegionError> {
    if p.slopes.len() != d || p.slopes.iter().any(|&v| v != 0.) {
        return Err(RegionError::Invalid(
            "unexpected displacement at a singleton".into(),
        ));
    }
    let raw = I::point(p.center) + I::symmetric(p.error);
    if !raw.is_valid() || !p.upper.is_finite() {
        return Err(RegionError::Unresolved(
            "nonfinite singleton enclosure".into(),
        ));
    }
    let clipped = I::new(raw.lower(), raw.upper().min(p.upper));
    if !clipped.is_valid() {
        return Err(RegionError::Invalid(
            "contradictory singleton bounds".into(),
        ));
    }
    Ok(clipped)
}

pub(super) fn at(model: &RegionalModel, x: &[f64]) -> Result<(Vec<I>, usize), RegionError> {
    let v = model.at(x)?;
    if v.patients.len() != model.subject_count() {
        return Err(RegionError::Invalid("incomplete analytical column".into()));
    }
    let logs = v
        .patients
        .into_iter()
        .map(|p| singleton(p, x.len()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((logs, v.attempts))
}

pub(super) fn replay(model: &RegionalModel, x: &[f64]) -> Result<Point, RegionError> {
    match model.ode_values(x) {
        Ok((logs, steps)) => Ok(Point {
            logs,
            steps,
            enclosed: false,
        }),
        Err(RegionError::Unsupported(_)) => {
            let (logs, steps) = at(model, x)?;
            Ok(Point {
                logs,
                steps,
                enclosed: true,
            })
        }
        Err(e) => Err(e),
    }
}

// Keep the optional coefficient payload within 4 MiB of binary64
// intervals per visit. Other scratch and allocator overhead are extra.
pub(super) fn packed(d: usize, n: usize) -> Option<usize> {
    let p = d.checked_add(1)?.checked_mul(d)? / 2;
    (n.checked_mul(p.checked_add(d)?)? <= 262_144).then_some(p)
}

#[test]
fn optional_quadratic_storage_is_bounded() {
    assert_eq!(packed(3, 50), Some(6));
    assert_eq!(packed(100, 1000), None);
    assert_eq!(packed(usize::MAX, 1), None);
    assert_eq!(packed(1, usize::MAX), None);
}
