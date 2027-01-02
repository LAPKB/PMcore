//! Regional calculations used to propose and score candidate points.
pub use super::{
    expansion::{OdeMetric, OdeProposal, OdeResponsePair, OdeScale, OdeTrialReading},
    response::Responses,
};
use super::{Enclosure, RegionalModel, Result};
pub use pmcore_numerics::{rounding_supported, Interval};

pub fn subject_count(m: &RegionalModel) -> usize {
    m.subject_count()
}
pub fn fingerprint(m: &RegionalModel) -> [u8; 32] {
    m.replay_fingerprint()
}
pub fn responses(m: &RegionalModel) -> Option<Responses> {
    m.responses()
}
pub fn fixed_calendar(m: &RegionalModel) -> bool {
    m.ode_fixed_calendar()
}
pub fn breaks(m: &RegionalModel, bounds: &[(f64, f64)]) -> Result<Vec<(usize, f64)>> {
    m.ode_breaks(bounds)
}
pub fn scales(m: &RegionalModel, bounds: &[(f64, f64)]) -> Result<Vec<OdeScale>> {
    m.ode_scales(bounds)
}
pub fn response_pair(m: &RegionalModel, bounds: &[(f64, f64)]) -> Result<Option<OdeResponsePair>> {
    m.ode_response_pair(bounds)
}
pub fn bands(m: &RegionalModel, bounds: &[(f64, f64)]) -> Result<Option<super::OdeBands>> {
    m.ode_bands(bounds)
}
pub fn patch(m: &RegionalModel, bounds: &[(f64, f64)], anchor: &[f64]) -> Result<super::OdePatch> {
    m.ode_patch(bounds, anchor)
}
pub fn values(m: &RegionalModel, point: &[f64]) -> Result<(Vec<Interval>, usize)> {
    m.ode_values(point)
}
pub fn values_at_target(
    m: &RegionalModel,
    point: &[f64],
    target: f64,
) -> Result<(Vec<Interval>, usize)> {
    m.ode_values_at_target(point, target)
}
pub fn slopes(cell: Enclosure) -> impl ExactSizeIterator<Item = Vec<f64>> {
    cell.patients.into_iter().map(|p| p.slopes)
}
