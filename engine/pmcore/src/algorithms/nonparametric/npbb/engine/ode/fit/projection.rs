//! Small, optional numerical oracles for the projected dual.
//! They contribute neither certified bounds nor atoms to the full fit.
use super::{BTreeMap, OdeFitOptions, OdeFitWork, RegionalModel, Search, Span};

pub(in super::super) fn projected_trials(
    model: &RegionalModel,
    cell: &[(f64, f64)],
    calls: Vec<(Vec<f64>, Vec<f64>)>,
) -> Vec<Vec<f64>> {
    let Ok(breaks) = model.ode_breaks(cell) else {
        return vec![];
    };
    let n = model.subject_count();
    let mut s = Search {
        model,
        span: Span {
            breaks,
            bounds: cell.to_vec(),
            widths: cell.iter().map(|(l, h)| h - l).collect(),
        },
        cfg: OdeFitOptions {
            local_steps: 10,
            max_new_sites: 1500,
            ..Default::default()
        },
        // On low-dimensional linear and scalar systems, the validated
        // flow can be much cheaper than the generic numerical integrator.
        approximate: false,
        profiles: Vec::new(),
        responses: None,
        rate: None,
        pair_cursor: 0,
        cache: BTreeMap::new(),
        work: OdeFitWork::default(),
        history: Default::default(),
    };
    let mut extra = vec![];
    for (x, q) in calls {
        if q.len() != n || !q.iter().all(|v| v.is_finite()) || x.len() != cell.len() {
            continue;
        }
        if !s.ensure_site(&x, false, false) {
            continue;
        }
        let q = q
            .into_iter()
            .map(super::LogMarginal::plain)
            .collect::<Vec<_>>();
        if let Some(t) = s.maximize_price(x.clone(), &q, &[]) {
            if x != t.point && !extra.contains(&t.point) {
                extra.push(t.point);
            }
        }
    }
    extra
}
