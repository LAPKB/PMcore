//! Evidence kept only for exceptionally large scores. The ordinary cache
//! may hold numerical proposals, so use only replay or directed columns.
use super::super::panel::{gain_from_cache, index_law};
use super::{verify, Theta, Weights, I};
use anyhow::{ensure, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct WideLaw(Arc<Evidence>);

struct Evidence {
    theta: Theta,
    // Preserve each row, even two masses at the same physical site.
    rows: Vec<(Vec<f64>, Vec<f64>, f64)>,
}

impl WideLaw {
    pub fn from_directed(t: &Theta, columns: &[verify::Column<'_>]) -> Self {
        Self(Arc::new(Evidence {
            theta: t.clone(),
            rows: columns
                .iter()
                .map(|c| (c.ll.to_vec(), c.error.to_vec(), c.weight))
                .collect(),
        }))
    }
    pub fn from_raw(t: &Theta, w: &Weights, raw: &[Vec<I>]) -> Result<Self> {
        let mut positions = Vec::new();
        let indices = index_law(t, w, &mut positions, &mut BTreeMap::new())?;
        ensure!(positions.len() == raw.len(), "wrong wide score table");
        let mut active = t.clone();
        if indices.len() != t.nspp() {
            let keep = w
                .iter()
                .enumerate()
                .filter_map(|(j, m)| (m > 0.).then_some(j))
                .collect::<Vec<_>>();
            active.filter_indices(&keep);
        }
        let rows = indices
            .into_iter()
            .map(|(j, mass)| {
                let (ll, err) = raw[j]
                    .iter()
                    .map(|z| {
                        let mid = z.midpoint();
                        (mid, (*z - I::point(mid)).magnitude())
                    })
                    .unzip();
                (ll, err, mass)
            })
            .collect();
        Ok(Self(Arc::new(Evidence {
            theta: active,
            rows,
        })))
    }
    fn columns(&self) -> Vec<verify::Column<'_>> {
        self.0
            .rows
            .iter()
            .map(|(ll, error, w)| verify::Column {
                ll,
                error,
                weight: *w,
            })
            .collect()
    }
    pub fn gain(&self, old: &Self) -> Result<(f64, f64)> {
        gain_from_cache([
            (&old.0.theta, &old.columns()),
            (&self.0.theta, &self.columns()),
        ])
    }
}

/// A separately verified difference can only narrow the independent one.
pub(super) fn relative(
    next: Option<&WideLaw>,
    previous: Option<&WideLaw>,
    new: (f64, f64),
    old: (f64, f64),
) -> Result<Option<(f64, f64)>> {
    let (Some(next), Some(previous)) = (next, previous) else {
        return Ok(None);
    };
    let (l, h) = next.gain(previous)?;
    let delta = I::new(new.0, new.1) - I::new(old.0, old.1);
    ensure!(delta.is_valid(), "invalid absolute gain");
    let pair = I::new(delta.lower().max(l), delta.upper().min(h));
    ensure!(pair.is_valid(), "paired and absolute gains disagree");
    Ok(Some((pair.lower(), pair.upper())))
}
