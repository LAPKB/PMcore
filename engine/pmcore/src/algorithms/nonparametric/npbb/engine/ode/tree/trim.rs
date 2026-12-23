//! Shrink a stale chart cell before buying a new Taylor patch. Every
//! removed strip must first be priced with the existing trajectory jets.
use super::{Conflict, Node, OdeWork, I};

pub(super) fn prune(
    node: &mut Node,
    q: &[I],
    goal: f64,
    maximum: &mut f64,
    work: &mut OdeWork,
    limit: usize,
    conflict: Option<&Conflict>,
) -> bool {
    let (Some(p), Some(c)) = (node.patch.as_ref(), node.chart.as_ref()) else {
        return false;
    };
    if node.depth < 2 || !node.upper.is_finite() {
        return false;
    }
    // Consider the more sensitive half of chart directions. Try removing
    // the half-interval farther from the origin. Both choices affect cost
    // only. The origin may be an uninformative midpoint or a fitted site.
    let mut order = (0..node.cell.len()).collect::<Vec<_>>();
    let size = |j: usize| (node.cell[j].1 - node.cell[j].0) * c.priority[j];
    order.sort_by(|&a, &b| size(b).total_cmp(&size(a)));
    let mut changed = false;
    for &j in order.iter().take(order.len().div_ceil(2)) {
        if work.boxes >= limit {
            break;
        }
        let (lo, hi) = node.cell[j];
        let at = lo.midpoint(hi);
        if !(lo < at && at < hi) {
            continue;
        }
        let mut strip = node.cell.clone();
        strip[j] = if at >= 0. { (at, hi) } else { (lo, at) };
        work.boxes += 1;
        if c.contract(&mut strip) {
            work.reused += 1;
            let Some(cap) = p.cap(&strip, q, goal, Some(c), conflict) else {
                continue;
            };
            if !cap.is_finite() || cap > goal {
                continue;
            }
            *maximum = maximum.max(cap);
        }
        // The rejected strip is either physically empty or accounted
        // for in maximum. Retain the common face in the surviving half.
        node.cell[j] = if at >= 0. { (lo, at) } else { (at, hi) };
        if !c.contract(&mut node.cell) {
            return true;
        }
        if node.cell.iter().any(|&(l, h)| l > 0. || h < 0.) {
            node.indices.clear();
        }
        changed = true;
    }
    if changed && work.boxes < limit {
        work.boxes += 1;
        work.reused += 1;
        if let Some(cap) = p.cap(&node.cell, q, goal, Some(c), conflict) {
            node.upper = node.upper.min(cap);
            if node.upper <= goal {
                *maximum = maximum.max(node.upper);
                return true;
            }
        }
    }
    false
}
