//! Joint restrictions for several coordinates sharing one response scale.
//! The proof uses the actual signed row selected, even if the trial normal
//! or multiplier is a poor guess.
use super::{clip, coupling, planes::Common, price, Cell, Conflict, Node, OdeScaling, I};
use pharmsol::regions::{OdePatch, OdeScore};

pub(super) fn contract(node: &mut Node, scale: &OdeScaling, physical: &[(f64, f64)]) -> bool {
    if scale.partners.len() < 2 {
        return !node.windows.is_empty();
    }
    for _ in 0..2 {
        let Some(s) = node.windows.iter().map(|w| w.s).reduce(|a, b| a.hull(b)) else {
            return false;
        };
        for &(j, ratio) in &scale.partners {
            let k = I::new(physical[j].0, physical[j].1);
            let shape = if ratio { k * s } else { k / s };
            let Some(h) = clip(I::new(node.cell[j].0, node.cell[j].1), shape) else {
                return false;
            };
            node.cell[j] = (h.lower(), h.upper());
            node.windows.retain_mut(|w| {
                let Some(t) = clip(w.s, if ratio { h / k } else { k / h }) else {
                    return false;
                };
                w.s = t;
                true
            });
        }
    }
    !node.windows.is_empty()
}

struct Row {
    axis: usize,
    terms: Vec<f64>,
    limits: I,
}

// On the scale window let H=h+u, s=m+v. For H=Ks the
// physical inequality is Ls<=H<=Us, so H-lambda*s is contained
// in ([L,U]-lambda)[s]. For K=Hs, enclose m*u+h*v by
// [L,U]-h*m-[u][v]. Both use the same common scale displacement.
fn restrictions(
    scale: &OdeScaling,
    physical: &[(f64, f64)],
    center: &[f64],
    cell: &[(f64, f64)],
    d: &[I],
) -> Vec<Row> {
    let p = scale.pivot;
    let s = I::new(cell[p].0, cell[p].1);
    let m = s.midpoint();
    let mut rows = vec![];
    for &(k, ratio) in &scale.partners {
        let h = center[k];
        let (l, r) = physical[k];
        let bounds = I::new(l, r);
        let mut terms = vec![0.; cell.len()];
        let limits = if ratio {
            let slope = if h / m < l.midpoint(r) { l } else { r };
            terms[k] = 1.;
            terms[p] = -slope;
            (bounds - I::point(slope)) * s - I::point(h) + I::point(slope) * I::point(m)
        } else {
            terms[k] = m;
            terms[p] = h;
            bounds - I::point(h) * I::point(m) - d[k] * d[p]
        };
        if limits.is_valid() && terms[k] != 0. {
            rows.push(Row {
                axis: k,
                terms,
                limits,
            });
        }
    }
    rows
}

// General path for measured and censored log expansions, even when
// the ODE solver cannot provide independent Gaussian bands. Build an
// exponential chord on each complete trajectory, then add on the same
// displacement. Keep the scale quadratic and the part of each s*H
// term matching its linear slope. Bound the remaining terms once.
fn shared(scores: &[OdeScore], q: &[I], v: &[I], common: &Common, p: usize, s: I) -> Option<f64> {
    let n = v.len();
    let mut a = I::ZERO;
    let mut g = vec![I::ZERO; n];
    let mut c = vec![I::ZERO; n * (n + 1) / 2];
    // Dimensions and arithmetic are already checked by price::bounded.
    for (r, &reference) in scores.iter().zip(q) {
        let q = I::point(reference.lower());
        let range = r.bound - q;
        let h = I::point(range.upper());
        let top = h.fast_exp();
        if !range.is_valid() || !top.is_valid() {
            return None;
        }
        let beta = price::slope(I::point(range.lower()), h, top);
        a = a + top + beta * (r.log.value - q - h);
        if beta == I::ZERO {
            continue;
        }
        for (u, &x) in g.iter_mut().zip(&r.log.gradient) {
            *u = *u + beta * x;
        }
        for (u, &x) in c.iter_mut().zip(&r.log.curvature) {
            *u = *u + beta * x;
        }
    }
    // With s=m+v_p, g_j v_j = (g_j/m) s v_j − (g_j/m) v_p v_j.
    // The correction combines with 2 C_pj before interval evaluation.
    let m = I::point(s.midpoint());
    let mut b = g[p];
    a = a - b * m;
    g[p] = I::ZERO;
    for z in &mut g {
        *z = *z / m;
    }
    let mut d = I::ZERO;
    let mut k = 0;
    for i in 0..n {
        for j in i..n {
            let z = c[k];
            k += 1;
            if i == j && i == p {
                d = z;
                a = a + z * m.square();
                b = b - I::point(2.) * z * m;
            } else if i == j {
                a = a + z * v[i].square();
            } else {
                let t = if i == p {
                    g[j]
                } else if j == p {
                    g[i]
                } else {
                    I::ZERO
                };
                a = a + (I::point(2.) * z - t) * v[i] * v[j];
            }
        }
    }
    common.maximum(s, [a, b, d], &g, v).filter(|x| *x > 0.)
}

pub(super) fn cap(
    patch: &OdePatch,
    scale: &OdeScaling,
    physical: &[(f64, f64)],
    cell: &Cell,
    q: &[I],
    goal: f64,
    conflict: Option<&Conflict>,
) -> Option<f64> {
    let (scores, displacement) = patch.price_scores(cell).ok()?;
    let rows = restrictions(scale, physical, patch.anchor(), cell, &displacement);
    let slabs = rows
        .iter()
        .map(|r| price::Slab {
            row: &r.terms,
            limits: r.limits,
            pivot: r.axis,
        })
        .collect::<Vec<_>>();
    let target = I::point(goal).fast_exp().lower();
    let mut raw = price::bounded(&scores, q, &displacement, target, None, &slabs)?;
    if raw > target {
        let p = scale.pivot;
        let s = I::new(cell[p].0, cell[p].1);
        if let Some(h) = Common::new(scale, physical, cell, patch.anchor())
            .and_then(|u| shared(&scores, q, &displacement, &u, p, s))
        {
            raw = raw.min(h);
        }
    }
    let h = super::super::normal_log_upper(raw);
    coupling::tighten(h, scores.iter().map(|r| r.bound), q, conflict)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chord_aggregates_shape_scale_terms_before_maximizing() {
        use pharmsol::regions::OdeExpansion;
        let map = OdeScaling {
            pivot: 1,
            partners: vec![(0, true), (2, false)],
        };
        let limits = [(1., 2.), (0.5, 1.), (2., 3.)];
        let cell = [(1., 4.), (1., 2.), (1., 3.)];
        let group = Common::new(&map, &limits, &cell, &[1., 1., 1.]).unwrap();
        let v = [I::new(0., 3.), I::symmetric(0.5), I::new(0., 2.)];
        // log = 3s − sH0 + 2sH2 − 8.25 − (s−1.5)². Its maximum
        // on the physical image is zero. The rectangular shape and
        // scale relaxation permits log scores as large as 7.5.
        let row = OdeScore {
            bound: I::new(-8., 8.),
            log: OdeExpansion {
                value: I::point(-2.25),
                gradient: vec![-1.5, 4., 3.].into_iter().map(I::point).collect(),
                curvature: vec![0., -0.5, 0., -1., 1., 0.]
                    .into_iter()
                    .map(I::point)
                    .collect(),
            },
        };
        let z = shared(&[row], &[I::ZERO], &v, &group, 1, I::new(1., 2.)).unwrap();
        let truth = 0.5 * (8_f64.exp() + (-8_f64).exp());
        assert!(z >= truth && z - truth < 1e-9, "{z} vs {truth}");
    }

    #[test]
    fn one_scale_satisfies_every_derived_row_after_recentering() {
        let map = OdeScaling {
            pivot: 1,
            partners: vec![(0, true), (2, false)],
        };
        let limits = [(0.25, 1.25), (0.5, 2.), (0.25, 1.25)];
        let cell = map.transform(&limits).unwrap();
        let center = [0.6, 1.25, 1.4];
        let mut part = cell.clone();
        part[1] = (0.75, 1.);
        let mids = [center[0], 0.875, center[2]];
        let v = part
            .iter()
            .zip(mids)
            .map(|(&(a, b), m)| I::new(a, b) - I::point(m))
            .collect::<Vec<_>>();
        let rows = restrictions(&map, &limits, &center, &part, &v);
        assert_eq!(rows.len(), 2);
        for i in 0..=16 {
            let s = 0.75 + i as f64 / 64.;
            for j in 0..=16 {
                let k = 0.25 + j as f64 / 16.;
                let a = [k * s - mids[0], s - mids[1], k / s - mids[2]];
                for row in &rows {
                    let z = row.terms.iter().zip(a).map(|(u, v)| u * v).sum::<f64>();
                    assert!(row.limits.contains(z));
                }
            }
        }
    }
}
