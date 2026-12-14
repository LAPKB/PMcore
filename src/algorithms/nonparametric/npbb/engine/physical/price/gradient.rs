//! Use necessary zero derivatives as constraints on the same six
//! displacements used by the shared price majorant.
use super::*;

pub(super) enum Contact {
    Retain,
    Excluded,
    Bounded(f64),
}

pub(super) fn intersect(
    problem: &Problem,
    d: &Domain,
    rows: &[Readout],
    linear: &Linear,
    term: &Term,
    x: &mut chart::State,
    contact: Option<(Upper, Vec<Affine>, I, f64)>,
) -> Option<Contact> {
    let interior = |i: usize| {
        problem.chart.root[i].lower() < x[i].lower() && x[i].upper() < problem.chart.root[i].upper()
    };
    if !interior(9) || width(x[0]) + width(x[1]) > 0.04 {
        return Some(Contact::Retain);
    }
    let mut equations = [Affine::ZERO; 2];
    equations[0].error = -term.dual;
    let [e, l] = linear.first;
    // Choose a second feasible direction. When both S and beta are
    // free use the fast component. Otherwise try an unblocked rate
    // with strictly positive mass and a nonvanishing anchor slope.
    let mut second = interior(8);
    let mut zone = Vec::new();
    if second {
        let mut field = linear.field[2];
        field.add_scaled(l, d.at[2].h);
        let k = d.state[5];
        equations[1].error = e + field.range(k - p(k.midpoint()))?;
        for (i, &late) in problem.table.late.iter().enumerate() {
            let v = d.at[2].residual[i].val;
            zone.push(if late { v + d.f } else { v + I::ONE });
        }
    } else {
        let a = d.alpha;
        let b = d.beta;
        let o = I::ONE;
        let c = [a * (o - b), (o - a) * (o - b), b];
        for (j, pair) in [[10, 12], [10, 11], [11, 12]].into_iter().enumerate() {
            if !(interior(j + 3) && pair.into_iter().all(interior) && c[j].lower() > 0.) {
                continue;
            }
            let r = &d.at[j];
            let u = if j < 2 { r.l } else { r.e };
            if u.slope.contains(0.) {
                continue;
            }
            let h = valid(r.h.val + (u.val / u.slope) * r.h.slope)?;
            let q = valid(u.val / u.slope)?;
            let field = linear.field[j];
            let k = d.state[3 + j];
            let dx = k - p(k.midpoint());
            let slope = both(field.slope, field.first + field.second * dx)?;
            let base = if j < 2 { l + e * h } else { e + l * h };
            equations[1].error = valid(base + field.range(dx)? + q * slope)?;
            for (i, &late) in problem.table.late.iter().enumerate() {
                let v = r.residual[i];
                let fixed = if late == (j < 2) { o } else { h };
                zone.push(fixed + v.val + q * v.slope);
            }
            second = true;
            break;
        }
    }
    let fast = |i: usize| zone[i];
    for person in &problem.patients {
        let mut z_scale = I::ZERO;
        let mut z_fast = I::ZERO;
        let mut dist = I::ZERO;
        for r in &person.rows {
            let u = &rows[r.design];
            let z = (r.observed - u.prediction) * r.precision;
            let der = if person.log_scale {
                r.precision / u.range
            } else {
                r.precision
            };
            let k = if person.log_scale {
                r.precision
            } else {
                der * u.range
            };
            z_scale = z_scale + z * k;
            if second {
                z_fast = z_fast + z * der * fast(r.design);
            }
            dist = dist + z.square();
        }
        let fx = valid(exp(person.log_factor - p(0.5) * dist))?;
        for r in &person.rows {
            let u = &rows[r.design];
            let z = (r.observed - u.prediction) * r.precision;
            let der = if person.log_scale {
                r.precision / u.range
            } else {
                r.precision
            };
            let corr = if person.log_scale {
                -r.precision
            } else {
                z - der * u.range
            };
            equations[0].add(fx * der * (z * z_scale + corr), &u.planar);
            if second {
                let extra = if person.log_scale {
                    z / r.precision
                } else {
                    I::ZERO
                };
                equations[1].add(
                    fx * der * (z * z_fast - (I::ONE + extra) * der * fast(r.design)),
                    &u.planar,
                );
            }
        }
    }
    let coords = [d.a, d.b, d.state[2], d.state[3], d.state[4], d.state[5]];
    let weights = [
        I::ONE,
        I::ONE,
        d.b,
        d.w * d.share,
        d.w * (I::ONE - d.share),
        d.z,
    ];
    let mut box_u = [I::new(-1., 1.); 6];
    for _ in 0..2 {
        if let Some((_, cuts, _, _)) = &contact {
            for cut in cuts {
                // q*u+b >= 0. Keep every possible displacement.
                let mut prefix = [cut.error; 7];
                for j in 0..6 {
                    prefix[j + 1] = prefix[j] + cut.basis[j] * box_u[j];
                }
                if valid(prefix[6])?.upper() < 0. {
                    return Some(Contact::Excluded);
                }
                if prefix[6].lower() >= 0. {
                    continue;
                }
                let mut suffix = I::ZERO;
                for j in (0..6).rev() {
                    let a = valid(cut.basis[j])?;
                    let v = valid(prefix[j] + suffix)?;
                    if !a.contains(0.) {
                        let edge = valid(-v / a)?;
                        let axis = &mut box_u[j];
                        let (lo, hi) = if a.lower() > 0. {
                            (axis.lower().max(edge.lower()), axis.upper())
                        } else {
                            (axis.lower(), axis.upper().min(edge.upper()))
                        };
                        if lo > hi {
                            return Some(Contact::Excluded);
                        }
                        *axis = I::new(lo, hi);
                    }
                    suffix = suffix + a * box_u[j];
                }
            }
        }
        for eq in equations.iter().take(1 + usize::from(second)) {
            let mut prefix = [eq.error; 7];
            for j in 0..6 {
                prefix[j + 1] = prefix[j] + eq.basis[j] * box_u[j];
            }
            if !valid(prefix[6])?.contains(0.) {
                return Some(Contact::Excluded);
            }
            let mut suffix = I::ZERO;
            for j in (0..6).rev() {
                let a = valid(eq.basis[j])?;
                if !a.contains(0.) && !clip(&mut box_u[j], -(prefix[j] + suffix) / a)? {
                    return Some(Contact::Excluded);
                }
                suffix = suffix + a * box_u[j];
            }
        }
        if second {
            let [a, b] = equations;
            let det = valid(a.basis[0] * b.basis[1] - a.basis[1] * b.basis[0])?;
            if !det.contains(0.) {
                let [r, s] =
                    equations.map(|q| (2..6).fold(q.error, |v, j| v + q.basis[j] * box_u[j]));
                if !clip(&mut box_u[0], (s * a.basis[1] - r * b.basis[1]) / det)?
                    || !clip(&mut box_u[1], (r * b.basis[0] - s * a.basis[0]) / det)?
                {
                    return Some(Contact::Excluded);
                }
            }
        }
    }
    if let Some((joint, mut cuts, basic, goal)) = contact {
        for eq in equations.iter().take(1 + usize::from(second)) {
            cuts.push(*eq);
            cuts.push(Affine {
                basis: eq.basis.map(|u| -u),
                error: -eq.error,
            });
        }
        // Use the entire narrowed box even when a mass is too small
        // to transport its displacement back to a useful rate interval.
        if box_u.iter().any(|&u| width(u) < 1.6) {
            let reduced = joint.recentered(box_u, &mut cuts)?;
            let sc = reduced.limit()?;
            let sc = reduced
                .constrained(&cuts)
                .map_or(sc.upper(), |c| c.upper().min(sc.upper()));
            let bound = valid(basic + p(sc))?.upper();
            if bound <= goal {
                return Some(Contact::Bounded(bound));
            }
        } else if let Some(z) = joint.constrained(&cuts) {
            let bound = valid(basic + z)?.upper();
            if bound <= goal {
                return Some(Contact::Bounded(bound));
            }
        }
    }
    for i in 0..6 {
        if width(box_u[i]) > 1.92 || weights[i].lower() <= 0. {
            continue;
        }
        let c = p(coords[i].midpoint());
        let delta = p(valid(coords[i] - c)?.magnitude());
        let mut u = c + box_u[i] * (delta * p(weights[i].upper())) / weights[i];
        if !clip(&mut u, coords[i])? {
            return Some(Contact::Excluded);
        }
        let range = if i < 2 { ln(u) } else { u };
        if (i < 3 || width(range) < 0.6 * width(x[i])) && !clip(&mut x[i], range)? {
            return Some(Contact::Excluded);
        }
    }
    Some(Contact::Retain)
}
