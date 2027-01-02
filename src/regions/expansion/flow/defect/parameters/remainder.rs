//! Write L(v)=X(0)+DX(0)v for the exact first-order trajectory.
//! The field on L has finite quadratic coefficients G_ij, supplied by
//! the regular anchored algebra. The difference X(v)−L(v) then solves
//! a linear inhomogeneous equation with Jacobian averaged over the line
//! from L(v) to X(v). A single Jacobian enclosure on a verified tube
//! works for every channel and every displacement in the requested box.
use super::{comparison, pairs, Family, I, J, N};

use super::super::super::super::{linear, Op, Program};

// Cancel only exact syntactically repeated terms in the field sum.
// All original operations remain live and are checked by the Jacobian.
fn sum(code: &Program, mask: usize, ids: &[usize]) -> Option<Vec<(usize, i32)>> {
    if code.results.len() < 2 {
        return None;
    }

    let mut count = vec![0_i32; ids.len()];
    for (i, &k) in code.results.iter().enumerate() {
        if mask & (1 << i) != 0 {
            let id = ids[k];
            count[id] = count[id].checked_add(1)?;
        }
    }
    let mut terms = Vec::new();
    for k in (0..count.len()).rev() {
        let c = count[k];
        if c == 0 {
            continue;
        }
        let mut put = |a: usize, s: i32| -> Option<()> {
            let j = ids[a];
            if j >= k {
                return None;
            }
            count[j] = count[j].checked_add(c.checked_mul(s)?)?;
            Some(())
        };
        use Op::*;
        match code.ops[k] {
            Add(i, j) => {
                put(i, 1)?;
                put(j, 1)?;
            }
            Sub(i, j) => {
                put(i, 1)?;
                put(j, -1)?;
            }
            Mul(i, j) if matches!(code.ops[i], Constant(1.)) => put(j, 1)?,
            Mul(i, j) | Div(i, j) if matches!(code.ops[j], Constant(1.)) => put(i, 1)?,
            Mul(i, j) if matches!(code.ops[i], Constant(-1.)) => put(j, -1)?,
            Mul(i, j) | Div(i, j) if matches!(code.ops[j], Constant(-1.)) => put(i, -1)?,
            _ => terms.push((k, c)),
        }
    }
    Some(terms)
}

use comparison::blocks::{meet, Channel, Relations, SETS};

pub(super) struct Plan {
    rows: Vec<Vec<(usize, i32)>>,
    source: Program,
    map: Vec<Vec<(usize, i32)>>,
}
impl Plan {
    pub(super) fn new(p: &Program) -> Option<Self> {
        if !(2..=N).contains(&p.results.len()) {
            return None;
        }
        let ids = linear::representatives(p);
        let mut rows = Vec::new();
        let mut map = Vec::new();
        let mut source = p.clone();
        for mask in 0..(1 << p.results.len()) {
            let row = sum(p, mask, &ids)?;
            let indices = row
                .iter()
                .map(|&(j, c)| {
                    let k = source
                        .results
                        .iter()
                        .position(|&i| i == j)
                        .unwrap_or_else(|| {
                            source.results.push(j);
                            source.results.len() - 1
                        });
                    (k, c)
                })
                .collect();
            rows.push(row);
            map.push(indices);
        }
        Some(Self { rows, source, map })
    }
}

impl Family<'_> {
    pub(super) fn remainder(
        &self,
        x: &[J],
        time: I,
        h: I,
        linear: &[J],
        end: &mut [J],
        carry: &super::Carry,
    ) -> Option<super::Carry> {
        let seg = self.segment;
        let v = seg.v;
        let n = x.len();
        let m = 1usize << n;
        let p = self.balance.as_ref();
        let iterations = 3;
        let data = super::chart::chart(seg, p.map_or(seg.rhs, |p| &p.source), linear, time, &[])?;
        if data.len() < n {
            return None;
        }
        let mut baseline = [I::ZERO; N];
        let mut margin = [0.; N];
        let mut channels = Vec::with_capacity(v.len() * (v.len() + 1) / 2);
        let mut error = [I::ZERO; N];
        for (k, (i, j)) in pairs(v.len()).enumerate() {
            let mut initial = [I::ZERO; N];
            let mut force = [I::ZERO; N];
            let scale = I::point(v[i].magnitude())
                * I::point(v[j].magnitude())
                * I::point(if i == j { 1. } else { 2. });
            if !scale.is_valid() {
                return None;
            }
            for a in 0..n {
                let c = x[a].curvature.get(k).copied().unwrap_or(I::ZERO);
                let g = h * data[a].0.curvature.get(k).copied().unwrap_or(I::ZERO);
                if !c.is_valid() || !g.is_valid() {
                    return None;
                }
                initial[a] = c;
                force[a] = g;
                error[a] = error[a] + scale * I::point(c.magnitude());
            }
            let mut old = [I::ZERO; SETS];
            let mut source = [I::ZERO; SETS];
            if let Some(plan) = p {
                for s in 1..m {
                    let j = s.trailing_zeros() as usize;
                    old[s] = old[s ^ (1 << j)] + initial[j];
                    source[s] = source[s ^ (1 << j)] + force[j];
                    if let Some(prev) = carry.0.get(k * m + s) {
                        old[s] = meet(old[s], *prev)?;
                    }
                    let z = plan.map[s].iter().fold(I::ZERO, |y, &(id, c)| {
                        y + I::point(f64::from(c))
                            * data[id].0.curvature.get(k).copied().unwrap_or(I::ZERO)
                    });
                    source[s] = meet(source[s], h * z)?;
                }
            }
            let absolute = |a: I| I::point(a.magnitude());
            channels.push(Channel {
                initial: initial.map(absolute),
                force: force.map(absolute),
                scale,
                old,
                source,
            });
        }
        for i in 0..n {
            baseline[i] = linear[i].range(v);
            if !baseline[i].is_valid() || !error[i].is_valid() {
                return None;
            }
            margin[i] = (error[i].upper() * 1.5)
                .max(1e-10 * baseline[i].magnitude())
                .max(f64::MIN_POSITIVE);
        }
        let mut pass = Vec::new();
        for _ in 0..6 {
            let mut range = baseline;
            for i in 0..n {
                range[i] = range[i] + I::symmetric(margin[i]);
                if !range[i].is_valid() {
                    return None;
                }
            }
            let (mut region, positive) = self.regional.inward(time, &range, &carry.1)?;
            for i in 0..n {
                region[i] = region[i].hull(baseline[i]);
            }
            let (jac, rates) = self
                .regional
                .jacobian_sum(time, &region, p.map(|a| &a.rows[..]))?;
            let proof = rates.and_then(|r| Relations::new(n, h, &jac, &r));
            let op = if channels.len() > 2 * n {
                comparison::Basis::new(n, &jac, h)
            } else {
                None
            };
            let mut tube = [I::ZERO; N];
            pass.clear();
            for (k, ch) in channels.iter().enumerate() {
                let bound = op
                    .as_ref()
                    .and_then(|b| b.apply(&ch.initial, &ch.force))
                    .or_else(|| comparison::transport(n, &jac, h, &ch.initial, &ch.force));
                if let Some(r) = &proof {
                    let (e, b) = r.advance(ch, bound.as_ref(), iterations)?;
                    pass.extend_from_slice(&e[..m]);
                    for a in 0..n {
                        tube[a] = tube[a] + ch.scale * I::point(b[1 << a].magnitude());
                        end[a].curvature[k] = e[1 << a];
                    }
                } else {
                    let b = bound?;
                    for a in 0..n {
                        tube[a] = tube[a] + ch.scale * I::point(b.tube[a]);
                        end[a].curvature[k] = I::symmetric(b.end[a]);
                    }
                }
            }
            let mut closed = true;
            for i in 0..n {
                if !tube[i].is_valid() {
                    return None;
                }
                if tube[i].upper() >= margin[i] {
                    margin[i] = 1.25 * tube[i].upper();
                    closed = false;
                }
            }
            if closed {
                return Some((pass, positive));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_only_exact_unit_factors_from_transfer_sums() {
        use Op::*;
        for c in [1., 1_f64.next_up()] {
            let p = Program {
                ops: vec![
                    State(0),
                    Constant(c),
                    Constant(-1.),
                    Mul(0, 1),
                    Div(3, 1),
                    Mul(2, 0),
                ],
                results: vec![4, 5],
            };
            assert_eq!(Plan::new(&p).unwrap().rows[3].is_empty(), c == 1.);
        }
    }
}
