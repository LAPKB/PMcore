//! Evaluate smooth static instructions with both an anchored jet and
//! the natural interval range. Intersect these two independent bounds
//! for each intermediate, including the actual quotient denominator.
use super::super::super::super::algebra::{Algebra, Core, Term};
use super::super::super::Program;
use super::{Op, Segment, I, J};

pub(super) fn chart(
    seg: &Segment<'_>,
    program: &Program,
    x: &[J],
    time: I,
    ranges: &[I],
) -> Option<Vec<(J, I)>> {
    use Op::*;
    let a = Algebra {
        v: seg.v,
        delta: &[],
    };
    let mut v = Vec::<Term>::with_capacity(program.ops.len());
    for &op in &program.ops {
        let at = |j: usize| v[j].core.clone();
        let product = |i: usize, j: usize| {
            let mut r = Core::constant(I::ZERO);
            r.product(I::ONE, &v[i], &v[j]);
            r
        };
        let (row, range) = match op {
            Constant(c) => (Core::constant(I::point(c)), None),
            Parameter(j) => (Core::from(seg.params.get(j)?.clone()), None),
            Rate(j) => (Core::constant(*seg.at.rates.get(j)?), None),
            Covariate(j) => {
                let &(c, b) = seg.at.covariates.get(j)?;
                (Core::constant(c + b * time), None)
            }
            Time => (Core::constant(time), None),
            State(j) => (Core::from(x.get(j)?.clone()), ranges.get(j).copied()),
            Add(i, j) | Sub(i, j) => {
                let sign = if matches!(op, Add(..)) {
                    I::ONE
                } else {
                    -I::ONE
                };
                let mut y = at(i);
                y.axpy(sign, &v[j].core);
                (y, Some(v[i].range() + sign * v[j].range()))
            }
            Square(i) => (product(i, i), Some(v[i].range().square())),
            Mul(i, j) => (product(i, j), Some(v[i].range() * v[j].range())),
            Div(i, j) => (a.quotient(at(i), &v[j])?, Some(v[i].range() / v[j].range())),
            _ => {
                let (u, i) = super::super::function(op)?;
                (a.unary(u, &v[i])?, Some(u.value(v[i].range())))
            }
        };
        let mut y = a.finish(row)?;
        if let Some(r) = range {
            y.constrain(r)?;
        }
        v.push(y);
    }
    Some(
        program
            .results
            .iter()
            .map(|&j| (v[j].full().clone(), v[j].range()))
            .collect(),
    )
}
