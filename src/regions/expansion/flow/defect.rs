//! Translate the model into a collocation tape and charge the original
//! per-segment limits against the shared integration budget.
use super::super::{algebra::Unary, precision::Dispatch};
use super::{Op, Segment, I, J};

use pmcore_numerics::collocation::{comparison, Equation, Input, N};
pub(super) mod parameters;

fn function(op: Op) -> Option<(Unary, usize)> {
    Some(match op {
        Op::Exp(i) => (Unary::Exp, i),
        Op::Ln(i) | Op::PowLog(i, _) => (Unary::Log, i),
        Op::Sqrt(i) => (Unary::Sqrt, i),
        Op::Sin(i, _) => (Unary::Sin, i),
        Op::Cos(i, _) => (Unary::Cos, i),
        _ => return None,
    })
}

fn eligible(ops: &[Op]) -> bool {
    ops.iter().any(|&op| {
        matches!(op, Op::Div(..) | Op::Mul(..) | Op::Square(_)) || function(op).is_some()
    })
}

// Retain every operation, even one whose coefficient may vanish.
// State-independent powers have already been enclosed by Folded.
fn equation<'a>(segment: &'a Segment<'_>) -> Option<Equation<'a>> {
    use Input::*;
    let n = segment.rhs.results.len();
    if !segment.v.is_empty() || !(1..=N).contains(&n) {
        return None;
    }
    let mut tape: Vec<Input> = Vec::with_capacity(segment.rhs.ops.len());
    let mut nonlinear = false;
    for &op in &segment.rhs.ops {
        let at = segment.at;
        let make =
            |i: usize, j: usize, code: fn(usize, usize) -> Input, compose: fn(I, I) -> I| match (
                tape[i], tape[j],
            ) {
                (Fixed(a), Fixed(b)) => Fixed(compose(a, b)),
                _ => code(i, j),
            };
        let row = match op {
            Op::State(i) if i < n => X(i),
            Op::Constant(c) => Fixed(I::point(c)),
            Op::Parameter(i) => Fixed(segment.params.get(i)?.value),
            Op::Rate(i) => Fixed(*at.rates.get(i)?),
            Op::Time => Clock(I::ZERO, I::ONE),
            Op::Covariate(i) => {
                let &(a, b) = at.covariates.get(i)?;
                if b == I::ZERO {
                    Fixed(a)
                } else {
                    Clock(a, b)
                }
            }
            Op::Add(i, j) => make(i, j, Add, |a, b| a + b),
            Op::Sub(i, j) => make(i, j, Sub, |a, b| a - b),
            Op::Mul(i, j) => {
                nonlinear |= !matches!(tape[i], Fixed(_)) && !matches!(tape[j], Fixed(_));
                make(i, j, Mul, |a, b| a * b)
            }
            Op::Square(i) => {
                nonlinear |= !matches!(tape[i], Fixed(_));
                make(i, i, Mul, |a, _| a.square())
            }
            Op::Div(i, j) => {
                if let Fixed(den) = tape[j] {
                    if den.contains(0.) {
                        return None;
                    }
                } else {
                    nonlinear = true;
                }
                make(i, j, Div, |a, b| a / b)
            }
            _ => {
                let (f, i) = function(op)?;
                if let Fixed(z) = tape[i] {
                    Fixed(f.value(z))
                } else {
                    nonlinear = true;
                    Smooth(f, i)
                }
            }
        };
        if matches!(row,Fixed(v) if !v.is_valid()) {
            return None;
        }
        tape.push(row);
    }
    nonlinear.then_some(Equation {
        tape,
        outputs: &segment.rhs.results,
    })
}

pub(super) fn integrate(
    segment: &Segment<'_>,
    x: &[J],
    from: I,
    duration: I,
    attempts: &mut usize,
) -> Option<Vec<J>> {
    if !segment.v.is_empty() || !eligible(&segment.rhs.ops) {
        return None;
    }
    let room = segment.config.max_attempts.checked_sub(*attempts)?;
    if room < 4 {
        return None;
    }
    let limit = *attempts + (room / 2).min(512);
    equation(segment)?.integrate(
        x,
        from,
        duration,
        segment.config.remainder_target,
        limit,
        attempts,
    )
}
