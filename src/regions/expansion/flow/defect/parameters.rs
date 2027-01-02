//! Verified extension of a stiff smooth flow to a parameter box.
//!
//! The three layers are deliberately triangular. First bound a nominal
//! solution. Transport its first variations with the same signed Jacobian
//! comparison, including the error of evaluating on the nominal polynomial.
//! Finally transport second-order finite differences on the entire box.
//! No differentiation of a Newton iterate or a step controller is trusted.
use super::super::pairs;
use super::{comparison, Dispatch, Equation, Input, Op, Segment, I, J, N};
use pmcore_numerics::collocation::parameters::{slope, Column, ParameterFamily};
mod chart;
pub(super) type Carry = (Vec<I>, Vec<bool>);
mod remainder;

pub(super) struct Family<'a> {
    segment: &'a Segment<'a>,
    dispatch: &'a mut Dispatch,
    carry: &'a mut Carry,
    regional: Equation<'a>,
    columns: Vec<Column>,
    balance: Option<remainder::Plan>,
}
fn constant_clock(u: &J) -> bool {
    u.value.is_valid() && u.gradient.iter().chain(&u.curvature).all(|&x| x == I::ZERO)
}

impl<'a> Family<'a> {
    // Singleton AD checks use a one-ulp neighborhood. Measure its
    // physical width after applying the parameter map.
    pub(super) fn derivative_probe(&self) -> bool {
        self.segment.params.iter().all(|p| {
            let span = p
                .gradient
                .iter()
                .zip(self.segment.v)
                .map(|(g, v)| g.magnitude() * v.magnitude())
                .sum::<f64>();
            span <= 4. * f64::EPSILON * p.value.magnitude().max(1.)
        })
    }

    // Fold parameter-only subexpressions once. Both tapes keep the same
    // state, clock and quotient nodes. Every use of a fixed coefficient
    // in the regional Jacobian must cover its FULL parameter range.
    fn new(
        segment: &'a Segment<'a>,
        dispatch: &'a mut Dispatch,
        carry: &'a mut Carry,
    ) -> Option<(Equation<'a>, Self)> {
        use Op::*;
        let n = segment.rhs.results.len();
        if !(1..=N).contains(&n) || !(1..=10).contains(&segment.v.len()) {
            return None;
        }
        let mut fixed = Vec::<bool>::with_capacity(segment.rhs.ops.len());
        let mut ids = Vec::new();
        let mut nonlinear = false;
        for (r, &op) in segment.rhs.ops.iter().enumerate() {
            let yes = match op {
                Parameter(_) | Constant(_) | Rate(_) => true,
                Time | State(_) => false,
                Covariate(i) => segment.at.covariates.get(i)?.1 == I::ZERO,
                Div(i, j) => {
                    nonlinear |= !fixed[j];
                    fixed[i] && fixed[j]
                }
                Mul(i, j) => {
                    nonlinear |= !fixed[i] && !fixed[j];
                    fixed[i] && fixed[j]
                }
                Add(i, j) | Sub(i, j) | PowLog(i, j) => fixed[i] && fixed[j],
                Square(i) | Exp(i) | Sqrt(i) | Ln(i) | Cos(i, _) | Sin(i, _) => fixed[i],
                _ => return None,
            };
            nonlinear |= !yes && (matches!(op, Square(_)) || super::function(op).is_some());
            fixed.push(yes);
            if yes {
                ids.push(r);
            }
        }
        if !nonlinear {
            return None;
        }
        let values = chart::chart(segment, &segment.rhs.slice(&ids), &[], I::ZERO, &[])?;
        if values.len() != ids.len() {
            return None;
        }
        let mut iter = values.into_iter();
        let mut center = Vec::with_capacity(fixed.len());
        let mut region = Vec::with_capacity(fixed.len());
        let mut columns = (0..segment.v.len())
            .map(|_| Column {
                initial: [I::ZERO; N],
                fixed: vec![I::ZERO; fixed.len()],
            })
            .collect::<Vec<_>>();
        for (j, (&op, is_fixed)) in segment.rhs.ops.iter().zip(fixed).enumerate() {
            if is_fixed {
                let (u, full) = iter.next()?;
                if !u.valid() || !full.is_valid() {
                    return None;
                }
                center.push(Input::Fixed(u.value));
                region.push(Input::Fixed(full));
                for (k, col) in columns.iter_mut().enumerate() {
                    col.fixed[j] = slope(&u, k);
                }
                continue;
            }
            let row = match op {
                State(i) if i < n => Input::X(i),
                Time => Input::Clock(I::ZERO, I::ONE),
                Covariate(i) => {
                    let &(a, b) = segment.at.covariates.get(i)?;
                    Input::Clock(a, b)
                }
                Add(i, k) => Input::Add(i, k),
                Sub(i, k) => Input::Sub(i, k),
                Mul(i, k) => Input::Mul(i, k),
                Square(i) => Input::Mul(i, i),
                Div(i, k) => Input::Div(i, k),
                _ => {
                    let (f, i) = super::function(op)?;
                    Input::Smooth(f, i)
                }
            };
            center.push(row);
            region.push(row);
        }
        let outputs = &segment.rhs.results;
        let nominal = Equation {
            tape: center,
            outputs,
        };
        Some((
            nominal,
            Self {
                segment,
                dispatch,
                carry,
                regional: Equation {
                    tape: region,
                    outputs,
                },
                columns,
                balance: remainder::Plan::new(segment.rhs),
            },
        ))
    }
}

impl ParameterFamily for Family<'_> {
    fn select(&mut self, rigidity: f64) -> bool {
        self.dispatch.defect(rigidity, self.derivative_probe())
    }
    fn columns(&self) -> &[Column] {
        &self.columns
    }
    fn finish(&mut self, x: &[J], time: I, h: I, tube: &[J], mut end: Vec<J>) -> Option<Vec<J>> {
        let next = self.remainder(x, time, h, tube, &mut end, self.carry)?;
        end.iter()
            .all(|u| u.valid() && u.range(self.segment.v).is_valid())
            .then_some(())?;
        *self.carry = next;
        Some(end)
    }
}

#[cfg(test)]
pub(in super::super) fn integrate(
    segment: &Segment<'_>,
    x: &[J],
    from: &J,
    duration: &J,
    attempts: &mut usize,
) -> Option<Vec<J>> {
    propagate(
        segment,
        x,
        from,
        duration,
        attempts,
        &mut (
            vec![],
            x.iter().map(|u| u.range(segment.v).lower() >= 0.).collect(),
        ),
        &mut super::Dispatch::Rescue,
    )
}
pub(in super::super) fn propagate(
    segment: &Segment<'_>,
    x: &[J],
    from: &J,
    duration: &J,
    attempts: &mut usize,
    carry: &mut Carry,
    dispatch: &mut super::Dispatch,
) -> Option<Vec<J>> {
    if segment.v.is_empty()
        || x.len() > N
        || !constant_clock(from)
        || !constant_clock(duration)
        || !super::eligible(&segment.rhs.ops)
    {
        return None;
    }
    let room = segment.config.max_attempts.checked_sub(*attempts)?;
    if room == 0 {
        return None;
    }
    let (nominal, mut family) = Family::new(segment, dispatch, carry)?;
    // A replay with exactly the measured work budget must be able to
    // use every previously accepted panel. Keep the per-segment cap.
    let limit = *attempts + room.min(512);
    nominal.sweep(
        x,
        from.value,
        duration.value,
        segment.config.remainder_target,
        (limit, attempts),
        Some(&mut family),
    )
}

#[cfg(test)]
mod adversarial;
