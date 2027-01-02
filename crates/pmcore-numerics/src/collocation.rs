//! Verified error transport along a candidate collocation polynomial.
//!
//! This is an optional shortcut at a point or on a parameter box. The
//! nonlinear solve is untrusted. We bound its continuous residual on the
//! entire slab and transport it with a positive comparison system.
use crate::{algebra::Unary, Interval as I, OdeExpansion as J};

pub mod comparison;
pub mod parameters;
mod polynomial;
mod trial;

/// Maximum number of state components per system.
pub const N: usize = 4;
const M: usize = 12;
const TICKS: u64 = 1 << 52;
pub type Vector<T> = [T; N];
pub type Matrix<T> = [Vector<T>; N];
type Path = [[f64; M]; N];

#[derive(Clone, Copy)]
pub enum Input {
    Fixed(I),
    Clock(I, I),
    X(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Smooth(Unary, usize),
}

fn numerical(f: Unary, x: f64) -> (f64, f64) {
    match f {
        Unary::Exp => {
            let y = x.exp();
            (y, y)
        }
        Unary::Log => (x.ln(), 1. / x),
        Unary::Sqrt => {
            let y = x.sqrt();
            (y, 0.5 / y)
        }
        Unary::Sin => (x.sin(), x.cos()),
        Unary::Cos => (x.cos(), -x.sin()),
    }
}

/// A topologically ordered tape for one to four states. Operand indices
/// refer to earlier rows, state indices to the initial vector and each
/// output to a tape row. The caller supplies an enclosure for each input.
pub struct Equation<'a> {
    pub tape: Vec<Input>,
    pub outputs: &'a [usize],
}

struct Accepted {
    end: Vector<I>,
    local: f64,
    tube: Vector<f64>,
    residual: polynomial::Residual,
}

impl Equation<'_> {
    #[cfg(test)]
    fn verify(&self, start: Vector<I>, t: I, h: I, coeff: &Path) -> Option<Accepted> {
        self.verify_step(start, t, h, coeff, &start.map(|x| x.magnitude().min(1.)))
    }

    fn verify_step(
        &self,
        start: Vector<I>,
        t: I,
        h: I,
        coeff: &Path,
        reference: &Vector<f64>,
    ) -> Option<Accepted> {
        let n = self.outputs.len();
        let data = self.residual(start, t, h, coeff)?;
        let mut incoming = [I::ZERO; N];
        let mut margin = [0.; N];
        for i in 0..n {
            let mismatch = start[i] - I::point(start[i].midpoint()) - data.input[i];
            if !mismatch.is_valid() {
                return None;
            }
            incoming[i] = I::point(mismatch.magnitude());
            // Only a first guess. A common absolute radius can cross a
            // pole in a second state measured in much smaller units.
            let seed = (1e-10 * data.range[i].magnitude()).max(f64::MIN_POSITIVE);
            margin[i] = (2. * incoming[i].upper()).max(seed);
        }
        let time = t + h * I::new(0., 1.);
        for _ in 0..3 {
            let mut domain = data.range;
            for i in 0..n {
                domain[i] = domain[i] + I::symmetric(margin[i]);
                if !domain[i].is_valid() {
                    return None;
                }
            }
            let jac = self.jacobian(time, &domain)?;
            let bound = comparison::transport(n, &jac, h, &incoming, &data.error)?;
            let mut local = 0_f64;
            let mut inside = true;
            let mut end = [I::ZERO; N];
            for i in 0..n {
                if bound.tube[i] >= margin[i] {
                    margin[i] = 1.25 * bound.tube[i];
                    inside = false;
                }
                end[i] = data.end[i] + I::symmetric(bound.end[i]);
                if !end[i].is_valid() {
                    return None;
                }
                // Keep the entire outward error in end. Only the step
                // controller uses this relative-to-amplitude target.
                let scale = data.range[i].magnitude().max(reference[i]);
                let scale = if scale > 0. { scale } else { 1. };
                local = local.max(bound.local[i] / scale);
            }
            if inside {
                return Some(Accepted {
                    end,
                    local,
                    tube: bound.tube,
                    residual: data,
                });
            }
        }
        None
    }

    pub fn integrate(
        &self,
        x: &[J],
        from: I,
        duration: I,
        goal: f64,
        limit: usize,
        attempts: &mut usize,
    ) -> Option<Vec<J>> {
        self.sweep(x, from, duration, goal, (limit, attempts), None)
    }

    pub fn sweep(
        &self,
        x: &[J],
        from: I,
        duration: I,
        goal: f64,
        (limit, attempts): (usize, &mut usize),
        mut family: Option<&mut dyn parameters::ParameterFamily>,
    ) -> Option<Vec<J>> {
        let n = self.outputs.len();
        let mut jets = family.as_ref().map(|_| x.to_vec());
        if x.len() != n || !duration.is_valid() || !from.is_valid() || duration.lower() <= 0. {
            return None;
        }
        let mut start = [I::ZERO; N];
        for (z, y) in start.iter_mut().zip(x) {
            *z = y.value;
        }
        let derivatives = self.jacobian(from, &start)?;
        let rate = derivatives[..n]
            .iter()
            .flat_map(|r| &r[..n])
            .map(|v| v.magnitude())
            .fold(0., f64::max);
        let rigidity = duration.magnitude() * rate;
        if !rigidity.is_finite() {
            return None;
        }
        // A small value defect need not imply tight parameter curvature.
        // On a failed Taylor occasion a second pass may use the more
        // robust signed enclosure even for short transfers.
        match &mut family {
            Some(model) => {
                if !model.select(rigidity) {
                    return None;
                }
            }
            None if rigidity < 8. => return None,
            None => {}
        }
        // This only proposes the first step. A large one-way transfer
        // changes with the choice of state units. The diagonal and the
        // geometric means of reciprocal couplings do not.
        let mut intrinsic = 0_f64;
        for (i, row) in derivatives[..n].iter().enumerate() {
            intrinsic = intrinsic.max(row[i].magnitude());
            for (&forward, other) in row[..i].iter().zip(&derivatives) {
                let pair = forward.magnitude().sqrt() * other[i].magnitude().sqrt();
                intrinsic = intrinsic.max(pair);
            }
        }
        let estimate = if intrinsic > 0. && 8. * intrinsic < rate {
            duration.magnitude() * intrinsic
        } else {
            rigidity
        };
        let mut ticks = ((TICKS as f64 / estimate.max(1.)) as u64).clamp(1, TICKS);
        // Preserve the usual absolute floor for large states. For
        // smaller states, remember the largest accepted amplitude on
        // this segment so terminal decay need not resolve relative to zero.
        let mut reference = start.map(|x| x.magnitude().min(1.));
        let mut done = 0u64;
        let mut failed = 0;
        while done < TICKS {
            if *attempts >= limit {
                return None;
            }
            *attempts += 1;
            ticks = ticks.min(TICKS - done);
            let scaled = |u: u64| duration * I::point((u as f64) / (TICKS as f64));
            let t = from + scaled(done);
            let h = scaled(ticks);
            let verified = self
                .solve(start, t.midpoint(), h.midpoint())
                .and_then(|path| {
                    let step = self.verify_step(start, t, h, &path, &reference)?;
                    if step.local <= goal {
                        if let Some(model) = family.as_deref_mut() {
                            jets = Some(self.step(jets.as_ref()?, t, h, &path, &step, model)?);
                        }
                    }
                    Some(step)
                });
            let mut ratio = 0.25;
            let mut accepted = false;
            if let Some(step) = verified {
                if step.local <= goal {
                    start = step.end;
                    for i in 0..n {
                        reference[i] = reference[i].max(start[i].magnitude().min(1.));
                    }
                    done += ticks;
                    accepted = true;
                }
                ratio = (0.88 * (goal / step.local.max(f64::MIN_POSITIVE)).powf(1. / M as f64))
                    .clamp(0.125, 4.);
            }
            if !accepted {
                if ticks == 1 || failed >= 12 {
                    return None;
                }
                failed += 1;
                ratio = ratio.min(0.75);
            } else {
                failed = 0;
            }
            ticks = ((ratio * ticks as f64) as u64).clamp(1, TICKS);
        }
        Some(jets.unwrap_or_else(|| start[..n].iter().copied().map(J::constant).collect()))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod adversarial;

#[cfg(test)]
mod scaled;
