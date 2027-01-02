//! Transport first variations along a verified nominal path. A parameter
//! family supplies the input columns and encloses the nonlinear remainder.
use super::{comparison, Accepted, Equation, Input, Path, Vector, I, J, N};
mod chart;
mod variation;

pub struct Column {
    pub initial: Vector<I>,
    pub fixed: Vec<I>,
}

pub fn slope(x: &J, j: usize) -> I {
    x.gradient.get(j).copied().unwrap_or(I::ZERO)
}

/// Coupling to the caller's parameter map and remainder enclosure.
pub trait ParameterFamily {
    /// Decide whether to attempt a sweep at this stiffness.
    fn select(&mut self, rigidity: f64) -> bool;
    /// One variation column per parameter, in the order used by the jets.
    fn columns(&self) -> &[Column];
    /// Include the remaining parameter error on the whole step. Return
    /// None on failure, preserving the last accepted step's carry.
    fn finish(&mut self, x: &[J], time: I, h: I, tube: &[J], end: Vec<J>) -> Option<Vec<J>>;
}

impl Equation<'_> {
    pub(super) fn step(
        &self,
        x: &[J],
        t: I,
        h: I,
        coeff: &Path,
        point: &Accepted,
        model: &mut dyn ParameterFamily,
    ) -> Option<Vec<J>> {
        let n = x.len();
        let initial = std::array::from_fn(|i| x.get(i).map_or(I::ZERO, |z| z.value));
        let nominal = &point.residual;
        let mut columns = model
            .columns()
            .iter()
            .map(|c| Column {
                initial: [I::ZERO; N],
                fixed: c.fixed.clone(),
            })
            .collect::<Vec<_>>();
        for (k, c) in columns.iter_mut().enumerate() {
            for (p, state) in c.initial.iter_mut().zip(x) {
                *p = slope(state, k);
            }
        }
        let mut tube = vec![J::zero(columns.len()); n];
        let mut end = tube.clone();
        let mut domain = nominal.range;
        for i in 0..n {
            domain[i] = domain[i] + I::symmetric(point.tube[i]);
            if !domain[i].is_valid() {
                return None;
            }
            tube[i].value = domain[i];
            end[i].value = point.end[i];
        }
        let time = t + h * I::new(0., 1.);
        let jac = self.jacobian(time, &domain)?;
        let paths = self.directions(
            t.midpoint(),
            h.midpoint(),
            initial.map(|r| r.midpoint()),
            coeff,
            &columns,
        )?;
        let linearization = self.linearization(nominal, h)?;
        for (k, (c, p)) in columns.iter().zip(paths).enumerate() {
            let col = linearization.sensitivity(c, &p)?;
            let shift = self.changed(time, nominal.range, point.tube, c, col.range)?;
            let mut defect = col.error;
            let mut incoming = [I::ZERO; N];
            for i in 0..n {
                let mismatch = c.initial[i] - I::point(c.initial[i].midpoint()) - col.input[i];
                let feed = h * shift[i];
                if !mismatch.is_valid() || !feed.is_valid() {
                    return None;
                }
                incoming[i] = I::point(mismatch.magnitude());
                defect[i] = defect[i] + I::point(feed.magnitude());
            }
            let b = comparison::transport(n, &jac, h, &incoming, &defect)?;
            for i in 0..n {
                end[i].gradient[k] = col.end[i] + I::symmetric(b.end[i]);
                tube[i].gradient[k] = col.range[i] + I::symmetric(b.tube[i]);
            }
        }
        if !end.iter().chain(&tube).all(J::valid) {
            return None;
        }
        model.finish(x, time, h, &tube, end)
    }
}
