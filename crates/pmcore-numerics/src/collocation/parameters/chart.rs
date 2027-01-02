use super::{Equation, Input, Vector, I};

impl Equation<'_> {
    fn values(&self, time: I, x: &Vector<I>) -> Option<Vector<I>> {
        use Input::*;
        let mut v = Vec::<I>::with_capacity(self.tape.len());
        for &op in &self.tape {
            let value = match op {
                Fixed(r) => r,
                X(i) => x[i],
                Clock(a, b) => a + b * time,
                Add(i, j) => v[i] + v[j],
                Sub(i, j) => v[i] - v[j],
                Mul(i, j) if i == j => v[i].square(),
                Mul(i, j) => v[i] * v[j],
                Div(i, j) => v[i] / v[j],
                Smooth(f, i) => f.value(v[i]),
            };
            if !value.is_valid() {
                return None;
            }
            v.push(value);
        }
        let mut y = [I::ZERO; super::N];
        for (u, &k) in y.iter_mut().zip(self.outputs) {
            *u = v[k];
        }
        Some(y)
    }

    pub fn inward(
        &self,
        time: I,
        raw: &Vector<I>,
        known: &[bool],
    ) -> Option<(Vector<I>, Vec<bool>)> {
        let n = self.outputs.len();
        let mut good = known.to_vec();
        if good.len() != n {
            return None;
        }
        loop {
            let mut region = *raw;
            for i in 0..n {
                if good[i] {
                    region[i] = I::new(raw[i].lower().max(0.), raw[i].upper());
                    if !region[i].is_valid() {
                        return None;
                    }
                }
            }
            let mut changed = false;
            for i in 0..n {
                if !good[i] || raw[i].lower() > 0. {
                    continue;
                }
                let mut face = region;
                face[i] = I::ZERO;
                if !self.values(time, &face).is_some_and(|v| v[i].lower() >= 0.) {
                    good[i] = false;
                    changed = true;
                }
            }
            if !changed {
                return Some((region, good));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalidated_face_is_removed_before_certifying_the_others() {
        // x'=y, y'=-1. At first x looks inward only because the
        // restriction on y is still present. Neither sign survives.
        let raw = [I::new(-1., 1.); super::super::N];
        for slope in [-1., 1.] {
            let eq = Equation {
                tape: vec![Input::X(1), Input::Fixed(I::point(slope))],
                outputs: &[0, 1],
            };
            let (tube, signs) = eq.inward(I::ONE, &raw, &[true, true]).unwrap();
            assert_eq!(signs, vec![slope > 0.; 2]);
            assert_eq!(tube[0].lower(), if slope > 0. { 0. } else { -1. });
        }
    }
}
