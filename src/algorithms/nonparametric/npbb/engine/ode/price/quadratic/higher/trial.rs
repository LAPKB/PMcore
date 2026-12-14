//! Floating-point trials for the Schur pivots. These numbers propose
//! a multiplier. The proof checks only the sign requirements on t.
use super::Form;

impl Form<'_> {
    // One conditional linear coefficient, evaluated approximately.
    fn slope(&self, i: usize, y: &[f64]) -> f64 {
        let row = i * self.x.len();
        self.free
            .iter()
            .filter(|&&j| i != j)
            .fold(self.g[i].midpoint(), |r, &j| {
                r + 2. * self.c[row + j].midpoint() * y[j]
            })
    }

    pub(super) fn guess(&self, y: &mut [f64]) {
        for _ in 0..3 {
            let mut changed = false;
            for &i in &self.free {
                let (l, h) = (self.x[i].lower(), self.x[i].upper());
                let a = self.c[i * self.x.len() + i].upper();
                let b = self.slope(i, y);
                let t = if a < 0. {
                    (-0.5 * b / a).clamp(l, h)
                } else if b + a * (l + h) > 0. {
                    h
                } else {
                    l
                };
                if t.is_finite() && t != y[i] {
                    changed = true;
                    y[i] = t;
                }
            }
            if !changed {
                break;
            }
        }
        let _ = self.polish(y);
    }

    // For z in [l,h], b = sum C_ij x_j, any t>0 and s=a+t>=0,
    //   a z² + (g+2b)z <= -s l h + (b + (g+s(l+h))/2)²/t.
    // The difference is s(z-l)(h-z) plus a square divided by t.
    // At fixed b the bound touches the conditional maximum for
    // t=max(-a, |g+2b+a(l+h)|/(h-l)) when positive. Use a trial b.
    pub(super) fn pivot(&self, y: &[f64]) -> Option<(usize, f64)> {
        let mut best = None;
        let mut top = 0.;
        for (k, &i) in self.free.iter().enumerate() {
            let a = self.c[i * self.x.len() + i].upper();
            let (l, h) = (self.x[i].lower(), self.x[i].upper());
            let w = h - l;
            let t = (-a).max((self.slope(i, y) + a * (l + h)).abs() / w);
            let score = t * w * w;
            if score > top && t.is_finite() && t > 0. {
                top = score;
                best = Some((k, t));
            }
        }
        best
    }

    // Optional active-set Newton polish. Move to the first box contact
    // or release a bound with an inward slope. A failed trial leaves
    // the most recent iterate in place.
    fn polish(&self, y: &mut [f64]) -> Option<()> {
        const D: usize = 16;
        if self.x.len() > D {
            return None;
        }
        let n = self.x.len();
        let mut a = [[0.; D]; D];
        let mut b = [0.; D];
        let mut ids = [0; D];
        let mut fixed = [false; D];
        for &i in &self.free {
            let r = self.slope(i, y) * 0.5 + self.c[i * n + i].upper() * y[i];
            fixed[i] =
                (y[i] == self.x[i].lower() && r <= 0.) || (y[i] == self.x[i].upper() && r >= 0.);
        }
        for _ in 0..2 * n {
            let mut size = 0;
            for &i in &self.free {
                if fixed[i] {
                    continue;
                }
                ids[size] = i;
                b[size] = self.slope(i, y) * 0.5 + self.c[i * n + i].upper() * y[i];
                size += 1;
            }

            for i in 0..size {
                for j in 0..=i {
                    let mut r = -self.c[ids[i] * n + ids[j]].midpoint();
                    for (&p, &q) in a[i][..j].iter().zip(&a[j][..j]) {
                        r -= p * q;
                    }
                    if i == j {
                        if !r.is_finite() || r <= 0. {
                            return None;
                        }
                        a[i][i] = r.sqrt();
                    } else {
                        a[i][j] = r / a[j][j];
                        b[i] -= a[i][j] * b[j];
                    }
                }
                b[i] /= a[i][i];
            }
            for i in (0..size).rev() {
                for j in i + 1..size {
                    b[i] -= a[j][i] * b[j];
                }
                b[i] /= a[i][i];
                if !b[i].is_finite() {
                    return None;
                }
            }
            let mut rate = 1.;
            let mut hit = None;
            for (&i, &delta) in ids[..size].iter().zip(&b) {
                let z = y[i] + delta;
                let bound = z.clamp(self.x[i].lower(), self.x[i].upper());
                if z != bound && delta != 0. && (bound - y[i]) / delta <= rate {
                    rate = (bound - y[i]) / delta;
                    hit = Some((i, bound));
                }
            }
            for (&i, &delta) in ids[..size].iter().zip(&b) {
                y[i] = (y[i] + rate * delta).clamp(self.x[i].lower(), self.x[i].upper());
            }
            if let Some((i, v)) = hit {
                fixed[i] = true;
                y[i] = v;
                continue;
            }
            let mut max = 0.;
            let mut release = None;
            for &i in &self.free {
                if !fixed[i] {
                    continue;
                }
                let r = self.slope(i, y) * 0.5 + self.c[i * n + i].upper() * y[i];
                let violation = if y[i] == self.x[i].lower() { r } else { -r };
                if violation > max {
                    max = violation;
                    release = Some(i);
                }
            }
            if let Some(i) = release {
                fixed[i] = false;
            } else {
                break;
            }
        }
        Some(())
    }
}
