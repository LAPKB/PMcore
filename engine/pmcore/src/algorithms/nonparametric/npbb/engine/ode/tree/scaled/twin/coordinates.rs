//! Closed, outward contractors for the two response multipliers and
//! the optional nominal rate rho = F + (1-F) H. The set at F=1
//! is retained even though H is then unidentified.
use super::{clip, Cell, OdeScaling, I};

pub(super) fn range(x: (f64, f64)) -> I {
    I::new(x.0, x.1)
}
pub(super) fn pair(x: I) -> (f64, f64) {
    (x.lower(), x.upper())
}
fn blend(h: I, f: I) -> I {
    let at = |u: I| u + (I::ONE - u) * h;
    at(I::point(f.lower())).hull(at(I::point(f.upper())))
}
pub(super) struct Coordinates<'a> {
    pub physical: &'a [(f64, f64)],
    pub scale: &'a OdeScaling,
    pub second: usize,
    pub gain: Option<usize>,
    pub blend: Option<usize>,
    pub difference: Option<(usize, usize)>,
    h: Option<I>,
    pub domain: Cell,
}
impl<'a> Coordinates<'a> {
    pub fn new(
        physical: &'a [(f64, f64)],
        scale: &'a OdeScaling,
        domain: &Cell,
        second: usize,
        gain: Option<usize>,
        rebase: Option<usize>,
    ) -> Option<Self> {
        let mut next = domain.clone();
        let f = gain.map_or(I::ONE, |k| range(domain[k]));
        let d = range(physical[second]);
        let s = range(next[scale.pivot]);
        let secondary = s * f / d;
        if !secondary.is_valid() || f.lower() < 0. || d.lower() <= 0. || s.lower() <= 0. {
            return None;
        }
        next[second] = (secondary.lower().max(0.), secondary.upper());
        let h = rebase.map(|j| range(next[j]));
        if let Some(k) = rebase {
            if f.upper() > 1. || gain.is_none() {
                return None;
            }
            let amount = blend(h?, f);
            if !amount.is_valid() || amount.lower() <= 0. {
                return None;
            }
            next[k] = pair(amount);
        }
        Some(Self {
            physical,
            scale,
            second,
            gain,
            blend: rebase,
            difference: None,
            h,
            domain: next,
        })
    }
    pub fn offset(&mut self, a: usize, b: usize) -> Option<()> {
        let z = range(self.physical[a]) - range(self.physical[b]);
        if !z.is_valid() || !(z.upper() - z.lower()).is_finite() {
            return None;
        }
        self.domain[a] = pair(z);
        self.difference = Some((a, b));
        Some(())
    }
    pub fn ratio(&self, cell: &Cell) -> I {
        let d = self.gain.map_or(I::ONE, |k| range(cell[k])) / range(self.physical[self.second]);
        if d.is_valid() {
            I::new(d.lower().max(0.), d.upper())
        } else {
            d
        }
    }
    pub fn hidden(&self, cell: &Cell, s: I) -> Option<I> {
        let k = self.blend?;
        let f = range(cell[self.gain?]);
        let ratio = self.scale.partners.iter().find(|p| p.0 == k)?.1;
        let allowed = range(self.physical[k]);
        let h = clip(self.h?, if ratio { allowed * s } else { allowed / s })?;
        if f.upper() < 1. {
            clip(h, I::ONE + (range(cell[k]) - I::ONE) / (I::ONE - f))
        } else {
            Some(h)
        }
    }
    /// Untrusted inverse only for proposing an actual physical point.
    /// The two singular faces do not require identifying H or R.
    pub fn trial(&self, cell: &Cell, at: Option<[f64; 2]>) -> Option<Vec<f64>> {
        let mut x = cell.iter().map(|&(l, h)| l.midpoint(h)).collect::<Vec<_>>();
        let p = self.scale.pivot;
        let j = self.second;
        if let Some([a, b]) = at {
            x[p] = a.clamp(cell[p].0, cell[p].1);
            x[j] = b.clamp(cell[j].0, cell[j].1);
        }
        let (s, v) = (x[p], x[j]);
        if let Some((a, b)) = self.difference {
            x[a] += x[b];
        }
        let f = self.gain.map_or(1., |k| x[k]);
        for &(k, ratio) in &self.scale.partners {
            if Some(k) == self.blend {
                if f >= 1. {
                    x[k] = range(self.physical[k]).midpoint();
                    continue;
                }
                x[k] = (x[k] - f) / (1. - f);
            }
            x[k] = if ratio { x[k] / s } else { x[k] * s };
        }
        x[p] = s.recip();
        x[j] = if v > 0. {
            s * f / v
        } else {
            range(self.physical[j]).midpoint()
        };
        for (c, &(l, h)) in x.iter_mut().zip(self.physical) {
            if !c.is_finite() {
                return None;
            }
            *c = c.clamp(l, h);
        }
        Some(x)
    }
    pub fn contract(&self, cell: &mut Cell) -> bool {
        self.narrow(cell).is_some()
    }
    fn narrow(&self, cell: &mut Cell) -> Option<()> {
        if let Some((a, b)) = self.difference {
            let u = range(self.physical[a]);
            let t = clip(range(cell[b]), u - range(cell[a]))?;
            let d = clip(range(cell[a]), u - t)?;
            cell[b] = pair(t);
            cell[a] = pair(d);
        }
        let p = self.scale.pivot;
        let mut s = range(cell[p]);
        let mut v = range(cell[self.second]);
        let r = range(self.physical[self.second]);
        let mut f = self.gain.map_or(I::ONE, |j| range(cell[j]));
        for _ in 0..3 {
            let before = (s, v, f);
            // Intersect both evaluations while still in the cheap
            // contractor. A rounded scale endpoint can be feasible
            // under the first enclosure but excluded by the second.
            v = clip(v, s * f / r)?;
            v = clip(v, s * (f / r))?;
            f = clip(f, v * r / s)?;
            if f.lower() > 0. {
                s = clip(s, v * r / f)?;
            }
            for &(j, ratio) in &self.scale.partners {
                let k = range(self.physical[j]);
                let allowed = if ratio { k * s } else { k / s };
                let h = if Some(j) == self.blend {
                    let mut rate = range(cell[j]);
                    let mut h = clip(self.h?, allowed)?;
                    rate = clip(rate, blend(h, f))?;
                    if f.upper() < 1. {
                        h = clip(h, I::ONE + (rate - I::ONE) / (I::ONE - f))?;
                    }
                    if !h.contains(1.) {
                        f = clip(f, I::ONE + (rate - I::ONE) / (I::ONE - h))?;
                    }
                    // rho >= f for nonnegative H, including F=1.
                    f = clip(f, I::new(0., rate.upper()))?;
                    cell[j] = pair(clip(rate, blend(h, f))?);
                    h
                } else {
                    let h = clip(range(cell[j]), allowed)?;
                    cell[j] = pair(h);
                    h
                };
                s = clip(s, if ratio { h / k } else { k / h })?;
            }
            if (s, v, f) == before {
                break;
            }
        }
        if let Some(j) = self.gain {
            cell[j] = pair(f);
        }
        cell[p] = pair(s);
        cell[self.second] = pair(v);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_enclosures_reject_a_rounding_sliver_before_the_ode() {
        let scale = OdeScaling {
            pivot: 2,
            partners: vec![],
        };
        let domain = vec![(0., 1.), (0.1, 1.), (0.5, 2.)];
        let axes = Coordinates::new(&domain, &scale, &domain, 1, Some(0), None).unwrap();
        let s = I::point(1.25);
        let f = I::point(0.125);
        let high = (s * f / range(domain[1])).upper();
        let mut cell = vec![pair(f), (high, high), pair(s)];
        assert!(!axes.contract(&mut cell));
        cell[1] = (1.25, 1.25);
        assert!(axes.contract(&mut cell));
    }
    #[test]
    fn all_original_points_survive_signed_constraints() {
        for ratio in [true, false] {
            let scale = OdeScaling {
                pivot: 3,
                partners: vec![(0, ratio)],
            };
            let original = vec![(0.125, 8.), (0., 1.), (0.125, 1.), (0.25, 4.)];
            let domain = scale.transform(&original).unwrap();
            for blend in [None, Some(0)] {
                let c = Coordinates::new(&original, &scale, &domain, 2, Some(1), blend).unwrap();
                for h0 in [0.125, 0.5, 1., 2., 8.] {
                    for f in [0., 0.0625, 0.5, 0.875, 1.] {
                        for r in [0.125, 0.25, 1.] {
                            for vol in [0.25, 0.5, 1., 2., 4.] {
                                let h = if ratio { h0 / vol } else { h0 * vol };
                                let at = [
                                    if blend.is_some() { f + (1. - f) * h } else { h },
                                    f,
                                    f / (r * vol),
                                    1. / vol,
                                ];
                                for sign in [false, true] {
                                    let mut cell = c.domain.clone();
                                    for (j, a) in cell.iter_mut().enumerate() {
                                        let m = at[j];
                                        if (j % 2 == 0) == sign {
                                            a.0 = m;
                                        } else {
                                            a.1 = m;
                                        }
                                    }
                                    assert!(c.contract(&mut cell), "{at:?}");
                                    assert!(cell
                                        .into_iter()
                                        .zip(at)
                                        .all(|(z, v)| range(z).contains(v)));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
