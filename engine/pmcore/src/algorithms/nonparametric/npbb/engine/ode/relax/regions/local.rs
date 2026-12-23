//! Localize an omitted loss using a separate retained-output cover.
//! The proof does not discard sites outside the chosen neighborhoods.
//! It adds a directed price correction for their possible contribution.
use super::super::{OdeProjection, I};
use super::{Cell, Shapes};
use pharmsol::regions::{GaussianBand, OdeCircuit};
use std::collections::VecDeque;

pub(in super::super) struct Tail {
    index: usize,
    // Upper log value before subtracting the common dual reference.
    weight: f64,
}

impl Tail {
    // A linked pair cost is only known on U_i ∩ U_j. Use attenuation
    // zero for every linked subject outside its own neighborhood.
    // Every product constraint involving one of those subjects now
    // holds automatically. Restore its *whole* contribution using
    // the original global gain b_i even if the local gain was weaker.
    pub(super) fn whole(index: usize, b: f64, t: f64) -> Self {
        let cap = I::point(t) - I::point(b);
        let weight = if cap.is_valid() {
            cap.upper()
        } else {
            f64::INFINITY
        };
        Self { index, weight }
    }

    pub(super) fn new(index: usize, b: f64, g: f64, t: f64) -> Self {
        let d = I::point(b) - I::point(g);
        let fraction = I::ONE - d.fast_exp();
        let base = I::point(t) - I::point(b);
        let sharp = base + fraction.ln();
        let weight = if sharp.is_valid() {
            sharp.upper()
        } else if base.is_valid() {
            base.upper()
        } else {
            f64::INFINITY
        };
        Self { index, weight }
    }

    // C_i is the true omitted loss, b_i a global lower bound, g_i >=
    // b_i valid on U_i, T_i an upper for retained log likelihood off
    // U_i. Let r_i=max(C_i-g_i,0). For any nonnegative weights w,
    //    Σ w_i r_i >= Σ w_i C_i - Σ w_i g_i,
    // so the original pair and weighted pair constraints still apply to
    // exp(-r_i) after g_i is deducted. The missing term is zero in U_i
    // and elsewhere at most exp(T_i-s_i) [exp(-b_i)-exp(-g_i)].
    // The correction belongs inside the common dual's logarithm.
    pub(in super::super) fn restore(tails: &[Self], price: f64, s: &[f64]) -> f64 {
        if tails.is_empty() {
            return price;
        }
        if !price.is_finite() {
            return f64::INFINITY;
        }
        let values = tails
            .iter()
            .map(|t| I::point(t.weight) - I::point(s[t.index]))
            .collect::<Vec<_>>();
        if values.iter().any(|v| !v.is_valid()) {
            return f64::INFINITY;
        }
        let m = I::point(values.iter().map(|v| v.upper()).fold(price, f64::max));
        let sum = values
            .into_iter()
            .fold((I::point(price) - m).fast_exp(), |sum, x| {
                sum + (x - m).fast_exp()
            });
        let answer = m + sum.ln();
        if answer.is_valid() {
            answer.upper()
        } else {
            f64::INFINITY
        }
    }
}

// Measured readings in assay units. Choose a residual d near the
// minimum over the common positive multiplier. For every choice,
// ||y-s x||² >= max(d·y-s d·x,0)²/||d||². The final margin uses
// the entire prediction box and both scale endpoints, including signs.
fn gaussian(row: &GaussianBand, scale: I) -> Option<f64> {
    let (mut lo, mut hi) = (scale.lower(), scale.upper());
    let mut observed = I::ZERO;
    let mut slope = I::ZERO;
    let mut norm = I::ZERO;
    for it in 0..15 {
        let m = lo.midpoint(hi);
        let mut deriv = 0.;
        for &(y, p) in &row.readings {
            let center = y.midpoint();
            let x = (center / m).clamp(p.lower(), p.upper());
            let d = center - m * x;
            deriv += d * x;
            if it == 14 {
                observed = observed + I::point(d) * y;
                slope = slope + I::point(d) * p;
                norm = norm + I::point(d).square();
            }
        }
        if deriv > 0. {
            lo = m;
        } else {
            hi = m;
        }
    }
    let margin = observed - scale * slope;
    let mut upper = row.normalization;
    if margin.is_valid() && margin.lower() > 0. && norm.is_valid() && norm.upper() > 0. {
        upper = upper - I::point(0.5) * I::point(margin.lower()).square() / I::point(norm.upper());
    }
    upper.is_valid().then_some(upper.upper())
}

// A successful local proof gives a retained parameter hull for each
// subject and an upper for its price before attenuation outside it.
// Empty, failed or unresolved boxes default to the full retained hull.
pub(super) struct Neighborhood {
    pub domain: Cell,
    pub outside: Option<f64>,
}
struct Cover {
    hull: Option<Cell>,
    outside: Option<f64>,
}
impl Cover {
    fn include(&mut self, cell: &Cell) {
        if let Some(bounds) = self.hull.as_mut() {
            for ((l, h), &(a, b)) in bounds.iter_mut().zip(cell) {
                *l = l.min(a);
                *h = h.max(b);
            }
        } else {
            self.hull = Some(cell.clone());
        }
    }
}

fn divide(cell: &Cell, pivot: usize) -> Option<[Cell; 2]> {
    let mut choice = None;
    let mut best = 0.;
    for (j, &(a, b)) in cell.iter().enumerate() {
        if j == pivot || a >= b {
            continue;
        }
        let (width, cut) = if a > 0. {
            (b.ln() - a.ln(), a.sqrt() * b.sqrt())
        } else {
            ((b - a) / a.abs().max(b.abs()).max(1.), a.midpoint(b))
        };
        if width > best && a < cut && cut < b {
            choice = Some((j, cut));
            best = width;
        }
    }
    let (j, cut) = choice?;
    let mut children = [cell.clone(), cell.clone()];
    children[0][j].1 = cut;
    children[1][j].0 = cut;
    Some(children)
}

struct Screen<'a> {
    projection: &'a OdeProjection,
    circuit: Option<OdeCircuit>,
    scale: I,
}
impl Screen<'_> {
    fn evaluate(&self, cell: &Cell, active: &[usize]) -> Option<Vec<f64>> {
        let bands = if let Some(circuit) = &self.circuit {
            circuit.bands(cell).ok()?
        } else {
            self.projection.model.ode_bands(cell).ok()??
        };
        if let Some(rows) = bands.gaussians() {
            return active
                .iter()
                .map(|&i| gaussian(&rows[i], self.scale))
                .collect();
        }
        let logs = bands.logs(self.scale).ok()?;
        Some(active.iter().map(|&i| logs[i].upper()).collect())
    }
}

pub(super) fn neighborhoods(
    shapes: &Shapes,
    p: &OdeProjection,
    full: &Cell,
    scores: &[f64],
    work: &[usize],
    limit: usize,
) -> Option<(Vec<Neighborhood>, usize)> {
    let pivot = shapes.map.pivot;
    let root = p.parameters.iter().map(|&j| full[j]).collect::<Cell>();
    if root[pivot] != (1., 1.) {
        return None;
    }
    let v = shapes.physical[pivot];
    let scale = I::new(v.0, v.1).reciprocal();
    if !scale.is_valid() || scale.lower() <= 0. {
        return None;
    }
    let screen = Screen {
        projection: p,
        circuit: p.model.ode_circuit().ok().flatten(),
        scale,
    };
    let n = work.len();
    let mut cover = (0..n)
        .map(|_| Cover {
            hull: None,
            outside: None,
        })
        .collect::<Vec<_>>();
    // These are trial thresholds only. Every excluded box supplies
    // its actual directed upper to the correction below.
    let cutoff = 6. + (n as f64).ln();
    let active = (0..n).filter(|&j| work[j] > 0).collect::<Vec<_>>();
    let mut todo = VecDeque::from([(root, active)]);
    let mut boxes = 0;
    while let Some((cell, mut live)) = todo.pop_front() {
        if boxes < limit {
            boxes += 1;
            if let Some(bounds) = screen.evaluate(&cell, &live) {
                let mut next = vec![];
                for (&j, t) in live.iter().zip(bounds) {
                    if t.is_finite() && t <= scores[j] - cutoff {
                        let c = &mut cover[j];
                        c.outside = Some(c.outside.map_or(t, |u| u.max(t)));
                    } else {
                        next.push(j);
                    }
                }
                live = next;
                if live.is_empty() {
                    continue;
                }
            }
            if boxes + todo.len() + 2 <= limit {
                if let Some([a, b]) = divide(&cell, pivot) {
                    todo.push_back((a, live.clone()));
                    todo.push_back((b, live));
                    continue;
                }
            }
        }
        for j in live {
            cover[j].include(&cell);
        }
    }
    let neighborhoods = cover
        .into_iter()
        .map(|c| {
            let mut domain = full.clone();
            let mut outside = None;
            if let (Some(hull), Some(t)) = (c.hull, c.outside) {
                for (&j, &interval) in p.parameters.iter().zip(&hull) {
                    domain[j] = interval;
                }
                if domain != *full {
                    outside = Some(t);
                }
            }
            Neighborhood { domain, outside }
        })
        .collect();
    Some((neighborhoods, boxes))
}

#[cfg(test)]
mod tests {
    use super::super::super::Conflict;
    use super::*;

    #[test]
    fn a_local_gain_needs_its_outside_charge() {
        // A completely unattenuated off-box site has price one.
        // Treating the local loss as global would incorrectly give e^-2.
        let charge = Tail::new(0, 0., 2., -850.);
        let corrected = Tail::restore(&[charge], -2., &[-850.]);
        assert!(corrected >= 0. && corrected < 1e-10, "{corrected}");
        assert_eq!(Tail::restore(&[], -2., &[-850.]), -2.);
    }

    #[test]
    fn clipping_local_losses_preserves_pair_and_weighted_pair_caps() {
        let c = [0.25, 1.5, 2.25, 0.5];
        let b = [0.125, 0.5, 0.5, 0.25];
        let s = [-950., -10., 10., 750.];
        let score = [-949.5, -11., 11.5, 751.];
        let costs = |w: f64| {
            c.iter()
                .map(|&a| c.iter().map(|&b| w * a + b).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let simple = costs(1.);
        let tilted = costs(3.);
        let steep = costs(15.);
        for mask in 0..16 {
            let mut gains = vec![];
            let mut tails = vec![];
            let mut values = vec![];
            let mut actual = I::ZERO;
            let mut clipped = I::ZERO;
            for i in 0..c.len() {
                let g = if mask & (1 << i) == 0 {
                    b[i]
                } else {
                    c[i] + 0.375
                };
                let ell = I::point(score[i]) - I::point(s[i]);
                gains.push(g);
                values.push((ell - I::point(g)).fast_exp().upper());
                actual = actual + (ell - I::point(c[i])).fast_exp();
                clipped = clipped + (ell - I::point(c[i].max(g))).fast_exp();
                if g > c[i] {
                    tails.push(Tail::new(i, b[i], g, score[i]));
                }
            }
            for (extra, additional) in [
                (&[][..], &[][..]),
                (tilted.as_slice(), &[][..]),
                (tilted.as_slice(), steep.as_slice()),
            ] {
                for cache in [false, true] {
                    let price = Conflict::prepare_steep(&simple, extra, additional, &gains, cache)
                        .and_then(|caps| caps.cap(&values))
                        .unwrap_or_else(|| values.iter().fold(0., |v, &t| (v + t).next_up()));
                    assert!(price >= clipped.lower(), "mask {mask}");
                    let corrected = Tail::restore(&tails, I::point(price).ln().upper(), &s);
                    assert!(corrected >= actual.ln().lower(), "mask {mask}");
                }
            }
        }
    }

    #[test]
    fn a_local_pair_requires_complete_restoration_of_both_outside_prices() {
        let score = [-850., 1., 750., 2.];
        let s = [-850., 1.5, 751., 0.];
        let gain = [0.125, 0.5, 0.75, 0.25];
        for mask in 0..16 {
            let active = |i: usize| mask & (1 << i) != 0;
            let cost = |i: usize| if active(i) { gain[i] + 0.375 } else { gain[i] };
            // These deliberately false off-box pair inequalities would
            // exclude feasible sites if used with nonzero attenuation.
            let matrix = |w: f64| {
                (0..4)
                    .map(|i| {
                        (0..4)
                            .map(|j| {
                                if active(i) && active(j) {
                                    w * cost(i) + cost(j)
                                } else {
                                    42.
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            };
            let (simple, heavy, steep) = (matrix(1.), matrix(3.), matrix(15.));
            let profiles = (0..4)
                .map(|i| {
                    let row = (0..4)
                        .map(|j| {
                            if active(i) && active(j) {
                                cost(j)
                            } else {
                                f64::INFINITY
                            }
                        })
                        .collect();
                    (i, vec![row])
                })
                .collect::<Vec<_>>();
            let mut actual = I::ZERO;
            let mut values = vec![];
            let mut tails = vec![];
            for i in 0..4 {
                let ell = I::point(score[i]) - I::point(s[i]);
                actual = actual + (ell - I::point(cost(i))).fast_exp();
                values.push((ell - I::point(gain[i])).fast_exp().upper());
                if !active(i) {
                    tails.push(Tail::whole(i, gain[i], score[i]));
                }
            }
            for cache in [false, true] {
                for rows in [&[][..], profiles.as_slice()] {
                    let price =
                        Conflict::prepare_linked(&simple, &heavy, &steep, rows, &gain, cache)
                            .unwrap()
                            .cap(&values)
                            .unwrap();
                    let covered = Tail::restore(&tails, I::point(price).ln().upper(), &s);
                    assert!(covered >= actual.ln().lower(), "mask {mask} cache {cache}");
                    if mask == 0 {
                        assert!(price < actual.lower());
                    }
                }
            }
        }
    }

    #[test]
    fn common_scale_screen_covers_signed_readings_at_both_faces() {
        let row = GaussianBand {
            normalization: I::new(-2., -1.),
            readings: vec![
                (I::new(-4., -3.), I::new(-1., 0.25)),
                (I::point(3.), I::new(1.5, 2.)),
                (I::new(1., 1.5), I::new(-2., 0.)),
            ],
        };
        let bound = gaussian(&row, I::new(0.25, 4.)).unwrap();
        assert!(bound < -1.5);
        for s in [0.25, 0.75, 1., 1.25, 2., 4.] {
            for t in [0., 0.5, 1.] {
                let mut score = -1.;
                for &(y, p) in &row.readings {
                    let x = (1. - t) * p.lower() + t * p.upper();
                    let v = t * y.lower() + (1. - t) * y.upper();
                    score -= 0.5 * (v - s * x).powi(2);
                }
                assert!(bound >= score, "{bound} {score}");
            }
        }
    }
}
