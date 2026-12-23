//! Slab penalties can jump at an internal face. An unrestricted numerical
//! ascent need not find that face or the high side of the jump. Profile a
//! few Gaussian columns at a fixed shape and vary their common scale within
//! both physical limits. No trial here can remove a cell or certify a price.
use super::super::{regions::Slab, RegionalModel};
use super::{sample_price, Column, Conflict, Trial};

#[derive(Clone, Copy)]
struct Face<'a> {
    model: &'a RegionalModel,
    domain: &'a [(f64, f64)],
    dual: &'a [f64],
    costs: &'a [f64],
    cap: Option<&'a Conflict>,
    slab: Slab,
    h: f64,
}

impl Face<'_> {
    fn profile(&self, seed: &[f64]) -> Option<(f64, Vec<f64>)> {
        let map = self.slab.map;
        let (p, k) = (map.pivot, map.paired?);
        let mut x = seed.to_vec();
        let (l, u) = self.domain[k];
        let (a, b) = if map.ratio {
            (self.h / u, self.h / l)
        } else {
            (l / self.h, u / self.h)
        };
        let lo = a.max(self.domain[p].1.recip());
        let hi = b.min(self.domain[p].0.recip());
        if !(lo > 0. && lo <= hi && hi.is_finite()) {
            return None;
        }
        x[p] = 1.;
        x[k] = self.h;
        let point = x.iter().map(|&v| (v, v)).collect::<Vec<_>>();
        let rows = self.model.ode_bands(&point).ok()??.trial_quadratics()?;
        let mut col = Column {
            bin: 0,
            site: 0,
            logits: vec![0.; rows.len()],
        };
        let mut score = |s: f64| {
            for ((z, &[a, b, c]), &g) in col.logits.iter_mut().zip(&rows).zip(self.costs) {
                *z = c + s * (b - 0.5 * a * s) - g;
            }
            sample_price(&col, self.dual, self.cap)
        };
        let mut best = (f64::NEG_INFINITY, lo);
        let profiles = rows.iter().filter(|r| r[0] > 0.).map(|r| r[1] / r[0]);
        for s in [lo, hi, seed[p].recip()].into_iter().chain(profiles) {
            let s = s.clamp(lo, hi);
            let value = score(s);
            if value.is_finite() && value > best.0 {
                best = (value, s);
            }
        }
        if !best.0.is_finite() {
            return None;
        }
        if best.0 > (self.dual.len() as f64).ln() - 0.5 {
            let mut radius = 0.08 * best.1;
            for _ in 0..10 {
                for s in [(best.1 - radius).max(lo), (best.1 + radius).min(hi)] {
                    let value = score(s);
                    if value.is_finite() && value > best.0 {
                        best = (value, s);
                    }
                }
                radius *= 0.5;
            }
        }
        x[p] = best.1.recip().clamp(self.domain[p].0, self.domain[p].1);
        x[k] = if map.ratio {
            self.h / best.1
        } else {
            self.h * best.1
        }
        .clamp(l, u);
        self.slab.contains(&x).then_some((best.0, x))
    }

    fn refine(&self, mut best: (f64, Vec<f64>)) -> (f64, Vec<f64>) {
        for j in 0..self.domain.len() {
            if j == self.slab.map.pivot || Some(j) == self.slab.map.paired {
                continue;
            }
            let (lo, hi) = self.domain[j];
            let mut step = 0.06 * (hi - lo);
            for _ in 0..9 {
                let mut x = best.1.clone();
                for v in [(x[j] - step).max(lo), (x[j] + step).min(hi)] {
                    x[j] = v;
                    if let Some(y) = self.profile(&x) {
                        if y.0 > best.0 {
                            best = y;
                        }
                    }
                }
                step *= 0.5;
            }
        }
        best
    }

    // At fixed shape the scale is profiled against the *current*
    // coupled price. Moving a coordinate can change which group or
    // attenuation pattern supplies the maximum, so a smooth ascent on
    // one fixed profile need not find even a nearby maximum.
    fn polish(mut self, seed: &[f64]) -> Option<(f64, Vec<f64>)> {
        let k = self.slab.map.paired?;
        let mut best = self.profile(seed)?;
        let mut radius = 1.;
        for _ in 0..10 {
            for j in 0..self.domain.len() {
                if j == self.slab.map.pivot {
                    continue;
                }
                let (lo, hi, center, step) = if j == k {
                    let (l, h) = self.slab.bounds;
                    let margin = 1e-10 * (h - l);
                    (l + margin, h - margin, self.h, 0.2 * radius)
                } else {
                    let (l, h) = self.domain[j];
                    (l, h, best.1[j], 0.05 * radius)
                };
                if lo >= hi {
                    continue;
                }
                let seed = best.1.clone();
                for d in [-step, step] {
                    let v = if lo > 0. && center > 0. {
                        (center.ln() + d * (hi.ln() - lo.ln())).exp()
                    } else {
                        center + d * (hi - lo)
                    }
                    .clamp(lo, hi);
                    let mut trial = seed.clone();
                    let mut face = self;
                    if j == k {
                        face.h = v;
                    } else {
                        trial[j] = v;
                    }
                    if let Some(y) = face.profile(&trial) {
                        if y.0 > best.0 {
                            best = y;
                            self.h = face.h;
                        }
                    }
                }
            }
            radius *= 0.5;
        }
        Some(best)
    }
}

pub(in super::super) fn coupled(
    model: &RegionalModel,
    domain: &[(f64, f64)],
    trials: &[Trial],
    dual: &[f64],
    slabs: &[Option<Slab>],
    offsets: &[Vec<f64>],
    conflicts: &[Option<Conflict>],
) -> Vec<Vec<f64>> {
    let target = (dual.len() as f64).ln();
    let mut ranked = vec![];
    for (bin, ((slab, costs), cap)) in slabs.iter().zip(offsets).zip(conflicts).enumerate() {
        let (Some(slab), Some(cap)) = (*slab, cap.as_ref()) else {
            continue;
        };
        let Some(k) = slab.map.paired else {
            continue;
        };
        for (site, x) in trials.iter().enumerate() {
            if !x.in_cell[bin] {
                continue;
            }
            let col = Column {
                site,
                bin,
                logits: x.ll.iter().zip(costs).map(|(l, g)| l - g).collect(),
            };
            let score = sample_price(&col, dual, Some(cap));
            if !score.is_finite() || score < target - 0.08 {
                continue;
            }
            let Ok(site) = slab.map.forward(&x.x) else {
                continue;
            };
            let face = Face {
                model,
                domain,
                dual,
                costs,
                cap: Some(cap),
                slab,
                h: site[k],
            };
            ranked.push((score, bin, x.x.as_slice(), face));
        }
    }
    ranked.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut starts: Vec<(usize, &[f64])> = vec![];
    let mut sites = vec![];
    for (score, bin, x, face) in ranked {
        if starts.iter().any(|&(j, y)| {
            j == bin
                && x.iter()
                    .zip(y)
                    .zip(domain)
                    .all(|((&l, &r), &(a, b))| (l - r).abs() <= 0.002 * (b - a))
        }) {
            continue;
        }
        starts.push((bin, x));
        if let Some((price, y)) = face.polish(x) {
            if price > target.max(score) + 1e-5 {
                sites.push(y);
            }
        }
        if starts.len() >= 16 {
            break;
        }
    }
    sites
}

pub(in super::super) fn proposals(
    model: &RegionalModel,
    domain: &[(f64, f64)],
    trials: &[Trial],
    dual: &[f64],
    slabs: &[Option<Slab>],
    offsets: &[Vec<f64>],
    conflicts: &[Option<Conflict>],
) -> Vec<Vec<f64>> {
    if slabs.len().saturating_mul(trials.len()) > 8192 {
        return vec![];
    }
    let mut ranked = vec![];
    let base = (dual.len() as f64).ln();
    for ((slab, costs), cap) in slabs.iter().zip(offsets).zip(conflicts) {
        let Some(slab) = *slab else {
            continue;
        };
        let Some(k) = slab.map.paired else {
            continue;
        };
        let (l, h) = slab.bounds;
        // Aim just inside each closed slab. Adjacent columns can have
        // different penalties even when their coordinates nearly agree.
        for h in [l + 1e-10 * (h - l), h - 1e-10 * (h - l)] {
            let face = Face {
                model,
                domain,
                dual,
                costs,
                cap: cap.as_ref(),
                slab,
                h,
            };
            let mut starts = trials
                .iter()
                .filter_map(|t| {
                    let old = slab.map.forward(&t.x).ok()?[k];
                    if (old / h).ln().abs() > 0.45 {
                        return None;
                    }
                    face.profile(&t.x)
                })
                .filter(|(price, _)| *price > base - 0.16)
                .collect::<Vec<_>>();
            starts.sort_by(|x, y| y.0.total_cmp(&x.0));
            for start in starts.into_iter().take(2) {
                ranked.push(face.refine(start));
            }
        }
    }
    ranked.sort_by(|x, y| y.0.total_cmp(&x.0));
    ranked.into_iter().take(32).map(|(_, x)| x).collect()
}
