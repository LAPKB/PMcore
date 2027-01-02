//! A split usually changes only one multiplier. The other factor
//! remains reusable until its interval changes (including clipping).
//! Each cache owns the readouts and reference for a single shape.
use super::{piece, GaussianBand, Piece, I};

pub(super) struct Axis {
    readings: Vec<(I, I)>,
    patients: Vec<(usize, f64)>,
    cache: Vec<([u64; 2], Vec<Piece>)>,
    slot: usize,
    limit: usize,
}
impl Axis {
    pub fn new(rows: &[GaussianBand], q: &[I], flags: &[Vec<bool>], second: bool) -> Self {
        let mut readings = Vec::new();
        let mut patients = Vec::with_capacity(rows.len());
        for ((r, t), mask) in rows.iter().zip(q).zip(flags) {
            let base = if second {
                0.
            } else {
                (r.normalization.upper() - t.lower()).next_up()
            };
            readings.extend(
                r.readings
                    .iter()
                    .zip(mask)
                    .filter_map(|(&p, &flag)| (flag == second).then_some(p)),
            );
            patients.push((readings.len(), base));
        }
        let limit = (2048 / rows.len().max(1)).clamp(1, 48);
        Self {
            readings,
            patients,
            cache: Vec::new(),
            limit,
            slot: 0,
        }
    }
    pub fn at(&mut self, scale: I) -> Option<&[Piece]> {
        let key = [scale.lower().to_bits(), scale.upper().to_bits()];
        if let Some(i) = self.cache.iter().rposition(|v| v.0 == key) {
            return Some(&self.cache[i].1);
        }
        let mut reused = if self.cache.len() == self.limit {
            let (_, mut p) = self.cache.swap_remove(self.slot);
            self.slot = (self.slot + 1) % self.limit;
            p.clear();
            p
        } else {
            Vec::with_capacity(self.patients.len())
        };
        let mut start = 0;
        for &(end, base) in &self.patients {
            reused.push(piece(
                self.readings[start..end].iter().copied(),
                base,
                scale,
            )?);
            start = end;
        }
        self.cache.push((key, reused));
        Some(&self.cache.last()?.1)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_shape_cache_matches_both_uncached_factors_including_evictions() {
        let mut rows = vec![];
        let mut flags = vec![];
        for i in 0..47 {
            rows.push(GaussianBand {
                normalization: I::point(2.),
                readings: (0..5)
                    .map(|j| {
                        let k = (i + j) as f64 * 0.1;
                        (I::point(k - 1.), I::new(k - 1.6, k - 0.8))
                    })
                    .collect(),
            });
            flags.push((0..5).map(|k| i % 6 == 0 || k + i % 2 >= 3).collect());
        }
        let q = vec![I::point(-1.7); rows.len()];
        for second in [false, true] {
            let mut a = Axis::new(&rows, &q, &flags, second);
            for k in (0..256).map(|k| (k * 53) % 65) {
                let z = (k as f64) / 64.;
                for x in [I::new(z, z + 0.125), I::new(z, z + 0.125), I::point(z)] {
                    let p = a.at(x).unwrap();
                    assert_eq!(p.len(), rows.len());
                    for ((b, row), mask) in p.iter().zip(&rows).zip(&flags) {
                        let c = super::super::bounds(
                            &row.readings,
                            mask,
                            second,
                            if second {
                                0.
                            } else {
                                (2.0_f64 + 1.7).next_up()
                            },
                            x,
                        )
                        .unwrap();
                        assert_eq!((b.cap, b.ends, b.sample), (c.cap, c.ends, c.sample));
                    }
                }
            }
        }
    }
}
